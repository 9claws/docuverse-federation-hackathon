"""Structural chunks preserve source text separately from search normalization."""

import hashlib
import re
import unicodedata
from collections.abc import Callable
from dataclasses import replace

from docuverse.ingestion.schemas import Chunk, ParsedBlock, ParsedDocument


def build_chunks(
    document: ParsedDocument,
    *,
    count_tokens: Callable[[str], int],
    target_tokens: int = 300,
    max_tokens: int = 600,
    parent_max_tokens: int = 2000,
    overlap_tokens: int = 75,
) -> tuple[Chunk, ...]:
    """Split exact raw spans at structural, sentence, then word boundaries.

    Oversized parents overlap by up to ``overlap_tokens`` tokenizer tokens. Child
    chunks overlap only when a long source block crosses their boundary. Every
    child remains an exact substring of its parent; nothing is truncated.
    """
    limits = (target_tokens, max_tokens, parent_max_tokens, overlap_tokens)
    if any(type(value) is not int for value in limits):
        raise ValueError("Chunk limits must be integers")
    if not 0 < target_tokens <= max_tokens <= parent_max_tokens or overlap_tokens < 0:
        raise ValueError("Invalid chunk limits")

    def tokens(text: str) -> int:
        value = count_tokens(text)
        if type(value) is not int or value <= 0:
            raise ValueError(
                "Tokenizer must return a positive integer for nonempty text"
            )
        return value

    if not document.metadata.doc_id or not document.content_sha256:
        raise ValueError("Document identity and revision are required")
    sections: list[list[ParsedBlock]] = []
    seen_locators: set[str] = set()
    ordered_blocks, linked_notes = _with_attached_notes(document.blocks)
    for block in ordered_blocks:
        if not block.locator or block.locator in seen_locators:
            raise ValueError("Source locators must be unique and nonempty")
        seen_locators.add(block.locator)
        if not block.text.strip():
            continue
        if not sections or sections[-1][-1].section_path != block.section_path:
            sections.append([])
        sections[-1].append(block)

    if not sections:
        raise ValueError("Document contains no nonempty source text")
    chunks = []
    emitted_spans: set[tuple[int, int, int]] = set()
    m = document.metadata
    for section_index, section in enumerate(sections):
        raw_section = "\n".join(b.text for b in section)
        positions = []
        position = 0
        for block in section:
            positions.append((position, position + len(block.text), block))
            position += len(block.text) + 1
        structural_boundaries = {end for _, end, _ in positions}
        parent_windows = _spans(
            raw_section,
            tokens,
            limit=parent_max_tokens,
            target=parent_max_tokens - min(overlap_tokens, parent_max_tokens // 4),
            overlap=min(overlap_tokens, parent_max_tokens // 4),
            natural_boundaries=structural_boundaries,
        )
        for parent_start, parent_end in parent_windows:
            parent = raw_section[parent_start:parent_end]
            boundaries = {
                end - parent_start
                for end in structural_boundaries
                if parent_start < end <= parent_end
            }
            child_windows = _spans(
                parent,
                tokens,
                limit=max_tokens,
                target=target_tokens,
                overlap=min(overlap_tokens, max_tokens // 4),
                natural_boundaries=boundaries,
                overlap_only_inside_blocks=True,
                search_span=lambda lo, hi, offset=parent_start, text=raw_section, spans=positions: (
                    _search_content(text, spans, lo + offset, hi + offset)
                ),
            )
            for child_start, child_end in child_windows:
                start, end = parent_start + child_start, parent_start + child_end
                if (section_index, start, end) in emitted_spans:
                    continue
                emitted_spans.add((section_index, start, end))
                raw = raw_section[start:end]
                group = [
                    block for lo, hi, block in positions if lo < end and hi > start
                ]
                if not group or not raw.strip():
                    raise ValueError("Splitter produced an empty source span")
                locator = group[0].locator
                if len(group) > 1:
                    locator += ".." + group[-1].locator
                whole_start = next(
                    lo for lo, _, block in positions if block is group[0]
                )
                whole_end = next(hi for _, hi, block in positions if block is group[-1])
                if start != whole_start or end != whole_end:
                    locator += f"/segment:{start}:{end}"
                chunk_id = hashlib.sha256(
                    f"{m.doc_id}\0{document.content_sha256}\0{locator}".encode()
                ).hexdigest()[:24]
                signals = tuple(
                    dict.fromkeys(s for b in group for s in b.injection_signals)
                )
                parent_context = _note_context(
                    parent, raw, group, linked_notes, tokens, parent_max_tokens
                )
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=m.doc_id,
                        doc_title=m.title,
                        document_type=m.document_type,
                        department=m.department,
                        process=m.process,
                        stage=m.stage,
                        section_path=group[0].section_path,
                        content=_search_content(raw_section, positions, start, end),
                        parent_content=parent_context,
                        quote_snippet_raw=raw,
                        quote_hash=hashlib.sha256(raw.encode()).hexdigest(),
                        locator=locator,
                        bbox=None,
                        version=m.version,
                        version_status=m.version_status,
                        effective_date=m.effective_date,
                        supersedes=m.supersedes,
                        visibility=m.visibility,
                        acl=m.acl,
                        has_injection_signal=any(b.has_injection_signal for b in group),
                        injection_signals=signals,
                        numbering=tuple(b.numbering for b in group if b.numbering),
                        link_targets=tuple(
                            dict.fromkeys(
                                target for b in group for target in b.link_targets
                            )
                        ),
                        source_locators=tuple(b.locator for b in group),
                    )
                )
    return tuple(chunks)


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _note_parent(block: ParsedBlock) -> str | None:
    if block.parent_locator:
        return block.parent_locator
    # Legacy persisted records retain the parent in their source locator.
    if (
        block.locator.startswith(("footnote:", "endnote:"))
        and "/parent:" in block.locator
    ):
        return block.locator.split("/parent:", 1)[1].rsplit("/paragraph:", 1)[0]
    return None


def _with_attached_notes(blocks: tuple[ParsedBlock, ...]):
    by_locator = {}
    for block in blocks:
        if not block.locator or block.locator in by_locator:
            raise ValueError("Source locators must be unique and nonempty")
        by_locator[block.locator] = block
    attached: dict[str, list[ParsedBlock]] = {}
    body = []
    for block in blocks:
        parent = _note_parent(block)
        if parent is None:
            body.append(block)
            continue
        if parent not in by_locator or _note_parent(by_locator[parent]) is not None:
            raise ValueError("Footnote parent must identify an existing source block")
        attached.setdefault(parent, []).append(
            replace(
                block,
                section_path=by_locator[parent].section_path,
                parent_locator=parent,
            )
        )
    ordered = []
    for block in body:
        ordered.append(block)
        ordered.extend(attached.get(block.locator, ()))
    return ordered, attached


def _search_content(text, positions, start: int, end: int) -> str:
    pieces = []
    for lo, hi, block in positions:
        if lo < end and hi > start:
            piece = text[max(start, lo) : min(end, hi)]
            if block.numbering:
                # Keep full numbering metadata separately; embed the actual label.
                label = block.numbering.split(" (ilvl=", 1)[0]
                piece = label + " " + piece
            pieces.append(piece)
    return _normalized("\n".join(pieces))


def _note_context(parent, raw, group, linked_notes, tokens, limit):
    notes = list(
        dict.fromkeys(
            note.text for block in group for note in linked_notes.get(block.locator, ())
        )
    )
    missing = [text for text in notes if text not in parent]
    if not missing:
        return parent
    expanded = parent + "\n" + "\n".join(missing)
    if tokens(expanded) <= limit:
        return expanded
    # Retain the exact cited span and complete linked exceptions rather than
    # unrelated neighbouring paragraphs when the context window is full.
    expanded = raw + "\n" + "\n".join(text for text in notes if text not in raw)
    if tokens(expanded) > limit:
        raise ValueError("Cited span and its linked notes exceed parent token limit")
    return expanded


def _spans(
    text: str,
    tokens: Callable[[str], int],
    *,
    limit: int,
    target: int,
    overlap: int,
    natural_boundaries: set[int],
    overlap_only_inside_blocks: bool = False,
    search_span: Callable[[int, int], str] | None = None,
) -> list[tuple[int, int]]:
    """Produce covering half-open spans, preserving whitespace and forward progress."""
    if not text.strip():
        raise ValueError("Cannot split empty text")

    def fits(start: int, end: int, cap: int = limit) -> bool:
        raw = text[start:end]
        normalized = search_span(start, end) if search_span else _normalized(raw)
        return bool(normalized) and tokens(raw) <= cap and tokens(normalized) <= cap

    word_ends = {match.end() for match in re.finditer(r"\S+\s*", text)}
    sentence_ends = {match.end() for match in re.finditer(r'[.!?]["»”)]*\s+', text)}
    all_ends = sorted(word_ends | natural_boundaries | {len(text)})
    natural = sentence_ends | natural_boundaries
    spans = []
    start = 0
    while start < len(text):
        if fits(start, len(text)):
            spans.append((start, len(text)))
            break
        candidates = [
            end for end in all_ends if end > start and text[start:end].strip()
        ]
        # Token counts can decrease at BPE boundaries. Binary search selects a
        # fitting boundary, not necessarily the longest; every chosen span is
        # checked explicitly and no monotonicity is needed for safety.
        low, high = 0, len(candidates) - 1
        selected = None
        while low <= high:
            middle = (low + high) // 2
            if fits(start, candidates[middle]):
                selected = candidates[middle]
                low = middle + 1
            else:
                high = middle - 1
        if selected is None:
            raise ValueError(
                "Tokenizer cannot fit an indivisible word into chunk limit"
            )
        preferred = [
            end
            for end in candidates
            if end <= selected
            and end in natural
            and tokens(text[start:end]) >= target
            and fits(start, end)
        ]
        end = preferred[-1] if preferred else selected
        spans.append((start, end))
        if end == len(text):
            break
        needs_overlap = not overlap_only_inside_blocks or end not in natural_boundaries
        next_start = end
        if overlap and needs_overlap:
            # Choose an exact suffix on word boundaries within the overlap cap.
            suffix_starts = [
                match.start() + start
                for match in re.finditer(r"\S+", text[start:end])
                if match.start() + start > start
            ]
            for candidate in reversed(suffix_starts):
                if tokens(text[candidate:end]) <= overlap:
                    next_start = candidate
                else:
                    break
            # Overlap must leave room for at least the next word. Otherwise
            # reduce it rather than stall or omit the new source material.
            next_end = next((boundary for boundary in all_ends if boundary > end), None)
            if next_end is not None:
                while next_start < end and not fits(next_start, next_end):
                    next_start = next(
                        (point for point in suffix_starts if point > next_start), end
                    )
        if next_start <= start:
            raise ValueError("Tokenizer prevents forward progress")
        start = next_start
    return spans
