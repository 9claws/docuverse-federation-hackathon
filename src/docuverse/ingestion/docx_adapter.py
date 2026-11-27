"""DOCX SourceAdapter with deterministic paragraph/table locators."""

import re
import zipfile
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from defusedxml import ElementTree
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from .schemas import DocumentMetadata, ParsedBlock, ParsedDocument


class SourceAdapter:
    max_file_bytes = 32 * 1024 * 1024
    max_uncompressed_bytes = 128 * 1024 * 1024

    def parse(self, path: str | Path, metadata: DocumentMetadata) -> ParsedDocument:
        path = Path(path)
        with path.open("rb") as source:
            data = source.read(self.max_file_bytes + 1)
        if len(data) > self.max_file_bytes:
            raise ValueError("DOCX exceeds compressed size limit")
        with zipfile.ZipFile(BytesIO(data)) as package:
            if (
                sum(item.file_size for item in package.infolist())
                > self.max_uncompressed_bytes
            ):
                raise ValueError("DOCX exceeds uncompressed size limit")
        doc = Document(BytesIO(data))
        blocks = []
        pi = ti = 0
        headings: list[str] = []
        numbering = _numbering_map(doc)
        number_counts = defaultdict(dict)
        note_sections = {}
        for child in doc.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                p = Paragraph(child, doc)
                paragraph_text = _paragraph_text(p._p)
                if paragraph_text.strip():
                    style = p.style.name if p.style else ""
                    match = re.match(r"Heading\s+(\d+)", style, re.IGNORECASE)
                    section = tuple(headings)
                    if match:
                        level = max(1, int(match.group(1)))
                        headings = headings[: level - 1] + [paragraph_text.strip()]
                        section = tuple(headings)
                    number = _paragraph_number(
                        p, doc, numbering, number_counts
                    )
                    blocks.append(
                        ParsedBlock(
                            "paragraph", f"paragraph:{pi}", paragraph_text, section, number,
                            link_targets=_link_targets(p._p, p.part),
                        )
                    )
                    for ref in p._p.iter():
                        if ref.tag.endswith("}footnoteReference") or ref.tag.endswith(
                            "}endnoteReference"
                        ):
                            note_sections[
                                (
                                    "footnote"
                                    if ref.tag.endswith("}footnoteReference")
                                    else "endnote",
                                    ref.get(
                                        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}id"
                                    ),
                                )
                            ] = (section, f"paragraph:{pi}")
                pi += 1
            elif tag == "tbl":
                table = Table(child, doc)
                for ri, row in enumerate(table.rows):
                    for ci, cell in enumerate(row.cells):
                        _extract_cell(
                            cell,
                            f"table:{ti}/row:{ri}/cell:{ci}",
                            tuple(headings),
                            blocks,
                            note_sections,
                            doc,
                            numbering,
                            number_counts,
                        )
                ti += 1
        # Notes are retained as source blocks where Word stores them in a separate OOXML part.
        with zipfile.ZipFile(BytesIO(data)) as archive:
            names = set(archive.namelist())
            for part, kind in (
                ("word/footnotes.xml", "footnote"),
                ("word/endnotes.xml", "endnote"),
            ):
                if part not in names:
                    continue
                root = ElementTree.fromstring(archive.read(part))
                for node in root:
                    note_id = node.get(
                        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}id"
                    )
                    for paragraph_index, paragraph in enumerate(
                        node.findall(
                            ".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"
                        )
                    ):
                        text = _paragraph_text(paragraph)
                        if text.strip():
                            section, parent = note_sections.get(
                                (kind, note_id), ((), None)
                            )
                            parent_locator = f"/parent:{parent}" if parent else ""
                            blocks.append(
                                ParsedBlock(
                                    "paragraph",
                                    f"{kind}:{note_id}{parent_locator}/paragraph:{paragraph_index}",
                                    text,
                                    section,
                                    parent_locator=parent,
                                )
                            )
        return ParsedDocument(metadata, sha256(data).hexdigest(), tuple(blocks))


def _extract_cell(
    cell, locator: str, section_path: tuple[str, ...], blocks: list, note_sections: dict,
    doc, numbering, number_counts,
) -> None:
    p_index = t_index = 0
    for child in cell._tc.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            from docx.text.paragraph import Paragraph

            paragraph = Paragraph(child, cell._parent)
            paragraph_text = _paragraph_text(paragraph._p)
            if paragraph_text.strip():
                number = _paragraph_number(paragraph, doc, numbering, number_counts)
                for ref in paragraph._p.iter():
                    if ref.tag.endswith("}footnoteReference") or ref.tag.endswith("}endnoteReference"):
                        kind = "footnote" if ref.tag.endswith("}footnoteReference") else "endnote"
                        note_id = ref.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}id")
                        # The caller records section association after parsing this cell.
                        note_sections[(kind, note_id)] = (
                            section_path,
                            f"{locator}/paragraph:{p_index}",
                        )
                blocks.append(
                    ParsedBlock(
                        "table_cell",
                        f"{locator}/paragraph:{p_index}",
                        paragraph_text,
                        section_path,
                        numbering=number,
                        link_targets=_link_targets(paragraph._p, paragraph.part),
                    )
                )
            p_index += 1
        elif tag == "tbl":
            nested = Table(child, cell._parent)
            for ri, row in enumerate(nested.rows):
                for ci, nested_cell in enumerate(row.cells):
                    _extract_cell(
                        nested_cell,
                        f"{locator}/nested:{t_index}/row:{ri}/cell:{ci}",
                        section_path,
                        blocks,
                        note_sections,
                        doc,
                        numbering,
                        number_counts,
                    )
            t_index += 1


def _style_numbering(doc, style_id: str) -> str | None:
    style = doc.styles.element
    for node in style.iter():
        if (
            node.tag.endswith("}style")
            and node.get(
                "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}styleId"
            )
            == style_id
        ):
            for child in node.iter():
                if child.tag.endswith("}numId"):
                    return child.get(
                        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val"
                    )
    return None


def _numbering_map(doc) -> dict[str, dict[int, tuple[str, int, str, int | None]]]:
    result = {}
    root = doc.part.numbering_part.element
    for num in root:
        if not num.tag.endswith("}num"):
            continue
        num_id = num.get(
            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}numId"
        )
        abstract = next(
            (
                e.get(
                    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val"
                )
                for e in num
                if e.tag.endswith("}abstractNumId")
            ),
            None,
        )
        definition = next(
            (
                e
                for e in root
                if e.tag.endswith("}abstractNum")
                and e.get(
                    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}abstractNumId"
                )
                == abstract
            ),
            None,
        )
        levels = {}
        for lvl in (definition if definition is not None else []):
            if not lvl.tag.endswith("}lvl"):
                continue
            ilvl = int(lvl.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}ilvl", "0"))
            def value(name, default, *, level_node=lvl):
                item = next((x for x in level_node if x.tag.endswith("}" + name)), None)
                return item.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val", default) if item is not None else default
            fmt = value("numFmt", "bullet")
            start = int(value("start", "1"))
            template = value("lvlText", f"%{ilvl + 1}.")
            restart_node = next((x for x in lvl if x.tag.endswith("}lvlRestart")), None)
            restart_val = restart_node.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val") if restart_node is not None else None
            restart = (int(restart_val) - 1 if int(restart_val) > 0 else None) if restart_val is not None else (ilvl - 1 if ilvl > 0 else None)
            override = next((e for e in num if e.tag.endswith("}lvlOverride") and int(e.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}ilvl", "0")) == ilvl), None)
            if override is not None:
                start_override = next((x for x in override if x.tag.endswith("}startOverride")), None)
                if start_override is not None:
                    start = int(start_override.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val"))
                replacement = next((x for x in override if x.tag.endswith("}lvl")), None)
                if replacement is not None:
                    template = next((x.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val") for x in replacement if x.tag.endswith("}lvlText")), template)
            levels[ilvl] = (fmt, start, template, restart)
        result[num_id] = levels
    return result


def _paragraph_text(node) -> str:
    text = []
    for item in node.iter():
        if item.tag.endswith("}t"):
            text.append(item.text or "")
        elif item.tag.endswith("}tab"):
            text.append("\t")
        elif item.tag.endswith("}br") or item.tag.endswith("}cr"):
            text.append("\n")
    return "".join(text)


def _link_targets(node, part) -> tuple[str, ...]:
    targets = []
    for link in node.iter():
        if not link.tag.endswith("}hyperlink"):
            continue
        rid = link.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        anchor = link.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}anchor")
        if rid and rid in part.rels:
            targets.append(str(part.rels[rid].target_ref))
        elif anchor:
            targets.append(f"#{anchor}")
    return tuple(targets)


def _paragraph_number(paragraph, doc, numbering, number_counts):
    num_pr = paragraph._p.pPr.numPr if paragraph._p.pPr is not None else None
    num_id = num_pr.numId.val if num_pr is not None and num_pr.numId is not None else None
    ilvl = int(num_pr.ilvl.val) if num_pr is not None and num_pr.ilvl is not None else 0
    if num_id is None and paragraph.style is not None and paragraph.style.style_id:
        num_id = _style_numbering(doc, paragraph.style.style_id)
    number_info = numbering.get(str(num_id)) if num_id is not None else None
    if not number_info:
        return None
    level_info = number_info.get(ilvl, number_info.get(0))
    if level_info is None:
        return None
    fmt, start, template, restart = level_info
    counts = number_counts[str(num_id)]
    counts[ilvl] = counts.get(ilvl, start - 1) + 1
    for child_level, child_info in number_info.items():
        if child_level > ilvl and child_info[3] == ilvl:
            counts.pop(child_level, None)
    level_formats = {level: info[0] for level, info in number_info.items()}
    return (
        f"{_format_number(template, counts, ilvl, fmt, level_formats)} "
        f"[start={start};restart={restart};lvlText={template}]"
    )


def _format_number(template, counts, ilvl, fmt, level_formats):
    def replace(match):
        level = int(match.group(1)) - 1
        count = counts.get(level, 1)
        style = level_formats.get(level, fmt)
        if style == "lowerLetter":
            label = chr(96 + (count - 1) % 26 + 1)
        elif style == "upperLetter":
            label = chr(64 + (count - 1) % 26 + 1)
        elif style == "lowerRoman":
            label = _roman(count).lower()
        elif style == "upperRoman":
            label = _roman(count)
        elif style == "bullet":
            label = "•"
        else:
            label = str(count)
        return label
    return re.sub(r"%(\d+)", replace, template) + f" (ilvl={ilvl}; fmt={fmt})"


def _roman(number):
    result = ""
    for value, symbol in ((1000,"M"),(900,"CM"),(500,"D"),(400,"CD"),(100,"C"),(90,"XC"),(50,"L"),(40,"XL"),(10,"X"),(9,"IX"),(5,"V"),(4,"IV"),(1,"I")):
        while number >= value:
            result += symbol
            number -= value
    return result


def parse(path: str | Path, *, metadata: DocumentMetadata) -> ParsedDocument:
    return SourceAdapter().parse(path, metadata)
