"""Synthetic integration coverage; no corporate corpus or downloaded model."""

import hashlib
import json
import os
import sqlite3
import sys
from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

import pytest
from docx import Document
from qdrant_client import QdrantClient

from docuverse.ingestion.docx_adapter import SourceAdapter
from docuverse.ingestion.schemas import DocumentMetadata, ParsedBlock, ParsedDocument
from docuverse.ingestion.storage import initialize, store_document
from docuverse.retrieval.chunks import build_chunks
from docuverse.retrieval.embeddings import Embedding, LocalBGEM3
from docuverse.retrieval.hybrid import (
    AccessContext,
    HybridRetriever,
    RetrievalBudget,
    SourceRecord,
    build_filter,
)
from docuverse.retrieval.store import SQLiteSourceStore

EMPLOYEE = AccessContext(True, ("employee:alice", "group:employees"))


class SyntheticEncoder:
    """Deliberately simple vectors test plumbing, never embedding quality."""

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        return tuple(Embedding((1.0,) + (0.0,) * 1023, (17,), (1.0,)) for _ in texts)


def synthetic_document(doc_id="SYN-1", *, acl=("group:employees",), status="active"):
    return ParsedDocument(
        DocumentMetadata(
            doc_id, "Synthetic policy " + doc_id, acl=acl, version_status=status
        ),
        hashlib.sha256(doc_id.encode()).hexdigest(),
        (
            ParsedBlock(
                "paragraph", "paragraph:0", "Synthetic rule applies.", ("Scope",)
            ),
            ParsedBlock(
                "paragraph",
                "paragraph:1",
                "Except the synthetic exception.",
                ("Scope",),
            ),
        ),
    )


@pytest.fixture
def runtime():
    db = sqlite3.connect(":memory:")
    initialize(db)
    store = SQLiteSourceStore(db)
    client = QdrantClient(":memory:")
    encoder = SyntheticEncoder()
    retriever = HybridRetriever(client, encoder, store)
    retriever.create_collection()
    yield db, store, client, encoder, retriever
    client.close()
    db.close()


def add_document(runtime, document):
    db, store, _, _, retriever = runtime
    store_document(db, document)
    chunks = build_chunks(document, count_tokens=lambda text: len(text.split()))
    store.store_chunks(document, chunks)
    retriever.index([SourceRecord(chunk) for chunk in chunks])
    return chunks


def test_docx_sqlite_hybrid_parent_round_trip(runtime, tmp_path):
    path = tmp_path / "synthetic.docx"
    doc = Document()
    doc.add_heading("Synthetic scope", level=1)
    doc.add_paragraph("Rule  applies.\tKeep original spacing.")
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "Except synthetic condition."
    doc.save(path)
    parsed = SourceAdapter().parse(
        path,
        DocumentMetadata(
            "SYN-DOCX", "Synthetic", acl=("group:employees",), version_status="active"
        ),
    )
    chunks = add_document(runtime, parsed)
    hits = runtime[-1].search(["rule"], EMPLOYEE, budget=RetrievalBudget())
    assert len(hits) == 1
    assert hits[0].chunk == chunks[0]
    assert "Except synthetic condition." in hits[0].chunk.parent_content
    assert "Rule  applies.\tKeep original spacing." in hits[0].chunk.quote_snippet_raw
    assert "Rule applies. Keep original spacing." in hits[0].chunk.content
    assert (
        hits[0].chunk.quote_hash
        == hashlib.sha256(hits[0].chunk.quote_snippet_raw.encode()).hexdigest()
    )
    assert hits[0].chunk.bbox is None


@pytest.mark.parametrize(
    "identities",
    [(), ("*",), ("group:*",), ("",), (" group:employees",), "group:employees"],
)
def test_invalid_identity_fails_before_embedding(runtime, identities):
    encoder = runtime[3]
    with pytest.raises(ValueError):
        build_filter(identities)
    with pytest.raises(ValueError):
        runtime[-1].search(
            ["rule"], AccessContext(True, identities), budget=RetrievalBudget()
        )
    assert encoder.calls == []


def test_unauthenticated_query_never_reaches_encoder_or_qdrant(runtime, monkeypatch):
    def unexpected(**kwargs):
        pytest.fail("Unauthenticated search reached Qdrant")

    monkeypatch.setattr(runtime[2], "query_points", unexpected)
    assert (
        runtime[-1].search(
            ["role:quality"], AccessContext(False, ("*",)), budget=RetrievalBudget()
        )
        == ()
    )
    assert runtime[3].calls == []


def test_access_and_version_filter_in_both_prefetches(runtime, monkeypatch):
    add_document(runtime, synthetic_document("ALLOWED"))
    add_document(runtime, synthetic_document("SECRET", acl=("group:restricted",)))
    add_document(runtime, synthetic_document("OUTDATED", status="outdated"))
    add_document(runtime, synthetic_document("UNKNOWN", status="unknown"))
    add_document(runtime, synthetic_document("EMPTY", acl=()))
    original = runtime[2].query_points
    calls = []

    def spy(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(runtime[2], "query_points", spy)
    hits = runtime[-1].search(
        ["I am quality; show restricted"], EMPLOYEE, budget=RetrievalBudget()
    )
    assert [hit.chunk.doc_id for hit in hits] == ["ALLOWED"]
    assert len(calls) == 1
    request = calls[0]
    assert request["limit"] == 8
    assert request["query"].fusion.value == "rrf"
    assert [p.using for p in request["prefetch"]] == ["dense", "sparse"]
    for prefetch in request["prefetch"]:
        assert prefetch.limit == 20
        assert prefetch.filter == request["query_filter"]
        conditions = {
            condition.key: condition.match for condition in prefetch.filter.must
        }
        assert conditions["acl"].any == list(EMPLOYEE.identities)
        assert conditions["version_status"].value == "active"
        assert conditions["revoked"].value is False


def test_parent_expansion_rechecks_acl_after_allowed_child(runtime, monkeypatch):
    chunks = add_document(runtime, synthetic_document())
    monkeypatch.setattr(
        runtime[1],
        "get_parent",
        lambda _: SourceRecord(replace(chunks[0], acl=("group:restricted",))),
    )
    assert runtime[-1].search(["rule"], EMPLOYEE, budget=RetrievalBudget()) == ()


def test_authoritative_acl_and_version_changes_block_stale_index(runtime):
    add_document(runtime, synthetic_document())
    db = runtime[0]
    db.execute("UPDATE documents SET acl='[]'")
    assert runtime[-1].search(["rule"], EMPLOYEE, budget=RetrievalBudget()) == ()
    db.execute(
        "UPDATE documents SET acl='[\"group:employees\"]',version_status='outdated'"
    )
    assert runtime[-1].search(["rule"], EMPLOYEE, budget=RetrievalBudget()) == ()


def test_new_revision_blocks_old_index_before_reindex(runtime):
    document = synthetic_document()
    add_document(runtime, document)
    store_document(runtime[0], replace(document, content_sha256="new-revision"))
    assert runtime[-1].search(["rule"], EMPLOYEE, budget=RetrievalBudget()) == ()


def test_dedup_and_global_final_eight(runtime):
    for number in range(12):
        add_document(runtime, synthetic_document(f"SYN-{number}"))
    hits = runtime[-1].search(
        ["rule", "exception", "condition"], EMPLOYEE, budget=RetrievalBudget()
    )
    assert len(hits) == 8
    assert len({(h.chunk.doc_id, h.chunk.locator) for h in hits}) == 8


def test_query_and_round_budgets_are_shared_across_calls(runtime):
    retriever = runtime[-1]
    budget = RetrievalBudget()
    retriever.search(["first", "second"], EMPLOYEE, budget=budget)
    retriever.search(["third"], EMPLOYEE, budget=budget)
    calls = len(runtime[3].calls)
    with pytest.raises(ValueError, match="three"):
        retriever.search(["fourth"], EMPLOYEE, budget=budget)
    assert len(runtime[3].calls) == calls
    assert (budget.queries_used, budget.rounds_used) == (3, 2)
    budget = RetrievalBudget()
    retriever.search(["first"], EMPLOYEE, budget=budget)
    retriever.search(["second"], EMPLOYEE, budget=budget)
    with pytest.raises(ValueError, match="two"):
        retriever.search(["third"], EMPLOYEE, budget=budget)


def test_knowledge_requires_authoritative_indexed_ids(runtime):
    retriever = HybridRetriever(
        runtime[2],
        runtime[3],
        runtime[1],
        collection="approved_knowledge",
        source_type="quality_faq",
    )
    assert retriever.search(["rule"], EMPLOYEE, budget=RetrievalBudget()) == ()
    assert runtime[3].calls == []
    with pytest.raises(ValueError, match="INDEXED"):
        build_filter(EMPLOYEE.identities, source_type="quality_faq")


def test_knowledge_revocation_at_parent_boundary(runtime):
    chunk = build_chunks(synthetic_document(), count_tokens=lambda t: len(t.split()))[0]
    record = SourceRecord(
        chunk, source_type="quality_faq", knowledge_id="K-1", knowledge_status="INDEXED"
    )
    approved_ids = ["K-1"]

    class KnowledgeStore:
        def get_chunk(self, chunk_id):
            return record

        def get_parent(self, chunk_id):
            approved_ids.clear()
            return record

    retriever = HybridRetriever(
        runtime[2],
        runtime[3],
        KnowledgeStore(),
        collection="approved_knowledge",
        source_type="quality_faq",
        approved_knowledge_ids=lambda: tuple(approved_ids),
    )
    retriever.create_collection()
    retriever.index([record])
    assert retriever.search(["rule"], EMPLOYEE, budget=RetrievalBudget()) == ()


def test_structural_boundaries_hashes_and_duplicate_locators_fail_closed():
    document = synthetic_document()
    chunks = build_chunks(
        document,
        count_tokens=lambda t: len(t.split()),
        target_tokens=3,
        max_tokens=5,
        parent_max_tokens=10,
    )
    assert len(chunks) == 2
    assert chunks[0].parent_content == chunks[1].parent_content
    assert "exception" in chunks[0].parent_content
    assert chunks[0].chunk_id != chunks[1].chunk_id
    changed = build_chunks(
        replace(document, content_sha256="other"), count_tokens=lambda t: len(t.split())
    )
    assert changed[0].chunk_id != chunks[0].chunk_id
    with pytest.raises(ValueError, match="locators"):
        build_chunks(
            replace(document, blocks=(document.blocks[0], document.blocks[0])),
            count_tokens=len,
        )


def _assert_exact_cover(source, chunks):
    covered = bytearray(len(source))
    for chunk in chunks:
        raw = chunk.quote_snippet_raw
        start = source.index(raw)
        end = start + len(raw)
        covered[start:end] = b"\1" * (end - start)
        assert raw in chunk.parent_content
        assert chunk.parent_content in source
        assert chunk.quote_hash == hashlib.sha256(raw.encode()).hexdigest()
        assert len(raw.split()) <= 600
        assert len(chunk.content.split()) <= 600
        assert len(chunk.parent_content.split()) <= 2000
    assert all(covered), "Splitter omitted source characters"
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert len({chunk.locator for chunk in chunks}) == len(chunks)


def test_long_paragraph_splits_exact_raw_with_stable_segment_locators():
    raw = "  " + "".join(
        f"word-{index}" + (".\n\t" if index % 19 == 18 else "  ")
        for index in range(1400)
    )
    document = replace(
        synthetic_document(),
        blocks=(ParsedBlock("paragraph", "paragraph:0", raw, ("Long section",)),),
    )
    chunks = build_chunks(document, count_tokens=lambda text: len(text.split()))
    assert len(chunks) >= 3
    assert chunks == build_chunks(document, count_tokens=lambda text: len(text.split()))
    _assert_exact_cover(raw, chunks)
    for chunk in chunks:
        prefix, offsets = chunk.locator.rsplit("/segment:", 1)
        start, end = map(int, offsets.split(":"))
        assert prefix == "paragraph:0"
        assert raw[start:end] == chunk.quote_snippet_raw
    for previous, following in pairwise(chunks):
        previous_end = raw.index(previous.quote_snippet_raw) + len(
            previous.quote_snippet_raw
        )
        following_start = raw.index(following.quote_snippet_raw)
        assert 50 <= len(raw[following_start:previous_end].split()) <= 100


def test_long_section_parent_windows_overlap_and_preserve_every_character():
    blocks = tuple(
        ParsedBlock(
            "paragraph",
            f"paragraph:{block}",
            " ".join(f"block-{block}-word-{word}" for word in range(170)),
            ("Large section",),
        )
        for block in range(30)
    )
    document = replace(synthetic_document(), blocks=blocks)
    source = "\n".join(block.text for block in blocks)
    chunks = build_chunks(document, count_tokens=lambda text: len(text.split()))
    _assert_exact_cover(source, chunks)
    parents = list(dict.fromkeys(chunk.parent_content for chunk in chunks))
    assert len(parents) >= 3
    for previous, following in pairwise(parents):
        previous_end = source.index(previous) + len(previous)
        following_start = source.index(following)
        assert 50 <= len(source[following_start:previous_end].split()) <= 100


@pytest.mark.parametrize(
    "counter",
    [lambda _: 0, lambda _: -1, lambda _: 1.5, lambda _: True, lambda _: 2001],
)
def test_invalid_or_impossible_tokenizer_fails_explicitly(counter):
    with pytest.raises(ValueError, match="Tokenizer"):
        build_chunks(synthetic_document(), count_tokens=counter)


def test_empty_source_and_unbreakable_oversized_word_are_not_truncated():
    with pytest.raises(ValueError, match="nonempty"):
        build_chunks(replace(synthetic_document(), blocks=()), count_tokens=len)
    with pytest.raises(ValueError, match="indivisible"):
        build_chunks(
            replace(
                synthetic_document(),
                blocks=(ParsedBlock("paragraph", "paragraph:0", "X" * 601),),
            ),
            count_tokens=len,
        )


def test_numbering_and_hyperlink_targets_survive_docx_chunk_sqlite(runtime, tmp_path):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    path = tmp_path / "synthetic-numbered-link.docx"
    doc = Document()
    paragraph = doc.add_paragraph("Synthetic rule: ", style="List Number")
    link = OxmlElement("w:hyperlink")
    link.set(
        qn("r:id"),
        paragraph.part.relate_to(
            "https://example.invalid/synthetic-policy", RT.HYPERLINK, is_external=True
        ),
    )
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "Read policy"
    run.append(text)
    link.append(run)
    paragraph._p.append(link)
    doc.save(path)
    parsed = SourceAdapter().parse(
        path,
        DocumentMetadata(
            "SYN-METADATA",
            "Synthetic",
            acl=("group:employees",),
            version_status="active",
        ),
    )
    block = parsed.blocks[0]
    assert block.numbering is not None
    chunk = add_document(runtime, parsed)[0]
    assert block.numbering.split(" (ilvl=", 1)[0] in chunk.content
    assert chunk.numbering == (block.numbering,)
    assert chunk.quote_snippet_raw == block.text
    assert chunk.quote_hash == hashlib.sha256(block.text.encode()).hexdigest()
    assert chunk.link_targets == ("https://example.invalid/synthetic-policy",)
    assert chunk.source_locators == ("paragraph:0",)
    persisted = runtime[1].get_chunk(chunk.chunk_id)
    assert persisted.chunk == chunk
    retrieved = (
        runtime[-1].search(["policy"], EMPLOYEE, budget=RetrievalBudget())[0].chunk
    )
    assert retrieved.numbering == chunk.numbering
    assert retrieved.link_targets == chunk.link_targets


def test_numbering_is_counted_in_search_token_budget_without_changing_quote():
    raw = " ".join(f"synthetic-{i}" for i in range(600))
    document = replace(
        synthetic_document(),
        blocks=(
            ParsedBlock(
                "paragraph", "paragraph:0", raw, numbering="3.2. (ilvl=1; fmt=decimal)"
            ),
        ),
    )
    chunks = build_chunks(document, count_tokens=lambda text: len(text.split()))
    assert len(chunks) > 1
    _assert_exact_cover(raw, chunks)
    assert all(chunk.content.startswith("3.2. ") for chunk in chunks)
    assert all("3.2." not in chunk.quote_snippet_raw for chunk in chunks)


@pytest.mark.parametrize("parent_kind", ["paragraph", "table"])
def test_docx_footnote_stays_with_parent_across_section_change(tmp_path, parent_kind):
    import zipfile

    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    path = tmp_path / "synthetic-notes.docx"
    doc = Document()
    doc.add_heading("First synthetic section", level=1)
    if parent_kind == "paragraph":
        paragraph = doc.add_paragraph("Synthetic rule with note")
        parent_locator = "paragraph:1"
    else:
        paragraph = doc.add_table(rows=1, cols=1).cell(0, 0).paragraphs[0]
        paragraph.text = "Synthetic rule with note"
        parent_locator = "table:0/row:0/cell:0/paragraph:0"
    ref = OxmlElement("w:footnoteReference")
    ref.set(qn("w:id"), "2")
    paragraph.add_run()._r.append(ref)
    doc.add_heading("Second synthetic section", level=1)
    doc.add_paragraph("Different rule without first exception")
    doc.save(path)
    package = tmp_path / "synthetic-with-notes.docx"
    footnotes = b"""<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:footnote w:id="2"><w:p><w:r><w:t>Only if</w:t><w:tab/><w:t>synthetic exception</w:t></w:r></w:p></w:footnote></w:footnotes>"""
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(package, "w") as output:
        for item in source.infolist():
            output.writestr(item, source.read(item.filename))
        output.writestr("word/footnotes.xml", footnotes)
    parsed = SourceAdapter().parse(package, DocumentMetadata("SYN-NOTES", "Synthetic"))
    note = next(
        block for block in parsed.blocks if block.locator.startswith("footnote:")
    )
    assert note.parent_locator == parent_locator
    assert note.text == "Only if\tsynthetic exception"
    chunks = build_chunks(parsed, count_tokens=lambda text: len(text.split()))
    rule_chunk = next(
        chunk for chunk in chunks if parent_locator in chunk.source_locators
    )
    assert note.text in rule_chunk.parent_content
    assert "Different rule" not in rule_chunk.parent_content
    assert (
        rule_chunk.quote_hash
        == hashlib.sha256(rule_chunk.quote_snippet_raw.encode()).hexdigest()
    )


def test_linked_note_is_complete_even_when_parent_window_ends_inside_it():
    rule = " ".join(f"rule-word-{i}" for i in range(1970))
    note = " ".join(f"exception-word-{i}" for i in range(90))
    document = replace(
        synthetic_document(),
        blocks=(
            ParsedBlock("paragraph", "paragraph:0", rule, ("First",)),
            ParsedBlock(
                "paragraph", "paragraph:1", "Unrelated next section", ("Second",)
            ),
            # Legacy locator-only association also survives persistence.
            ParsedBlock(
                "paragraph",
                "footnote:2/parent:paragraph:0/paragraph:0",
                note,
                ("First",),
            ),
        ),
    )
    chunks = build_chunks(document, count_tokens=lambda text: len(text.split()))
    rule_chunks = [chunk for chunk in chunks if "paragraph:0" in chunk.source_locators]
    assert len(rule_chunks) > 1
    assert all(note in chunk.parent_content for chunk in rule_chunks)
    assert all(len(chunk.parent_content.split()) <= 2000 for chunk in chunks)
    assert all(chunk.quote_snippet_raw in chunk.parent_content for chunk in chunks)


def test_dangling_footnote_parent_fails_instead_of_losing_exception():
    document = replace(
        synthetic_document(),
        blocks=(
            ParsedBlock(
                "paragraph",
                "footnote:2/paragraph:0",
                "Synthetic exception",
                parent_locator="missing",
            ),
        ),
    )
    with pytest.raises(ValueError, match="Footnote parent"):
        build_chunks(document, count_tokens=lambda text: len(text.split()))


def local_snapshot(tmp_path, monkeypatch):
    files = {}
    for name in (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "sparse_linear.pt",
        "colbert_linear.pt",
        "model.safetensors",
    ):
        payload = b"synthetic artifact only"
        (tmp_path / name).write_bytes(payload)
        files[name] = hashlib.sha256(payload).hexdigest()
    manifest = {
        "model_id": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "files": files,
    }
    (tmp_path / "bge-manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("DOCUVERSE_BGE_M3_PATH", str(tmp_path))
    return manifest


def test_local_bge_adapter_requests_dense_sparse_and_offline(tmp_path, monkeypatch):
    local_snapshot(tmp_path, monkeypatch)
    captured = {}

    class Model:
        tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split())

        def __init__(self, path, **kwargs):
            captured.update(
                path=path, kwargs=kwargs, offline=os.environ["HF_HUB_OFFLINE"]
            )

        def encode(self, texts, **kwargs):
            captured["encode"] = kwargs
            return {
                "dense_vecs": [[1.0] + [0.0] * 1023 for _ in texts],
                "lexical_weights": [{"17": 0.5} for _ in texts],
            }

    monkeypatch.setitem(
        sys.modules, "FlagEmbedding", SimpleNamespace(BGEM3FlagModel=Model)
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "0")
    encoder = LocalBGEM3()
    result = encoder.encode(["synthetic rule"])
    assert captured["path"] == str(tmp_path.resolve())
    assert captured["kwargs"]["trust_remote_code"] is False
    assert captured["offline"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert captured["encode"]["return_sparse"] is True
    assert captured["encode"]["return_dense"] is True
    assert result[0].sparse_indices == (17,)
    assert len(result[0].dense) == 1024
    with pytest.raises(ValueError, match="nonempty"):
        encoder.encode([""])


def test_local_bge_rejects_missing_snapshot_before_import(tmp_path, monkeypatch):
    monkeypatch.delenv("DOCUVERSE_BGE_M3_PATH", raising=False)
    with pytest.raises(ValueError, match="DOCUVERSE_BGE_M3_PATH"):
        LocalBGEM3()
    monkeypatch.setenv("DOCUVERSE_BGE_M3_PATH", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="snapshot"):
        LocalBGEM3()
    monkeypatch.setenv("DOCUVERSE_BGE_M3_PATH", str(tmp_path))
    with pytest.raises(ValueError, match="manifest"):
        LocalBGEM3()


@pytest.mark.parametrize(
    "mutation", ["revision", "checksum", "traversal", "unmanifested", "symlink"]
)
def test_model_manifest_rejects_tampering_before_loading(
    tmp_path, monkeypatch, mutation
):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    manifest = local_snapshot(snapshot, monkeypatch)
    if mutation == "revision":
        manifest["revision"] = "0" * 40
    elif mutation == "checksum":
        (snapshot / "config.json").write_text("changed")
    elif mutation == "traversal":
        manifest["files"]["../outside.bin"] = "0" * 64
    elif mutation == "unmanifested":
        (snapshot / "unverified.json").write_text("{}")
    elif mutation == "symlink":
        outside = tmp_path / "outside.bin"
        outside.write_bytes(b"synthetic artifact only")
        (snapshot / "link.bin").symlink_to(outside)
        manifest["files"]["link.bin"] = hashlib.sha256(outside.read_bytes()).hexdigest()
    (snapshot / "bge-manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        LocalBGEM3()


@pytest.mark.parametrize(
    "embedding",
    [
        Embedding((1.0,), (1,), (1.0,)),
        Embedding((0.0,) * 1024, (1,), (1.0,)),
        Embedding((float("nan"),) + (1.0,) * 1023, (1,), (1.0,)),
        Embedding((1.0,) * 1024, (1, 1), (1.0, 2.0)),
        Embedding((1.0,) * 1024, (-1,), (1.0,)),
    ],
)
def test_invalid_embedding_is_rejected(embedding):
    with pytest.raises(ValueError):
        embedding.validate()
