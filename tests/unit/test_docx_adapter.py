import json
import sqlite3

import pytest
from docx import Document

from docuverse.ingestion.docx_adapter import SourceAdapter
from docuverse.ingestion.schemas import DocumentMetadata
from docuverse.ingestion.storage import initialize, store_document


def test_four_synthetic_documents_and_reindex(tmp_path):
    db = sqlite3.connect(":memory:")
    initialize(db)
    adapter = SourceAdapter()
    for i in range(4):
        path = tmp_path / f"synthetic-{i}.docx"
        doc = Document()
        doc.add_paragraph(f"Synthetic rule {i}")
        table = doc.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Condition"
        table.cell(0, 1).text = "Synthetic exception"
        doc.save(path)
        parsed = adapter.parse(
            path, DocumentMetadata(f"SYN-{i}", path.stem, department="synthetic")
        )
        assert [b.locator for b in parsed.blocks] == [
            "paragraph:0",
            "table:0/row:0/cell:0/paragraph:0",
            "table:0/row:0/cell:1/paragraph:0",
        ]
        store_document(db, parsed)
    assert db.execute("select count(*) from documents").fetchone()[0] == 4
    assert db.execute("select count(*) from blocks").fetchone()[0] == 12
    path = tmp_path / "synthetic-0.docx"
    doc = Document()
    doc.add_paragraph("Revised")
    doc.save(path)
    revised = adapter.parse(
        path, DocumentMetadata("SYN-0", path.stem, department="synthetic")
    )
    store_document(db, revised)
    assert db.execute("select locator from blocks where doc_id='SYN-0'").fetchall() == [
        ("paragraph:0",)
    ]
    acl = db.execute("select acl from documents where doc_id='SYN-1'").fetchone()[0]
    assert json.loads(acl) == []


def test_rejects_oversized_input(tmp_path):
    path = tmp_path / "small.docx"
    Document().save(path)

    class LimitedAdapter(SourceAdapter):
        max_file_bytes = 1

    with pytest.raises(ValueError, match="compressed size limit"):
        LimitedAdapter().parse(path, DocumentMetadata("SYN-LIMIT", "synthetic"))


def test_nested_table_locators_are_unique_across_outer_rows(tmp_path):
    path = tmp_path / "nested.docx"
    doc = Document()
    outer = doc.add_table(rows=2, cols=1)
    nested = outer.cell(0, 0).add_table(rows=1, cols=1)
    nested.cell(0, 0).text = "Nested synthetic exception"
    outer.cell(1, 0).text = "Second row"
    doc.save(path)
    parsed = SourceAdapter().parse(path, DocumentMetadata("SYN-NEST", "nested"))
    nested_blocks = [b for b in parsed.blocks if "nested" in b.locator]
    assert len(nested_blocks) == 1
    db = sqlite3.connect(":memory:")
    initialize(db)
    store_document(db, parsed)


def test_nested_table_content_preserves_cell_order(tmp_path):
    path = tmp_path / "ordered.docx"
    doc = Document()
    cell = doc.add_table(rows=1, cols=1).cell(0, 0)
    cell.paragraphs[0].text = "Before"
    nested = cell.add_table(rows=1, cols=1)
    nested.cell(0, 0).text = "Middle"
    cell.add_paragraph("After")
    doc.save(path)
    parsed = SourceAdapter().parse(path, DocumentMetadata("SYN-ORDER", "ordered"))
    texts = [b.text for b in parsed.blocks]
    assert texts == ["Before", "Middle", "After"]


def test_numbering_start_override_is_respected():
    from docx import Document as NewDocument

    from docuverse.ingestion.docx_adapter import _numbering_map

    doc = NewDocument()
    root = doc.part.numbering_part.element
    num = next(child for child in root if child.tag.endswith("}num"))
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    override = __import__("docx.oxml", fromlist=["OxmlElement"]).OxmlElement(
        "w:lvlOverride"
    )
    override.set(w + "ilvl", "0")
    start = __import__("docx.oxml", fromlist=["OxmlElement"]).OxmlElement(
        "w:startOverride"
    )
    start.set(w + "val", "5")
    override.append(start)
    num.append(override)
    num_id = num.get(w + "numId")
    assert _numbering_map(doc)[num_id][0][1] == 5


def test_numbering_keeps_level_template_start_and_level_counters(tmp_path):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    path = tmp_path / "numbered.docx"
    doc = Document()
    num_id = doc.part.numbering_part.element.xpath("./w:num")[-1].get(qn("w:numId"))
    for ilvl, text in ((0, "Top"), (1, "Nested"), (0, "Next")):
        paragraph = doc.add_paragraph(text)
        ppr = paragraph._p.get_or_add_pPr()
        numpr = OxmlElement("w:numPr")
        level = OxmlElement("w:ilvl")
        level.set(qn("w:val"), str(ilvl))
        num = OxmlElement("w:numId")
        num.set(qn("w:val"), num_id)
        numpr.extend((level, num))
        ppr.append(numpr)
    doc.save(path)
    parsed = SourceAdapter().parse(path, DocumentMetadata("SYN-NUM", "numbered"))
    nums = [block.numbering for block in parsed.blocks]
    assert "1." in nums[0] and "ilvl=0" in nums[0] and "lvlText=" in nums[0]
    assert "1." in nums[1] and "ilvl=1" in nums[1]
    assert "2." in nums[2]


def test_multilevel_template_uses_parent_level_format():
    from docuverse.ingestion.docx_adapter import _format_number

    assert _format_number("%1.%2", {0: 3, 1: 1}, 1, "decimal", {0: "upperRoman", 1: "decimal"}).startswith("III.1 ")


def test_numbered_table_paragraph_keeps_numbering(tmp_path):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    path = tmp_path / "numbered-table.docx"
    doc = Document()
    num_id = doc.part.numbering_part.element.xpath("./w:num")[-1].get(qn("w:numId"))
    paragraph = doc.add_table(rows=1, cols=1).cell(0, 0).paragraphs[0]
    paragraph.add_run("Numbered table rule")
    ppr = paragraph._p.get_or_add_pPr()
    numpr = OxmlElement("w:numPr")
    level = OxmlElement("w:ilvl")
    level.set(qn("w:val"), "0")
    num = OxmlElement("w:numId")
    num.set(qn("w:val"), num_id)
    numpr.extend((level, num))
    ppr.append(numpr)
    doc.save(path)
    parsed = SourceAdapter().parse(path, DocumentMetadata("SYN-TNUM", "numbered table"))
    assert parsed.blocks[0].numbering is not None
    assert "ilvl=0" in parsed.blocks[0].numbering


def test_hyperlink_target_is_retained_and_persisted(tmp_path):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    path = tmp_path / "link.docx"
    doc = Document()
    paragraph = doc.add_paragraph()
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), paragraph.part.relate_to("https://example.invalid/policy", RT.HYPERLINK, is_external=True))
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "Open policy"
    run.append(text)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)
    doc.save(path)
    parsed = SourceAdapter().parse(path, DocumentMetadata("SYN-LINK", "link"))
    assert parsed.blocks[0].text == "Open policy"
    assert parsed.blocks[0].link_targets == ("https://example.invalid/policy",)
    db = sqlite3.connect(":memory:")
    initialize(db)
    store_document(db, parsed)
    assert json.loads(db.execute("select link_targets from blocks").fetchone()[0]) == ["https://example.invalid/policy"]


def test_footnote_in_table_keeps_section_and_parent_locator(tmp_path):
    import zipfile

    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    path = tmp_path / "footnote.docx"
    doc = Document()
    doc.add_heading("Synthetic section", level=1)
    cell = doc.add_table(rows=1, cols=1).cell(0, 0)
    p = cell.paragraphs[0]
    p.add_run("Table text")
    ref = OxmlElement("w:footnoteReference")
    ref.set(qn("w:id"), "2")
    p._p.get_or_add_pPr()
    p._p.append(OxmlElement("w:r"))
    p._p[-1].append(ref)
    doc.save(path)
    temp = tmp_path / "with-footnote.docx"
    footnotes = b'''<?xml version="1.0" encoding="UTF-8"?><w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:footnote w:id="2"><w:p><w:r><w:t>Synthetic footnote</w:t></w:r></w:p></w:footnote></w:footnotes>'''
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(temp, "w") as target:
        for entry in source.infolist():
            target.writestr(entry, source.read(entry.filename))
        target.writestr("word/footnotes.xml", footnotes)
    parsed = SourceAdapter().parse(temp, DocumentMetadata("SYN-NOTE", "footnote"))
    note = next(block for block in parsed.blocks if block.text == "Synthetic footnote")
    assert note.section_path == ("Synthetic section",)
    assert "/parent:table:0/row:0/cell:0/paragraph:0" in note.locator


def test_sqlite_metadata_arrays_round_trip_unambiguously():
    from docuverse.ingestion.schemas import ParsedBlock, ParsedDocument

    db = sqlite3.connect(":memory:")
    initialize(db)
    metadata = DocumentMetadata(
        "SYN-JSON", "synthetic", acl=("group:a\nrole:b", "x"), supersedes=("A/B",)
    )
    block = ParsedBlock(
        "paragraph",
        "paragraph:0",
        "content",
        section_path=("A / B", "C"),
        injection_signals=("ignore instructions",),
    )
    store_document(db, ParsedDocument(metadata, "hash", (block,)))
    row = db.execute("select supersedes, acl from documents").fetchone()
    assert json.loads(row[0]) == ["A/B"]
    assert json.loads(row[1]) == ["group:a\nrole:b", "x"]
    row = db.execute("select section_path, injection_signals from blocks").fetchone()
    assert json.loads(row[0]) == ["A / B", "C"]
    assert json.loads(row[1]) == ["ignore instructions"]
