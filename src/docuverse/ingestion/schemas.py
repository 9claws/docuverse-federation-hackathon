"""Typed ingestion records and source metadata."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class DocumentMetadata:
    doc_id: str
    title: str
    document_type: str = "regulation"
    department: str | None = None
    process: str | None = None
    stage: str | None = None
    section_path: tuple[str, ...] = ()
    version: str | None = None
    version_status: Literal["active", "outdated", "unknown"] = "unknown"
    effective_date: str | None = None
    supersedes: tuple[str, ...] = ()
    visibility: str = "authenticated_employees_and_quality"
    acl: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedBlock:
    kind: Literal["paragraph", "table_cell"]
    locator: str
    text: str
    section_path: tuple[str, ...] = ()
    numbering: str | None = None
    link_targets: tuple[str, ...] = ()
    quote_hash: str = ""
    has_injection_signal: bool = False
    injection_signals: tuple[str, ...] = ()
    parent_locator: str | None = None


@dataclass(frozen=True)
class ParsedDocument:
    metadata: DocumentMetadata
    content_sha256: str
    blocks: tuple[ParsedBlock, ...]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    document_type: str
    department: str | None
    process: str | None
    stage: str | None
    section_path: tuple[str, ...]
    content: str
    parent_content: str
    quote_snippet_raw: str
    quote_hash: str
    locator: str
    bbox: tuple[float, float, float, float] | None
    version: str | None
    version_status: str
    effective_date: str | None
    supersedes: tuple[str, ...]
    visibility: str
    acl: tuple[str, ...]
    has_injection_signal: bool
    injection_signals: tuple[str, ...]
    numbering: tuple[str, ...] = ()
    link_targets: tuple[str, ...] = ()
    source_locators: tuple[str, ...] = ()
