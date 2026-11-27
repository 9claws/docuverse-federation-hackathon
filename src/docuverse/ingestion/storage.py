"""Transactional SQLite persistence for parsed source documents."""

import hashlib
import json
import sqlite3

from .schemas import ParsedDocument

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS documents(doc_id TEXT PRIMARY KEY,title TEXT NOT NULL,document_type TEXT NOT NULL,department TEXT,process TEXT,stage TEXT,version TEXT,version_status TEXT NOT NULL,effective_date TEXT,supersedes TEXT NOT NULL,acl TEXT NOT NULL,content_sha256 TEXT NOT NULL,visibility TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS blocks(chunk_id TEXT PRIMARY KEY,doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,locator TEXT NOT NULL,kind TEXT NOT NULL,section_path TEXT NOT NULL,numbering TEXT,content TEXT NOT NULL,quote_hash TEXT NOT NULL,has_injection_signal INTEGER NOT NULL,injection_signals TEXT NOT NULL,link_targets TEXT NOT NULL DEFAULT '[]',UNIQUE(doc_id,locator));
"""


def initialize(connection: sqlite3.Connection) -> None:
    connection.executescript(SCHEMA)


def store_document(connection: sqlite3.Connection, document: ParsedDocument) -> None:
    m = document.metadata
    with connection:
        connection.execute("DELETE FROM documents WHERE doc_id=?", (m.doc_id,))
        connection.execute(
            "INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                m.doc_id,
                m.title,
                m.document_type,
                m.department,
                m.process,
                m.stage,
                m.version,
                m.version_status,
                m.effective_date,
                json.dumps(m.supersedes, ensure_ascii=False),
                json.dumps(m.acl, ensure_ascii=False),
                document.content_sha256,
                m.visibility,
            ),
        )
        for b in document.blocks:
            digest = hashlib.sha256(b.text.encode()).hexdigest()
            chunk_id = hashlib.sha256(
                f"{m.doc_id}\0{document.content_sha256}\0{b.locator}".encode()
            ).hexdigest()[:24]
            connection.execute(
                "INSERT INTO blocks VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    chunk_id,
                    m.doc_id,
                    b.locator,
                    b.kind,
                    json.dumps(b.section_path, ensure_ascii=False),
                    b.numbering,
                    b.text,
                    digest,
                    int(b.has_injection_signal),
                    json.dumps(b.injection_signals, ensure_ascii=False),
                    json.dumps(b.link_targets, ensure_ascii=False),
                ),
            )
