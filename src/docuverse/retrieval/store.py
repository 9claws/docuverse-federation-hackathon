"""SQLite chunk/parent source of truth; stale document revisions are excluded."""

import json
import sqlite3
from dataclasses import asdict, replace

from docuverse.ingestion.schemas import Chunk, ParsedDocument

from .hybrid import SourceRecord


class SQLiteSourceStore:
    """Regulatory records only. Knowledge requires its own authoritative store."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        connection.execute(
            "CREATE TABLE IF NOT EXISTS retrieval_chunks("
            "chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, "
            "revision TEXT NOT NULL, chunk_json TEXT NOT NULL)"
        )

    def store_chunks(self, document: ParsedDocument, chunks: tuple[Chunk, ...]) -> None:
        if any(chunk.doc_id != document.metadata.doc_id for chunk in chunks):
            raise ValueError("Chunk belongs to another document")
        with self.connection:
            self.connection.execute(
                "DELETE FROM retrieval_chunks WHERE doc_id=?",
                (document.metadata.doc_id,),
            )
            self.connection.executemany(
                "INSERT INTO retrieval_chunks VALUES(?,?,?,?)",
                [
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        document.content_sha256,
                        json.dumps(asdict(chunk), ensure_ascii=False),
                    )
                    for chunk in chunks
                ],
            )

    def get_chunk(self, chunk_id: str) -> SourceRecord | None:
        row = self.connection.execute(
            "SELECT c.chunk_json,d.acl,d.version_status,d.version,d.visibility "
            "FROM retrieval_chunks c JOIN documents d ON d.doc_id=c.doc_id "
            "AND d.content_sha256=c.revision WHERE c.chunk_id=?",
            (chunk_id,),
        ).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        for key in (
            "section_path",
            "supersedes",
            "acl",
            "injection_signals",
            "numbering",
            "link_targets",
            "source_locators",
        ):
            data[key] = tuple(data.get(key, ()))
        if data["bbox"] is not None:
            data["bbox"] = tuple(data["bbox"])
        chunk = replace(
            Chunk(**data),
            acl=tuple(json.loads(row[1])),
            version_status=row[2],
            version=row[3],
            visibility=row[4],
        )
        return SourceRecord(chunk)

    def get_parent(self, chunk_id: str) -> SourceRecord | None:
        # Re-read metadata at expansion time; never trust a previously allowed child.
        return self.get_chunk(chunk_id)
