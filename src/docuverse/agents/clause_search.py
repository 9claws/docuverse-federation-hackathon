import re

import numpy as np

from docuverse.retrieval.hybrid import _permitted


def normalize(text):
    return re.sub(
        r"\bРП\b",
        "РП (руководитель проекта)",
        text
    )


class ClauseSearch:
    def __init__(self, encoder, store, db):
        self.encoder = encoder
        self.store = store
        self.db = db
        self.cache = {}

    def search(
        self, question, departments, identities, limit=5, *, doc_ids=None
    ):
        if doc_ids is not None and (
            isinstance(doc_ids, (str, bytes))
            or not doc_ids
            or any(not isinstance(doc_id, str) or not doc_id for doc_id in doc_ids)
        ):
            raise ValueError("A nonempty document allowlist is required")
        clauses = []
        seen = set()

        if doc_ids is None:
            rows = self.db.execute("SELECT chunk_id FROM retrieval_chunks").fetchall()
        else:
            rows = []
            for doc_id in doc_ids:
                rows.extend(
                    self.db.execute(
                        "SELECT chunk_id FROM retrieval_chunks WHERE doc_id=?",
                        (doc_id,),
                    ).fetchall()
                )

        for (cid,) in rows:
            record = self.store.get_chunk(cid)

            if record is None or not _permitted(
                record, identities, "regulation"
            ):
                continue

            c = record.chunk

            if departments and c.department not in departments:
                continue

            if c.has_injection_signal:
                continue

            for part in re.split(
                r"(?m)(?=^\s*\d+(?:\.\d+)+\.\s)",
                c.quote_snippet_raw
            ):
                part = part.strip()
                key = (c.doc_id, part)

                if len(part) < 30 or key in seen:
                    continue

                seen.add(key)
                clauses.append((c.chunk_id, part))

        if not clauses:
            return []

        missing = list(dict.fromkeys(
            normalize(text)
            for _, text in clauses
            if normalize(text) not in self.cache
        ))

        if missing:
            vectors = self.encoder.encode(missing)

            for text, vector in zip(missing, vectors):
                v = np.asarray(
                    vector.dense, dtype=np.float32
                )
                self.cache[text] = v / max(
                    np.linalg.norm(v), 1e-12
                )

        matrix = np.asarray([
            self.cache[normalize(text)]
            for _, text in clauses
        ])

        q = np.asarray(
            self.encoder.encode([question])[0].dense,
            dtype=np.float32
        )

        q /= max(np.linalg.norm(q), 1e-12)

        scores = matrix @ q
        order = np.argsort(-scores)

        result = []

        for idx in order[:limit]:
            cid, text = clauses[idx]

            result.append({
                "chunk_id": cid,
                "clause": text,
                "score": float(scores[idx])
            })

        return result
