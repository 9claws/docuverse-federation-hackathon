import json
import re

from docuverse.retrieval.hybrid import _identities

DEPARTMENT_PATTERNS = {
    "Отдел испытаний": (
        r"отдел\w*\s+испытан",
        r"групп\w*\s+испытан",
    ),
    "Служба контроля": (
        r"служб\w*\s+контрол",
        r"отдел\w*\s+контрол",
    ),
    "ДЕМОР": (
        r"\bдемор\b",
        r"департамент\w*\s+демо.решени",
    ),
}


def detect_departments(question: str) -> list[str]:
    return [
        department
        for department, patterns in DEPARTMENT_PATTERNS.items()
        if any(
            re.search(pattern, question, re.IGNORECASE)
            for pattern in patterns
        )
    ]


def route_hits(hits, departments):
    if not departments:
        return list(hits)

    return [
        hit for hit in hits
        if hit.chunk.department in departments
    ]


def resolve_doc_ids(db, department, identities):
    """Resolve only active documents visible to the authenticated identity."""
    ids = _identities(identities)
    rows = db.execute(
        "SELECT doc_id, acl FROM documents "
        "WHERE department=? AND version_status='active' ORDER BY doc_id",
        (department,),
    ).fetchall()
    allowed = []
    for doc_id, raw_acl in rows:
        try:
            acl = json.loads(raw_acl)
        except (TypeError, json.JSONDecodeError):
            continue
        if (
            isinstance(doc_id, str)
            and doc_id
            and isinstance(acl, list)
            and all(isinstance(item, str) and item and "*" not in item for item in acl)
            and set(ids).intersection(acl)
        ):
            allowed.append(doc_id)
    return tuple(allowed)


def available_departments(db, identities):
    return tuple(
        department
        for department in DEPARTMENT_PATTERNS
        if resolve_doc_ids(db, department, identities)
    )
