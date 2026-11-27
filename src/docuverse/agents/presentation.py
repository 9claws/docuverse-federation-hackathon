"""Allowlist only user-facing response fields into the chat UI."""

import re

PUBLIC_STATUS = {
    "ANSWER": "Ответ готов",
    "CONDITIONAL": "Ответ с условиями",
    "CLARIFY": "Нужно уточнение",
    "ESCALATE": "Нужна проверка специалиста",
}

PUBLIC_CITATION_FIELDS = (
    "doc_title",
    "doc_id",
    "locator",
    "quote",
    "quote_hash",
)

SERVICE_FIELD_PATTERN = re.compile(
    r"\b(?:covered_branch_ids|covered_aspect_ids|citation_ids|evidence_id|"
    r"branch_ids|branch_id|insufficient_evidence|reasoning_trace|"
    r"escalation_reason|llm_calls|pipeline_error)\b|branch-[0-9a-f]{12}",
    re.IGNORECASE,
)


def contains_service_fields(answer):
    return bool(SERVICE_FIELD_PATTERN.search(answer))


def public_response(result):
    """Remove orchestration, critic, and persistence metadata before rendering."""
    response = {
        "answer": str(result.get("answer", "")),
        "status": PUBLIC_STATUS.get(result.get("status"), "Статус неизвестен"),
        "citations": [
            {
                field: citation[field]
                for field in PUBLIC_CITATION_FIELDS
                if field in citation
            }
            for citation in (result.get("citations") or [])
            if isinstance(citation, dict)
        ],
    }
    if isinstance(result.get("confidence"), (int, float)):
        response["confidence"] = result["confidence"]
    if isinstance(result.get("latency_sec"), (int, float)):
        response["latency_sec"] = result["latency_sec"]
    if result.get("ticket_id"):
        response["ticket_id"] = str(result["ticket_id"])
        response["mail_status"] = str(result.get("mail_status", "UNKNOWN"))
    if result.get("knowledge"):
        response["knowledge_used"] = True
    return response
