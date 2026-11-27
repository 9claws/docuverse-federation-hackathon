"""Reusable visual, demo-identity, and simulated quality-console helpers."""

import hashlib
import hmac
import os
import re
import time
from email.message import EmailMessage
from email.policy import SMTP
from pathlib import Path
from uuid import uuid4

_TICKET_ID = re.compile(r"Q-\d{6,}\Z")
_DEMO_SESSION_ID = re.compile(r"demo-[0-9a-f]{32}\Z")
_STATUS_LABELS = {
    "ANSWER": "Статус: ANSWER · найдены подтверждённые основания",
    "CONDITIONAL": "Статус: CONDITIONAL · ответ зависит от условий регламента",
    "CLARIFY": "Статус: CLARIFY · нужно уточнение контекста",
    "ESCALATE": "Статус: ESCALATE · требуется проверка специалиста",
    "ERROR": "Статус: ERROR · обработка запроса не завершена",
}


def response_status_label(status: str) -> str:
    """Return a safe, explicit UI label for the response state."""
    return _STATUS_LABELS.get(status, "Статус ответа не определён")


def effective_response_status(result: dict) -> str:
    """Do not present an un-ticketed pipeline failure as a human escalation."""
    status = result.get("status", "UNKNOWN")
    if status == "ESCALATE" and result.get("escalation_reason") == "PIPELINE_ERROR":
        return "ERROR"
    return status


def new_demo_session_id() -> str:
    """Create a non-authenticating owner id unique to one demo session."""
    return f"demo-{uuid4().hex}"


def clear_demo_history(state) -> None:
    """Clear this Streamlit browser's chat and ephemeral query analytics."""
    state["messages"] = []
    state["session_events"] = []


def quality_console_token_matches(candidate: str, configured: str | None) -> bool:
    """Compare a one-time form value to an operator secret in constant time."""
    if not isinstance(candidate, str) or not candidate or not configured:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), configured.encode("utf-8"))


def issue_quality_console_capability(
    configured_token: str | None,
    session_id: str,
    *,
    now: int | None = None,
    ttl_seconds: int = 900,
) -> str:
    """Sign a short-lived capability bound to this demo browser session."""
    if (
        not configured_token
        or not isinstance(session_id, str)
        or not _DEMO_SESSION_ID.fullmatch(session_id)
    ):
        raise ValueError("Quality console is not configured for this session")
    if not 1 <= ttl_seconds <= 900:
        raise ValueError("Capability lifetime must be at most 15 minutes")
    expires = int(time.time() if now is None else now) + ttl_seconds
    payload = f"docuverse-quality-demo-v1\n{session_id}\n{expires}".encode()
    signature = hmac.new(
        configured_token.encode("utf-8"), payload, hashlib.sha256
    ).hexdigest()
    return f"{expires}.{signature}"


def quality_console_capability_valid(
    capability: str | None,
    configured_token: str | None,
    session_id: str,
    *,
    now: int | None = None,
) -> bool:
    """Verify expiry, session binding, and HMAC using the current env token."""
    if (
        not isinstance(capability, str)
        or not configured_token
        or not isinstance(session_id, str)
        or not _DEMO_SESSION_ID.fullmatch(session_id)
    ):
        return False
    try:
        expiry_text, supplied_signature = capability.split(".", maxsplit=1)
        expires = int(expiry_text)
    except (ValueError, AttributeError):
        return False
    current_time = int(time.time() if now is None else now)
    if expires <= current_time or not re.fullmatch(r"[0-9a-f]{64}", supplied_signature):
        return False
    payload = f"docuverse-quality-demo-v1\n{session_id}\n{expires}".encode()
    expected_signature = hmac.new(
        configured_token.encode("utf-8"), payload, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(supplied_signature, expected_signature)


def build_expert_reply(ticket_id: str, answer: str, source_reference: str) -> bytes:
    """Build an RFC822 final answer without any network transport."""
    if not isinstance(ticket_id, str) or not _TICKET_ID.fullmatch(ticket_id):
        raise ValueError("Invalid ticket identifier")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Expert answer is required")
    if not isinstance(source_reference, str) or not source_reference.strip():
        raise ValueError("Source reference is required")
    if "\r" in source_reference or "\n" in source_reference:
        raise ValueError("Source reference must be a single line")

    message = EmailMessage(policy=SMTP)
    message["From"] = "demo-quality@example.invalid"
    message["To"] = "docuverse-inbox@example.invalid"
    message["Subject"] = f"[{ticket_id}] Демонстрационный ответ эксперта"
    message["X-DocuVerse-Ticket"] = ticket_id
    message["X-DocuVerse-Final"] = "yes"
    message["X-DocuVerse-Source"] = source_reference.strip()
    message.set_content(answer.strip())
    return message.as_bytes()


def deliver_expert_reply(
    quality_service,
    inbox_directory,
    ticket_id,
    answer,
    source_reference,
    *,
    capability,
    configured_token,
    session_id,
    now=None,
):
    """Require a valid demo capability before touching the simulated inbox."""
    if not quality_console_capability_valid(
        capability, configured_token, session_id, now=now
    ):
        raise PermissionError("Quality console capability denied")
    raw_message = build_expert_reply(ticket_id, answer, source_reference)
    inbox = Path(inbox_directory)
    inbox.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(inbox, 0o700)
    message_path = inbox / f"{ticket_id}-{uuid4().hex}.eml"
    descriptor = os.open(
        message_path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as output:
            descriptor = -1
            output.write(raw_message)
    except Exception:
        if descriptor >= 0:
            os.close(descriptor)
        message_path.unlink(missing_ok=True)
        raise
    knowledge_id = quality_service.inbox.process(
        raw_message,
        authenticated=True,
        expert_id="demo-quality-operator",
        identities=("group:quality",),
    )
    return knowledge_id


def ensure_demo_session() -> str:
    """Give each Streamlit browser session a distinct demo data owner.

    This identifier isolates demo-owned tickets/knowledge. It is not an
    authentication factor or corporate identity.
    """
    import streamlit as st

    if "demo_user_id" not in st.session_state:
        st.session_state.demo_user_id = new_demo_session_id()
    return st.session_state.demo_user_id


def install_styles() -> None:
    import streamlit as st

    st.markdown(
        """
        <style>
        .block-container { max-width: 1440px; padding-top: 4rem; }
        [data-testid="stMetric"] { border: 1px solid currentColor;
            border-color: color-mix(in srgb, currentColor 25%, transparent);
            border-radius: 12px; padding: 14px 16px; }
        [data-testid="stChatMessage"] { border-radius: 14px; padding: 0.6rem 0.9rem; }
        .dv-title { color: inherit; font-size: 2rem; font-weight: 750; line-height: 1.15;
            margin: .2rem 0 .25rem; }
        .dv-subtitle { color: inherit; font-size: 1rem; margin-bottom: 1rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand() -> None:
    import streamlit as st

    st.markdown(
        '<h1 class="dv-title">DocuVerse Federation</h1>'
        '<div class="dv-subtitle">Ответы по регламентам с проверяемыми основаниями</div>',
        unsafe_allow_html=True,
    )


def render_answer(result: dict) -> None:
    """Render only public fields. Never display orchestration metadata."""
    import streamlit as st

    from docuverse.agents.presentation import public_response

    safe = public_response(result)
    status = effective_response_status(result)
    st.caption(response_status_label(status))
    if status == "ANSWER":
        st.success(safe["answer"] or "Ответ сформирован без текста.")
    elif status == "CONDITIONAL":
        st.warning(safe["answer"] or "Ответ зависит от условий регламента.")
    elif status == "CLARIFY":
        st.info("Нужно уточнение контекста.")
        clarification = result.get("clarification_question")
        if clarification:
            st.markdown(f"**Уточните, пожалуйста:** {clarification}")
        if safe["answer"]:
            st.write(safe["answer"])
    elif status == "ESCALATE":
        st.warning(safe["answer"] or "Требуется проверка специалиста.")
    elif status == "ERROR":
        st.error("Не удалось безопасно обработать запрос. Повторите попытку позже.")
    else:
        st.error("Не удалось определить статус ответа. Повторите запрос позже.")

    knowledge = result.get("knowledge")
    if isinstance(knowledge, dict) and knowledge:
        st.success(
            "Использован ответ, сохранённый оператором demo-консоли. "
            "Источник указан оператором; независимая экспертная проверка не подтверждена."
        )
        if knowledge.get("source_reference"):
            st.caption("Источник ответа специалиста")
            st.text(knowledge["source_reference"])

    if result.get("ticket_id"):
        mail_status = result.get("mail_status", "UNKNOWN")
        if mail_status == "SIMULATED":
            st.info(
                f"Обращение {result['ticket_id']} сохранено. Почтовый транспорт: "
                "SIMULATED — сообщение не отправлялось внешнему адресату."
            )
        elif mail_status == "FAILED":
            st.error(
                f"Обращение {result['ticket_id']} создано, но локальная почтовая "
                "симуляция не записала сообщение."
            )
        else:
            st.info(f"Обращение {result['ticket_id']} передано в очередь проверки.")

    cols = st.columns(3)
    cols[0].metric("Цитаты", len(safe["citations"]))
    confidence = safe.get("confidence")
    if confidence is not None:
        cols[1].metric("Эвристический балл · не вероятность", f"{confidence:.2f}/1,00")
    if "latency_sec" in safe:
        cols[2].metric("Время обработки", f"{safe['latency_sec']:.2f} с")

    for index, citation in enumerate(safe["citations"], start=1):
        title = citation.get("doc_title") or citation.get("doc_id") or f"Источник {index}"
        locator = citation.get("locator") or "Пункт не указан"
        with st.expander(f"Источник {index} · {title} · {locator}"):
            st.caption(f"Пункт регламента: {locator}")
            st.markdown("**Точная цитата из источника**")
            st.text(citation.get("quote", "Цитата отсутствует"))
            quote_hash = citation.get("quote_hash")
            if quote_hash:
                st.caption(f"SHA-256 цитаты: `{quote_hash}`")


def summarize_session(events: list[dict]) -> dict:
    """Compute dashboard values from this browser session only."""
    total = len(events)
    latencies = [
        float(event["latency_sec"])
        for event in events
        if event.get("latency_sec") is not None
    ]
    return {
        "total": total,
        "answered": sum(e.get("status") in {"ANSWER", "CONDITIONAL"} for e in events),
        "clarifications": sum(e.get("status") == "CLARIFY" for e in events),
        "escalations": sum(e.get("status") == "ESCALATE" for e in events),
        "gaps": sum(e.get("is_gap", False) for e in events),
        "tickets": sum(bool(e.get("ticket_id")) for e in events),
        "simulated_mail": sum(e.get("mail_status") == "SIMULATED" for e in events),
        "avg_latency": sum(latencies) / len(latencies) if latencies else None,
        "input_tokens": sum(int(e.get("input_tokens", 0)) for e in events),
        "output_tokens": sum(int(e.get("output_tokens", 0)) for e in events),
        "llm_calls": sum(int(e.get("llm_calls", 0)) for e in events),
    }
