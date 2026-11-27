import os
import sqlite3
import stat
from email import policy
from email.parser import BytesParser
from types import SimpleNamespace

import pytest

from docuverse.quality.service import QualityService
from docuverse.ui.presentation import (
    build_expert_reply,
    clear_demo_history,
    deliver_expert_reply,
    effective_response_status,
    issue_quality_console_capability,
    new_demo_session_id,
    quality_console_capability_valid,
    quality_console_token_matches,
    response_status_label,
    summarize_session,
)


def test_empty_session_has_no_average_latency():
    summary = summarize_session([])

    assert summary["total"] == 0
    assert summary["avg_latency"] is None


def test_zero_latency_sample_is_preserved_as_a_real_measurement():
    summary = summarize_session([{"status": "ANSWER", "latency_sec": 0.0}])

    assert summary["total"] == 1
    assert summary["avg_latency"] == 0.0


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("ANSWER", "Статус: ANSWER"),
        ("CONDITIONAL", "Статус: CONDITIONAL"),
        ("CLARIFY", "Статус: CLARIFY"),
        ("ESCALATE", "Статус: ESCALATE"),
        ("ERROR", "Статус: ERROR"),
        ("unexpected", "Статус ответа не определён"),
    ],
)
def test_response_status_label_is_explicit_and_fail_safe(status, expected):
    assert response_status_label(status).startswith(expected)


def test_pipeline_error_is_not_presented_as_an_expert_escalation():
    assert effective_response_status({
        "status": "ESCALATE",
        "escalation_reason": "PIPELINE_ERROR",
    }) == "ERROR"
    assert effective_response_status({
        "status": "ESCALATE",
        "escalation_reason": "INSUFFICIENT_EVIDENCE",
    }) == "ESCALATE"


def test_session_metrics_count_only_current_events():
    summary = summarize_session([
        {
            "status": "ANSWER",
            "latency_sec": 2.0,
            "input_tokens": 100,
            "output_tokens": 20,
            "llm_calls": 1,
            "citation_count": 2,
        },
        {
            "status": "ESCALATE",
            "latency_sec": 4.0,
            "is_gap": True,
            "ticket_id": "Q-000001",
            "mail_status": "SIMULATED",
        },
    ])

    assert summary["total"] == 2
    assert summary["answered"] == 1
    assert summary["gaps"] == 1
    assert summary["tickets"] == 1
    assert summary["simulated_mail"] == 1
    assert summary["avg_latency"] == 3.0


def test_quality_console_token_gate_requires_configured_exact_token(monkeypatch):
    from docuverse.ui import presentation

    compared = []

    def constant_time_spy(candidate, configured):
        compared.append((candidate, configured))
        return candidate == configured

    monkeypatch.setattr(presentation.hmac, "compare_digest", constant_time_spy)
    assert not quality_console_token_matches("candidate", None)
    assert not quality_console_token_matches("", "operator-secret")
    assert quality_console_token_matches("operator-secret", "operator-secret")
    assert compared == [(b"operator-secret", b"operator-secret")]


def test_quality_capability_is_signed_expiring_and_bound_to_key_and_session():
    owner = "demo-" + "a" * 32
    capability = issue_quality_console_capability(
        "operator-secret", owner, now=1_000, ttl_seconds=900
    )

    assert quality_console_capability_valid(
        capability, "operator-secret", owner, now=1_001
    )
    assert not quality_console_capability_valid(
        capability, "operator-secret", owner, now=1_900
    )
    assert not quality_console_capability_valid(
        capability, "changed-secret", owner, now=1_001
    )
    assert not quality_console_capability_valid(
        capability, "operator-secret", "demo-" + "b" * 32, now=1_001
    )


@pytest.mark.parametrize("capability_kind", ["missing", "expired", "wrong-key", "wrong-session"])
def test_delivery_denies_invalid_capability_before_writing_inbox(tmp_path, capability_kind):
    owner = "demo-" + "a" * 32
    configured = "operator-secret"
    now = 1_000
    capability = None
    session_id = owner
    if capability_kind == "expired":
        capability = issue_quality_console_capability(configured, owner, now=0)
    elif capability_kind == "wrong-key":
        capability = issue_quality_console_capability("old-secret", owner, now=now)
    elif capability_kind == "wrong-session":
        capability = issue_quality_console_capability(configured, owner, now=now)
        session_id = "demo-" + "b" * 32

    class ForbiddenInbox:
        def process(self, raw_message, **kwargs):
            raise AssertionError("Unauthorized delivery reached ExpertInbox")

    with pytest.raises(PermissionError):
        deliver_expert_reply(
            SimpleNamespace(inbox=ForbiddenInbox()),
            tmp_path / "inbox",
            "Q-000123",
            "answer",
            "source",
            capability=capability,
            configured_token=configured,
            session_id=session_id,
            now=now,
        )

    assert not (tmp_path / "inbox").exists()


def test_expert_reply_mime_marks_final_answer_and_required_source():
    raw = build_expert_reply(
        "Q-000123",
        "Ответ, проверенный оператором.",
        "Регламент 4.2, версия 3",
    )
    message = BytesParser(policy=policy.default).parsebytes(raw)

    assert message["X-DocuVerse-Ticket"] == "Q-000123"
    assert message["X-DocuVerse-Final"] == "yes"
    assert message["X-DocuVerse-Source"] == "Регламент 4.2, версия 3"
    assert message.get_body(preferencelist=("plain",)).get_content().strip() == "Ответ, проверенный оператором."


@pytest.mark.parametrize(
    ("answer", "source"),
    [("", "doc §1"), ("answer", " "), ("answer", "doc\nX-Injected: yes")],
)
def test_expert_reply_requires_safe_answer_and_source(answer, source):
    with pytest.raises(ValueError):
        build_expert_reply("Q-000123", answer, source)


def test_expert_reply_uses_existing_quality_inbox_and_local_directory(tmp_path):
    observed = {}

    class FakeInbox:
        def process(self, raw_message, **kwargs):
            observed["message"] = BytesParser(policy=policy.default).parsebytes(raw_message)
            observed["kwargs"] = kwargs
            return "K-000042"

    quality = SimpleNamespace(inbox=FakeInbox())
    knowledge_id = deliver_expert_reply(
        quality,
        tmp_path / "inbox",
        "Q-000123",
        "Подтверждённый ответ",
        "Регламент §2",
        capability=issue_quality_console_capability(
            "operator-secret", "demo-" + "a" * 32, now=1_000
        ),
        configured_token="operator-secret",
        session_id="demo-" + "a" * 32,
        now=1_001,
    )

    files = list((tmp_path / "inbox").glob("*.eml"))
    assert knowledge_id == "K-000042"
    assert len(files) == 1
    assert observed["kwargs"] == {
        "authenticated": True,
        "expert_id": "demo-quality-operator",
        "identities": ("group:quality",),
    }
    assert observed["message"]["X-DocuVerse-Final"] == "yes"
    assert observed["message"]["X-DocuVerse-Source"] == "Регламент §2"


def test_expert_reply_resolves_ticket_and_stores_owner_scoped_knowledge(tmp_path):
    db = sqlite3.connect(":memory:")
    quality = QualityService(db, directory=tmp_path / "mail")
    demo_owner = "demo-owner-one"
    ticket_id = quality.store.create_ticket(
        demo_owner,
        "Проверочный вопрос для UI-сценария",
        "INSUFFICIENT_EVIDENCE",
    )

    previous_umask = os.umask(0)
    try:
        knowledge_id = deliver_expert_reply(
            quality,
            quality.mail.inbox,
            ticket_id,
            "Проверенный ответ",
            "Регламент v3, пункт 2.1",
            capability=issue_quality_console_capability(
                "operator-secret", "demo-" + "a" * 32, now=1_000
            ),
            configured_token="operator-secret",
            session_id="demo-" + "a" * 32,
            now=1_001,
        )
    finally:
        os.umask(previous_umask)

    status = db.execute(
        "SELECT status FROM quality_tickets WHERE id = ?", (1,)
    ).fetchone()[0]
    assert status == "RESOLVED"
    assert knowledge_id == "K-000001"
    inbox_dir = tmp_path / "mail" / "inbox"
    inbox_files = list(inbox_dir.glob("*.eml"))
    assert len(inbox_files) == 1
    assert stat.S_IMODE(inbox_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(inbox_files[0].stat().st_mode) == 0o600
    assert quality.store.find_knowledge(
        "Проверочный вопрос для UI-сценария",
        authenticated=True,
        identities=("group:employees",),
        user_id=demo_owner,
    )["knowledge_id"] == knowledge_id
    assert quality.store.find_knowledge(
        "Проверочный вопрос для UI-сценария",
        authenticated=True,
        identities=("group:employees",),
        user_id="demo-owner-two",
    ) is None


def test_demo_session_owners_are_unique_and_session_metrics_do_not_mix():
    first_owner, second_owner = new_demo_session_id(), new_demo_session_id()
    first_session = [{"status": "ANSWER", "latency_sec": 1.5}]
    second_session = [{"status": "ESCALATE", "latency_sec": 3.0, "is_gap": True}]

    assert first_owner != second_owner
    assert first_session is not second_session
    assert summarize_session(first_session)["answered"] == 1
    assert summarize_session(first_session)["gaps"] == 0
    assert summarize_session(second_session)["answered"] == 0
    assert summarize_session(second_session)["gaps"] == 1


def test_clear_demo_history_removes_raw_queries_but_not_backend_tickets():
    session_state = {
        "messages": [{"role": "user", "content": "private query"}],
        "session_events": [{"question": "private query", "status": "ESCALATE"}],
        "demo_user_id": "demo-owner",
    }

    clear_demo_history(session_state)

    assert session_state["messages"] == []
    assert session_state["session_events"] == []
    assert session_state["demo_user_id"] == "demo-owner"
