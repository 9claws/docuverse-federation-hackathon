import hashlib
import socket
from email import policy
from email.parser import BytesParser
from pathlib import Path

import pytest

from demo.synthetic import (
    AMBIGUOUS_QUESTION,
    CLARIFICATION,
    DIRECT_QUESTION,
    FEDERATED_QUESTION,
    UNKNOWN_QUESTION,
    DemoRuntime,
    documents,
)


def test_demo_routes_and_verifies_synthetic_sources(monkeypatch):
    def reject_connection(*_args, **_kwargs):
        pytest.fail("The synthetic demo opened a socket connection")

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_connection)
    expected_quotes = {
        (document.metadata.doc_id, block.locator): block.text
        for document in documents()
        for block in document.blocks
    }
    runtime = DemoRuntime()
    try:
        direct = runtime.ask(DIRECT_QUESTION, "synthetic-user")
        assert direct["status"] == "ANSWER"
        assert [c["locator"] for c in direct["citations"]] == ["п. 1.1"]
        assert "семь дней" in direct["answer"]

        compared = runtime.ask(FEDERATED_QUESTION, "synthetic-user")
        assert compared["status"] == "CONDITIONAL"
        assert [c["locator"] for c in compared["citations"]] == ["п. 1.1", "п. 2.1"]
        assert "выставке" in compared["answer"] and "три дня" in compared["answer"]
        for citation in compared["citations"]:
            quote = expected_quotes[citation["doc_id"], citation["locator"]]
            assert citation["quote"] == quote
            assert citation["quote_hash"] == hashlib.sha256(quote.encode()).hexdigest()

        ambiguous = runtime.ask(AMBIGUOUS_QUESTION, "synthetic-user")
        assert ambiguous["status"] == "CLARIFY"
        assert not ambiguous["citations"] and ambiguous["ticket_id"] is None
        clarified = runtime.ask(CLARIFICATION, "synthetic-user")
        assert clarified["status"] == "ANSWER"
        assert [c["locator"] for c in clarified["citations"]] == ["п. 1.2"]

        unknown = runtime.ask(UNKNOWN_QUESTION, "synthetic-user")
        assert unknown["status"] == "ESCALATE"
        assert unknown["escalation_reason"] == "INSUFFICIENT_EVIDENCE"
        assert not unknown["citations"] and unknown["mail_status"] == "SIMULATED"
        mail_path = Path(unknown["mail_path"])
        assert mail_path.is_relative_to(runtime.quality.mail.outbox)
        message = BytesParser(policy=policy.default).parsebytes(mail_path.read_bytes())
        assert message["X-DocuVerse-Ticket"] == unknown["ticket_id"]
        assert message["To"] == "quality@example.invalid"
        assert UNKNOWN_QUESTION in message.get_body().get_content()
    finally:
        runtime.close()
    assert not mail_path.exists()


def test_streamlit_demo_scenarios(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    entry = Path(__file__).resolve().parents[2] / "demo" / "streamlit_app.py"
    monkeypatch.chdir(tmp_path)

    page = testing.AppTest.from_file(str(entry)).run()
    assert not page.exception
    assert "Все регламенты вымышлены" in page.info[0].value

    page.button(key="Ответ с цитатой").click().run()
    assert not page.exception
    assert [item.label.split(" · ")[-1] for item in page.expander] == ["п. 1.1"]

    page.button(key="Два подразделения").click().run()
    assert not page.exception
    assert [item.label.split(" · ")[-1] for item in page.expander][-2:] == [
        "п. 1.1", "п. 2.1",
    ]

    page.button(key="Уточнение").click().run()
    assert not page.exception
    assert any("Нужно уточнение контекста" in item.value for item in page.info)
    reply = next(button for button in page.button if button.label.startswith("Уточнить ·"))
    reply.click().run()
    assert not page.exception
    assert page.expander[-1].label.endswith("п. 1.2")

    page.button(key="Пробел знаний").click().run()
    assert not page.exception
    assert any("SIMULATED" in item.value for item in page.info)
    assert len(page.chat_message) == 10
    assert not (tmp_path / "runtime").exists()
