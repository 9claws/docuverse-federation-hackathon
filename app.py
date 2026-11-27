"""Private, local-first Streamlit demonstration interface."""

import os
import sqlite3
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from qdrant_client import QdrantClient

from docuverse.agents.dialogue import DialogueManager, DialogueState
from docuverse.agents.llm import LocalLLM
from docuverse.agents.pipeline import AgentPipeline
from docuverse.analytics.quality_dashboard import (
    record_quality_event,
    render_quality_dashboard,
)
from docuverse.quality.service import QualityService
from docuverse.retrieval.embeddings import LocalBGEM3
from docuverse.retrieval.hybrid import AccessContext, HybridRetriever
from docuverse.retrieval.store import SQLiteSourceStore
from docuverse.ui.presentation import (
    clear_demo_history,
    deliver_expert_reply,
    ensure_demo_session,
    install_styles,
    issue_quality_console_capability,
    quality_console_capability_valid,
    quality_console_token_matches,
    render_answer,
    render_brand,
    summarize_session,
)

# Runtime services create local mail files during initialization. Set private
# process defaults before `load_runtime()` constructs those services.
os.umask(0o077)

st.set_page_config(
    page_title="DocuVerse Federation",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)
install_styles()
render_brand()

st.warning(
    "Демонстрационный стенд. Идентификатор сессии разделяет состояние браузеров, "
    "но не заменяет корпоративную аутентификацию."
)


@st.cache_resource
def load_encoder():
    return LocalBGEM3(device="cuda:0")


def load_runtime():
    db_path = Path("regulations.sqlite")
    if not db_path.is_file():
        raise FileNotFoundError("Локальная база регламентов не найдена.")
    db = sqlite3.connect(
        f"file:{db_path.resolve()}?mode=rw",
        uri=True,
        check_same_thread=False,
    )
    store = SQLiteSourceStore(db)
    retriever = HybridRetriever(
        QdrantClient(url="http://127.0.0.1:6333"),
        load_encoder(),
        store,
        collection="regulatory_chunks",
    )
    llm = LocalLLM()
    pipeline = AgentPipeline(llm, retriever, store, db)
    quality = QualityService(db)
    # `mkdir(..., exist_ok=True)` does not tighten permissions on old runtime
    # directories, so enforce private mode before the UI can expose the queue.
    os.chmod(quality.mail.outbox, 0o700)
    os.chmod(quality.mail.inbox, 0o700)
    return {
        "db": db,
        "llm": llm,
        "dialogue": DialogueManager(pipeline),
        "quality": quality,
        "store": store,
    }


demo_user_id = ensure_demo_session()
for key, default in (
    ("messages", []),
    ("session_events", []),
    ("dialogue_state", DialogueState()),
    ("runtime", None),
    ("runtime_error", None),
):
    if key not in st.session_state:
        st.session_state[key] = default

if st.session_state.runtime is None and st.session_state.runtime_error is None:
    try:
        st.session_state.runtime = load_runtime()
    except Exception:  # noqa: BLE001 - show a safe status, not internal details
        st.session_state.runtime_error = "Не удалось подключить локальные компоненты стенда."

with st.sidebar:
    st.markdown("### Состояние стенда")
    st.caption(f"Демо-сессия · {demo_user_id[-8:]}")
    st.caption("Это метка изоляции сессии, не учётная запись компании.")
    if st.session_state.runtime is not None:
        try:
            inventory = st.session_state.runtime["db"].execute(
                "SELECT (SELECT COUNT(*) FROM documents), "
                "(SELECT COUNT(*) FROM retrieval_chunks)"
            ).fetchone()
            st.metric("Активные документы", inventory[0])
            st.metric("Индексированные фрагменты", inventory[1])
        except sqlite3.Error:
            st.caption("Инвентаризация документов недоступна")
    st.markdown("**Вычисления**")
    st.write("Qwen2.5:14b · локальная Ollama")
    st.write("BGE-M3 · локальный GPU")
    st.write("Qdrant · `127.0.0.1:6333`")
    if st.session_state.runtime_error:
        st.error(st.session_state.runtime_error)
        if st.button("Повторить подключение", use_container_width=True):
            st.session_state.runtime_error = None
            st.rerun()
    elif st.session_state.runtime is not None:
        st.success("Локальные компоненты инициализированы")

    st.divider()
    if st.button("Очистить чат и начать заново", use_container_width=True):
        clear_demo_history(st.session_state)
        st.session_state.dialogue_state = DialogueState()
        st.rerun()
    st.caption(
        "Очистка удаляет историю и метрики из этой сессии. Обращения, локальная почта "
        "и обезличенная статистика службы качества сохраняются."
    )
    configured_quality_token = os.environ.get("DOCUVERSE_QUALITY_CONSOLE_TOKEN")
    if not configured_quality_token:
        st.caption("Консоль специалиста отключена: операторский токен не настроен.")

tab_names = ["Ассистент", "Пробелы знаний", "Инженерные метрики"]
if configured_quality_token:
    tab_names.append("Консоль специалиста · demo role")
tab_objects = st.tabs(tab_names)
chat, dashboard, engineering = tab_objects[:3]
quality_console = tab_objects[3] if configured_quality_token else None

with chat:
    st.subheader("Вопрос по корпоративным регламентам")
    st.caption(
        "Опишите ситуацию обычным языком. Ответ появится только при наличии "
        "проверенных оснований; источники раскрываются под ответом."
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_answer(message["result"])
            else:
                st.write(message["content"])

    question = st.chat_input(
        "Например: какие документы нужны для согласования заявки?",
        disabled=st.session_state.runtime is None,
    )

    if question and st.session_state.runtime is not None:
        st.session_state.messages.append({"role": "user", "content": question})
        runtime = st.session_state.runtime
        context = AccessContext(True, ("group:employees",))
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.status("Проверяем контекст и ищем основания…", expanded=False) as status:
                runtime["llm"].telemetry.clear()
                started = time.perf_counter()
                error = False
                try:
                    result = runtime["quality"].handle(
                        question,
                        context,
                        user_id=demo_user_id,
                        employee_email=f"{demo_user_id}@example.invalid",
                        run_agent=lambda: runtime["dialogue"].run(
                            question,
                            context,
                            st.session_state.dialogue_state,
                        ),
                    )
                except Exception:  # noqa: BLE001 - fail closed at the UI boundary
                    error = True
                    result = {
                        "status": "ERROR",
                        "answer": "Не удалось безопасно обработать запрос. Повторите его позже.",
                        "citations": [],
                    }
                latency = time.perf_counter() - started
                result["latency_sec"] = latency
                status.update(
                    label=("Проверка завершена" if not error else "Обработка завершилась ошибкой"),
                    state=("complete" if not error else "error"),
                )

            render_answer(result)
            try:
                record_quality_event(runtime["db"], question, result)
            except sqlite3.Error:
                st.warning("Локальная статистика службы качества для этого запроса недоступна.")
            telemetry = runtime["llm"].telemetry
            reason = result.get("escalation_reason", "")
            st.session_state.session_events.append({
                "question": question,
                "status": result.get("status", "ERROR"),
                "is_gap": reason in {"NO_EVIDENCE", "INSUFFICIENT_EVIDENCE", "UNRESOLVED_CONFLICT", "MISSING_BRANCH_EVIDENCE"},
                "latency_sec": latency,
                "input_tokens": sum(x.get("input_tokens", 0) for x in telemetry),
                "output_tokens": sum(x.get("output_tokens", 0) for x in telemetry),
                "llm_calls": len(telemetry),
                "ticket_id": result.get("ticket_id"),
                "mail_status": result.get("mail_status"),
                "citation_count": len(result.get("citations") or []),
            })
        st.session_state.messages.append({"role": "assistant", "result": result})

with dashboard:
    st.subheader("Пробелы знаний в этой демо-сессии")
    st.caption(
        "Показаны только обращения текущего браузера. Данные других сессий и "
        "тексты чужих запросов здесь недоступны; метрики хранятся в памяти сессии."
    )
    summary = summarize_session(st.session_state.session_events)
    cols = st.columns(4)
    cols[0].metric("Запросы", summary["total"])
    cols[1].metric("Ответы", summary["answered"])
    cols[2].metric("Пробелы", summary["gaps"])
    cols[3].metric("Эскалации", summary["escalations"])
    cols = st.columns(4)
    cols[0].metric("Уточнения", summary["clarifications"])
    cols[1].metric("Обращения", summary["tickets"])
    avg_latency = summary["avg_latency"]
    latency_label = f"{avg_latency:.2f} с" if avg_latency is not None else "—"
    cols[2].metric("Среднее время", latency_label, help="Нет измеренных запросов в этой сессии" if avg_latency is None else None)
    cols[3].metric("Обращения SIMULATED", summary["simulated_mail"])

    if not st.session_state.session_events:
        st.info("В этой сессии пока нет запросов. Задайте вопрос ассистенту.")
    else:
        chart = pd.DataFrame(
            {
                "Количество": [
                    summary["answered"],
                    summary["clarifications"],
                    summary["escalations"],
                    summary["gaps"],
                ]
            },
            index=["Ответы", "Уточнения", "Эскалации", "Пробелы знаний"],
        )
        st.bar_chart(chart)
        gaps = [event for event in st.session_state.session_events if event["is_gap"]]
        if gaps:
            st.markdown("#### Запросы без достаточных оснований")
            gap_rows = [
                {"Запрос этой сессии": e["question"], "Частота": sum(x["question"] == e["question"] for x in gaps),
                 "Следующий шаг": "Проверить владельцу соответствующего регламента"}
                for e in gaps
            ]
            st.dataframe(pd.DataFrame(gap_rows).drop_duplicates(), hide_index=True, use_container_width=True)
        else:
            st.success("Пробелов знаний в запросах этой сессии пока не выявлено.")

    st.caption("Служба качества отдельно видит общую частоту запросов и темы зарегистрированных обращений.")

with engineering:
    st.info("Публичная сборка содержит синтетический пример и средства проверки исходного кода.")

if quality_console is not None:
    with quality_console:
        st.subheader("Консоль службы качества · демонстрационная роль")
        st.warning(
            "Это локальная демонстрационная роль, активируемая операторским токеном. "
            "Она не является корпоративной экспертной аутентификацией. "
            "Ответы записываются только в локальный simulated inbox; внешней отправки нет."
        )
        capability = st.session_state.get("quality_console_capability")
        capability_valid = quality_console_capability_valid(
            capability,
            configured_quality_token,
            demo_user_id,
        )
        if not capability_valid:
            st.session_state.pop("quality_console_capability", None)
            with st.form("quality_console_unlock", clear_on_submit=True):
                candidate_token = st.text_input(
                    "Операторский токен",
                    type="password",
                    help="Значение сравнивается с DOCUVERSE_QUALITY_CONSOLE_TOKEN. Не используйте токен повторно для других систем.",
                )
                unlock = st.form_submit_button("Открыть очередь")
            if unlock:
                if quality_console_token_matches(candidate_token, configured_quality_token):
                    # Keep only a signed, short-lived capability; the supplied
                    # token itself is never assigned to session_state or logged.
                    st.session_state["quality_console_capability"] = (
                        issue_quality_console_capability(
                            configured_quality_token,
                            demo_user_id,
                        )
                    )
                    st.rerun()
                else:
                    st.error("Не удалось открыть консоль. Проверьте токен или обратитесь к оператору стенда.")
        else:
            if st.button("Закрыть консоль специалиста"):
                st.session_state.pop("quality_console_capability", None)
                st.rerun()
            last_resolution = st.session_state.pop("quality_console_last_resolution", None)
            if last_resolution:
                st.success(
                    f"Статус: RESOLVED · экспертное знание {last_resolution['knowledge_id']} "
                    f"сохранено для обращения {last_resolution['ticket_id']}. "
                    "Запись обработана локальным simulated inbox; демонстрационная роль "
                    "не заменяет корпоративную проверку эксперта."
                )
            if st.session_state.runtime is None:
                st.error("Локальная база обращений недоступна.")
            else:
                db = st.session_state.runtime["db"]
                try:
                    render_quality_dashboard(db)
                except sqlite3.Error:
                    st.warning("Не удалось загрузить общую статистику службы качества.")
                try:
                    open_tickets = db.execute(
                        "SELECT id, question, reason, created_at FROM quality_tickets "
                        "WHERE status = 'OPEN' ORDER BY created_at ASC LIMIT 100"
                    ).fetchall()
                except sqlite3.Error:
                    open_tickets = None

                if open_tickets is None:
                    st.error("Не удалось безопасно прочитать локальную очередь.")
                elif not open_tickets:
                    st.info("Открытых обращений нет.")
                else:
                    ticket_ids = [f"Q-{row[0]:06d}" for row in open_tickets]
                    selected_id = st.selectbox("Открытое обращение", ticket_ids)
                    selected = next(row for row in open_tickets if row[0] == int(selected_id[2:]))
                    st.markdown("#### Запрос сотрудника")
                    st.write(selected[1])
                    st.caption(f"Причина эскалации: {selected[2]} · создано {selected[3]}")
                    with st.form(f"expert_reply_form_{selected_id}"):
                        expert_answer = st.text_area(
                            "Подтверждённый ответ",
                            placeholder="Введите ответ по утверждённому источнику…",
                            max_chars=20_000,
                        )
                        source_reference = st.text_input(
                            "Обязательная ссылка на источник",
                            placeholder="Регламент, версия и пункт",
                            max_chars=1_000,
                        )
                        submit_reply = st.form_submit_button(
                            "Сохранить ответ в simulated inbox",
                        )
                    if submit_reply and not (expert_answer.strip() and source_reference.strip()):
                        st.error("Заполните ответ и ссылку на источник.")
                    elif submit_reply:
                        try:
                            knowledge_id = deliver_expert_reply(
                                st.session_state.runtime["quality"],
                                st.session_state.runtime["quality"].mail.inbox,
                                selected_id,
                                expert_answer,
                                source_reference,
                                capability=st.session_state.get("quality_console_capability"),
                                configured_token=configured_quality_token,
                                session_id=demo_user_id,
                            )
                        except Exception:  # noqa: BLE001 - avoid exposing inbox/database internals
                            st.error("Не удалось обработать локальный ответ. Проверьте поля и статус обращения.")
                        else:
                            st.session_state["quality_console_last_resolution"] = {
                                "ticket_id": selected_id,
                                "knowledge_id": knowledge_id,
                            }
                            st.rerun()
