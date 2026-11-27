"""Operator-only aggregate reports for locally observed chat turns."""

import hashlib
import hmac
import sqlite3


def _prepare(db):
    db.execute("CREATE TABLE IF NOT EXISTS quality_topic_key (id INTEGER PRIMARY KEY CHECK(id=1), secret BLOB NOT NULL)")
    db.execute("INSERT OR IGNORE INTO quality_topic_key VALUES (1, randomblob(32))")
    db.execute("""CREATE TABLE IF NOT EXISTS quality_topic_counts (
        topic TEXT, status TEXT, reason TEXT, turns INTEGER NOT NULL,
        PRIMARY KEY(topic,status,reason))""")
    return db.execute("SELECT secret FROM quality_topic_key WHERE id=1").fetchone()[0]


def _topic(secret, question):
    normalized = " ".join(question.casefold().split())
    return hmac.new(secret, normalized.encode(), hashlib.sha256).hexdigest()


def record_quality_event(db, question, result):
    with db:
        secret = _prepare(db)
        db.execute("""INSERT INTO quality_topic_counts VALUES (?,?,?,1)
            ON CONFLICT(topic,status,reason) DO UPDATE SET turns=turns+1""",
            (_topic(secret, question), result["status"], result.get("escalation_reason") or ""))


def render_quality_dashboard(db):
    import streamlit as st

    st.subheader("Аналитика службы качества")
    try:
        with db:
            secret = _prepare(db)
        labels = {_topic(secret, q): q for (q,) in db.execute(
            "SELECT DISTINCT question FROM quality_tickets")}
        topics = db.execute("""SELECT topic,SUM(turns) FROM quality_topic_counts
            GROUP BY topic ORDER BY SUM(turns) DESC,topic LIMIT 10""").fetchall()
        reasons = db.execute("""SELECT reason,SUM(turns) FROM quality_topic_counts
            WHERE status='ESCALATE' GROUP BY reason ORDER BY SUM(turns) DESC,reason""").fetchall()
        gaps = db.execute("""SELECT topic,SUM(turns) FROM quality_topic_counts
            WHERE status='ESCALATE' AND reason IN ('INSUFFICIENT_EVIDENCE','NO_EVIDENCE','UNRESOLVED_CONFLICT','MISSING_BRANCH_EVIDENCE')
            GROUP BY topic ORDER BY SUM(turns) DESC,topic LIMIT 10""").fetchall()
        refs = db.execute("""SELECT source_reference,COUNT(*) FROM expert_knowledge
            WHERE active=1 GROUP BY source_reference ORDER BY COUNT(*) DESC,source_reference LIMIT 10""").fetchall()
    except sqlite3.Error:
        st.warning("Сводка временно недоступна.")
        return
    if topics:
        st.write("Частые вопросы по числу запросов")
        st.table([{"Вопрос или код темы": labels.get(k, k[:12]), "Запросы": n} for k,n in topics])
    else:
        st.caption("Запросов для сводки пока нет.")
    if reasons:
        st.table([{"Причина эскалации": r, "Количество": n} for r,n in reasons])
    if gaps:
        st.write("Темы для проверки документации в порядке частоты")
        st.table([{"Тема": labels.get(k,k[:12]), "Обращения без ответа": n,
                   "Рекомендация": "Проверить повторяющийся пробел" if n>1 else "Уточнить у владельца процесса"}
                  for k,n in gaps])
    if refs:
        st.write("Источники, указанные оператором при устранении пробелов")
        st.table([{"Ссылка на раздел": ref, "Записи знаний": n} for ref,n in refs])
