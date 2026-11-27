import sqlite3

from docuverse.analytics.quality_dashboard import record_quality_event


def test_quality_topics_count_turns_without_storing_question_text():
    with sqlite3.connect(":memory:") as db:
        record_quality_event(db, " Срок   ПОДАЧИ ", {"status": "ANSWER"})
        record_quality_event(db, "срок подачи", {"status": "ANSWER"})
        record_quality_event(db, "срок подачи", {
            "status": "ESCALATE", "escalation_reason": "MISSING_BRANCH_EVIDENCE",
        })
        rows = db.execute(
            "SELECT topic,status,reason,turns FROM quality_topic_counts ORDER BY status"
        ).fetchall()
        topic = rows[0][0]
        assert len(topic) == 64 and "срок" not in db.serialize().decode(errors="ignore")
        assert rows == [
            (topic, "ANSWER", "", 2),
            (topic, "ESCALATE", "MISSING_BRANCH_EVIDENCE", 1),
        ]
