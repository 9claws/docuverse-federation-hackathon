from datetime import UTC, datetime


class AnalyticsStore:
    def __init__(self, db):
        self.db = db

        db.execute("""
            CREATE TABLE IF NOT EXISTS query_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                question TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT NOT NULL,
                source_type TEXT NOT NULL,
                confidence REAL,
                latency_sec REAL NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                llm_calls INTEGER NOT NULL,
                is_gap INTEGER NOT NULL
            )
        """)
        db.commit()

    def record(self, question, result, latency, telemetry):
        status = result["status"]
        reason = result.get("escalation_reason", "")

        is_gap = int(
            status == "ESCALATE"
            and reason in {
                "NO_EVIDENCE",
                "INSUFFICIENT_EVIDENCE",
                "UNRESOLVED_CONFLICT",
            }
        )

        with self.db:
            self.db.execute("""
                INSERT INTO query_events (
                    created_at, question, status,
                    reason, source_type, confidence,
                    latency_sec, input_tokens,
                    output_tokens, llm_calls, is_gap
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now(UTC).isoformat(),
                question,
                status,
                reason,
                result.get("source_type", "regulation"),
                result.get("confidence"),
                latency,
                sum(x.get("input_tokens", 0) for x in telemetry),
                sum(x.get("output_tokens", 0) for x in telemetry),
                len(telemetry),
                is_gap,
            ))

    def summary(self):
        row = self.db.execute("""
            SELECT COUNT(*),
                SUM(status IN ('ANSWER', 'CONDITIONAL')),
                SUM(status = 'CLARIFY'),
                SUM(status = 'ESCALATE'),
                SUM(is_gap),
                AVG(latency_sec),
                SUM(input_tokens),
                SUM(output_tokens),
                SUM(source_type = 'expert_knowledge'),
                SUM(reason = 'PIPELINE_ERROR'),
                SUM(reason = 'PROMPT_INJECTION')
            FROM query_events
        """).fetchone()

        keys = (
            "total", "answered", "clarifications",
            "escalations", "gaps", "avg_latency",
            "input_tokens", "output_tokens",
            "expert_reuse", "technical_errors", "security_events",
        )

        return dict(zip(keys, (x or 0 for x in row)))

    def recommendations(self):
        rows = self.db.execute("""
            SELECT question, reason, COUNT(*) AS frequency
            FROM query_events
            WHERE is_gap = 1
            GROUP BY question, reason
            ORDER BY frequency DESC
        """).fetchall()

        return [
            {
                "question": question,
                "reason": reason,
                "frequency": frequency,
                "priority": (
                    "HIGH" if frequency >= 3
                    else "MEDIUM" if frequency >= 2
                    else "LOW"
                ),
                "recommendation": (
                    "Передать владельцу процесса для "
                    "проверки и дополнения регламента"
                ),
            }
            for question, reason, frequency in rows
        ]
