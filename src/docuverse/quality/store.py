from datetime import UTC, datetime


def now():
    return datetime.now(UTC).isoformat()


class QualityStore:
    def __init__(self, db):
        self.db = db

        db.executescript("""
            CREATE TABLE IF NOT EXISTS quality_tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                question TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'OPEN',
                created_at TEXT NOT NULL,
                resolved_at TEXT
            );

            CREATE TABLE IF NOT EXISTS expert_knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id INTEGER NOT NULL UNIQUE,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                expert_id TEXT NOT NULL,
                source_reference TEXT NOT NULL,
                created_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY(ticket_id)
                    REFERENCES quality_tickets(id)
            );
        """)

    def create_ticket(self, user_id, question, reason):
        if not all(
            x.strip() for x in (user_id, question, reason)
        ):
            raise ValueError("Missing ticket fields")

        with self.db:
            cursor = self.db.execute(
                """
                INSERT INTO quality_tickets
                    (user_id, question, reason, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, question, reason, now()),
            )

        return f"Q-{cursor.lastrowid:06d}"

    def statistics(self):
        total = self.db.execute(
            "SELECT COUNT(*) FROM quality_tickets"
        ).fetchone()[0]

        opened = self.db.execute(
            """
            SELECT COUNT(*) FROM quality_tickets
            WHERE status = 'OPEN'
            """
        ).fetchone()[0]

        knowledge = self.db.execute(
            """
            SELECT COUNT(*) FROM expert_knowledge
            WHERE active = 1
            """
        ).fetchone()[0]

        return {
            "total_tickets": total,
            "open_tickets": opened,
            "resolved_tickets": total - opened,
            "knowledge_entries": knowledge,
        }

    def resolve_ticket(
        self,
        ticket_id,
        answer,
        expert_id,
        source_reference,
        *,
        identities,
    ):
        import re

        if (
            not isinstance(identities, (tuple, list))
            or "group:quality" not in identities
            or "*" in identities
        ):
            raise PermissionError("Expert access required")

        if not re.fullmatch(r"Q-\d{6,}", ticket_id):
            raise ValueError("Invalid ticket ID")

        if not all(
            x.strip()
            for x in (answer, expert_id, source_reference)
        ):
            raise ValueError("Incomplete expert answer")

        numeric_id = int(ticket_id[2:])

        with self.db:
            updated = self.db.execute(
                """
                UPDATE quality_tickets
                SET status = 'RESOLVED', resolved_at = ?
                WHERE id = ? AND status = 'OPEN'
                """,
                (now(), numeric_id),
            )

            if updated.rowcount != 1:
                raise ValueError(
                    "Ticket missing or already resolved"
                )

            cursor = self.db.execute(
                """
                INSERT INTO expert_knowledge (
                    ticket_id, question, answer,
                    expert_id, source_reference,
                    created_at
                )
                SELECT id, question, ?, ?, ?, ?
                FROM quality_tickets
                WHERE id = ?
                """,
                (
                    answer,
                    expert_id,
                    source_reference,
                    now(),
                    numeric_id,
                ),
            )

            knowledge_id = cursor.lastrowid

        return f"K-{knowledge_id:06d}"

    def find_knowledge(
        self,
        question,
        *,
        authenticated,
        identities,
        user_id,
    ):
        if (
            not authenticated
            or not isinstance(identities, (tuple, list))
            or not identities
            or "*" in identities
            or not user_id
            or not (
                {"group:employees", "group:quality"}
                & set(identities)
            )
        ):
            return None

        def normalize(text):
            return " ".join(text.casefold().split())

        target = normalize(question)

        if not target:
            return None

        rows = self.db.execute(
            """
            SELECT k.id, k.question, k.answer,
                   k.expert_id, k.source_reference,
                   k.created_at, k.ticket_id
            FROM expert_knowledge k
            JOIN quality_tickets t ON t.id = k.ticket_id
            WHERE k.active = 1
              AND t.status = 'RESOLVED'
              AND t.user_id = ?
            ORDER BY k.id DESC
            """,
            (user_id,),
        )

        for row in rows:
            if normalize(row[1]) == target:
                return {
                    "knowledge_id": f"K-{row[0]:06d}",
                    "question": row[1],
                    "answer": row[2],
                    "expert_id": row[3],
                    "source_reference": row[4],
                    "created_at": row[5],
                    "ticket_id": f"Q-{row[6]:06d}",
                }

        return None
