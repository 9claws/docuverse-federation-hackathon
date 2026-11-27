import re
from email import policy
from email.parser import BytesParser


class ExpertInbox:
    def __init__(self, store):
        self.store = store

    def process(
        self,
        raw_message,
        *,
        authenticated,
        expert_id,
        identities,
    ):
        if (
            not authenticated
            or not isinstance(identities, (tuple, list))
            or "group:quality" not in identities
            or "*" in identities
        ):
            raise PermissionError("Expert access required")

        if len(raw_message) > 1024 * 1024:
            raise ValueError("Message too large")

        message = BytesParser(
            policy=policy.default
        ).parsebytes(raw_message)

        ticket_id = str(
            message.get("X-DocuVerse-Ticket", "")
        ).strip()

        if not re.fullmatch(r"Q-\d{6,}", ticket_id):
            raise ValueError("Invalid ticket reference")

        if message.get("X-DocuVerse-Final") != "yes":
            return None

        source = str(
            message.get("X-DocuVerse-Source", "")
        ).strip()

        body = message.get_body(
            preferencelist=("plain",)
        )

        if body is None:
            raise ValueError("Missing plain text answer")

        answer = body.get_content().strip()

        return self.store.resolve_ticket(
            ticket_id,
            answer,
            expert_id,
            source,
            identities=identities,
        )
