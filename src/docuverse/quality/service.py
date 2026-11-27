from docuverse.security.injection_guard import detect_injection

from .inbox import ExpertInbox
from .mail import LocalMail
from .store import QualityStore


class QualityService:
    def __init__(self, db, directory="runtime/mail"):
        self.store = QualityStore(db)
        self.mail = LocalMail(directory)
        self.inbox = ExpertInbox(self.store)

    def handle(
        self,
        question,
        context,
        *,
        user_id,
        employee_email,
        run_agent,
    ):
        if (
            not context.authenticated
            or not context.identities
            or "*" in context.identities
            or not user_id
            or not (
                {"group:employees", "group:quality"}
                & set(context.identities)
            )
        ):
            raise PermissionError("Access denied")

        signals = detect_injection(question)

        if signals:
            return {
                "status": "ESCALATE",
                "answer": (
                    "Запрос содержит признаки попытки "
                    "обхода правил безопасности. "
                    "Сформулируйте вопрос по регламентам."
                ),
                "source_type": "security",
                "confidence": 0.0,
                "escalated_to_human": False,
                "escalation_reason": "PROMPT_INJECTION",
                "ticket_id": None,
                "citations": [],
                "llm_calls": 0,
                "reasoning_trace": [
                    "Security Guard: BLOCKED",
                    *signals,
                ],
            }

        knowledge = self.store.find_knowledge(
            question,
            authenticated=context.authenticated,
            identities=context.identities,
            user_id=user_id,
        )

        if knowledge:
            return {
                "status": "ANSWER",
                "answer": knowledge["answer"],
                "source_type": "expert_knowledge",
                "knowledge": knowledge,
                "ticket_id": None,
                "llm_calls": 0,
            }

        response = run_agent()

        result = response.model_dump(mode="json")
        result["source_type"] = "regulation"
        result["ticket_id"] = None

        if (
            response.status == "ESCALATE"
            and response.escalation_reason not in {
                "ACCESS_DENIED",
                "PIPELINE_ERROR",
            }
        ):
            ticket_id = self.store.create_ticket(
                user_id,
                question,
                response.escalation_reason,
            )

            result["ticket_id"] = ticket_id

            try:
                path = self.mail.send_ticket(
                    ticket_id,
                    question,
                    response.escalation_reason,
                    employee_email,
                )
                result["mail_status"] = "SIMULATED"
                result["mail_path"] = str(path)
            except (OSError, ValueError):
                result["mail_status"] = "FAILED"

        return result
