import re
from dataclasses import dataclass, field

from .router import detect_departments
from .schemas import AgentResponse


@dataclass
class DialogueState:
    original_question: str = ""
    clarifications: list[str] = field(default_factory=list)
    rounds: int = 0
    pending: bool = False


class DialogueManager:
    MAX_ROUNDS = 3

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def needs_department(self, question):
        if detect_departments(question):
            return False

        return bool(re.search(
            r"бюджетн\w*\s+оценк",
            question,
            re.IGNORECASE,
        ))

    def needs_federation(self, question):
        if len(detect_departments(question)) > 1:
            return True
        return bool(re.search(
            r"\b(между|сопостав\w*|сравн\w*|одновременн\w*|"
            r"в обоих|по обоим|междокумент\w*)\b",
            question,
            re.IGNORECASE,
        ))

    def ask_department(self, state):
        state.rounds += 1
        state.pending = True

        question = (
            "Уточните, пожалуйста, подразделение: "
            "Отдел испытаний, Служба контроля "
            "или ДЕМОР?"
        )

        return AgentResponse(
            status="CLARIFY",
            answer=question,
            citations=[],
            confidence=0.0,
            escalated_to_human=False,
            clarification_question=question,
            reasoning_trace=[
                f"Clarification round: {state.rounds}",
                "Missing department context",
            ],
        )

    def run(self, message, context, state):
        if not context.authenticated:
            return self.pipeline.escalate(
                "ACCESS_DENIED", []
            )

        message = message.strip()

        if not state.pending:
            state.original_question = message
            state.clarifications.clear()
            state.rounds = 0
        else:
            state.clarifications.append(message)

        question = "\n".join([
            state.original_question,
            *state.clarifications,
        ])

        if self.needs_department(question):
            if state.rounds >= self.MAX_ROUNDS:
                state.pending = False

                return self.pipeline.escalate(
                    "MISSING_CONTEXT",
                    ["Clarification limit reached"],
                )

            return self.ask_department(state)

        state.pending = False

        return self.pipeline.run(
            question,
            context,
            complex_query=self.needs_federation(question),
        )
