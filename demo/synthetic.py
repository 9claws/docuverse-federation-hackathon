"""Build the public demo from invented regulations and CPU-only adapters."""

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from qdrant_client import QdrantClient

from docuverse.agents.dialogue import DialogueManager, DialogueState
from docuverse.agents.pipeline import AgentPipeline
from docuverse.agents.router import detect_departments
from docuverse.ingestion.schemas import DocumentMetadata, ParsedBlock, ParsedDocument
from docuverse.ingestion.storage import initialize, store_document
from docuverse.quality.service import QualityService
from docuverse.retrieval.chunks import build_chunks
from docuverse.retrieval.embeddings import Embedding
from docuverse.retrieval.hybrid import AccessContext, HybridRetriever, SourceRecord
from docuverse.retrieval.store import SQLiteSourceStore

DIRECT_QUESTION = "Как часто проверяют учебный маяк в Отделе испытаний?"
FEDERATED_QUESTION = (
    "Сравни частоту проверки учебного маяка в Отделе испытаний и ДЕМОР."
)
AMBIGUOUS_QUESTION = "Когда обновляют бюджетную оценку учебного маяка?"
UNKNOWN_QUESTION = "Когда у учебного маяка меняют линзу в Отделе испытаний?"
CLARIFICATION = "Отдел испытаний"
EXAMPLES = (
    ("Ответ с цитатой", DIRECT_QUESTION),
    ("Два подразделения", FEDERATED_QUESTION),
    ("Уточнение", AMBIGUOUS_QUESTION),
    ("Пробел знаний", UNKNOWN_QUESTION),
)
DEMO_ACCESS = AccessContext(True, ("group:employees",))


def _normalize_question(question: str) -> str:
    return " ".join(re.sub(r"[.!?]+(?=\s|$)", "", question.casefold()).split())


TOPICS = {
    _normalize_question(DIRECT_QUESTION): "inspection",
    _normalize_question(FEDERATED_QUESTION): "inspection",
    _normalize_question(f"{AMBIGUOUS_QUESTION} {CLARIFICATION}"): "assessment",
}


@dataclass(frozen=True)
class Rule:
    topic: str
    department: str
    locator: str
    quote: str
    conditional: bool = False


RULES = (
    Rule(
        "inspection",
        "Отдел испытаний",
        "1.1",
        "1.1. Учебный маяк проверяют каждые семь дней.",
    ),
    Rule(
        "assessment",
        "Отдел испытаний",
        "1.2",
        "1.2. Бюджетную оценку учебного маяка обновляют перед заменой батареи.",
    ),
    Rule(
        "inspection",
        "ДЕМОР",
        "2.1",
        "2.1. Если учебный маяк используется на выставке, его проверяют каждые три дня.",
        conditional=True,
    ),
)


def documents() -> tuple[ParsedDocument, ...]:
    result = []
    for prefix, department in (("TECH", "Отдел испытаний"), ("DIGITAL", "ДЕМОР")):
        blocks = tuple(
            ParsedBlock(
                kind="paragraph",
                locator=f"п. {rule.locator}",
                text=rule.quote,
                section_path=(rule.topic,),
            )
            for rule in RULES
            if rule.department == department
        )
        content_hash = hashlib.sha256(
            "\n".join(block.text for block in blocks).encode("utf-8")
        ).hexdigest()
        result.append(
            ParsedDocument(
                metadata=DocumentMetadata(
                    doc_id=f"SYNTH-{prefix}",
                    title=f"Учебные маяки · {department} · вымышленный регламент",
                    department=department,
                    version="1",
                    version_status="active",
                    acl=DEMO_ACCESS.identities,
                ),
                content_sha256=content_hash,
                blocks=blocks,
            )
        )
    return tuple(result)


class LexicalEncoder:
    """Hash words for the in-memory dense and sparse retrieval demonstration."""

    def encode(self, texts) -> tuple[Embedding, ...]:
        embeddings = []
        for text in texts:
            words = re.findall(r"\w+", text.casefold()) or [text]
            indices = {
                int.from_bytes(hashlib.sha256(word.encode("utf-8")).digest()[:4], "big")
                for word in words
            }
            dense = [0.0] * 1024
            for index in indices:
                dense[index % len(dense)] = 1.0
            ordered = tuple(sorted(indices))
            embeddings.append(Embedding(tuple(dense), ordered, (1.0,) * len(ordered)))
        return tuple(embeddings)


class ScriptedModel:
    """Return schema-compatible decisions for the documented demo questions."""

    @staticmethod
    def _rule(question, evidence):
        topic = TOPICS.get(_normalize_question(question))
        return next(
            (
                rule for rule in RULES
                if rule.quote == evidence["quote"] and rule.topic == topic
            ),
            None,
        )

    def generate(self, *, data, schema, step, **_):
        question = data["question"]
        if step == "planner":
            departments = detect_departments(question) or data["allowed_departments"][:1]
            return schema(branches=[
                {
                    "query": question,
                    "department": department,
                    "required_aspects": ["Правило из учебного регламента"],
                }
                for department in departments
            ])
        if step == "extractor":
            return schema(evidence_ids=[
                item["id"] for item in data["candidates"] if self._rule(question, item)
            ])

        branch = data["required_branches"][0]
        coverage = {
            "covered_branch_ids": [branch["branch_id"]],
            "covered_aspect_ids": [
                aspect["aspect_id"] for aspect in branch["required_aspects"]
            ],
        }
        if step == "synthesizer":
            for evidence in data["evidence"]:
                rule = self._rule(question, evidence)
                if rule and rule.department == branch["department"]:
                    return schema(
                        answer=evidence["quote"],
                        citation_ids=[evidence["id"]],
                        insufficient_evidence=False,
                        **coverage,
                    )
            return schema(answer="", citation_ids=[], insufficient_evidence=True)
        if step == "grounding_critic":
            citation = data["citations"][0]
            rule = self._rule(question, citation)
            supported = (
                len(data["citations"]) == 1
                and rule is not None
                and rule.department == branch["department"]
                and data["answer"] == citation["quote"]
            )
            return schema(
                supported=supported,
                complete=supported,
                scope_correct=supported,
                conflict_detected=False,
                conditional=bool(supported and rule.conditional),
                conditions_exceptions_preserved=supported,
                absence_claims_grounded=supported,
                reason="Дословная проверка вымышленного правила.",
                **coverage,
            )
        raise ValueError(f"Unknown demo adapter step: {step}")


class DemoRuntime:
    """Own isolated SQLite, Qdrant and a temporary local mail directory."""

    def __init__(self):
        self._directory = TemporaryDirectory(prefix="docuverse-synthetic-")
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._client = QdrantClient(location=":memory:")
        try:
            initialize(self._db)
            store = SQLiteSourceStore(self._db)
            retriever = HybridRetriever(self._client, LexicalEncoder(), store)
            retriever.create_collection()
            for document in documents():
                store_document(self._db, document)
                chunks = build_chunks(document, count_tokens=lambda text: len(text.split()))
                store.store_chunks(document, chunks)
                retriever.index(tuple(SourceRecord(chunk) for chunk in chunks))
            self.quality = QualityService(self._db, Path(self._directory.name) / "mail")
            self.dialogue = DialogueManager(
                AgentPipeline(ScriptedModel(), retriever, store, self._db)
            )
            self.state = DialogueState()
        except Exception:
            self.close()
            raise

    def ask(self, question: str, user_id: str) -> dict:
        return self.quality.handle(
            question,
            DEMO_ACCESS,
            user_id=user_id,
            employee_email=f"{user_id}@example.invalid",
            run_agent=lambda: self.dialogue.run(question, DEMO_ACCESS, self.state),
        )

    def close(self) -> None:
        self._client.close()
        self._db.close()
        self._directory.cleanup()
