import hashlib
import sqlite3
from types import SimpleNamespace

import pytest

from docuverse.agents import llm as llm_module
from docuverse.agents.critic import CriticVerdict, GroundingCritic
from docuverse.agents.dialogue import DialogueManager, DialogueState
from docuverse.agents.evidence_merger import EvidenceMerger
from docuverse.agents.llm import LocalLLM
from docuverse.agents.pipeline import AgentPipeline
from docuverse.agents.planner import QueryPlanner
from docuverse.agents.presentation import contains_service_fields, public_response
from docuverse.agents.schemas import (
    DraftAnswer,
    Evidence,
    PlannedBranch,
    PlannerOutput,
    QueryBranch,
)
from docuverse.retrieval.embeddings import Embedding
from docuverse.retrieval.hybrid import (
    AccessContext,
    HybridRetriever,
    RetrievalBudget,
    SearchHit,
    SourceRecord,
    build_filter,
)

EMPLOYEE = AccessContext(True, ("group:employees",))


class PlannerLLM:
    def __init__(self, output):
        self.output = output

    def generate(self, **kwargs):
        return self.output


def planner_db():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE documents(doc_id TEXT, acl TEXT, version_status TEXT, department TEXT)")
    db.executemany(
        "INSERT INTO documents VALUES(?,?,?,?)",
        [
            ("DOC-TECH", '["group:employees"]', "active", "Отдел испытаний"),
            ("DOC-DEMOR", '["group:employees"]', "active", "ДЕМОР"),
            ("DOC-IB", '["group:quality"]', "active", "Служба контроля"),
        ],
    )
    return db


def test_planner_binds_department_to_document_metadata_not_array_position():
    output = PlannerOutput(
        branches=[
            PlannedBranch(
                query="DEMOR question",
                department="ДЕМОР",
                required_aspects=["Requested outcome"],
            ),
            PlannedBranch(
                query="Tech question",
                department="Отдел испытаний",
                required_aspects=["Requested outcome"],
            ),
        ]
    )
    plan = QueryPlanner(PlannerLLM(output), planner_db()).plan(
        "Сравни Отдел испытаний и ДЕМОР",
        EMPLOYEE.identities,
        force_federated=True,
    )
    by_department = {branch.department: branch.doc_ids for branch in plan.branches}
    assert by_department["ДЕМОР"] == ["DOC-DEMOR"]
    assert by_department["Отдел испытаний"] == ["DOC-TECH"]


def test_planner_fails_closed_for_inaccessible_department_documents():
    plan = PlannerOutput(
        branches=[
            PlannedBranch(
                query="question",
                department="Служба контроля",
                required_aspects=["Requested outcome"],
            )
        ]
    )
    planner = QueryPlanner(PlannerLLM(plan), planner_db())
    with pytest.raises(PermissionError):
        planner.plan("Запрос по Службе контроля", EMPLOYEE.identities)


def test_planner_rejects_branch_outside_explicit_department_scope():
    output = PlannerOutput(
        branches=[
            PlannedBranch(
                query="requested branch",
                department="Отдел испытаний",
                required_aspects=["Requested outcome"],
            ),
            PlannedBranch(
                query="unrequested branch",
                department="ДЕМОР",
                required_aspects=["Requested outcome"],
            ),
        ]
    )
    planner = QueryPlanner(PlannerLLM(output), planner_db())
    with pytest.raises(ValueError, match="exceeded"):
        planner.plan(
            "Запрос по Отдела испытаний",
            EMPLOYEE.identities,
            force_federated=True,
        )


def test_doc_id_filter_keeps_acl_and_active_version_conditions():
    access_filter = build_filter(
        EMPLOYEE.identities,
        doc_ids=("DOC-TECH",),
    )
    conditions = {condition.key: condition for condition in access_filter.must}
    assert set(conditions) >= {"acl", "version_status", "revoked", "source_type", "doc_id"}
    assert conditions["doc_id"].match.any == ["DOC-TECH"]
    assert conditions["acl"].match.any == ["group:employees"]
    assert conditions["version_status"].match.value == "active"
    assert conditions["revoked"].match.value is False


def test_hybrid_retrieval_applies_doc_and_acl_filters_to_both_prefetches():
    class Encoder:
        def encode(self, texts):
            vector = Embedding((1.0,) + (0.0,) * 1023, (7,), (1.0,))
            return tuple(vector for _ in texts)

    class Client:
        def __init__(self):
            self.request = None

        def query_points(self, **kwargs):
            self.request = kwargs
            return SimpleNamespace(points=[])

    client = Client()
    retriever = HybridRetriever(client, Encoder(), FakeStore({}))
    retriever.search(
        ["synthetic query"],
        EMPLOYEE,
        budget=RetrievalBudget(),
        doc_ids=("DOC-TECH",),
    )
    filters = [item.filter for item in client.request["prefetch"]]
    assert client.request["query_filter"] == filters[0] == filters[1]
    conditions = {item.key: item for item in filters[0].must}
    assert conditions["doc_id"].match.any == ["DOC-TECH"]
    assert conditions["acl"].match.any == ["group:employees"]


def test_clause_search_and_extractor_stay_inside_branch_document_scope():
    from docuverse.agents.clause_search import ClauseSearch
    from docuverse.agents.extractor import EvidenceExtractor

    quote_a = "1.2.3. A synthetic rule applies with its condition."
    quote_b = "1.2.4. Another synthetic rule belongs elsewhere."

    def chunk(chunk_id, doc_id, department, quote):
        return SimpleNamespace(
            chunk_id=chunk_id,
            doc_id=doc_id,
            department=department,
            doc_title=doc_id,
            locator="paragraph:1",
            quote_snippet_raw=quote,
            quote_hash=hashlib.sha256(quote.encode()).hexdigest(),
            parent_content=quote,
            has_injection_signal=False,
            version_status="active",
            acl=("group:employees",),
        )

    chunk_a = chunk("chunk-a", "doc-a", "Отдел испытаний", quote_a)
    chunk_b = chunk("chunk-b", "doc-b", "ДЕМОР", quote_b)
    store = FakeStore({
        "chunk-a": SourceRecord(chunk_a),
        "chunk-b": SourceRecord(chunk_b),
    })
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE retrieval_chunks(chunk_id TEXT, doc_id TEXT)")
    db.executemany(
        "INSERT INTO retrieval_chunks VALUES(?,?)",
        [("chunk-a", "doc-a"), ("chunk-b", "doc-b")],
    )

    class Encoder:
        def encode(self, texts):
            vector = Embedding((1.0,) + (0.0,) * 1023, (1,), (1.0,))
            return tuple(vector for _ in texts)

    clause_search = ClauseSearch(Encoder(), store, db)
    clause_hits = clause_search.search(
        "synthetic rule",
        ["Отдел испытаний", "ДЕМОР"],
        EMPLOYEE.identities,
        doc_ids=("doc-a",),
    )
    assert clause_hits and {hit["chunk_id"] for hit in clause_hits} == {"chunk-a"}

    extractor = EvidenceExtractor(SimpleNamespace(), store, db)
    evidence = extractor.candidates(
        [
            SearchHit(chunk_a, 0.8, "regulation"),
            SearchHit(chunk_b, 0.9, "regulation"),
        ],
        ["Отдел испытаний", "ДЕМОР"],
        EMPLOYEE.identities,
        {"doc-a"},
        "branch-a",
    )
    assert [item.doc_id for item in evidence] == ["doc-a"]
    assert evidence[0].branch_ids == ["branch-a"]


@pytest.mark.parametrize(
    ("allowed_acl", "next_version", "valid_hash", "should_recover"),
    [
        (("group:employees",), "v1", True, True),
        (("group:quality",), "v1", True, False),
        (("group:employees",), "v2", True, False),
        (("group:employees",), "v1", False, False),
    ],
)
def test_extractor_recovers_truncated_clause_only_from_allowed_current_hash_valid_chunk(
    allowed_acl, next_version, valid_hash, should_recover
):
    from docuverse.agents.extractor import EvidenceExtractor
    from docuverse.agents.schemas import EvidenceSelection

    first_quote = "7.2.1."
    full_quote = "7.2.1. Работник подаёт заявление в течение пяти дней."
    first = SimpleNamespace(
        chunk_id="first", doc_id="doc-a", doc_title="Synthetic regulation",
        department="Отдел испытаний", parent_content=f"Context: {full_quote}",
        quote_snippet_raw=first_quote,
        quote_hash=hashlib.sha256(first_quote.encode()).hexdigest(),
        locator="segment:0:20", version="v1", version_status="active",
        acl=("group:employees",), has_injection_signal=False,
    )
    full_hash = hashlib.sha256(full_quote.encode()).hexdigest()
    if not valid_hash:
        full_hash = "0" * 64
    following = SimpleNamespace(
        chunk_id="following", doc_id="doc-a", doc_title="Synthetic regulation",
        department="Отдел испытаний", parent_content=full_quote,
        quote_snippet_raw=full_quote, quote_hash=full_hash,
        locator="segment:10:50", version=next_version,
        version_status="active", acl=allowed_acl, has_injection_signal=False,
    )
    records = {
        "first": SourceRecord(first),
        "following": SourceRecord(following),
    }

    class Store:
        def get_chunk(self, chunk_id):
            return records.get(chunk_id)

    class Selector:
        def generate(self, **kwargs):
            return EvidenceSelection(evidence_ids=[1])

    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE retrieval_chunks(chunk_id TEXT, doc_id TEXT)")
    db.executemany(
        "INSERT INTO retrieval_chunks VALUES(?, ?)",
        [("first", "doc-a"), ("following", "doc-a")],
    )
    extractor = EvidenceExtractor(Selector(), Store(), db)
    result = extractor.extract(
        "synthetic question", [SearchHit(first, 0.9, "regulation")],
        ["Отдел испытаний"], EMPLOYEE.identities,
        branch_id="branch-a", doc_ids=["doc-a"],
    )
    recovered = [item for item in result if item.chunk_id == "following"]
    assert bool(recovered) is should_recover
    if should_recover:
        assert recovered[0].quote == full_quote
        assert recovered[0].quote_hash == hashlib.sha256(
            recovered[0].quote.encode()
        ).hexdigest()


def test_local_llm_rejects_context_overflow_before_network_call(monkeypatch):
    llm = LocalLLM()

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Oversized prompt must not be sent")

    monkeypatch.setattr("urllib.request.urlopen", fail_if_called)
    with pytest.raises(ValueError, match="context"):
        llm.generate(
            system="system",
            data={"text": "x" * 5000},
            schema=DraftAnswer,
            num_ctx=1024,
            num_predict=128,
        )


def test_local_llm_uses_fixed_loopback_and_never_follows_redirects(monkeypatch):
    destinations = []

    class Response:
        status = 302

    class Connection:
        def __init__(self, host, port, timeout):
            destinations.append((host, port))

        def request(self, method, path, **kwargs):
            assert (method, path) == ("POST", "/api/chat")

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(llm_module, "HTTPConnection", Connection)
    monkeypatch.setattr(llm_module.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="Local LLM failed"):
        LocalLLM().generate(
            system="system",
            data={"question": "synthetic"},
            schema=DraftAnswer,
        )
    assert destinations == [("127.0.0.1", 11434)] * 2


def test_retrieval_budget_counts_branches_once_with_turn_query_limit():
    budget = RetrievalBudget()
    budget.consume(1, new_round=True)
    budget.consume(1, new_round=False)
    budget.consume(1, new_round=False)
    assert budget.queries_used == 3
    assert budget.rounds_used == 1
    with pytest.raises(ValueError):
        budget.consume(1, new_round=False)


def test_evidence_merger_deduplicates_and_assigns_turn_global_ids():
    quote = "Synthetic clause applies with condition."
    digest = hashlib.sha256(quote.encode()).hexdigest()
    one = Evidence(
        evidence_id=1,
        chunk_id="chunk-1",
        doc_id="doc-1",
        doc_title="Synthetic 1",
        locator="paragraph:1",
        quote=quote,
        quote_hash=digest,
        branch_ids=["branch-a"],
    )
    duplicate = one.model_copy(update={"evidence_id": 1, "branch_ids": ["branch-b"]})
    other = one.model_copy(
        update={"evidence_id": 1, "chunk_id": "chunk-2", "locator": "paragraph:2", "branch_ids": ["branch-b"]}
    )
    merged = EvidenceMerger.merge(([one], [duplicate, other]))
    assert [item.evidence_id for item in merged] == [1, 2]
    assert merged[0].branch_ids == ["branch-a", "branch-b"]


def make_branch(branch_id, department, doc_id, aspect="Requested outcome"):
    return QueryBranch(
        branch_id=branch_id,
        query=f"Synthetic query {branch_id}",
        department=department,
        doc_ids=[doc_id],
        required_aspects=[aspect, "Conditions and exceptions"],
    )


def test_grounding_critic_has_bounded_output_budget_and_restores_short_ids():
    class CaptureLLM:
        def generate(self, **kwargs):
            self.kwargs = kwargs
            return CriticVerdict(
                supported=True,
                complete=True,
                scope_correct=True,
                conflict_detected=False,
                conditional=False,
                conditions_exceptions_preserved=True,
                absence_claims_grounded=True,
                covered_branch_ids=["1"],
                covered_aspect_ids=["1", "2"],
                reason="Synthetic review",
            )

    branch = make_branch("opaque-branch-id", "Отдел испытаний", "DOC-SYNTHETIC")
    citation = Evidence(
        evidence_id=1,
        chunk_id="chunk-synthetic",
        doc_id="DOC-SYNTHETIC",
        doc_title="Synthetic document",
        locator="paragraph:1",
        quote="Synthetic source quote.",
        quote_hash=hashlib.sha256(b"Synthetic source quote.").hexdigest(),
        branch_ids=[branch.branch_id],
    )
    llm = CaptureLLM()
    verdict = GroundingCritic(llm).verify(
        "Synthetic question", "Synthetic answer", [citation], [branch]
    )
    assert llm.kwargs["num_ctx"] == 16384
    assert llm.kwargs["num_predict"] == 1536
    assert llm.kwargs["schema"].model_json_schema()["properties"]["reason"]["maxLength"] == 240
    assert llm.kwargs["data"]["required_branches"][0]["branch_id"] == "1"
    assert llm.kwargs["data"]["citations"][0]["branch_ids"] == ["1"]
    assert verdict.covered_branch_ids == [branch.branch_id]
    assert verdict.covered_aspect_ids == branch.required_aspect_ids


class FakeRetriever:
    encoder = object()

    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, queries, context, *, budget, doc_ids, new_round):
        budget.consume(len(queries), new_round=new_round)
        self.calls.append((queries, tuple(doc_ids), new_round))
        return tuple(self.hits[doc_ids[0]])


class FakeStore:
    def __init__(self, records):
        self.records = records

    def get_chunk(self, chunk_id):
        return self.records.get(chunk_id)


class FakeClauseSearch:
    def search(self, *args, **kwargs):
        return []


class FakeExtractor:
    def __init__(self, missing_branch=None):
        self.missing_branch = missing_branch

    def extract(self, query, hits, departments, identities, *, branch_id, doc_ids, clause_hits):
        if branch_id == self.missing_branch:
            return []
        hit = hits[0]
        chunk = hit.chunk
        return [
            Evidence(
                evidence_id=1,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                doc_title=chunk.doc_title,
                locator=chunk.locator,
                quote=chunk.quote_snippet_raw,
                quote_hash=chunk.quote_hash,
                branch_ids=[branch_id],
            )
        ]


class FakeSynthesizer:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def synthesize(self, question, evidence, branches):
        self.calls.append((evidence, branches))
        if self.fail:
            raise AssertionError("Synthesizer must not run without branch evidence")
        return DraftAnswer(
            answer="Synthetic answer with both branches.",
            citation_ids=[item.evidence_id for item in evidence],
            insufficient_evidence=False,
            covered_branch_ids=[branch.branch_id for branch in branches],
            covered_aspect_ids=[
                aspect_id
                for branch in branches
                for aspect_id in branch.required_aspect_ids
            ],
        )


class FakeCritic:
    def __init__(self, *, conditions=True, absence=True):
        self.conditions = conditions
        self.absence = absence

    def verify(self, question, answer, citations, branches):
        return CriticVerdict(
            supported=True,
            complete=True,
            scope_correct=True,
            conflict_detected=False,
            conditional=False,
            conditions_exceptions_preserved=self.conditions,
            absence_claims_grounded=self.absence,
            covered_branch_ids=[branch.branch_id for branch in branches],
            covered_aspect_ids=[
                aspect_id
                for branch in branches
                for aspect_id in branch.required_aspect_ids
            ],
            reason="synthetic fixture",
        )


def pipeline_fixture(missing_branch=None):
    branches = [
        make_branch("branch-a", "Отдел испытаний", "doc-a"),
        make_branch("branch-b", "ДЕМОР", "doc-b"),
    ]
    records = {}
    hits = {}
    for branch, score in zip(branches, (0.9, 0.3), strict=True):
        chunk_id = f"chunk-{branch.branch_id}"
        quote = f"Synthetic evidence for {branch.branch_id}."
        chunk = SimpleNamespace(
            chunk_id=chunk_id,
            doc_id=branch.doc_ids[0],
            doc_title=f"Synthetic {branch.department}",
            locator="paragraph:1",
            quote_snippet_raw=quote,
            quote_hash=hashlib.sha256(quote.encode()).hexdigest(),
            has_injection_signal=False,
            version_status="active",
            acl=("group:employees",),
        )
        records[chunk_id] = SourceRecord(chunk=chunk)
        hits[branch.doc_ids[0]] = [SearchHit(chunk, score, "regulation")]

    retriever = FakeRetriever(hits)
    pipeline = AgentPipeline(SimpleNamespace(), retriever, FakeStore(records), sqlite3.connect(":memory:"))
    pipeline.planner = SimpleNamespace(plan=lambda *args, **kwargs: SimpleNamespace(branches=branches))
    pipeline.clause_search = FakeClauseSearch()
    pipeline.extractor = FakeExtractor(missing_branch)
    pipeline.synthesizer = FakeSynthesizer(fail=missing_branch is not None)
    pipeline.critic = FakeCritic()
    return pipeline, branches


def test_pipeline_does_not_synthesize_when_a_required_branch_has_no_evidence():
    pipeline, _ = pipeline_fixture(missing_branch="branch-b")
    response = pipeline.run("synthetic federated question", EMPLOYEE, complex_query=True)
    assert response.status == "ESCALATE"
    assert response.escalation_reason == "MISSING_BRANCH_EVIDENCE"
    assert not pipeline.synthesizer.calls


def test_pipeline_passes_branch_contract_and_uses_aggregate_relevance_score():
    pipeline, branches = pipeline_fixture()
    response = pipeline.run("synthetic federated question", EMPLOYEE, complex_query=True)
    assert response.status == "ANSWER"
    assert len(pipeline.synthesizer.calls) == 2
    for (evidence, passed_branches), branch in zip(
        pipeline.synthesizer.calls, branches, strict=True
    ):
        assert len(evidence) == 1
        assert passed_branches == [branch]
    assert 0.85 < response.confidence < 0.9
    assert "not a calibrated probability" in response.reasoning_trace[-1]


@pytest.mark.parametrize(
    ("conditions", "absence", "reason"),
    [
        (False, True, "SEMANTIC_GROUNDING_FAILURE"),
        (True, False, "UNSUPPORTED_ABSENCE_CLAIM"),
    ],
)
def test_pipeline_escalates_when_conditions_or_absence_claims_are_unsupported(
    conditions, absence, reason
):
    pipeline, _ = pipeline_fixture()
    pipeline.critic = FakeCritic(conditions=conditions, absence=absence)
    response = pipeline.run("synthetic federated question", EMPLOYEE, complex_query=True)
    assert response.status == "ESCALATE"
    assert response.escalation_reason == reason


def test_dialogue_manager_automatically_activates_federation():
    result = SimpleNamespace(status="ANSWER")

    class Pipeline:
        def __init__(self):
            self.kwargs = None

        def run(self, question, context, **kwargs):
            self.kwargs = kwargs
            return result

    pipeline = Pipeline()
    manager = DialogueManager(pipeline)
    response = manager.run(
        "Сравни правила Отдела испытаний и ДЕМОР",
        EMPLOYEE,
        DialogueState(),
    )
    assert response is result
    assert pipeline.kwargs == {"complex_query": True}


def test_public_response_hides_service_and_expert_record_fields():
    result = public_response(
        {
            "answer": "Synthetic public answer",
            "status": "CONDITIONAL",
            "confidence": 0.83,
            "reasoning_trace": ["internal pipeline trace"],
            "escalation_reason": "internal code",
            "llm_calls": 5,
            "citations": [{
                "doc_title": "Synthetic regulation",
                "doc_id": "SYN-001",
                "locator": "paragraph:1",
                "quote": "Synthetic source quote",
                "quote_hash": "0" * 64,
                "branch_ids": ["internal-branch"],
                "chunk_id": "internal-chunk",
            }],
            "knowledge": {
                "knowledge_id": "K-000001",
                "expert_id": "private-expert",
                "source_reference": "private-reference",
            },
        }
    )
    assert result["status"] == "Ответ с условиями"
    assert result["knowledge_used"] is True
    assert set(result) == {
        "answer", "status", "citations", "confidence", "knowledge_used"
    }
    assert set(result["citations"][0]) == {
        "doc_title", "doc_id", "locator", "quote", "quote_hash"
    }
    assert contains_service_fields("Answer: citation_ids=[1]")
    assert not contains_service_fields("Synthetic public answer.")


def test_pipeline_escalates_when_synthesizer_exposes_service_fields():
    pipeline, _ = pipeline_fixture()

    class LeakingSynthesizer(FakeSynthesizer):
        def synthesize(self, question, evidence, branches):
            result = super().synthesize(question, evidence, branches)
            result.answer = "Internal covered_branch_ids=branch-123456abcdef"
            return result

    pipeline.synthesizer = LeakingSynthesizer()
    response = pipeline.run(
        "synthetic federated question", EMPLOYEE, complex_query=True
    )
    assert response.status == "ESCALATE"
    assert response.escalation_reason == "SERVICE_FIELD_LEAK"


def test_pipeline_fails_closed_when_critic_runtime_is_unavailable():
    pipeline, _ = pipeline_fixture()

    class BrokenCritic:
        def verify(self, *args, **kwargs):
            raise RuntimeError("synthetic local model failure")

    pipeline.critic = BrokenCritic()
    response = pipeline.run(
        "synthetic federated question", EMPLOYEE, complex_query=True
    )
    assert response.status == "ESCALATE"
    assert response.escalation_reason == "PIPELINE_ERROR"
    assert response.citations == []
    assert response.reasoning_trace[-1] == "Pipeline error: RuntimeError"
