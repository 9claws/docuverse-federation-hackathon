import hashlib
from statistics import fmean

from docuverse.retrieval.hybrid import (
    RetrievalBudget,
    SearchHit,
    _permitted,
)

from .clause_search import ClauseSearch
from .critic import GroundingCritic
from .evidence_merger import EvidenceMerger
from .extractor import EvidenceExtractor
from .planner import QueryPlanner
from .presentation import contains_service_fields
from .schemas import AgentResponse
from .synthesizer import Synthesizer


class AgentPipeline:
    def __init__(self, llm, retriever, store, db):
        self.llm = llm
        self.retriever = retriever
        self.store = store
        self.db = db
        self.clause_search = ClauseSearch(retriever.encoder, store, db)
        self.planner = QueryPlanner(llm, db)
        self.extractor = EvidenceExtractor(llm, store, db)
        self.evidence_merger = EvidenceMerger()
        self.synthesizer = Synthesizer(llm)
        self.critic = GroundingCritic(llm)

    def escalate(self, reason, trace):
        return AgentResponse(
            status="ESCALATE",
            answer=(
                "Не удалось подтвердить ответ регламентами. "
                "Необходимо обратиться в службу качества."
            ),
            citations=[],
            confidence=0.0,
            escalated_to_human=True,
            escalation_reason=reason,
            reasoning_trace=trace,
        )

    def run(self, question, context, *, complex_query=False):
        trace = []
        if not context.authenticated:
            return self.escalate("ACCESS_DENIED", trace)

        try:
            plan = self.planner.plan(
                question,
                context.identities,
                force_federated=complex_query,
            )
            if not plan.branches or len(plan.branches) > 3:
                return self.escalate("INVALID_BRANCH_PLAN", trace)
            trace.append(f"Planner: {len(plan.branches)} assigned branches")

            budget = RetrievalBudget()
            per_branch_evidence = []
            branch_scores = {}
            branch_ids = {branch.branch_id for branch in plan.branches}

            for index, branch in enumerate(plan.branches):
                if not branch.doc_ids:
                    return self.escalate("EMPTY_DOCUMENT_SCOPE", trace)

                branch_hits = self.retriever.search(
                    [branch.query],
                    context,
                    budget=budget,
                    doc_ids=branch.doc_ids,
                    new_round=index == 0,
                )
                clause_hits = self.clause_search.search(
                    branch.query,
                    [branch.department],
                    context.identities,
                    limit=5,
                    doc_ids=branch.doc_ids,
                )

                by_chunk = {hit.chunk.chunk_id: hit for hit in branch_hits}
                for item in clause_hits:
                    chunk_id = item["chunk_id"]
                    if chunk_id in by_chunk:
                        continue
                    record = self.store.get_chunk(chunk_id)
                    if (
                        record is None
                        or record.chunk.doc_id not in branch.doc_ids
                        or not _permitted(
                            record, context.identities, "regulation"
                        )
                    ):
                        continue
                    by_chunk[chunk_id] = SearchHit(
                        chunk=record.chunk,
                        score=item["score"],
                        source_type="regulation",
                    )

                hits = tuple(by_chunk.values())
                branch_scores[branch.branch_id] = {
                    hit.chunk.chunk_id: max(0.0, min(1.0, hit.score))
                    for hit in hits
                }
                evidence = self.extractor.extract(
                    branch.query,
                    hits,
                    [branch.department],
                    context.identities,
                    branch_id=branch.branch_id,
                    doc_ids=branch.doc_ids,
                    clause_hits=clause_hits,
                )
                if not evidence:
                    trace.append(f"Branch evidence missing: {branch.branch_id}")
                    return self.escalate("MISSING_BRANCH_EVIDENCE", trace)
                per_branch_evidence.append(evidence)
                trace.append(
                    f"Branch {branch.branch_id}: "
                    f"hybrid={len(branch_hits)}, clause={len(clause_hits)}, "
                    f"evidence={len(evidence)}"
                )

            evidence = self.evidence_merger.merge(per_branch_evidence)
            evidenced_branches = {
                branch_id
                for item in evidence
                for branch_id in item.branch_ids
            }
            if not branch_ids.issubset(evidenced_branches):
                return self.escalate("MISSING_BRANCH_EVIDENCE", trace)
            trace.append(f"Evidence Merger: {len(evidence)} unique items")

            all_answers = []
            all_citations = {}
            all_aspects = set()
            any_conditional = False
            all_branch_ids = set(branch_ids)

            for branch in plan.branches:
                branch_ids = {branch.branch_id}
                scoped_evidence = [
                    item for item in evidence
                    if branch.branch_id in item.branch_ids
                    and item.doc_id in branch.doc_ids
                ]

                draft = self.synthesizer.synthesize(
                    branch.query, scoped_evidence, [branch]
                )
                trace.append("Synthesizer: draft generated with required branches")
                if draft.insufficient_evidence:
                    return self.escalate("INSUFFICIENT_EVIDENCE", trace)
                if contains_service_fields(draft.answer):
                    return self.escalate("SERVICE_FIELD_LEAK", trace)

                required_aspects = {
                    aspect_id
                    for branch in [branch]
                    for aspect_id in branch.required_aspect_ids
                }
                if set(draft.covered_branch_ids) != branch_ids:
                    return self.escalate("DRAFT_BRANCH_COVERAGE_FAILURE", trace)
                if set(draft.covered_aspect_ids) != required_aspects:
                    return self.escalate("DRAFT_ASPECT_COVERAGE_FAILURE", trace)

                evidence_by_id = {item.evidence_id: item for item in scoped_evidence}
                citations = []
                for evidence_id in dict.fromkeys(draft.citation_ids):
                    item = evidence_by_id.get(evidence_id)
                    if item is None:
                        return self.escalate("INVALID_CITATION", trace)
                    record = self.store.get_chunk(item.chunk_id)
                    if record is None or not _permitted(
                        record, context.identities, "regulation"
                    ):
                        return self.escalate("INVALID_SOURCE", trace)
                    chunk = record.chunk
                    if (
                        chunk.has_injection_signal
                        or item.quote != chunk.quote_snippet_raw
                        or item.doc_id != chunk.doc_id
                        or item.locator != chunk.locator
                        or item.quote_hash != chunk.quote_hash
                        or hashlib.sha256(item.quote.encode("utf-8")).hexdigest()
                        != item.quote_hash
                    ):
                        return self.escalate("GROUNDING_FAILURE", trace)
                    citations.append(item)

                if not citations or not draft.answer.strip():
                    return self.escalate("EMPTY_ANSWER_OR_CITATIONS", trace)

                cited_branches = {
                    branch_id
                    for citation in citations
                    for branch_id in citation.branch_ids
                }
                if not branch_ids.issubset(cited_branches):
                    return self.escalate("CITATION_BRANCH_COVERAGE_FAILURE", trace)

                verdict = self.critic.verify(
                    branch.query, draft.answer, citations, [branch]
                )
                trace.append(
                    "Grounding L2: "
                    f"supported={verdict.supported}, complete={verdict.complete}, "
                    f"conditions={verdict.conditions_exceptions_preserved}, "
                    f"absence_grounded={verdict.absence_claims_grounded}, "
                    f"scope={verdict.scope_correct}, conflict={verdict.conflict_detected}"
                )

                critic_branches = set(verdict.covered_branch_ids)
                critic_aspects = set(verdict.covered_aspect_ids)
                if verdict.conflict_detected:
                    return self.escalate("UNRESOLVED_CONFLICT", trace)
                if critic_branches != branch_ids:
                    return self.escalate("CRITIC_BRANCH_COVERAGE_FAILURE", trace)
                if critic_aspects != required_aspects:
                    return self.escalate("CRITIC_ASPECT_COVERAGE_FAILURE", trace)
                if not verdict.absence_claims_grounded:
                    return self.escalate("UNSUPPORTED_ABSENCE_CLAIM", trace)
                if not (
                    verdict.supported
                    and verdict.complete
                    and verdict.conditions_exceptions_preserved
                    and verdict.scope_correct
                ):
                    return self.escalate("SEMANTIC_GROUNDING_FAILURE", trace)


                all_answers.append(
                    f"**{branch.department}**\n{draft.answer}"
                )
                for item in citations:
                    all_citations[item.evidence_id] = item
                all_aspects.update(critic_aspects)
                any_conditional = (
                    any_conditional or verdict.conditional
                )
                trace.append(
                    f"Branch verified: {branch.branch_id}"
                )

            branch_ids = all_branch_ids
            citations = list(all_citations.values())
            critic_aspects = all_aspects
            required_aspects = {
                aspect_id
                for branch in plan.branches
                for aspect_id in branch.required_aspect_ids
            }
            cited_branches = {
                bid
                for item in citations
                for bid in item.branch_ids
            }
            final_answer = "\n\n".join(all_answers)

            branch_relevance = []
            for branch in plan.branches:
                scores = branch_scores[branch.branch_id]
                if not scores:
                    return self.escalate("BRANCH_SCORE_MISSING", trace)
                branch_relevance.append(fmean(scores.values()))

            branch_coverage = len(cited_branches.intersection(branch_ids)) / len(
                branch_ids
            )
            aspect_coverage = len(critic_aspects.intersection(required_aspects)) / max(
                1, len(required_aspects)
            )
            relevance = fmean(branch_relevance)
            quality_score = round(
                0.45 * branch_coverage
                + 0.25 * aspect_coverage
                + 0.30 * relevance,
                4,
            )
            trace.append(
                "Decision: heuristic evidence quality score="
                f"{quality_score}; not a calibrated probability"
            )
            if quality_score < 0.7:
                return self.escalate("LOW_EVIDENCE_QUALITY", trace)

            return AgentResponse(
                status="CONDITIONAL" if any_conditional else "ANSWER",
                answer=final_answer,
                citations=citations,
                confidence=quality_score,
                escalated_to_human=False,
                reasoning_trace=trace,
            )
        except PermissionError:
            return self.escalate("ACCESS_DENIED", trace)
        except Exception as exc:  # noqa: BLE001 - fail closed at the user boundary
            trace.append(f"Pipeline error: {type(exc).__name__}")
            return self.escalate("PIPELINE_ERROR", trace)
