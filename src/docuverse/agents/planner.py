import hashlib
import re
import unicodedata

from .router import available_departments, detect_departments, resolve_doc_ids
from .schemas import PlannedBranch, PlannerOutput, QueryBranch, QueryPlan


class QueryPlanner:
    def __init__(self, llm, db):
        self.llm = llm
        self.db = db

    def plan(self, question: str, identities, *, force_federated=False) -> QueryPlan:
        question = question.strip()
        if not question:
            raise ValueError("Empty question")

        allowed_departments = available_departments(self.db, identities)
        explicit_departments = detect_departments(question)
        if explicit_departments and not set(explicit_departments).issubset(
            allowed_departments
        ):
            raise PermissionError("A requested department is not accessible")

        if not force_federated and len(explicit_departments) == 1:
            output = PlannerOutput(
                branches=[
                    PlannedBranch(
                        query=question,
                        department=explicit_departments[0],
                        required_aspects=["Ответ на запрос"],
                    )
                ]
            )
        elif not force_federated and not explicit_departments and len(
            allowed_departments
        ) == 1:
            output = PlannerOutput(
                branches=[
                    PlannedBranch(
                        query=question,
                        department=allowed_departments[0],
                        required_aspects=["Ответ на запрос"],
                    )
                ]
            )
        else:
            output = self.llm.generate(
                system=(
                    "Ты планировщик федеративного поиска по корпоративным "
                    "регламентам. Не отвечай на вопрос. Раздели его максимум "
                    "на три самостоятельные ветки. В каждой ветке укажи "
                    "department явно по смыслу самой ветки; запрещено связывать "
                    "ветку с подразделением по позиции в массиве. Используй "
                    "только доступные подразделения из входных данных. "
                    "Сохраняй пользовательские условия. Для каждой ветки "
                    "перечисли проверяемые обязательные аспекты ответа."
                ),
                data={
                    "question": question,
                    "allowed_departments": list(allowed_departments),
                    "explicit_departments": explicit_departments,
                },
                schema=PlannerOutput,
                step="planner",
                num_ctx=16384,
                num_predict=512,
            )

        branches = []
        seen_ids = set()
        planned_departments = set()
        for planned in output.branches:
            if planned.department not in allowed_departments:
                raise ValueError("Planner selected an unknown or inaccessible department")
            if explicit_departments and planned.department not in explicit_departments:
                raise ValueError("Planner exceeded the explicitly requested scope")
            doc_ids = resolve_doc_ids(self.db, planned.department, identities)
            if not doc_ids:
                raise PermissionError("No accessible active documents for branch")
            aspects = list(dict.fromkeys(
                aspect.strip()
                for aspect in planned.required_aspects
                if aspect.strip()
            ))[:7]
            if not aspects:
                raise ValueError("Empty required aspects")
            normalized_query = re.sub(r"\s+", " ", planned.query).strip()
            if not normalized_query:
                raise ValueError("Planner returned an empty branch query")
            stable_input = unicodedata.normalize(
                "NFKC", planned.department.casefold() + "\0" + normalized_query.casefold()
            )
            branch_id = "branch-" + hashlib.sha256(
                stable_input.encode("utf-8")
            ).hexdigest()[:12]
            if branch_id in seen_ids:
                raise ValueError("Planner returned duplicate branch assignments")
            seen_ids.add(branch_id)
            planned_departments.add(planned.department)
            branches.append(
                QueryBranch(
                    branch_id=branch_id,
                    query=normalized_query,
                    department=planned.department,
                    doc_ids=list(doc_ids),
                    required_aspects=aspects,
                )
            )

        if explicit_departments and not set(explicit_departments).issubset(
            planned_departments
        ):
            raise ValueError("Planner omitted an explicitly requested department")

        return QueryPlan(branches=branches)

    def decompose(self, question: str, identities) -> QueryPlan:
        return self.plan(question, identities, force_federated=True)
