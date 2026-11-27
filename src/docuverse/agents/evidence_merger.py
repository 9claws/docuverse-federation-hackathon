from .schemas import Evidence


class EvidenceMerger:
    """Deduplicate evidence while assigning turn-global IDs and branch coverage."""

    @staticmethod
    def merge(branch_evidence):
        merged = {}
        for evidence in branch_evidence:
            for item in evidence:
                key = (item.doc_id, item.locator, item.quote_hash)
                existing = merged.get(key)
                if existing is None:
                    merged[key] = item.model_dump()
                    merged[key]["branch_ids"] = list(item.branch_ids)
                else:
                    existing["branch_ids"] = sorted(
                        set(existing["branch_ids"]).union(item.branch_ids)
                    )

        result = []
        for evidence_id, item in enumerate(merged.values(), start=1):
            item["evidence_id"] = evidence_id
            result.append(Evidence.model_validate(item))
        return tuple(result)
