"""不调用 LLM 的多视角排序融合策略。"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Set


def _score(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def fuse_rankings(
    rankings: Mapping[str, List[Dict[str, Any]]],
    *,
    strategy: str,
    allowed_codes: Set[str],
    min_codes: int,
    max_codes: int,
    rrf_k: int = 60,
    original_order: Sequence[str] | None = None,
) -> List[Dict[str, Any]]:
    """用 average/max/RRF/vote 融合角色排序，并输出统一最终编码结构。"""
    per_code: Dict[str, Dict[str, Any]] = {}
    source_order: List[str] = []

    for role, rows in rankings.items():
        valid_role_rows: List[Dict[str, Any]] = []
        seen_role: set[str] = set()
        for row in rows or []:
            code = str(row.get("code") or "").strip()
            if not code or code not in allowed_codes or code in seen_role:
                continue
            seen_role.add(code)
            valid_role_rows.append(row)
        if not valid_role_rows:
            continue
        for position, row in enumerate(valid_role_rows, start=1):
            code = str(row["code"]).strip()
            if code not in source_order:
                source_order.append(code)
            entry = per_code.setdefault(
                code,
                {
                    "name": str(row.get("name") or code),
                    "scores": [],
                    "rrf": 0.0,
                    "votes": 0,
                    "roles": [],
                },
            )
            entry["scores"].append(_score(row.get("score", 0.0)))
            entry["rrf"] += 1.0 / (max(1, int(rrf_k)) + position)
            entry["votes"] += 1
            entry["roles"].append(role)

    if not per_code:
        return []

    preferred = list(original_order or source_order)
    preferred_index = {code: index for index, code in enumerate(preferred)}
    default_index = len(preferred_index) + len(per_code)

    max_rrf = max(float(entry["rrf"]) for entry in per_code.values()) or 1.0
    max_votes = max(int(entry["votes"]) for entry in per_code.values()) or 1

    def values(code: str) -> tuple[float, float, float, float]:
        entry = per_code[code]
        scores = entry["scores"]
        average = sum(scores) / len(scores)
        maximum = max(scores)
        rrf = float(entry["rrf"]) / max_rrf
        vote = int(entry["votes"]) / max_votes
        return average, maximum, rrf, vote

    def key(code: str):
        average, maximum, rrf, vote = values(code)
        tie_order = -preferred_index.get(code, default_index)
        if strategy == "average":
            return average, maximum, vote, tie_order
        if strategy == "max":
            return maximum, average, vote, tie_order
        if strategy == "rrf":
            return rrf, average, maximum, tie_order
        if strategy == "vote":
            return vote, average, maximum, tie_order
        raise ValueError(f"未知仲裁策略: {strategy}")

    ordered = sorted(per_code, key=key, reverse=True)
    limit = min(max(1, int(max_codes)), len(ordered))
    selected = ordered[:limit]

    rows: List[Dict[str, Any]] = []
    for code in selected:
        average, maximum, rrf, vote = values(code)
        confidence = {
            "average": average,
            "max": maximum,
            "rrf": rrf,
            "vote": vote,
        }[strategy]
        roles = ",".join(per_code[code]["roles"])
        rows.append(
            {
                "code": code,
                "name": str(per_code[code]["name"] or code),
                "confidence": round(_score(confidence), 4),
                "reason": f"{strategy} 多视角融合（来源: {roles}）",
            },
        )
    return rows
