from __future__ import annotations

import math
from collections.abc import Iterable


def recall_at_k(ranked_items: list[int], relevant_items: set[int], k: int) -> float:
    if k <= 0 or not relevant_items:
        return 0.0
    hits = sum(1 for item in ranked_items[:k] if item in relevant_items)
    return hits / len(relevant_items)


def ndcg_at_k(ranked_items: list[int], relevant_items: set[int], k: int) -> float:
    if k <= 0 or not relevant_items:
        return 0.0
    dcg = _dcg(ranked_items[:k], relevant_items)
    ideal_hits = min(len(relevant_items), k)
    idcg = sum(1.0 / math.log2(rank + 2.0) for rank in range(ideal_hits))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def _dcg(items: Iterable[int], relevant_items: set[int]) -> float:
    total = 0.0
    for rank, item in enumerate(items):
        if item in relevant_items:
            total += 1.0 / math.log2(rank + 2.0)
    return total

