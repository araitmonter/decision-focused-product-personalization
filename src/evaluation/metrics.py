from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import OptimizerWeights


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    recs = recommended[:k]
    return len(set(recs) & relevant) / max(len(recs), 1)


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(recommended[:k]) & relevant) / len(relevant)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    gains = np.array([1.0 if item in relevant else 0.0 for item in recommended[:k]])
    discounts = 1 / np.log2(np.arange(2, len(gains) + 2))
    dcg = float((gains * discounts).sum())
    ideal_len = min(len(relevant), k)
    idcg = float((np.ones(ideal_len) * (1 / np.log2(np.arange(2, ideal_len + 2)))).sum())
    return dcg / idcg if idcg else 0.0


def expected_revenue_at_k(recommendations: pd.DataFrame, k: int) -> float:
    return float(recommendations.head(k)["expected_revenue"].sum())


def expected_margin_at_k(recommendations: pd.DataFrame, k: int) -> float:
    return float(recommendations.head(k)["expected_margin"].sum())


def category_diversity_at_k(recommendations: pd.DataFrame, k: int) -> float:
    frame = recommendations.head(k)
    return float(frame["categoryid"].nunique() / max(len(frame), 1))


def repetitiveness_score(recommendations: pd.DataFrame, k: int) -> float:
    frame = recommendations.head(k)
    if frame.empty:
        return 0.0
    category_repeat = 1 - frame["categoryid"].nunique() / len(frame)
    repetition_proxy = float(frame.get("repetition_proxy", pd.Series([0])).mean())
    return float(0.55 * category_repeat + 0.45 * repetition_proxy)


def coverage(all_recommendations: list[list[int]], catalog_size: int) -> float:
    unique = {item for recs in all_recommendations for item in recs}
    return len(unique) / max(catalog_size, 1)


def business_objective_value(recommendations: pd.DataFrame, k: int, weights: OptimizerWeights) -> float:
    """Proxy downstream decision value for a selected shelf.

    This mirrors the project objective at the shelf level so every strategy can
    be compared on the same business-facing scale. It is an offline proxy, not
    realized profit.
    """
    frame = recommendations.head(k)
    if frame.empty:
        return 0.0
    revenue_value = weights.revenue * expected_revenue_at_k(frame, k)
    margin_value = weights.margin * expected_margin_at_k(frame, k)
    novelty_value = weights.novelty * float(frame.get("novelty", pd.Series([0] * len(frame))).sum())
    diversity_value = weights.diversity * category_diversity_at_k(frame, k) * len(frame)
    repetition_cost = weights.repetition * repetitiveness_score(frame, k) * len(frame)
    return float(revenue_value + margin_value + novelty_value + diversity_value - repetition_cost)
