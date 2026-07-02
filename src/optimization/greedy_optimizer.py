from __future__ import annotations

import pandas as pd

from src.config import BusinessConstraints, OptimizerWeights
from src.optimization.constraints import (
    annotate_threshold_fallbacks,
    build_eligible_candidates,
    constraint_summary,
)


def _score_row(row: pd.Series, weights: OptimizerWeights, selected_categories: dict[int, int]) -> float:
    category_count = selected_categories.get(int(row["categoryid"]), 0)
    diversity_bonus = weights.diversity / (1 + category_count)
    repeat_cost = weights.repetition * (row.get("repetition_proxy", 0) + 0.35 * category_count)
    return (
        weights.revenue * row["expected_revenue"]
        + weights.margin * row["expected_margin"]
        + weights.novelty * row.get("novelty", 0)
        + diversity_bonus
        - repeat_cost
    )


def greedy_optimize(
    candidates: pd.DataFrame,
    weights: OptimizerWeights,
    constraints: BusinessConstraints,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Greedy constrained fallback with category and inventory controls."""
    eligible, eligibility_diagnostics = build_eligible_candidates(
        candidates,
        constraints.shelf_size,
        constraints.max_per_category,
        constraints.min_margin,
        constraints.require_inventory,
        constraints.min_predicted_score,
        constraints.min_expected_revenue,
    )
    selected = []
    selected_categories: dict[int, int] = {}
    remaining = eligible.copy()
    while len(selected) < constraints.shelf_size and not remaining.empty:
        scored = remaining.copy()
        scored["decision_value"] = scored.apply(lambda row: _score_row(row, weights, selected_categories), axis=1)
        scored = scored.sort_values("decision_value", ascending=False)
        chosen = None
        for _, row in scored.iterrows():
            category = int(row["categoryid"])
            if selected_categories.get(category, 0) < constraints.max_per_category:
                chosen = row
                break
        if chosen is None:
            break
        selected.append(chosen)
        category = int(chosen["categoryid"])
        selected_categories[category] = selected_categories.get(category, 0) + 1
        remaining = remaining[remaining["itemid"].ne(chosen["itemid"])]
    output = annotate_threshold_fallbacks(
        pd.DataFrame(selected),
        constraints.min_predicted_score,
        constraints.min_expected_revenue,
        bool(eligibility_diagnostics["thresholds_relaxed"]),
    )
    diagnostics = constraint_summary(
        output,
        constraints.shelf_size,
        constraints.max_per_category,
        constraints.min_margin,
        constraints.min_predicted_score,
        constraints.min_expected_revenue,
        enforce_thresholds=not bool(eligibility_diagnostics["thresholds_relaxed"]),
    )
    diagnostics.update(eligibility_diagnostics)
    diagnostics["objective_value"] = float(output["decision_value"].sum()) if "decision_value" in output else 0.0
    diagnostics["optimizer"] = "greedy"
    return output, diagnostics
