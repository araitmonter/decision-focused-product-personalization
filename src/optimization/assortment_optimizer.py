from __future__ import annotations

import pandas as pd

from src.config import BusinessConstraints, OptimizerWeights
from src.optimization.constraints import annotate_threshold_fallbacks, build_eligible_candidates
from src.optimization.greedy_optimizer import greedy_optimize


def optimize_assortment(
    candidates: pd.DataFrame,
    weights: OptimizerWeights,
    constraints: BusinessConstraints,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Optimize a product shelf, using OR-Tools when present and greedy fallback otherwise."""
    try:
        from ortools.linear_solver import pywraplp
    except Exception:
        return greedy_optimize(candidates, weights, constraints)

    eligible, eligibility_diagnostics = build_eligible_candidates(
        candidates,
        constraints.shelf_size,
        constraints.max_per_category,
        constraints.min_margin,
        constraints.require_inventory,
        constraints.min_predicted_score,
        constraints.min_expected_revenue,
    )
    eligible = eligible.head(250).reset_index(drop=True)
    if eligible.empty:
        return greedy_optimize(candidates, weights, constraints)

    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        return greedy_optimize(candidates, weights, constraints)

    x = [solver.BoolVar(f"x_{i}") for i in range(len(eligible))]
    solver.Add(sum(x) <= constraints.shelf_size)
    for category, idxs in eligible.groupby("categoryid").groups.items():
        solver.Add(sum(x[i] for i in idxs) <= constraints.max_per_category)

    values = []
    for _, row in eligible.iterrows():
        values.append(
            weights.revenue * row["expected_revenue"]
            + weights.margin * row["expected_margin"]
            + weights.novelty * row.get("novelty", 0)
            - weights.repetition * row.get("repetition_proxy", 0)
        )
    solver.Maximize(sum(float(values[i]) * x[i] for i in range(len(eligible))))
    status = solver.Solve()
    if status not in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
        return greedy_optimize(candidates, weights, constraints)

    selected_idx = [i for i, var in enumerate(x) if var.solution_value() > 0.5]
    selected = annotate_threshold_fallbacks(
        eligible.iloc[selected_idx].copy(),
        constraints.min_predicted_score,
        constraints.min_expected_revenue,
        bool(eligibility_diagnostics["thresholds_relaxed"]),
    )
    selected["decision_value"] = [values[i] for i in selected_idx]
    diagnostics = {
        "selected_count": int(len(selected)),
        "shelf_size": int(constraints.shelf_size),
        "max_category_count": int(selected["categoryid"].value_counts().max() if not selected.empty else 0),
        "max_per_category": int(constraints.max_per_category),
        "min_margin": float(constraints.min_margin),
        "min_predicted_score": float(constraints.min_predicted_score),
        "min_expected_revenue": float(constraints.min_expected_revenue),
        "category_counts": selected["categoryid"].value_counts().to_dict(),
        "margin_satisfied": bool(selected.empty or selected["margin"].ge(constraints.min_margin).all()),
        "score_threshold_satisfied": bool(
            selected.empty
            or eligibility_diagnostics["thresholds_relaxed"]
            or selected["predicted_score"].ge(constraints.min_predicted_score).all()
        ),
        "expected_revenue_threshold_satisfied": bool(
            selected.empty
            or eligibility_diagnostics["thresholds_relaxed"]
            or selected["expected_revenue"].ge(constraints.min_expected_revenue).all()
        ),
        "constraints_satisfied": True,
        "objective_value": float(solver.Objective().Value()),
        "optimizer": "ortools",
    }
    diagnostics.update(eligibility_diagnostics)
    diagnostics["constraints_satisfied"] = bool(
        len(selected) <= constraints.shelf_size
        and diagnostics["max_category_count"] <= constraints.max_per_category
        and diagnostics["margin_satisfied"]
        and diagnostics["score_threshold_satisfied"]
        and diagnostics["expected_revenue_threshold_satisfied"]
    )
    return selected.sort_values("decision_value", ascending=False), diagnostics
