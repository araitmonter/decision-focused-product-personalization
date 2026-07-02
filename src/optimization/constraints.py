from __future__ import annotations

import pandas as pd


def apply_hard_constraints(
    candidates: pd.DataFrame,
    min_margin: float,
    require_inventory: bool = True,
    min_predicted_score: float = 0.0,
    min_expected_revenue: float = 0.0,
) -> pd.DataFrame:
    frame = candidates[candidates["margin"].ge(min_margin)].copy()
    if require_inventory and "inventory_status" in frame:
        frame = frame[frame["inventory_status"].eq("available")]
    if "predicted_score" in frame:
        frame = frame[frame["predicted_score"].ge(min_predicted_score)]
    if "expected_revenue" in frame:
        frame = frame[frame["expected_revenue"].ge(min_expected_revenue)]
    return frame


def category_capacity(candidates: pd.DataFrame, max_per_category: int) -> int:
    if candidates.empty:
        return 0
    return int(candidates["categoryid"].value_counts().clip(upper=max_per_category).sum())


def build_eligible_candidates(
    candidates: pd.DataFrame,
    shelf_size: int,
    max_per_category: int,
    min_margin: float,
    require_inventory: bool,
    min_predicted_score: float,
    min_expected_revenue: float,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply thresholds, relaxing score/revenue floors only when needed."""
    base = apply_hard_constraints(candidates, min_margin, require_inventory)
    strict = apply_hard_constraints(
        candidates,
        min_margin,
        require_inventory,
        min_predicted_score,
        min_expected_revenue,
    )
    strict_capacity = category_capacity(strict, max_per_category)
    base_capacity = category_capacity(base, max_per_category)
    relaxed = strict_capacity == 0 and base_capacity > 0
    eligible = base if relaxed else strict
    diagnostics = {
        "min_predicted_score": float(min_predicted_score),
        "min_expected_revenue": float(min_expected_revenue),
        "strict_eligible_count": int(len(strict)),
        "relaxed_eligible_count": int(len(base)),
        "strict_category_capacity": int(strict_capacity),
        "relaxed_category_capacity": int(base_capacity),
        "thresholds_relaxed": bool(relaxed),
        "fallback_reason": (
            "Score and expected revenue thresholds were relaxed because no products passed the strict thresholds."
            if relaxed
            else ""
        ),
    }
    return eligible, diagnostics


def annotate_threshold_fallbacks(
    selected: pd.DataFrame,
    min_predicted_score: float,
    min_expected_revenue: float,
    thresholds_relaxed: bool,
) -> pd.DataFrame:
    output = selected.copy()
    if output.empty:
        output["is_threshold_fallback"] = []
        return output
    output["is_threshold_fallback"] = (
        thresholds_relaxed
        & (
            output.get("predicted_score", pd.Series(1, index=output.index)).lt(min_predicted_score)
            | output.get("expected_revenue", pd.Series(float("inf"), index=output.index)).lt(min_expected_revenue)
        )
    )
    return output


def constraint_summary(
    selected: pd.DataFrame,
    shelf_size: int,
    max_per_category: int,
    min_margin: float,
    min_predicted_score: float = 0.0,
    min_expected_revenue: float = 0.0,
    enforce_thresholds: bool = False,
) -> dict[str, object]:
    counts = selected["categoryid"].value_counts().to_dict() if not selected.empty else {}
    margin_satisfied = bool(selected.empty or selected["margin"].ge(min_margin).all())
    score_satisfied = bool(
        selected.empty
        or not enforce_thresholds
        or selected.get("predicted_score", pd.Series(1, index=selected.index)).ge(min_predicted_score).all()
    )
    revenue_satisfied = bool(
        selected.empty
        or not enforce_thresholds
        or selected.get("expected_revenue", pd.Series(float("inf"), index=selected.index)).ge(min_expected_revenue).all()
    )
    return {
        "selected_count": int(len(selected)),
        "shelf_size": int(shelf_size),
        "max_category_count": int(max(counts.values()) if counts else 0),
        "max_per_category": int(max_per_category),
        "min_margin": float(min_margin),
        "min_predicted_score": float(min_predicted_score),
        "min_expected_revenue": float(min_expected_revenue),
        "margin_satisfied": margin_satisfied,
        "score_threshold_satisfied": score_satisfied,
        "expected_revenue_threshold_satisfied": revenue_satisfied,
        "category_counts": counts,
        "constraints_satisfied": bool(
            len(selected) <= shelf_size
            and all(v <= max_per_category for v in counts.values())
            and margin_satisfied
            and score_satisfied
            and revenue_satisfied
        ),
    }
