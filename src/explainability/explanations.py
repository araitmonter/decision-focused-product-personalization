from __future__ import annotations

import pandas as pd


def _money(value: float) -> str:
    return f"${value:,.0f}" if abs(value) >= 100 else f"${value:,.2f}"


def explain_recommendation(
    row: pd.Series,
    revenue_reference: float,
    margin_reference: float,
    repetition_reference: float,
    category_counts: dict[int, int],
) -> str:
    """Explain selection using the same signals the optimizer sees."""
    if row.get("is_threshold_fallback", False):
        return (
            "fallback selection: strict score and revenue thresholds left no eligible shelf; inventory is available"
        )

    reasons = []
    expected_revenue = float(row.get("expected_revenue", 0))
    expected_margin = float(row.get("expected_margin", 0))
    repetition_proxy = float(row.get("repetition_proxy", 0))
    category = int(row.get("categoryid", -1))
    category_count = category_counts.get(category, 0)

    if expected_revenue >= revenue_reference and expected_revenue > 0:
        reasons.append(f"expected revenue {_money(expected_revenue)}")
    if expected_margin >= margin_reference and expected_margin > 0:
        reasons.append(f"expected margin {_money(expected_margin)}")
    if row.get("item_category_match", 0) > 0:
        reasons.append(f"category {category} matches customer affinity")
    elif float(row.get("category_affinity", 0)) > 0:
        reasons.append(f"customer has prior interest in category {category}")
    if repetition_proxy <= repetition_reference:
        reasons.append(f"low repetition signal {repetition_proxy:.2f}")
    if category_count == 1:
        reasons.append(f"adds category {category} diversity")
    if row.get("inventory_status", "available") == "available":
        reasons.append("inventory available")

    if not reasons:
        reasons.append(f"selected for constrained shelf fit in category {category}")
    return "; ".join(reasons[:3])


def add_explanations(recommendations: pd.DataFrame) -> pd.DataFrame:
    frame = recommendations.copy()
    if frame.empty:
        frame["explanation"] = []
        return frame
    revenue_reference = float(frame["expected_revenue"].median()) if "expected_revenue" in frame else 0.0
    margin_reference = float(frame["expected_margin"].median()) if "expected_margin" in frame else 0.0
    repetition_reference = float(frame["repetition_proxy"].median()) if "repetition_proxy" in frame else 0.35
    category_counts = frame["categoryid"].value_counts().astype(int).to_dict()
    frame["explanation"] = frame.apply(
        lambda row: explain_recommendation(
            row,
            revenue_reference,
            margin_reference,
            repetition_reference,
            category_counts,
        ),
        axis=1,
    )
    return frame
