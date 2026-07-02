from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.config import BusinessConstraints, DEFAULT_CONSTRAINTS, DEFAULT_WEIGHTS, OptimizerWeights
from src.evaluation.metrics import (
    business_objective_value,
    category_diversity_at_k,
    coverage,
    expected_margin_at_k,
    expected_revenue_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    repetitiveness_score,
)
from src.models.baselines import model_top_k, popularity_baseline
from src.models.scoring import score_candidates
from src.models.train_model import train_model
from src.optimization.constraints import constraint_summary
from src.optimization.assortment_optimizer import optimize_assortment
from src.utils.paths import PROJECT_ROOT


DEFAULT_RESULTS_PATH = PROJECT_ROOT / "reports" / "results_summary.csv"


def _relevant_items(events: pd.DataFrame, visitorid: int) -> set[int]:
    user_events = events[events["visitorid"].eq(visitorid)]
    strong = user_events[user_events["event"].isin(["addtocart", "transaction"])]
    return set(strong["itemid"].astype(int))


def _row_for_strategy(
    visitorid: int,
    strategy: str,
    recommendations: pd.DataFrame,
    relevant: set[int],
    k: int,
    weights: OptimizerWeights,
    diagnostics: dict[str, object],
) -> dict[str, float | int | str]:
    ids = recommendations["itemid"].astype(int).tolist()
    return {
        "visitorid": int(visitorid),
        "strategy": strategy,
        "precision_at_k": precision_at_k(ids, relevant, k),
        "recall_at_k": recall_at_k(ids, relevant, k),
        "ndcg_at_k": ndcg_at_k(ids, relevant, k),
        "expected_revenue_at_k": expected_revenue_at_k(recommendations, k),
        "expected_margin_at_k": expected_margin_at_k(recommendations, k),
        "category_diversity_at_k": category_diversity_at_k(recommendations, k),
        "repetitiveness_score": repetitiveness_score(recommendations, k),
        "business_objective_value": business_objective_value(recommendations, k, weights),
        "optimizer": str(diagnostics.get("optimizer", "none")),
        "constraints_satisfied": bool(diagnostics.get("constraints_satisfied", False)),
        "selected_count": int(diagnostics.get("selected_count", len(recommendations.head(k)))),
        "max_category_count": int(diagnostics.get("max_category_count", 0)),
        "optimizer_objective_value": float(diagnostics.get("objective_value", 0.0)),
        "recommended_items": ids[:k],
    }


def _baseline_diagnostics(recommendations: pd.DataFrame, constraints: BusinessConstraints) -> dict[str, object]:
    diagnostics = constraint_summary(
        recommendations.head(constraints.shelf_size),
        constraints.shelf_size,
        constraints.max_per_category,
        constraints.min_margin,
    )
    diagnostics["optimizer"] = "none"
    diagnostics["objective_value"] = 0.0
    return diagnostics


def build_strategy_recommendations(
    visitorid: int,
    model,
    history_events: pd.DataFrame,
    catalog: pd.DataFrame,
    k: int,
    constraints: BusinessConstraints,
) -> dict[str, tuple[pd.DataFrame, dict[str, object]]]:
    scored = score_candidates(model, int(visitorid), history_events, catalog)
    no_margin_weights = replace(DEFAULT_WEIGHTS, margin=0.0)
    no_repetition_weights = replace(DEFAULT_WEIGHTS, repetition=0.0)
    popularity = popularity_baseline(history_events, catalog, k)
    top_k = model_top_k(scored, k, constraints.min_margin)
    optimized, optimized_diagnostics = optimize_assortment(scored, DEFAULT_WEIGHTS, constraints)
    no_margin, no_margin_diagnostics = optimize_assortment(scored, no_margin_weights, constraints)
    no_repetition, no_repetition_diagnostics = optimize_assortment(scored, no_repetition_weights, constraints)
    return {
        "popularity": (popularity, _baseline_diagnostics(popularity, constraints)),
        "model_top_k": (top_k, _baseline_diagnostics(top_k, constraints)),
        "optimized": (optimized, optimized_diagnostics),
        "ablation_no_margin": (no_margin, no_margin_diagnostics),
        "ablation_no_repetition": (no_repetition, no_repetition_diagnostics),
    }


def evaluate_strategies(
    k: int = 6,
    max_users: int = 20,
    seed: int = 42,
    constraints: BusinessConstraints = DEFAULT_CONSTRAINTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate baselines, optimizer, and ablations on the temporal test window."""
    artifacts = train_model(save=False, seed=seed)
    model = artifacts["model"]
    catalog = artifacts["catalog"]
    train_events = artifacts["train_events"]
    validation_events = artifacts["validation_events"]
    test_events = artifacts["test_events"]
    history_events = pd.concat([train_events, validation_events], ignore_index=True)

    rows = []
    recommendations_by_strategy: dict[str, list[list[int]]] = {}
    users = test_events["visitorid"].drop_duplicates().head(max_users)
    for visitorid in users:
        relevant = _relevant_items(test_events, int(visitorid))
        strategies = build_strategy_recommendations(int(visitorid), model, history_events, catalog, k, constraints)
        user_rows = []
        for name, (recs, diagnostics) in strategies.items():
            row = _row_for_strategy(int(visitorid), name, recs, relevant, k, DEFAULT_WEIGHTS, diagnostics)
            user_rows.append(row)
            rows.append(row)
            recommendations_by_strategy.setdefault(name, []).append(row["recommended_items"])
        feasible_rows = [row for row in user_rows if row["constraints_satisfied"]]
        reference_rows = feasible_rows or user_rows
        best_objective = max(float(row["business_objective_value"]) for row in reference_rows) if reference_rows else 0.0
        for row in user_rows:
            row["decision_regret_proxy"] = max(0.0, best_objective - float(row["business_objective_value"]))

    detail = pd.DataFrame(rows)
    summary = detail.groupby("strategy").mean(numeric_only=True).reset_index()
    summary["catalog_coverage"] = summary["strategy"].map(
        lambda strategy: coverage(recommendations_by_strategy.get(strategy, []), catalog["itemid"].nunique())
    )
    summary["k"] = k
    summary["evaluated_users"] = int(len(users))
    summary["validation_auc"] = artifacts["validation_auc"]
    summary["test_auc"] = artifacts["test_auc"]
    ordered_cols = [
        "strategy",
        "k",
        "evaluated_users",
        "precision_at_k",
        "recall_at_k",
        "ndcg_at_k",
        "expected_revenue_at_k",
        "expected_margin_at_k",
        "category_diversity_at_k",
        "repetitiveness_score",
        "business_objective_value",
        "decision_regret_proxy",
        "catalog_coverage",
        "constraints_satisfied",
        "selected_count",
        "max_category_count",
        "optimizer_objective_value",
        "validation_auc",
        "test_auc",
    ]
    return detail, summary[ordered_cols].sort_values("strategy").reset_index(drop=True)


def run_evaluation(
    output_path: Path = DEFAULT_RESULTS_PATH,
    k: int = 6,
    max_users: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    _, summary = evaluate_strategies(k=k, max_users=max_users, seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reproducible personalization strategy evaluation.")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH, help="CSV path for summary results.")
    parser.add_argument("--k", type=int, default=6, help="Recommendation shelf size.")
    parser.add_argument("--max-users", type=int, default=20, help="Maximum test users to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for model training samples.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = run_evaluation(output_path=args.output, k=args.k, max_users=args.max_users, seed=args.seed)
    print(results.round(3).to_string(index=False))
    print(f"\nSaved results to {args.output}")
