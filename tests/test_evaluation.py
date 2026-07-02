from src.evaluation.evaluate import evaluate_strategies


def test_evaluation_includes_baselines_and_ablations():
    detail, summary = evaluate_strategies(k=4, max_users=3, seed=11)
    strategies = set(summary["strategy"])
    assert {
        "popularity",
        "model_top_k",
        "optimized",
        "ablation_no_margin",
        "ablation_no_repetition",
    } <= strategies
    assert not detail.empty
    assert summary["catalog_coverage"].between(0, 1).all()
    assert summary["evaluated_users"].eq(3).all()
    assert {"business_objective_value", "decision_regret_proxy", "constraints_satisfied"} <= set(summary.columns)
    assert summary["decision_regret_proxy"].ge(0).all()
