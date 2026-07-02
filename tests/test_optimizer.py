import pandas as pd

from src.config import BusinessConstraints, OptimizerWeights
from src.optimization.greedy_optimizer import greedy_optimize


def _candidates():
    return pd.DataFrame(
        {
            "itemid": [1, 2, 3, 4, 5],
            "categoryid": [1, 1, 1, 2, 3],
            "expected_revenue": [20, 19, 18, 15, 14],
            "expected_margin": [8, 9, 7, 6, 5],
            "margin": [8, 9, 7, 6, 5],
            "novelty": [1, 1, 1, 1, 1],
            "repetition_proxy": [0.1, 0.2, 0.3, 0.1, 0.1],
            "inventory_status": ["available"] * 5,
            "predicted_score": [0.9, 0.8, 0.7, 0.6, 0.5],
        }
    )


def test_greedy_respects_category_and_k_constraints():
    selected, diagnostics = greedy_optimize(
        _candidates(),
        OptimizerWeights(),
        BusinessConstraints(shelf_size=3, max_per_category=1, min_margin=0, require_inventory=True),
    )
    assert len(selected) == 3
    assert selected["categoryid"].value_counts().max() == 1
    assert diagnostics["constraints_satisfied"]


def test_greedy_filters_margin_and_inventory():
    frame = _candidates()
    frame.loc[0, "inventory_status"] = "unavailable"
    selected, _ = greedy_optimize(
        frame,
        OptimizerWeights(),
        BusinessConstraints(shelf_size=4, max_per_category=2, min_margin=6, require_inventory=True),
    )
    assert 1 not in selected["itemid"].tolist()
    assert selected["margin"].ge(6).all()


def test_greedy_avoids_low_score_when_feasible_alternatives_exist():
    frame = _candidates()
    frame.loc[0, "predicted_score"] = 0.01
    frame.loc[0, "expected_revenue"] = 50
    selected, diagnostics = greedy_optimize(
        frame,
        OptimizerWeights(),
        BusinessConstraints(
            shelf_size=3,
            max_per_category=2,
            min_margin=0,
            require_inventory=True,
            min_predicted_score=0.05,
            min_expected_revenue=1.0,
        ),
    )
    assert 1 not in selected["itemid"].tolist()
    assert not diagnostics["thresholds_relaxed"]
    assert selected["predicted_score"].ge(0.05).all()


def test_greedy_relaxes_score_threshold_when_shelf_is_infeasible():
    frame = _candidates().head(3).copy()
    frame["expected_revenue"] = frame["expected_revenue"].astype(float)
    frame["categoryid"] = [1, 2, 3]
    frame["predicted_score"] = 0.01
    frame["expected_revenue"] = 0.5
    selected, diagnostics = greedy_optimize(
        frame,
        OptimizerWeights(),
        BusinessConstraints(
            shelf_size=3,
            max_per_category=1,
            min_margin=0,
            require_inventory=True,
            min_predicted_score=0.05,
            min_expected_revenue=1.0,
        ),
    )
    assert diagnostics["thresholds_relaxed"]
    assert len(selected) == 3
    assert selected["is_threshold_fallback"].any()


def test_greedy_returns_smaller_shelf_instead_of_low_score_fillers():
    frame = _candidates().head(3).copy()
    frame["expected_revenue"] = frame["expected_revenue"].astype(float)
    frame["categoryid"] = [1, 2, 3]
    frame.loc[0, "predicted_score"] = 0.01
    frame.loc[0, "expected_revenue"] = 0.5
    selected, diagnostics = greedy_optimize(
        frame,
        OptimizerWeights(),
        BusinessConstraints(
            shelf_size=3,
            max_per_category=1,
            min_margin=0,
            require_inventory=True,
            min_predicted_score=0.05,
            min_expected_revenue=1.0,
        ),
    )
    assert not diagnostics["thresholds_relaxed"]
    assert len(selected) == 2
    assert not selected["is_threshold_fallback"].any()
