import pandas as pd

from src.explainability.explanations import add_explanations


def test_explanations_use_optimizer_driver_signals():
    recommendations = pd.DataFrame(
        {
            "itemid": [1, 2],
            "categoryid": [10, 11],
            "expected_revenue": [120.0, 40.0],
            "expected_margin": [35.0, 8.0],
            "repetition_proxy": [0.1, 0.5],
            "item_category_match": [1, 0],
            "category_affinity": [5.0, 0.0],
            "inventory_status": ["available", "available"],
            "is_threshold_fallback": [False, False],
        }
    )
    explained = add_explanations(recommendations)
    first = explained.loc[0, "explanation"]
    assert "$120" in first
    assert "$35" in first
    assert "category 10" in first
    assert "balances predicted intent" not in first


def test_fallback_explanation_is_explicit():
    recommendations = pd.DataFrame(
        {
            "itemid": [1],
            "categoryid": [10],
            "expected_revenue": [0.01],
            "expected_margin": [0.0],
            "repetition_proxy": [0.2],
            "item_category_match": [0],
            "category_affinity": [0.0],
            "inventory_status": ["available"],
            "is_threshold_fallback": [True],
        }
    )
    explained = add_explanations(recommendations)
    assert "fallback selection" in explained.loc[0, "explanation"]
    assert "inventory is available" in explained.loc[0, "explanation"]
