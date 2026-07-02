import pandas as pd

from src.config import OptimizerWeights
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


def test_ranking_metrics():
    recs = [1, 2, 3, 4]
    relevant = {2, 4, 9}
    assert precision_at_k(recs, relevant, 3) == 1 / 3
    assert recall_at_k(recs, relevant, 4) == 2 / 3
    assert 0 < ndcg_at_k(recs, relevant, 4) <= 1


def test_business_metrics():
    frame = pd.DataFrame(
        {
            "itemid": [1, 2, 3],
            "categoryid": [10, 10, 11],
            "expected_revenue": [10.0, 20.0, 5.0],
            "expected_margin": [4.0, 8.0, 2.0],
            "repetition_proxy": [0.2, 0.4, 0.1],
        }
    )
    assert expected_revenue_at_k(frame, 2) == 30.0
    assert expected_margin_at_k(frame, 2) == 12.0
    assert category_diversity_at_k(frame, 3) == 2 / 3
    assert repetitiveness_score(frame, 3) > 0
    assert coverage([[1, 2], [2, 3]], 6) == 0.5
    assert business_objective_value(frame, 3, OptimizerWeights()) > 0
