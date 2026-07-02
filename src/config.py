from dataclasses import dataclass


EVENT_STRENGTH = {"view": 1, "addtocart": 3, "transaction": 5}


@dataclass(frozen=True)
class OptimizerWeights:
    revenue: float = 1.0
    margin: float = 0.75
    novelty: float = 0.45
    diversity: float = 0.5
    repetition: float = 0.95


@dataclass(frozen=True)
class BusinessConstraints:
    shelf_size: int = 6
    max_per_category: int = 2
    min_margin: float = 4.0
    require_inventory: bool = True
    min_predicted_score: float = 0.05
    min_expected_revenue: float = 1.0


DEFAULT_WEIGHTS = OptimizerWeights()
DEFAULT_CONSTRAINTS = BusinessConstraints()
