from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.feature_engineering import FEATURE_COLUMNS, build_candidate_features


def score_candidates(model, visitorid: int, events: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    candidates = build_candidate_features(visitorid, events, catalog)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(candidates[FEATURE_COLUMNS])[:, 1]
    else:
        raw = model.predict(candidates[FEATURE_COLUMNS])
        scores = np.asarray(raw, dtype=float)
    candidates["predicted_score"] = np.clip(scores, 0, 1)
    candidates["expected_revenue"] = candidates["predicted_score"] * candidates["price"]
    candidates["expected_margin"] = candidates["predicted_score"] * candidates["margin"]
    candidates["novelty"] = 1 - candidates["has_seen_item"].clip(0, 1)
    max_affinity = max(float(candidates["category_affinity"].max()), 1.0)
    candidates["repetition_proxy"] = (
        0.65 * candidates["recency_affinity"] + 0.35 * (candidates["category_affinity"] / max_affinity)
    ).fillna(0)
    return candidates.sort_values("predicted_score", ascending=False)
