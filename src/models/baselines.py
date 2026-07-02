from __future__ import annotations

import pandas as pd


def popularity_baseline(events: pd.DataFrame, catalog: pd.DataFrame, k: int) -> pd.DataFrame:
    popularity = events.groupby("itemid").size().reset_index(name="popularity")
    frame = catalog.merge(popularity, on="itemid", how="left").fillna({"popularity": 0})
    frame["predicted_score"] = frame["popularity"] / max(frame["popularity"].max(), 1)
    frame["expected_revenue"] = frame["predicted_score"] * frame["price"]
    frame["expected_margin"] = frame["predicted_score"] * frame["margin"]
    return frame.sort_values("popularity", ascending=False).head(k)


def model_top_k(scored_candidates: pd.DataFrame, k: int, min_margin: float = 0) -> pd.DataFrame:
    return scored_candidates[scored_candidates["margin"].ge(min_margin)].head(k).copy()

