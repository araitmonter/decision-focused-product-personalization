from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "user_views",
    "user_carts",
    "user_transactions",
    "user_recency_days",
    "user_interaction_diversity",
    "item_popularity",
    "item_conversion_proxy",
    "item_cart_proxy",
    "category_affinity",
    "item_category_match",
    "recency_affinity",
    "historical_strength",
    "has_seen_item",
    "price",
    "margin",
]


def build_user_features(events: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    merged = events.merge(catalog[["itemid", "categoryid"]], on="itemid", how="left")
    max_time = merged["timestamp"].max()
    pivot = (
        merged.pivot_table(index="visitorid", columns="event", values="itemid", aggfunc="count", fill_value=0)
        .rename(columns={"view": "user_views", "addtocart": "user_carts", "transaction": "user_transactions"})
        .reset_index()
    )
    for col in ["user_views", "user_carts", "user_transactions"]:
        if col not in pivot:
            pivot[col] = 0
    recency = merged.groupby("visitorid")["timestamp"].max().reset_index()
    recency["user_recency_days"] = (max_time - recency["timestamp"]).dt.total_seconds() / 86400
    diversity = merged.groupby("visitorid")["categoryid"].nunique().reset_index(name="user_interaction_diversity")
    favorite = (
        merged.groupby(["visitorid", "categoryid"])["event_strength"]
        .sum()
        .reset_index()
        .sort_values(["visitorid", "event_strength"], ascending=[True, False])
        .drop_duplicates("visitorid")
        .rename(columns={"categoryid": "favorite_category"})
    )
    return (
        pivot.merge(recency[["visitorid", "user_recency_days"]], on="visitorid", how="left")
        .merge(diversity, on="visitorid", how="left")
        .merge(favorite[["visitorid", "favorite_category"]], on="visitorid", how="left")
        .fillna(0)
    )


def build_item_features(events: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    counts = events.pivot_table(index="itemid", columns="event", values="visitorid", aggfunc="count", fill_value=0)
    for col in ["view", "addtocart", "transaction"]:
        if col not in counts:
            counts[col] = 0
    counts = counts.reset_index()
    counts["item_popularity"] = counts[["view", "addtocart", "transaction"]].sum(axis=1)
    counts["item_conversion_proxy"] = counts["transaction"] / counts["view"].clip(lower=1)
    counts["item_cart_proxy"] = counts["addtocart"] / counts["view"].clip(lower=1)
    return catalog.merge(
        counts[["itemid", "item_popularity", "item_conversion_proxy", "item_cart_proxy"]],
        on="itemid",
        how="left",
    ).fillna({"item_popularity": 0, "item_conversion_proxy": 0, "item_cart_proxy": 0})


def build_training_pairs(
    events: pd.DataFrame,
    catalog: pd.DataFrame,
    negatives_per_user: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Create labeled pairs with per-user negative sampling.

    Positive candidates are observed user-item pairs. The binary label is 1 for
    add-to-cart or transaction strength, and 0 for views or sampled unobserved
    products. Negatives are sampled only from products absent from that user's
    history in the supplied time window, which avoids training on known positives
    as negatives.
    """
    rng = np.random.default_rng(seed)
    positives = (
        events.groupby(["visitorid", "itemid"])["event_strength"]
        .max()
        .reset_index()
        .assign(label=lambda x: (x["event_strength"] >= 3).astype(int))
    )
    all_items = catalog["itemid"].unique()
    negative_rows = []
    for user, seen in events.groupby("visitorid")["itemid"]:
        unseen = np.setdiff1d(all_items, seen.unique(), assume_unique=False)
        if len(unseen) == 0:
            continue
        sample_size = min(len(unseen), negatives_per_user * max(1, len(seen.unique())))
        for item in rng.choice(unseen, size=sample_size, replace=False):
            negative_rows.append({"visitorid": int(user), "itemid": int(item), "event_strength": 0, "label": 0})
    pairs = pd.concat([positives, pd.DataFrame(negative_rows)], ignore_index=True)
    return pairs.drop_duplicates(["visitorid", "itemid"], keep="first")


def add_pair_features(pairs: pd.DataFrame, events: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    user_features = build_user_features(events, catalog)
    item_features = build_item_features(events, catalog)
    merged_events = events.merge(catalog[["itemid", "categoryid"]], on="itemid", how="left")
    user_cat_strength = (
        merged_events.groupby(["visitorid", "categoryid"])["event_strength"].sum().reset_index(name="category_affinity")
    )
    user_item_strength = (
        events.groupby(["visitorid", "itemid"])["event_strength"].sum().reset_index(name="historical_strength")
    )
    last_seen = events.groupby(["visitorid", "itemid"])["timestamp"].max().reset_index(name="last_item_seen")
    max_time = events["timestamp"].max()

    frame = pairs.merge(user_features, on="visitorid", how="left").merge(item_features, on="itemid", how="left")
    frame = frame.merge(user_cat_strength, on=["visitorid", "categoryid"], how="left")
    frame = frame.merge(user_item_strength, on=["visitorid", "itemid"], how="left")
    frame = frame.merge(last_seen, on=["visitorid", "itemid"], how="left")
    frame["has_seen_item"] = frame["historical_strength"].fillna(0).gt(0).astype(int)
    frame["item_category_match"] = (frame["favorite_category"].astype(int) == frame["categoryid"].astype(int)).astype(int)
    days = (max_time - frame["last_item_seen"]).dt.total_seconds() / 86400
    frame["recency_affinity"] = np.exp(-days.fillna(90) / 30)
    frame["category_affinity"] = frame["category_affinity"].fillna(0)
    frame["historical_strength"] = frame["historical_strength"].fillna(0)
    for col in FEATURE_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0)
    return frame


def build_candidate_features(visitorid: int, events: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    pairs = pd.DataFrame({"visitorid": visitorid, "itemid": catalog["itemid"].unique()})
    return add_pair_features(pairs, events, catalog)
