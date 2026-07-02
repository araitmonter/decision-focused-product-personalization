from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import EVENT_STRENGTH


def preprocess_events(events: pd.DataFrame, sample_rows: int | None = None) -> pd.DataFrame:
    """Normalize event timestamps and interaction strengths."""
    frame = events.copy()
    if sample_rows and len(frame) > sample_rows:
        frame = frame.sort_values("timestamp").tail(sample_rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", errors="coerce")
    frame = frame.dropna(subset=["timestamp", "visitorid", "itemid", "event"])
    frame["visitorid"] = frame["visitorid"].astype(int)
    frame["itemid"] = frame["itemid"].astype(int)
    frame["event_strength"] = frame["event"].map(EVENT_STRENGTH).fillna(1).astype(float)
    return frame.sort_values("timestamp").reset_index(drop=True)


def extract_item_catalog(
    item_properties: pd.DataFrame,
    events: pd.DataFrame,
    business_properties: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build product catalog features from properties and simulated business fields."""
    if business_properties is not None:
        catalog = business_properties.copy()
    else:
        category_props = item_properties[item_properties["property"].eq("categoryid")].copy()
        category_props["timestamp"] = pd.to_datetime(category_props["timestamp"], unit="ms", errors="coerce")
        category_props = category_props.sort_values("timestamp").drop_duplicates("itemid", keep="last")
        catalog = category_props[["itemid", "value"]].rename(columns={"value": "categoryid"})
        catalog["categoryid"] = pd.to_numeric(catalog["categoryid"], errors="coerce").fillna(-1).astype(int)

        rng = np.random.default_rng(7)
        catalog["price"] = rng.uniform(12, 240, len(catalog)).round(2)
        catalog["margin"] = (catalog["price"] * rng.uniform(0.18, 0.58, len(catalog))).round(2)
        catalog["inventory_status"] = rng.choice(["available", "unavailable"], len(catalog), p=[0.9, 0.1])
        catalog["product_name"] = "Product " + catalog["itemid"].astype(str)

    event_items = pd.DataFrame({"itemid": events["itemid"].unique()})
    catalog = event_items.merge(catalog, on="itemid", how="left")
    catalog["categoryid"] = catalog["categoryid"].fillna(-1).astype(int)
    catalog["price"] = catalog["price"].fillna(catalog["price"].median() if catalog["price"].notna().any() else 50)
    catalog["margin"] = catalog["margin"].fillna(catalog["margin"].median() if catalog["margin"].notna().any() else 12)
    catalog["inventory_status"] = catalog["inventory_status"].fillna("available")
    catalog["product_name"] = catalog["product_name"].fillna("Product " + catalog["itemid"].astype(str))
    return catalog


def temporal_split(events: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = events.sort_values("timestamp")
    split_idx = max(1, int(len(ordered) * (1 - test_fraction)))
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def temporal_train_validation_test_split(
    events: pd.DataFrame,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split events chronologically into train, validation, and test windows."""
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("validation_fraction and test_fraction must be positive.")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction + test_fraction must be less than 1.")

    ordered = events.sort_values("timestamp").reset_index(drop=True)
    n_events = len(ordered)
    train_end = max(1, int(n_events * (1 - validation_fraction - test_fraction)))
    validation_end = max(train_end + 1, int(n_events * (1 - test_fraction)))
    validation_end = min(validation_end, n_events - 1)

    train = ordered.iloc[:train_end].copy()
    validation = ordered.iloc[train_end:validation_end].copy()
    test = ordered.iloc[validation_end:].copy()
    return train, validation, test
