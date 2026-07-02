from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.paths import SAMPLE_DIR, ensure_project_dirs


PRODUCT_NAMES = [
    "Essential Tech Accessory",
    "Minimal Home Device",
    "Travel Utility Item",
    "Everyday Performance Product",
    "Compact Lifestyle Tool",
    "Precision Workspace Item",
]


def generate_sample_data(
    n_users: int = 80,
    n_items: int = 140,
    n_events: int = 2500,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Create deterministic e-commerce data with Retailrocket-like columns."""
    rng = np.random.default_rng(seed)
    categories = np.arange(1, 13)
    item_ids = np.arange(10000, 10000 + n_items)
    visitor_ids = np.arange(1000, 1000 + n_users)
    item_category = rng.choice(categories, size=n_items)

    category_tree = pd.DataFrame(
        {
            "categoryid": categories,
            "parentid": [np.nan if c <= 4 else int((c - 1) // 3) for c in categories],
        }
    )

    base_time = pd.Timestamp("2024-01-01")
    user_pref = {u: rng.choice(categories, size=3, replace=False) for u in visitor_ids}
    rows = []
    for idx in range(n_events):
        user = int(rng.choice(visitor_ids))
        if rng.random() < 0.72:
            preferred = user_pref[user]
            eligible = item_ids[np.isin(item_category, preferred)]
            item = int(rng.choice(eligible))
        else:
            item = int(rng.choice(item_ids))
        event = rng.choice(["view", "addtocart", "transaction"], p=[0.78, 0.16, 0.06])
        rows.append(
            {
                "timestamp": int((base_time + pd.Timedelta(minutes=idx * 17)).timestamp() * 1000),
                "visitorid": user,
                "event": event,
                "itemid": item,
                "transactionid": idx if event == "transaction" else np.nan,
            }
        )
    events = pd.DataFrame(rows)

    prices = rng.uniform(12, 240, size=n_items).round(2)
    margins = (prices * rng.uniform(0.18, 0.58, size=n_items)).round(2)
    inventory = rng.choice(["available", "unavailable"], size=n_items, p=[0.9, 0.1])
    names = [f"{PRODUCT_NAMES[i % len(PRODUCT_NAMES)]} {i + 1}" for i in range(n_items)]

    properties = pd.DataFrame(
        {
            "timestamp": int(base_time.timestamp() * 1000),
            "itemid": item_ids,
            "property": "categoryid",
            "value": item_category.astype(str),
        }
    )
    business_properties = pd.DataFrame(
        {
            "itemid": item_ids,
            "categoryid": item_category,
            "price": prices,
            "margin": margins,
            "inventory_status": inventory,
            "product_name": names,
        }
    )
    return {
        "events": events,
        "item_properties": properties,
        "category_tree": category_tree,
        "business_properties": business_properties,
    }


def write_sample_data(output_dir: Path = SAMPLE_DIR) -> None:
    ensure_project_dirs()
    output_dir.mkdir(parents=True, exist_ok=True)
    data = generate_sample_data()
    data["events"].to_csv(output_dir / "events.csv", index=False)
    half = len(data["item_properties"]) // 2
    data["item_properties"].iloc[:half].to_csv(output_dir / "item_properties_part1.csv", index=False)
    data["item_properties"].iloc[half:].to_csv(output_dir / "item_properties_part2.csv", index=False)
    data["category_tree"].to_csv(output_dir / "category_tree.csv", index=False)
    data["business_properties"].to_csv(output_dir / "business_properties.csv", index=False)


if __name__ == "__main__":
    write_sample_data()
    print(f"Sample data written to {SAMPLE_DIR}")

