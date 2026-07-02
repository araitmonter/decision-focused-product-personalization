from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.sample_data import generate_sample_data
from src.utils.paths import RAW_DIR


REQUIRED_RAW_FILES = {
    "events": "events.csv",
    "item_properties_part1": "item_properties_part1.csv",
    "item_properties_part2": "item_properties_part2.csv",
    "category_tree": "category_tree.csv",
}


def raw_data_available(raw_dir: Path = RAW_DIR) -> bool:
    return all((raw_dir / filename).exists() for filename in REQUIRED_RAW_FILES.values())


def load_retailrocket(raw_dir: Path = RAW_DIR, sample_fallback: bool = True) -> dict[str, pd.DataFrame]:
    """Load Retailrocket data, or deterministic sample data when raw files are absent."""
    if raw_data_available(raw_dir):
        events = pd.read_csv(raw_dir / "events.csv")
        props = pd.concat(
            [
                pd.read_csv(raw_dir / "item_properties_part1.csv"),
                pd.read_csv(raw_dir / "item_properties_part2.csv"),
            ],
            ignore_index=True,
        )
        category_tree = pd.read_csv(raw_dir / "category_tree.csv")
        return {"events": events, "item_properties": props, "category_tree": category_tree}
    if sample_fallback:
        return generate_sample_data()
    missing = ", ".join(str(raw_dir / f) for f in REQUIRED_RAW_FILES.values())
    raise FileNotFoundError(f"Retailrocket files were not found. Place files at: {missing}")

