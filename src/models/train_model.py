from __future__ import annotations

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from src.data.feature_engineering import FEATURE_COLUMNS, add_pair_features, build_training_pairs
from src.data.load_data import load_retailrocket
from src.data.preprocess import extract_item_catalog, preprocess_events, temporal_train_validation_test_split
from src.utils.paths import MODEL_DIR, PROCESSED_DIR, ensure_project_dirs


def _make_model():
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=120,
            learning_rate=0.06,
            max_depth=-1,
            random_state=42,
            verbosity=-1,
        )
    except Exception:
        return GradientBoostingClassifier(random_state=42)


def _score_auc(model, frame: pd.DataFrame) -> float:
    if frame["label"].nunique() > 1 and hasattr(model, "predict_proba"):
        return float(roc_auc_score(frame["label"], model.predict_proba(frame[FEATURE_COLUMNS])[:, 1]))
    return float("nan")


def train_model(save: bool = True, seed: int = 42):
    ensure_project_dirs()
    data = load_retailrocket()
    events = preprocess_events(data["events"], sample_rows=80000)
    catalog = extract_item_catalog(data["item_properties"], events, data.get("business_properties"))
    train_events, validation_events, test_events = temporal_train_validation_test_split(events)
    train_pairs = build_training_pairs(train_events, catalog, seed=seed)
    train_frame = add_pair_features(train_pairs, train_events, catalog)

    model = _make_model()
    model.fit(train_frame[FEATURE_COLUMNS], train_frame["label"])

    validation_pairs = build_training_pairs(validation_events, catalog, negatives_per_user=2, seed=seed + 1)
    validation_frame = add_pair_features(validation_pairs, train_events, catalog)
    test_pairs = build_training_pairs(test_events, catalog, negatives_per_user=2, seed=seed + 2)
    test_frame = add_pair_features(test_pairs, pd.concat([train_events, validation_events]), catalog)
    validation_auc = _score_auc(model, validation_frame)
    test_auc = _score_auc(model, test_frame)

    artifacts = {
        "model": model,
        "features": FEATURE_COLUMNS,
        "auc": validation_auc,
        "validation_auc": validation_auc,
        "test_auc": test_auc,
        "catalog": catalog,
        "train_events": train_events,
        "validation_events": validation_events,
        "test_events": test_events,
    }
    if save:
        joblib.dump(artifacts, MODEL_DIR / "personalization_model.joblib")
        catalog.to_csv(PROCESSED_DIR / "catalog.csv", index=False)
        train_events.to_csv(PROCESSED_DIR / "train_events.csv", index=False)
        validation_events.to_csv(PROCESSED_DIR / "validation_events.csv", index=False)
        test_events.to_csv(PROCESSED_DIR / "test_events.csv", index=False)
    return artifacts


if __name__ == "__main__":
    result = train_model()
    print(f"Model trained. Validation AUC: {result['validation_auc']:.3f} | Test AUC: {result['test_auc']:.3f}")
