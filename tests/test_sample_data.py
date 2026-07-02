from src.data.sample_data import generate_sample_data
from src.data.feature_engineering import build_training_pairs
from src.data.preprocess import extract_item_catalog, preprocess_events, temporal_train_validation_test_split


def test_sample_data_has_expected_tables_and_events():
    data = generate_sample_data(n_users=10, n_items=20, n_events=100, seed=1)
    assert {"events", "item_properties", "category_tree", "business_properties"} <= set(data)
    assert len(data["events"]) == 100
    assert {"view", "addtocart", "transaction"} & set(data["events"]["event"])
    assert data["business_properties"]["margin"].gt(0).all()


def test_temporal_three_way_split_is_ordered():
    data = generate_sample_data(n_users=10, n_items=20, n_events=120, seed=2)
    events = preprocess_events(data["events"])
    train, validation, test = temporal_train_validation_test_split(events, validation_fraction=0.2, test_fraction=0.2)
    assert len(train) + len(validation) + len(test) == len(events)
    assert train["timestamp"].max() <= validation["timestamp"].min()
    assert validation["timestamp"].max() <= test["timestamp"].min()


def test_negative_sampling_avoids_seen_user_items():
    data = generate_sample_data(n_users=8, n_items=25, n_events=100, seed=3)
    events = preprocess_events(data["events"])
    catalog = extract_item_catalog(data["item_properties"], events, data["business_properties"])
    pairs = build_training_pairs(events, catalog, negatives_per_user=2, seed=7)
    sampled_negatives = pairs[pairs["event_strength"].eq(0)]
    seen = set(map(tuple, events[["visitorid", "itemid"]].drop_duplicates().to_numpy()))
    sampled = set(map(tuple, sampled_negatives[["visitorid", "itemid"]].drop_duplicates().to_numpy()))
    assert sampled
    assert sampled.isdisjoint(seen)
