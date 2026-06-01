import pandas as pd

from src.features.session_features import (
    build_session_features,
    build_session_features_from_files,
    get_model_feature_columns,
    summarize_session_features,
)


def test_build_session_features_creates_purchase_target() -> None:
    events = pd.DataFrame(
        {
            "user_session": ["s1", "s1", "s2"],
            "user_id": [1, 1, 2],
            "event_time": pd.to_datetime(
                ["2020-01-01 00:00:00", "2020-01-01 00:01:00", "2020-01-01 00:02:00"]
            ),
            "event_type": ["view", "purchase", "view"],
            "product_id": [10, 10, 20],
            "brand": ["apple", "apple", "samsung"],
            "category_code": ["electronics.phone", "electronics.phone", "electronics.tv"],
            "price": [100.0, 100.0, 50.0],
        }
    )

    features = build_session_features(events)

    assert features.loc[features["user_session"] == "s1", "target_purchase"].item() == 1
    assert features.loc[features["user_session"] == "s2", "target_purchase"].item() == 0
    assert features.loc[features["user_session"] == "s1", "event_count"].item() == 1
    assert features.loc[features["user_session"] == "s1", "unique_products"].item() == 1


def test_get_model_feature_columns_excludes_target_and_purchase_count() -> None:
    feature_columns = get_model_feature_columns()

    assert "target_purchase" not in feature_columns
    assert "purchase_count" not in feature_columns
    assert "cart_count" in feature_columns


def test_summarize_session_features_returns_business_metrics() -> None:
    session_features = pd.DataFrame(
        {
            "user_session": ["s1", "s2"],
            "user_id": [1, 2],
            "target_purchase": [1, 0],
            "event_count": [3, 1],
            "session_duration_seconds": [60.0, 0.0],
            "unique_products": [2, 1],
            "has_cart": [1, 0],
        }
    )

    summary = summarize_session_features(session_features)

    assert summary.loc[summary["metric"] == "purchase_session_rate", "value"].item() == 0.5


def test_build_session_features_from_files_writes_output(tmp_path) -> None:
    events = pd.DataFrame(
        {
            "event_time": [
                "2020-01-01 00:00:00+00:00",
                "2020-01-01 00:01:00+00:00",
                "2020-01-01 00:02:00+00:00",
            ],
            "event_type": ["view", "cart", "purchase"],
            "product_id": [10, 10, 20],
            "category_id": [100, 100, 200],
            "category_code": ["electronics.phone", "electronics.phone", "electronics.tv"],
            "brand": ["apple", "apple", "samsung"],
            "price": [100.0, 100.0, 200.0],
            "user_id": [1, 1, 2],
            "user_session": ["s1", "s1", "s2"],
        }
    )
    input_file = tmp_path / "cleaned_events.csv"
    output_file = tmp_path / "session_features.csv"
    summary_file = tmp_path / "session_feature_summary.csv"
    events.to_csv(input_file, index=False)

    features = build_session_features_from_files(
        input_files=[input_file],
        output_file=output_file,
        summary_file=summary_file,
        chunksize=2,
    )

    assert output_file.exists()
    assert summary_file.exists()
    assert len(features) == 2
