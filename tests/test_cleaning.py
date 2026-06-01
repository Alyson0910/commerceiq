import pandas as pd
import pytest

from src.etl.cleaning import clean_events, validate_required_columns


def test_clean_events_standardizes_and_filters_invalid_rows() -> None:
    raw_events = pd.DataFrame(
        {
            "event_time": [
                "2019-10-01 00:00:00 UTC",
                "2019-10-01 00:01:00 UTC",
                "invalid-date",
                "2019-10-01 00:03:00 UTC",
            ],
            "event_type": [" View ", "purchase", "view", "unknown_event"],
            "product_id": [10, 20, 30, 40],
            "category_id": [100, 200, 300, 400],
            "category_code": ["electronics.phone", None, "apparel.shoes", "other"],
            "brand": [" Apple ", None, "Nike", "Brand"],
            "price": [999.0, -1.0, 50.0, 100.0],
            "user_id": [1, 2, 3, 4],
            "user_session": ["s1", "s2", "s3", "s4"],
        }
    )

    cleaned = clean_events(raw_events)

    assert len(cleaned) == 1
    assert cleaned.loc[0, "event_type"] == "view"
    assert cleaned.loc[0, "brand"] == "Apple"
    assert cleaned.loc[0, "category_code"] == "electronics.phone"


def test_clean_events_fills_optional_text_missing_values() -> None:
    raw_events = pd.DataFrame(
        {
            "event_time": ["2019-10-01 00:00:00 UTC"],
            "event_type": ["cart"],
            "product_id": [10],
            "category_id": [100],
            "category_code": [None],
            "brand": [None],
            "price": [100.0],
            "user_id": [1],
            "user_session": ["s1"],
        }
    )

    cleaned = clean_events(raw_events)

    assert cleaned.loc[0, "brand"] == "unknown"
    assert cleaned.loc[0, "category_code"] == "unknown"


def test_validate_required_columns_raises_for_missing_schema() -> None:
    raw_events = pd.DataFrame({"event_time": ["2019-10-01 00:00:00 UTC"]})

    with pytest.raises(ValueError):
        validate_required_columns(raw_events)
