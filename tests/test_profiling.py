import pandas as pd

from src.etl.profiling import column_profile, event_type_summary, session_summary


def test_event_type_summary_counts_events() -> None:
    data = pd.DataFrame({"event_type": ["view", "view", "cart", "purchase"]})

    summary = event_type_summary(data)

    assert summary.loc[summary["event_type"] == "view", "event_count"].item() == 2


def test_column_profile_reports_missing_rate() -> None:
    data = pd.DataFrame({"brand": ["apple", None, "samsung"], "price": [1.0, 2.0, 3.0]})

    profile = column_profile(data)

    assert profile.loc[profile["column"] == "brand", "missing_rate"].item() == 0.3333


def test_session_summary_reports_purchase_session_rate() -> None:
    data = pd.DataFrame(
        {
            "user_session": ["s1", "s1", "s2"],
            "user_id": [1, 1, 2],
            "event_time": ["2019-10-01 00:00:00 UTC", "2019-10-01 00:01:00 UTC", "2019-10-01 00:02:00 UTC"],
            "event_type": ["view", "purchase", "view"],
            "product_id": [10, 10, 20],
        }
    )

    summary = session_summary(data)

    assert summary.loc[summary["metric"] == "purchase_session_rate", "value"].item() == 0.5
