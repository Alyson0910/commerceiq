from pathlib import Path
from typing import Iterable

import pandas as pd

from src.etl.load_data import REQUIRED_COLUMNS


def read_event_sample(
    file_paths: Iterable[str | Path],
    rows_per_file: int = 100_000,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    """Read a bounded sample from each raw event CSV file."""
    frames = []
    selected_columns = usecols or sorted(REQUIRED_COLUMNS)

    for file_path in file_paths:
        path = Path(file_path)
        sample = pd.read_csv(path, nrows=rows_per_file, usecols=selected_columns)
        sample["source_file"] = path.name
        frames.append(sample)

    if not frames:
        return pd.DataFrame(columns=selected_columns + ["source_file"])

    return pd.concat(frames, ignore_index=True)


def memory_usage_mb(data: pd.DataFrame) -> float:
    """Return DataFrame memory usage in MB."""
    return round(data.memory_usage(deep=True).sum() / 1024**2, 2)


def dataset_overview(data: pd.DataFrame) -> pd.DataFrame:
    """Create a compact table describing dataset shape and memory footprint."""
    return pd.DataFrame(
        {
            "metric": ["rows", "columns", "memory_mb", "duplicate_rows"],
            "value": [
                len(data),
                data.shape[1],
                memory_usage_mb(data),
                int(data.duplicated().sum()),
            ],
        }
    )


def column_profile(data: pd.DataFrame) -> pd.DataFrame:
    """Profile column types, missing values, and cardinality."""
    row_count = len(data)
    profile = pd.DataFrame(
        {
            "column": data.columns,
            "dtype": [str(dtype) for dtype in data.dtypes],
            "missing_count": data.isna().sum().values,
            "missing_rate": data.isna().mean().round(4).values,
            "unique_count": data.nunique(dropna=True).values,
        }
    )
    profile["non_null_count"] = row_count - profile["missing_count"]
    return profile.sort_values("missing_rate", ascending=False).reset_index(drop=True)


def event_type_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize event counts and event share."""
    summary = (
        data["event_type"]
        .value_counts(dropna=False)
        .rename_axis("event_type")
        .reset_index(name="event_count")
    )
    summary["event_share"] = (summary["event_count"] / len(data)).round(4)
    return summary


def time_range_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize the event-time coverage of a sample."""
    event_time = pd.to_datetime(data["event_time"], errors="coerce")
    return pd.DataFrame(
        {
            "metric": ["min_event_time", "max_event_time", "invalid_event_time_count"],
            "value": [event_time.min(), event_time.max(), int(event_time.isna().sum())],
        }
    )


def price_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize price distribution and obvious price-quality issues."""
    price = pd.to_numeric(data["price"], errors="coerce")
    quantiles = price.quantile([0.0, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])

    summary = quantiles.rename("value").reset_index(names="statistic")
    quality_rows = pd.DataFrame(
        {
            "statistic": ["missing_price_count", "negative_price_count", "zero_price_count"],
            "value": [
                int(price.isna().sum()),
                int((price < 0).sum()),
                int((price == 0).sum()),
            ],
        }
    )
    return pd.concat([summary, quality_rows], ignore_index=True)


def session_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize sampled user-session behavior."""
    prepared = data.copy()
    prepared["event_time"] = pd.to_datetime(prepared["event_time"], errors="coerce")

    sessions = (
        prepared.groupby("user_session")
        .agg(
            user_id=("user_id", "first"),
            event_count=("event_type", "size"),
            unique_products=("product_id", "nunique"),
            session_start=("event_time", "min"),
            session_end=("event_time", "max"),
            has_purchase=("event_type", lambda values: int((values == "purchase").any())),
        )
        .reset_index()
    )
    sessions["session_duration_seconds"] = (
        sessions["session_end"] - sessions["session_start"]
    ).dt.total_seconds()

    purchase_rate = sessions["has_purchase"].mean() if len(sessions) else 0
    return pd.DataFrame(
        {
            "metric": [
                "sample_sessions",
                "sample_users",
                "purchase_session_rate",
                "avg_events_per_session",
                "median_events_per_session",
                "avg_unique_products_per_session",
                "median_session_duration_seconds",
            ],
            "value": [
                len(sessions),
                sessions["user_id"].nunique(),
                round(purchase_rate, 4),
                round(sessions["event_count"].mean(), 4),
                round(sessions["event_count"].median(), 4),
                round(sessions["unique_products"].mean(), 4),
                round(sessions["session_duration_seconds"].median(), 4),
            ],
        }
    )


def profile_csv_file_chunks(
    file_path: str | Path,
    chunksize: int = 1_000_000,
) -> dict[str, object]:
    """Profile a large raw CSV file without loading it entirely into memory."""
    path = Path(file_path)
    total_rows = 0
    missing_counts: pd.Series | None = None
    event_counts: pd.Series | None = None
    min_event_time = None
    max_event_time = None
    min_price = None
    max_price = None
    negative_price_count = 0
    zero_price_count = 0

    for chunk in pd.read_csv(path, chunksize=chunksize):
        total_rows += len(chunk)

        chunk_missing = chunk.isna().sum()
        missing_counts = chunk_missing if missing_counts is None else missing_counts.add(chunk_missing, fill_value=0)

        chunk_event_counts = chunk["event_type"].value_counts(dropna=False)
        event_counts = (
            chunk_event_counts
            if event_counts is None
            else event_counts.add(chunk_event_counts, fill_value=0)
        )

        chunk_time = pd.to_datetime(chunk["event_time"], errors="coerce")
        chunk_min_time = chunk_time.min()
        chunk_max_time = chunk_time.max()
        min_event_time = chunk_min_time if min_event_time is None else min(min_event_time, chunk_min_time)
        max_event_time = chunk_max_time if max_event_time is None else max(max_event_time, chunk_max_time)

        price = pd.to_numeric(chunk["price"], errors="coerce")
        chunk_min_price = price.min()
        chunk_max_price = price.max()
        min_price = chunk_min_price if min_price is None else min(min_price, chunk_min_price)
        max_price = chunk_max_price if max_price is None else max(max_price, chunk_max_price)
        negative_price_count += int((price < 0).sum())
        zero_price_count += int((price == 0).sum())

    return {
        "file_name": path.name,
        "total_rows": total_rows,
        "missing_counts": missing_counts.sort_values(ascending=False) if missing_counts is not None else pd.Series(dtype=int),
        "event_counts": event_counts.sort_values(ascending=False) if event_counts is not None else pd.Series(dtype=int),
        "min_event_time": min_event_time,
        "max_event_time": max_event_time,
        "min_price": min_price,
        "max_price": max_price,
        "negative_price_count": negative_price_count,
        "zero_price_count": zero_price_count,
    }
