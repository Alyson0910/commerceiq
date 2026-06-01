from pathlib import Path

import pandas as pd

from src.utils.logging import get_logger
from src.utils.paths import PROCESSED_DATA_DIR


logger = get_logger(__name__)

REQUIRED_COLUMNS = {"user_session", "user_id", "event_time", "event_type", "product_id", "price"}
PROCESSED_EVENT_PATTERN = "cleaned_*.csv"
SESSION_FEATURE_FILE = "session_features.csv"
SESSION_FEATURE_SUMMARY_FILE = "session_feature_summary.csv"


def validate_session_feature_inputs(events: pd.DataFrame) -> None:
    """Validate required event-level columns for session feature engineering."""
    missing_columns = REQUIRED_COLUMNS.difference(events.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")


def prepare_events_for_features(events: pd.DataFrame) -> pd.DataFrame:
    """Standardize event-level data types before feature aggregation."""
    validate_session_feature_inputs(events)
    prepared = events.copy()
    prepared["event_time"] = pd.to_datetime(prepared["event_time"], errors="coerce", utc=True)
    prepared["price"] = pd.to_numeric(prepared["price"], errors="coerce")
    prepared["event_type"] = prepared["event_type"].astype("string").str.strip().str.lower()
    prepared["brand"] = prepared.get("brand", "unknown")
    prepared["category_code"] = prepared.get("category_code", "unknown")
    prepared["brand"] = prepared["brand"].astype("string").fillna("unknown").str.strip()
    prepared["category_code"] = prepared["category_code"].astype("string").fillna("unknown").str.strip()

    return prepared.dropna(subset=["event_time", "user_session", "user_id", "product_id"]).reset_index(drop=True)


def _aggregate_event_chunk(events: pd.DataFrame, source_file: str | None = None) -> pd.DataFrame:
    prepared = prepare_events_for_features(events)
    prepared["is_view"] = (prepared["event_type"] == "view").astype(int)
    prepared["is_cart"] = (prepared["event_type"] == "cart").astype(int)
    prepared["is_purchase"] = (prepared["event_type"] == "purchase").astype(int)
    feature_events = prepared[prepared["event_type"] != "purchase"].copy()

    target_base = (
        prepared.groupby("user_session")
        .agg(
            user_id=("user_id", "first"),
            session_start=("event_time", "min"),
            session_end=("event_time", "max"),
            purchase_count=("is_purchase", "sum"),
        )
        .reset_index()
    )

    feature_base = (
        feature_events.groupby("user_session")
        .agg(
            event_count=("event_type", "size"),
            view_count=("is_view", "sum"),
            cart_count=("is_cart", "sum"),
            price_sum=("price", "sum"),
            price_count=("price", "count"),
            min_price=("price", "min"),
            max_price=("price", "max"),
            product_ids=("product_id", lambda values: frozenset(values.dropna())),
            brand_values=("brand", lambda values: frozenset(values.dropna())),
            category_values=("category_code", lambda values: frozenset(values.dropna())),
        )
        .reset_index()
    )

    aggregated = target_base.merge(feature_base, on="user_session", how="left")
    fill_zero_columns = ["event_count", "view_count", "cart_count", "price_sum", "price_count"]
    aggregated[fill_zero_columns] = aggregated[fill_zero_columns].fillna(0)
    for column in ["product_ids", "brand_values", "category_values"]:
        aggregated[column] = aggregated[column].map(lambda value: value if isinstance(value, frozenset) else frozenset())

    source_files = frozenset([source_file]) if source_file else frozenset()
    aggregated["source_files"] = [source_files for _ in range(len(aggregated))]
    return aggregated


def _union_sets(values: pd.Series) -> frozenset:
    merged = set()
    for value in values:
        if isinstance(value, (set, frozenset)):
            merged.update(value)
    return frozenset(merged)


def _combine_session_parts(session_parts: pd.DataFrame) -> pd.DataFrame:
    combined = (
        session_parts.groupby("user_session")
        .agg(
            user_id=("user_id", "first"),
            session_start=("session_start", "min"),
            session_end=("session_end", "max"),
            event_count=("event_count", "sum"),
            view_count=("view_count", "sum"),
            cart_count=("cart_count", "sum"),
            purchase_count=("purchase_count", "sum"),
            price_sum=("price_sum", "sum"),
            price_count=("price_count", "sum"),
            min_price=("min_price", "min"),
            max_price=("max_price", "max"),
            product_ids=("product_ids", _union_sets),
            brand_values=("brand_values", _union_sets),
            category_values=("category_values", _union_sets),
            source_files=("source_files", _union_sets),
        )
        .reset_index()
    )
    return _finalize_session_features(combined)


def _finalize_session_features(sessions: pd.DataFrame) -> pd.DataFrame:
    finalized = sessions.copy()
    finalized["session_duration_seconds"] = (
        finalized["session_end"] - finalized["session_start"]
    ).dt.total_seconds()
    finalized["session_duration_seconds"] = finalized["session_duration_seconds"].clip(lower=0)

    finalized["unique_products"] = finalized["product_ids"].map(len)
    finalized["unique_brands"] = finalized["brand_values"].map(len)
    finalized["unique_categories"] = finalized["category_values"].map(len)
    finalized["avg_price"] = finalized["price_sum"] / finalized["price_count"].replace(0, pd.NA)
    finalized["cart_rate"] = finalized["cart_count"] / finalized["event_count"]
    finalized["view_rate"] = finalized["view_count"] / finalized["event_count"]
    finalized["has_cart"] = (finalized["cart_count"] > 0).astype(int)
    finalized["target_purchase"] = (finalized["purchase_count"] > 0).astype(int)
    finalized["session_start_hour"] = finalized["session_start"].dt.hour
    finalized["session_start_dayofweek"] = finalized["session_start"].dt.dayofweek

    duration_minutes = (finalized["session_duration_seconds"] / 60).replace(0, pd.NA)
    finalized["events_per_minute"] = (finalized["event_count"] / duration_minutes).fillna(finalized["event_count"])

    finalized["source_files"] = finalized["source_files"].map(lambda values: ",".join(sorted(values)))

    output_columns = [
        "user_session",
        "user_id",
        "session_start",
        "session_end",
        "session_duration_seconds",
        "session_start_hour",
        "session_start_dayofweek",
        "event_count",
        "view_count",
        "cart_count",
        "purchase_count",
        "has_cart",
        "unique_products",
        "unique_brands",
        "unique_categories",
        "avg_price",
        "min_price",
        "max_price",
        "cart_rate",
        "view_rate",
        "events_per_minute",
        "target_purchase",
        "source_files",
    ]
    return finalized[output_columns].sort_values("session_start").reset_index(drop=True)


def build_session_features(events: pd.DataFrame) -> pd.DataFrame:
    """Aggregate event-level records into one row per user session."""
    session_parts = _aggregate_event_chunk(events)
    return _combine_session_parts(session_parts)


def list_processed_event_files(processed_dir: str | Path = PROCESSED_DATA_DIR) -> list[Path]:
    """Return cleaned event-level CSV files from processed data."""
    return sorted(Path(processed_dir).glob(PROCESSED_EVENT_PATTERN))


def build_session_features_from_files(
    input_files: list[str | Path] | None = None,
    output_file: str | Path = PROCESSED_DATA_DIR / SESSION_FEATURE_FILE,
    summary_file: str | Path = PROCESSED_DATA_DIR / SESSION_FEATURE_SUMMARY_FILE,
    chunksize: int = 1_000_000,
    max_rows_per_file: int | None = None,
) -> pd.DataFrame:
    """Build session-level features from cleaned event CSV files."""
    files = [Path(file_path) for file_path in input_files] if input_files else list_processed_event_files()
    if not files:
        raise FileNotFoundError("No cleaned CSV files found. Run: python main.py --clean-data")

    session_parts = []
    for file_path in files:
        rows_remaining = max_rows_per_file
        for chunk in pd.read_csv(file_path, chunksize=chunksize):
            if rows_remaining is not None:
                if rows_remaining <= 0:
                    break
                chunk = chunk.head(rows_remaining)
                rows_remaining -= len(chunk)

            part = _aggregate_event_chunk(chunk, source_file=file_path.name)
            session_parts.append(part)
            logger.info("Aggregated %s rows from %s into %s session parts.", len(chunk), file_path.name, len(part))

    combined_parts = pd.concat(session_parts, ignore_index=True)
    features = _combine_session_parts(combined_parts)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)

    summary = summarize_session_features(features)
    summary_path = Path(summary_file)
    summary.to_csv(summary_path, index=False)

    logger.info("Session features written to %s", output_path)
    logger.info("Session feature summary written to %s", summary_path)
    return features


def summarize_session_features(session_features: pd.DataFrame) -> pd.DataFrame:
    """Create a compact quality and business summary for session features."""
    return pd.DataFrame(
        {
            "metric": [
                "sessions",
                "users",
                "purchase_sessions",
                "purchase_session_rate",
                "avg_events_per_session",
                "median_events_per_session",
                "avg_session_duration_seconds",
                "median_session_duration_seconds",
                "avg_unique_products",
                "cart_session_rate",
            ],
            "value": [
                len(session_features),
                session_features["user_id"].nunique(),
                int(session_features["target_purchase"].sum()),
                round(session_features["target_purchase"].mean(), 6),
                round(session_features["event_count"].mean(), 6),
                round(session_features["event_count"].median(), 6),
                round(session_features["session_duration_seconds"].mean(), 6),
                round(session_features["session_duration_seconds"].median(), 6),
                round(session_features["unique_products"].mean(), 6),
                round(session_features["has_cart"].mean(), 6),
            ],
        }
    )


def get_model_feature_columns() -> list[str]:
    """Return model-ready feature columns, excluding target and leakage fields."""
    return [
        "session_duration_seconds",
        "session_start_hour",
        "session_start_dayofweek",
        "event_count",
        "view_count",
        "cart_count",
        "has_cart",
        "unique_products",
        "unique_brands",
        "unique_categories",
        "avg_price",
        "min_price",
        "max_price",
        "cart_rate",
        "view_rate",
        "events_per_minute",
    ]
