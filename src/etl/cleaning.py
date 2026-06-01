from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from src.etl.download_data import list_raw_data_files
from src.etl.load_data import REQUIRED_COLUMNS
from src.utils.logging import get_logger
from src.utils.paths import PROCESSED_DATA_DIR


logger = get_logger(__name__)

VALID_EVENT_TYPES = {"view", "cart", "purchase"}
TEXT_COLUMNS = ["event_type", "category_code", "brand", "user_session"]
ID_COLUMNS = ["product_id", "category_id", "user_id"]
OUTPUT_COLUMNS = [
    "event_time",
    "event_type",
    "product_id",
    "category_id",
    "category_code",
    "brand",
    "price",
    "user_id",
    "user_session",
]


@dataclass(frozen=True)
class CleaningReport:
    source_file: str
    output_file: str
    input_rows: int
    output_rows: int
    dropped_rows: int
    invalid_required_rows: int
    invalid_event_type_rows: int
    negative_price_rows: int
    duplicate_rows: int


def validate_required_columns(data: pd.DataFrame) -> None:
    """Validate that raw data contains the expected Kaggle schema."""
    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")


def clean_events(events: pd.DataFrame) -> pd.DataFrame:
    """Clean raw event-level data while preserving the event grain."""
    validate_required_columns(events)
    cleaned = events.copy()

    cleaned["event_time"] = pd.to_datetime(cleaned["event_time"], errors="coerce", utc=True)
    cleaned["price"] = pd.to_numeric(cleaned["price"], errors="coerce")

    for column in TEXT_COLUMNS:
        cleaned[column] = cleaned[column].astype("string").str.strip()

    cleaned["event_type"] = cleaned["event_type"].str.lower()
    cleaned["brand"] = cleaned["brand"].fillna("unknown")
    cleaned["category_code"] = cleaned["category_code"].fillna("unknown")

    for column in ID_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=["event_time", "event_type", "user_id", "user_session", "product_id"])
    cleaned = cleaned[cleaned["event_type"].isin(VALID_EVENT_TYPES)]
    cleaned = cleaned[cleaned["price"].fillna(0) >= 0]
    cleaned = cleaned.drop_duplicates()

    for column in ID_COLUMNS:
        cleaned[column] = cleaned[column].astype("Int64")

    return cleaned[OUTPUT_COLUMNS].reset_index(drop=True)


def build_cleaning_report(
    source_file: str,
    output_file: str,
    raw_chunk: pd.DataFrame,
    cleaned_chunk: pd.DataFrame,
) -> CleaningReport:
    """Build a cleaning report for a single chunk or file."""
    validate_required_columns(raw_chunk)

    prepared = raw_chunk.copy()
    prepared["event_time"] = pd.to_datetime(prepared["event_time"], errors="coerce", utc=True)
    prepared["event_type"] = prepared["event_type"].astype("string").str.strip().str.lower()
    prepared["price"] = pd.to_numeric(prepared["price"], errors="coerce")
    prepared["product_id"] = pd.to_numeric(prepared["product_id"], errors="coerce")

    invalid_required_rows = int(
        prepared[["event_time", "event_type", "user_id", "user_session", "product_id"]]
        .isna()
        .any(axis=1)
        .sum()
    )
    invalid_event_type_rows = int((~prepared["event_type"].isin(VALID_EVENT_TYPES)).sum())
    negative_price_rows = int((prepared["price"] < 0).sum())
    duplicate_rows = int(raw_chunk.duplicated().sum())

    return CleaningReport(
        source_file=source_file,
        output_file=output_file,
        input_rows=len(raw_chunk),
        output_rows=len(cleaned_chunk),
        dropped_rows=len(raw_chunk) - len(cleaned_chunk),
        invalid_required_rows=invalid_required_rows,
        invalid_event_type_rows=invalid_event_type_rows,
        negative_price_rows=negative_price_rows,
        duplicate_rows=duplicate_rows,
    )


def clean_raw_file(
    input_file: str | Path,
    output_dir: str | Path = PROCESSED_DATA_DIR,
    chunksize: int = 1_000_000,
    max_rows: int | None = None,
) -> CleaningReport:
    """Clean one large raw CSV file in chunks and write a processed CSV."""
    input_path = Path(input_file)
    output_path = Path(output_dir) / f"cleaned_{input_path.name}"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        output_path.unlink()

    total_report = {
        "input_rows": 0,
        "output_rows": 0,
        "invalid_required_rows": 0,
        "invalid_event_type_rows": 0,
        "negative_price_rows": 0,
        "duplicate_rows": 0,
    }

    rows_remaining = max_rows
    is_first_chunk = True

    for chunk in pd.read_csv(input_path, chunksize=chunksize):
        if rows_remaining is not None:
            if rows_remaining <= 0:
                break
            chunk = chunk.head(rows_remaining)
            rows_remaining -= len(chunk)

        cleaned_chunk = clean_events(chunk)
        chunk_report = build_cleaning_report(input_path.name, output_path.name, chunk, cleaned_chunk)

        for key in total_report:
            total_report[key] += getattr(chunk_report, key)

        cleaned_chunk.to_csv(
            output_path,
            mode="w" if is_first_chunk else "a",
            header=is_first_chunk,
            index=False,
        )
        is_first_chunk = False

        logger.info(
            "Cleaned %s rows from %s; retained %s rows.",
            total_report["input_rows"],
            input_path.name,
            total_report["output_rows"],
        )

    return CleaningReport(
        source_file=input_path.name,
        output_file=output_path.name,
        input_rows=total_report["input_rows"],
        output_rows=total_report["output_rows"],
        dropped_rows=total_report["input_rows"] - total_report["output_rows"],
        invalid_required_rows=total_report["invalid_required_rows"],
        invalid_event_type_rows=total_report["invalid_event_type_rows"],
        negative_price_rows=total_report["negative_price_rows"],
        duplicate_rows=total_report["duplicate_rows"],
    )


def clean_raw_dataset(
    output_dir: str | Path = PROCESSED_DATA_DIR,
    chunksize: int = 1_000_000,
    max_rows_per_file: int | None = None,
) -> pd.DataFrame:
    """Clean all raw CSV files and write a cleaning report to processed data."""
    raw_files = list_raw_data_files()
    if not raw_files:
        raise FileNotFoundError("No raw data files found. Run: python main.py --download-data")

    reports = [
        clean_raw_file(
            input_file=file_path,
            output_dir=output_dir,
            chunksize=chunksize,
            max_rows=max_rows_per_file,
        )
        for file_path in raw_files
    ]

    report_frame = pd.DataFrame([asdict(report) for report in reports])
    report_path = Path(output_dir) / "cleaning_report.csv"
    report_frame.to_csv(report_path, index=False)
    logger.info("Cleaning report written to %s", report_path)

    return report_frame
