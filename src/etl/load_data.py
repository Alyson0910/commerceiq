from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "event_time",
    "event_type",
    "product_id",
    "category_id",
    "category_code",
    "brand",
    "price",
    "user_id",
    "user_session",
}


def load_events(file_path: str | Path) -> pd.DataFrame:
    """Load raw e-commerce event data and validate the expected schema."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")

    events = pd.read_csv(path)
    missing_columns = REQUIRED_COLUMNS.difference(events.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    return events
