from pathlib import Path
from shutil import copy2

from src.utils.config import KAGGLE_DATASET_HANDLE
from src.utils.logging import get_logger
from src.utils.paths import RAW_DATA_DIR


logger = get_logger(__name__)


def download_raw_dataset(
    dataset_handle: str = KAGGLE_DATASET_HANDLE,
    output_dir: str | Path = RAW_DATA_DIR,
    force_download: bool = False,
) -> Path:
    """Download the Kaggle dataset into the project's raw data directory."""
    raw_dir = Path(output_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    try:
        import kagglehub
    except ImportError as exc:
        raise ImportError(
            "無法載入 kagglehub。請先執行：pip install -r requirements.txt。"
            "如果已安裝但仍失敗，通常是 kagglehub/kagglesdk 版本不相容，"
            "請重新安裝 requirements.txt 中指定的版本。"
        ) from exc

    logger.info("Downloading Kaggle dataset: %s", dataset_handle)
    downloaded_path = Path(
        kagglehub.dataset_download(
            dataset_handle,
            force_download=force_download,
        )
    )

    if downloaded_path.is_file():
        destination = raw_dir / downloaded_path.name
        copy2(downloaded_path, destination)
        logger.info("Copied raw dataset file to %s", destination)
        return destination

    copied_files = []
    for source_file in downloaded_path.rglob("*"):
        if source_file.is_file():
            destination = raw_dir / source_file.relative_to(downloaded_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy2(source_file, destination)
            copied_files.append(destination)

    logger.info("Copied %s raw dataset files to %s", len(copied_files), raw_dir)
    return raw_dir


def list_raw_data_files(raw_dir: str | Path = RAW_DATA_DIR) -> list[Path]:
    """Return raw dataset files currently available in the project."""
    data_suffixes = {".csv", ".parquet", ".json", ".jsonl", ".zip"}
    return sorted(
        path
        for path in Path(raw_dir).rglob("*")
        if path.is_file() and path.suffix.lower() in data_suffixes
    )
