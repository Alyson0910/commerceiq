import argparse

from src.etl.cleaning import clean_raw_dataset
from src.etl.download_data import download_raw_dataset, list_raw_data_files
from src.features.session_features import build_session_features_from_files
from src.models.evaluate import evaluate_prediction_outputs
from src.models.predict import generate_prediction_output
from src.models.train import train_and_evaluate_models
from src.utils.logging import get_logger
from src.utils.paths import ensure_project_directories
from dashboard.generate_dashboard import build_dashboard


logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CommerceIQ pipeline entry point.")
    parser.add_argument(
        "--download-data",
        action="store_true",
        help="Download the Kaggle raw dataset into data/raw.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force KaggleHub to re-download the dataset.",
    )
    parser.add_argument(
        "--clean-data",
        action="store_true",
        help="Clean raw CSV files and write processed CSV outputs.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=1_000_000,
        help="Number of rows per chunk for large CSV processing.",
    )
    parser.add_argument(
        "--max-rows-per-file",
        type=int,
        default=None,
        help="Optional row limit per raw file, useful for smoke tests.",
    )
    parser.add_argument(
        "--build-features",
        action="store_true",
        help="Build session-level features from cleaned event data.",
    )
    parser.add_argument(
        "--train-models",
        action="store_true",
        help="Train and evaluate Logistic Regression, Random Forest, and XGBoost.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of latest sessions used as test data.",
    )
    parser.add_argument(
        "--evaluate-models",
        action="store_true",
        help="Build evaluation artifacts from saved model test predictions.",
    )
    parser.add_argument(
        "--generate-predictions",
        action="store_true",
        help="Generate BI-ready prediction output using a trained model.",
    )
    parser.add_argument(
        "--prediction-model",
        default=None,
        help="Optional model name for prediction output. Defaults to best ROC AUC model.",
    )
    parser.add_argument(
        "--prediction-threshold",
        type=float,
        default=None,
        help="Optional decision threshold. Defaults to best F1 threshold for the selected model.",
    )
    parser.add_argument(
        "--build-dashboard",
        action="store_true",
        help="Build the interactive HTML dashboard.",
    )
    return parser.parse_args()


def main() -> None:
    """Run project setup and optional pipeline tasks."""
    args = parse_args()

    ensure_project_directories()
    logger.info("CommerceIQ project directories are ready.")

    if args.download_data:
        download_raw_dataset(force_download=args.force_download)
        raw_files = list_raw_data_files()
        logger.info("Raw data files available: %s", [str(path) for path in raw_files])

    if args.clean_data:
        report = clean_raw_dataset(
            chunksize=args.chunksize,
            max_rows_per_file=args.max_rows_per_file,
        )
        logger.info("Cleaning completed:\n%s", report.to_string(index=False))

    if args.build_features:
        features = build_session_features_from_files(
            chunksize=args.chunksize,
            max_rows_per_file=args.max_rows_per_file,
        )
        logger.info("Feature engineering completed. Session rows: %s", len(features))

    if args.train_models:
        performance = train_and_evaluate_models(test_size=args.test_size)
        logger.info("Model training completed:\n%s", performance.to_string(index=False))

    if args.evaluate_models:
        outputs = evaluate_prediction_outputs()
        logger.info("Model evaluation completed:\n%s", outputs["summary"].to_string(index=False))

    if args.generate_predictions:
        predictions = generate_prediction_output(
            model_name=args.prediction_model,
            threshold=args.prediction_threshold,
        )
        logger.info("Prediction output completed. Rows: %s", len(predictions))

    if args.build_dashboard:
        dashboard_path = build_dashboard()
        logger.info("Dashboard written to %s", dashboard_path)


if __name__ == "__main__":
    main()
