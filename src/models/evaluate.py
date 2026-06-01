from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils.logging import get_logger
from src.utils.paths import PROCESSED_DATA_DIR


logger = get_logger(__name__)

PREDICTIONS_FILE = PROCESSED_DATA_DIR / "model_test_predictions.csv"
EVALUATION_SUMMARY_FILE = PROCESSED_DATA_DIR / "model_evaluation_summary.csv"
THRESHOLD_ANALYSIS_FILE = PROCESSED_DATA_DIR / "model_threshold_analysis.csv"
CONFUSION_MATRIX_FILE = PROCESSED_DATA_DIR / "model_confusion_matrix.csv"
ROC_CURVE_FILE = PROCESSED_DATA_DIR / "model_roc_curve.csv"
PR_CURVE_FILE = PROCESSED_DATA_DIR / "model_precision_recall_curve.csv"


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float


def evaluate_binary_classifier(y_true, y_pred, y_proba) -> ClassificationMetrics:
    """Evaluate a binary classifier using business-friendly metrics."""
    roc_auc = roc_auc_score(y_true, y_proba) if len(set(y_true)) > 1 else float("nan")
    return ClassificationMetrics(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        roc_auc=roc_auc,
    )


def metrics_to_frame(metrics: ClassificationMetrics) -> pd.DataFrame:
    """Convert metrics into a dashboard-friendly table."""
    return pd.DataFrame([metrics.__dict__])


def get_prediction_model_names(predictions: pd.DataFrame) -> list[str]:
    """Infer model names from probability columns in the prediction output."""
    suffix = "_purchase_probability"
    return sorted(column.removesuffix(suffix) for column in predictions.columns if column.endswith(suffix))


def build_threshold_analysis(
    y_true: pd.Series,
    y_proba: pd.Series,
    model_name: str,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Evaluate classification metrics across decision thresholds."""
    threshold_values = thresholds or [round(value / 100, 2) for value in range(5, 100, 5)]
    rows = []

    for threshold in threshold_values:
        y_pred = (y_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "model_name": model_name,
                "threshold": threshold,
                "accuracy": accuracy_score(y_true, y_pred),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "true_positive": tp,
                "false_positive": fp,
                "true_negative": tn,
                "false_negative": fn,
                "predicted_positive": int(y_pred.sum()),
            }
        )

    return pd.DataFrame(rows)


def build_confusion_matrix_frame(
    y_true: pd.Series,
    y_pred: pd.Series,
    model_name: str,
) -> pd.DataFrame:
    """Create a long-form confusion matrix table."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return pd.DataFrame(
        [
            {"model_name": model_name, "actual": 0, "predicted": 0, "count": tn},
            {"model_name": model_name, "actual": 0, "predicted": 1, "count": fp},
            {"model_name": model_name, "actual": 1, "predicted": 0, "count": fn},
            {"model_name": model_name, "actual": 1, "predicted": 1, "count": tp},
        ]
    )


def build_roc_curve_frame(
    y_true: pd.Series,
    y_proba: pd.Series,
    model_name: str,
) -> pd.DataFrame:
    """Create ROC curve points for visualization."""
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    return pd.DataFrame(
        {
            "model_name": model_name,
            "false_positive_rate": fpr,
            "true_positive_rate": tpr,
            "threshold": thresholds,
        }
    )


def build_precision_recall_curve_frame(
    y_true: pd.Series,
    y_proba: pd.Series,
    model_name: str,
) -> pd.DataFrame:
    """Create precision-recall curve points for visualization."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    threshold_values = list(thresholds) + [float("nan")]
    return pd.DataFrame(
        {
            "model_name": model_name,
            "precision": precision,
            "recall": recall,
            "threshold": threshold_values,
        }
    )


def evaluate_prediction_outputs(
    predictions_file: str | Path = PREDICTIONS_FILE,
    evaluation_summary_file: str | Path = EVALUATION_SUMMARY_FILE,
    threshold_analysis_file: str | Path = THRESHOLD_ANALYSIS_FILE,
    confusion_matrix_file: str | Path = CONFUSION_MATRIX_FILE,
    roc_curve_file: str | Path = ROC_CURVE_FILE,
    pr_curve_file: str | Path = PR_CURVE_FILE,
) -> dict[str, pd.DataFrame]:
    """Evaluate saved model prediction outputs and write BI-ready CSV files."""
    predictions = pd.read_csv(predictions_file)
    y_true = predictions["target_purchase"]
    model_names = get_prediction_model_names(predictions)
    if not model_names:
        raise ValueError("No model probability columns found in prediction output.")

    summary_rows = []
    threshold_frames = []
    confusion_frames = []
    roc_frames = []
    pr_frames = []

    for model_name in model_names:
        probability_column = f"{model_name}_purchase_probability"
        prediction_column = f"{model_name}_predicted_purchase"
        y_proba = predictions[probability_column]
        y_pred = predictions[prediction_column]
        metrics = evaluate_binary_classifier(y_true, y_pred, y_proba)

        pr_precision, pr_recall, _ = precision_recall_curve(y_true, y_proba)
        summary_rows.append(
            {
                "model_name": model_name,
                **metrics.__dict__,
                "pr_auc": auc(pr_recall, pr_precision),
                "positive_rate": y_true.mean(),
            }
        )
        threshold_frames.append(build_threshold_analysis(y_true, y_proba, model_name))
        confusion_frames.append(build_confusion_matrix_frame(y_true, y_pred, model_name))
        roc_frames.append(build_roc_curve_frame(y_true, y_proba, model_name))
        pr_frames.append(build_precision_recall_curve_frame(y_true, y_proba, model_name))

    outputs = {
        "summary": pd.DataFrame(summary_rows).sort_values("roc_auc", ascending=False),
        "threshold_analysis": pd.concat(threshold_frames, ignore_index=True),
        "confusion_matrix": pd.concat(confusion_frames, ignore_index=True),
        "roc_curve": pd.concat(roc_frames, ignore_index=True),
        "precision_recall_curve": pd.concat(pr_frames, ignore_index=True),
    }

    outputs["summary"].to_csv(evaluation_summary_file, index=False)
    outputs["threshold_analysis"].to_csv(threshold_analysis_file, index=False)
    outputs["confusion_matrix"].to_csv(confusion_matrix_file, index=False)
    outputs["roc_curve"].to_csv(roc_curve_file, index=False)
    outputs["precision_recall_curve"].to_csv(pr_curve_file, index=False)

    logger.info("Model evaluation summary written to %s", evaluation_summary_file)
    logger.info("Threshold analysis written to %s", threshold_analysis_file)
    logger.info("Confusion matrix written to %s", confusion_matrix_file)
    logger.info("ROC curve data written to %s", roc_curve_file)
    logger.info("Precision-recall curve data written to %s", pr_curve_file)

    return outputs
