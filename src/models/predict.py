from pathlib import Path

import joblib
import pandas as pd

from src.features.session_features import get_model_feature_columns
from src.utils.logging import get_logger
from src.utils.paths import MODEL_DIR, PROCESSED_DATA_DIR


logger = get_logger(__name__)

SESSION_FEATURE_FILE = PROCESSED_DATA_DIR / "session_features.csv"
MODEL_EVALUATION_FILE = PROCESSED_DATA_DIR / "model_evaluation_summary.csv"
THRESHOLD_ANALYSIS_FILE = PROCESSED_DATA_DIR / "model_threshold_analysis.csv"
PREDICTION_OUTPUT_FILE = PROCESSED_DATA_DIR / "prediction_output.csv"
PREDICTION_SUMMARY_FILE = PROCESSED_DATA_DIR / "prediction_output_summary.csv"


def build_prediction_output(
    session_features: pd.DataFrame,
    prediction_proba,
    session_id_column: str = "user_session",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Create a compact output table for BI and downstream analysis."""
    output = session_features[[session_id_column]].copy()
    output["purchase_probability"] = prediction_proba
    output["predicted_purchase"] = (output["purchase_probability"] >= threshold).astype(int)
    return output


def select_best_model(
    evaluation_file: str | Path = MODEL_EVALUATION_FILE,
    metric: str = "roc_auc",
) -> str:
    """Select the best model from evaluation summary."""
    evaluation = pd.read_csv(evaluation_file)
    if metric not in evaluation.columns:
        raise ValueError(f"Metric not found in evaluation summary: {metric}")
    return evaluation.sort_values(metric, ascending=False).iloc[0]["model_name"]


def select_best_threshold(
    model_name: str,
    threshold_file: str | Path = THRESHOLD_ANALYSIS_FILE,
    metric: str = "f1",
) -> float:
    """Select a model decision threshold from threshold analysis."""
    thresholds = pd.read_csv(threshold_file)
    model_thresholds = thresholds[thresholds["model_name"] == model_name]
    if model_thresholds.empty:
        raise ValueError(f"No threshold analysis found for model: {model_name}")
    if metric not in model_thresholds.columns:
        raise ValueError(f"Metric not found in threshold analysis: {metric}")
    return float(model_thresholds.sort_values(metric, ascending=False).iloc[0]["threshold"])


def assign_probability_segment(probability: float) -> str:
    """Map purchase probability to a business-friendly segment."""
    if probability >= 0.75:
        return "very_high"
    if probability >= 0.5:
        return "high"
    if probability >= 0.25:
        return "medium"
    return "low"


def assign_recommended_action(segment: str) -> str:
    """Map probability segment to a suggested business action."""
    actions = {
        "very_high": "priority_target",
        "high": "target_with_offer",
        "medium": "nurture",
        "low": "monitor",
    }
    return actions[segment]


def load_model(model_name: str, model_dir: str | Path = MODEL_DIR):
    """Load a trained model by name."""
    model_path = Path(model_dir) / f"{model_name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return joblib.load(model_path)


def generate_prediction_output(
    feature_file: str | Path = SESSION_FEATURE_FILE,
    model_name: str | None = None,
    threshold: float | None = None,
    output_file: str | Path = PREDICTION_OUTPUT_FILE,
    summary_file: str | Path = PREDICTION_SUMMARY_FILE,
) -> pd.DataFrame:
    """Generate a BI-ready session-level prediction output dataset."""
    selected_model = model_name or select_best_model()
    selected_threshold = threshold if threshold is not None else select_best_threshold(selected_model)
    model = load_model(selected_model)

    session_features = pd.read_csv(feature_file, parse_dates=["session_start", "session_end"])
    feature_columns = get_model_feature_columns()
    probabilities = model.predict_proba(session_features[feature_columns])[:, 1]

    output_columns = [
        "user_session",
        "user_id",
        "session_start",
        "session_end",
        "event_count",
        "cart_count",
        "has_cart",
        "unique_products",
        "avg_price",
        "target_purchase",
    ]
    prediction_output = session_features[output_columns].copy()
    prediction_output["model_name"] = selected_model
    prediction_output["decision_threshold"] = selected_threshold
    prediction_output["purchase_probability"] = probabilities
    prediction_output["predicted_purchase"] = (
        prediction_output["purchase_probability"] >= selected_threshold
    ).astype(int)
    prediction_output["probability_segment"] = prediction_output["purchase_probability"].map(
        assign_probability_segment
    )
    prediction_output["recommended_action"] = prediction_output["probability_segment"].map(
        assign_recommended_action
    )

    prediction_output = prediction_output.sort_values(
        ["purchase_probability", "session_start"], ascending=[False, True]
    ).reset_index(drop=True)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_output.to_csv(output_path, index=False)

    summary = summarize_prediction_output(prediction_output)
    summary.to_csv(summary_file, index=False)

    logger.info("Prediction output written to %s", output_path)
    logger.info("Prediction output summary written to %s", summary_file)
    return prediction_output


def summarize_prediction_output(prediction_output: pd.DataFrame) -> pd.DataFrame:
    """Create a compact summary of prediction output for dashboard checks."""
    segment_counts = (
        prediction_output["probability_segment"]
        .value_counts()
        .rename_axis("probability_segment")
        .reset_index(name="session_count")
    )
    segment_counts["session_share"] = (
        segment_counts["session_count"] / len(prediction_output)
    ).round(6)

    top_level = pd.DataFrame(
        {
            "metric": [
                "sessions",
                "predicted_purchase_sessions",
                "predicted_purchase_rate",
                "avg_purchase_probability",
                "max_purchase_probability",
            ],
            "value": [
                len(prediction_output),
                int(prediction_output["predicted_purchase"].sum()),
                round(prediction_output["predicted_purchase"].mean(), 6),
                round(prediction_output["purchase_probability"].mean(), 6),
                round(prediction_output["purchase_probability"].max(), 6),
            ],
        }
    )
    segment_summary = pd.DataFrame(
        {
            "metric": "segment_" + segment_counts["probability_segment"] + "_sessions",
            "value": segment_counts["session_count"],
        }
    )
    return pd.concat([top_level, segment_summary], ignore_index=True)
