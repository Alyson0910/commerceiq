import pandas as pd

from src.models.evaluate import (
    build_confusion_matrix_frame,
    build_threshold_analysis,
    evaluate_prediction_outputs,
    get_prediction_model_names,
)


def test_get_prediction_model_names_infers_names_from_probability_columns() -> None:
    predictions = pd.DataFrame(
        {
            "target_purchase": [0, 1],
            "random_forest_purchase_probability": [0.1, 0.9],
            "random_forest_predicted_purchase": [0, 1],
        }
    )

    assert get_prediction_model_names(predictions) == ["random_forest"]


def test_build_threshold_analysis_returns_metrics_for_thresholds() -> None:
    y_true = pd.Series([0, 0, 1, 1])
    y_proba = pd.Series([0.1, 0.4, 0.6, 0.9])

    analysis = build_threshold_analysis(y_true, y_proba, "model", thresholds=[0.5])

    assert analysis.loc[0, "true_positive"] == 2
    assert analysis.loc[0, "false_positive"] == 0


def test_build_confusion_matrix_frame_returns_four_cells() -> None:
    y_true = pd.Series([0, 0, 1, 1])
    y_pred = pd.Series([0, 1, 0, 1])

    matrix = build_confusion_matrix_frame(y_true, y_pred, "model")

    assert len(matrix) == 4
    assert matrix["count"].sum() == 4


def test_evaluate_prediction_outputs_writes_files(tmp_path) -> None:
    predictions_file = tmp_path / "predictions.csv"
    summary_file = tmp_path / "summary.csv"
    threshold_file = tmp_path / "threshold.csv"
    confusion_file = tmp_path / "confusion.csv"
    roc_file = tmp_path / "roc.csv"
    pr_file = tmp_path / "pr.csv"

    pd.DataFrame(
        {
            "user_session": ["s1", "s2", "s3", "s4"],
            "target_purchase": [0, 0, 1, 1],
            "model_purchase_probability": [0.1, 0.4, 0.6, 0.9],
            "model_predicted_purchase": [0, 0, 1, 1],
        }
    ).to_csv(predictions_file, index=False)

    outputs = evaluate_prediction_outputs(
        predictions_file=predictions_file,
        evaluation_summary_file=summary_file,
        threshold_analysis_file=threshold_file,
        confusion_matrix_file=confusion_file,
        roc_curve_file=roc_file,
        pr_curve_file=pr_file,
    )

    assert summary_file.exists()
    assert threshold_file.exists()
    assert confusion_file.exists()
    assert roc_file.exists()
    assert pr_file.exists()
    assert "summary" in outputs
