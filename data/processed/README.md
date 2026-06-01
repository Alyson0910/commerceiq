# 處理後資料

此資料夾用來存放清洗後資料、session-level 特徵表、模型預測結果，以及提供給
Power BI 使用的 dashboard-ready 匯出資料。

大型產出檔案不建議提交到 Git。若需要分享資料版本，建議另外使用雲端儲存、資料倉儲
或明確的資料版本管理流程。

## Phase 2 清洗輸出

執行：

```bash
python main.py --clean-data
```

預期會產生：

- `cleaned_2019-Oct.csv`
- `cleaned_2019-Nov.csv`
- `cleaning_report.csv`

`cleaning_report.csv` 會記錄每個 raw CSV 的輸入列數、輸出列數、移除列數，以及常見資料品質問題。

## Phase 3 特徵工程輸出

執行：

```bash
python main.py --build-features
```

預期會產生：

- `session_features.csv`
- `session_feature_summary.csv`

`session_features.csv` 是模型訓練的主要輸入資料，一列代表一個 `user_session`。
`purchase_count` 只用於 target audit，不應作為模型輸入欄位。

## Phase 4 模型輸出

執行：

```bash
python main.py --train-models --test-size 0.2
```

預期會產生：

- `model_performance.csv`
- `model_test_predictions.csv`

`model_performance.csv` 用於比較 Logistic Regression、Random Forest 與 XGBoost 的
Accuracy、Precision、Recall、F1 與 ROC AUC。

## Phase 5 模型評估輸出

執行：

```bash
python main.py --evaluate-models
```

預期會產生：

- `model_evaluation_summary.csv`
- `model_threshold_analysis.csv`
- `model_confusion_matrix.csv`
- `model_roc_curve.csv`
- `model_precision_recall_curve.csv`

這些檔案可直接提供給 Power BI 做 Model Performance 頁面。

## Phase 6 預測輸出資料集

執行：

```bash
python main.py --generate-predictions
```

預期會產生：

- `prediction_output.csv`
- `prediction_output_summary.csv`

`prediction_output.csv` 是 Power BI 與商業使用者最常使用的輸出表，包含：

- `purchase_probability`
- `predicted_purchase`
- `probability_segment`
- `recommended_action`
- session metadata 與核心行為特徵
