# Notebooks

此資料夾用於 EDA、快速驗證想法與視覺化探索。

當某段邏輯已經確認會重複使用，應移到 `src/` 中，避免正式流程依賴 notebook 內的
臨時程式碼。

建議 notebook 順序：

1. `01_eda_data_understanding.ipynb`
2. `02_data_cleaning_validation.ipynb`
3. `03_feature_engineering_experiments.ipynb`
4. `04_modeling_baseline.ipynb`

## Phase 1：EDA 與資料理解

`01_eda_data_understanding.ipynb` 用於初步理解原始資料。由於 Kaggle CSV 檔案很大，
此 notebook 預設使用抽樣資料進行互動式探索，避免一次讀取完整資料造成記憶體壓力。

主要檢查項目：

- 資料列數、欄位數與記憶體使用量
- 欄位型別、缺失率與唯一值數量
- `event_type` 分布與購買漏斗
- `event_time` 時間範圍
- `price` 分布與異常值
- `user_session` 粒度的購買率與 session 行為摘要

可重複使用的 EDA 函式放在 `src/etl/profiling.py`。

## Phase 2：Data Cleaning

`02_data_cleaning_validation.ipynb` 用於檢查清洗結果與 cleaning report。正式清洗邏輯
放在 `src/etl/cleaning.py`，可透過下列指令執行：

```bash
python main.py --clean-data
```

若只想快速驗證流程：

```bash
python main.py --clean-data --max-rows-per-file 10000 --chunksize 5000
```

## Phase 3：Session-level Feature Engineering

`03_feature_engineering_experiments.ipynb` 用於檢查 session-level 特徵表。正式特徵工程邏輯
放在 `src/features/session_features.py`。

執行完整 feature pipeline：

```bash
python main.py --build-features
```

快速 smoke test：

```bash
python main.py --build-features --max-rows-per-file 10000 --chunksize 5000
```

## Phase 4：Machine Learning Modeling

`04_modeling_baseline.ipynb` 用於比較 Logistic Regression、Random Forest 與 XGBoost。
正式訓練流程放在 `src/models/train.py`。

執行：

```bash
python main.py --train-models --test-size 0.2
```

模型會儲存在 `models/`，評估結果會輸出到 `data/processed/model_performance.csv`。

## Phase 5：Model Evaluation

`05_model_evaluation.ipynb` 用於檢查模型評估結果、threshold trade-off、confusion matrix、
ROC curve 與 precision-recall curve。正式評估流程放在 `src/models/evaluate.py`。

執行：

```bash
python main.py --evaluate-models
```

## Phase 6：Prediction Output Dataset

`06_prediction_output_dataset.ipynb` 用於檢查最終商業預測輸出資料集。正式輸出流程
放在 `src/models/predict.py`。

執行：

```bash
python main.py --generate-predictions
```

若要手動指定模型與 threshold：

```bash
python main.py --generate-predictions --prediction-model random_forest --prediction-threshold 0.75
```
