# Models

此資料夾用於存放訓練後的模型檔案。

Phase 4 執行：

```bash
python main.py --train-models --test-size 0.2
```

預期會產生：

- `logistic_regression.joblib`
- `random_forest.joblib`
- `xgboost.joblib`

模型檔案屬於產出物，不建議提交到 Git。
