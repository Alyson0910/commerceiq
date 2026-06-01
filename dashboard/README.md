# Dashboard

此資料夾用於存放互動式網頁 dashboard、Power BI 檔案、儀表板文件，以及提供給 BI 的匯出資料說明。

## 互動式網頁 Dashboard

產生 HTML dashboard：

```bash
python dashboard/generate_dashboard.py
```

輸出檔案：

```text
dashboard/commerceiq_dashboard.html
```

這是一個 standalone HTML，可以直接用瀏覽器開啟，不需要啟動後端服務。

功能包含：

- Overview KPI
- Prediction segment 圖表
- Model performance 比較
- Threshold analysis
- Confusion matrix
- ROC curve
- Precision-recall curve
- 高機率 session 互動式表格與分層篩選

預計儀表板頁面：

1. Executive Overview：整體營運與購買轉換概況
2. Purchase Funnel：瀏覽、加入購物車、購買漏斗
3. User Behavior Analysis：使用者行為與 session 分析
4. Product Analysis：商品、品牌與品類表現
5. Model Performance：模型評估指標與分類效果
6. Prediction Results：購買機率與高價值 session 名單
