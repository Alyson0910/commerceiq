# CommerceIQ

CommerceIQ 是一個電商購買預測與分析平台專案。

本專案目標是根據使用者在電商網站中的行為事件，預測一個
`user_session` 是否最終會產生購買行為，並產出可供 Power BI 儀表板使用的分析資料。

## 商業目標

使用 Kaggle 資料集建立 session-level 購買預測模型：

`mkechinov/ecommerce-behavior-data-from-multi-category-store`

預測目標：

如果一個 `user_session` 中至少包含一次 `purchase` 事件，則標記為 `1`；
否則標記為 `0`。

## 專案結構

```text
commerceiq/
|-- data/
|   |-- raw/              # 原始 Kaggle 資料，不直接修改
|   `-- processed/        # 清洗後、特徵工程後、預測輸出資料
|-- notebooks/            # EDA、實驗與視覺化探索
|-- src/
|   |-- etl/              # 資料下載、讀取與清洗流程
|   |-- features/         # session-level 特徵工程
|   |-- models/           # 模型訓練、評估與預測輸出
|   `-- utils/            # 共用設定、路徑與 logging 工具
|-- dashboard/            # Power BI 檔案與儀表板相關資料
|-- sql/                  # 分析 SQL 草稿
|-- tests/                # 可重複使用函式的測試
|-- main.py               # 專案 pipeline 入口
|-- requirements.txt
`-- README.md
```

## 下載原始資料

本專案使用 KaggleHub 取得 Kaggle 原始資料，讓資料下載流程可以重現。

先安裝依賴套件：

```bash
pip install -r requirements.txt
```

下載資料：

```bash
python main.py --download-data
```

如果需要強制重新下載：

```bash
python main.py --download-data --force-download
```

下載後的 Kaggle 原始資料會被複製到 `data/raw/`。清洗後資料、特徵資料與模型預測輸出
應放在 `data/processed/`。

若遇到 KaggleHub / kagglesdk 版本錯誤，請重新安裝專案指定版本：

```bash
pip install -r requirements.txt --upgrade --force-reinstall
```

## 專案階段

1. EDA 與資料理解
2. Data Cleaning
3. Session-level Feature Engineering
4. 模型訓練：Logistic Regression、Random Forest、XGBoost
5. 模型評估：Accuracy、Precision、Recall、F1、ROC AUC
6. 預測結果輸出資料集
7. Power BI 儀表板

## 工程原則

- 原始資料保持不可變，不直接覆蓋或清洗 `data/raw/` 中的檔案。
- 可重複使用的邏輯放在 `src/`，避免只寫在 notebook 中。
- Notebook 用於探索、驗證假設與視覺化，不作為正式 pipeline。
- 因為預測單位是 session，所以建模資料應整理成一列代表一個 `user_session`。
- 第一版先保持簡潔可靠，再視需要加入排程、模型註冊、部署或資料倉儲工具。
