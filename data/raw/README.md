# 原始資料

此資料夾用來存放從 Kaggle 下載的原始資料。

資料來源：

`mkechinov/ecommerce-behavior-data-from-multi-category-store`

原始資料應視為不可變資料。請不要在此資料夾中直接清洗、修改或覆蓋原始檔案。

## 使用 KaggleHub 下載

先安裝專案依賴套件：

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

KaggleHub 可能需要本機已設定 Kaggle 認證。如果下載失敗，請確認 Kaggle 帳號與
API token 是否已正確設定。

若出現 `get_web_endpoint` 或 `kagglesdk` 相關錯誤，通常是 KaggleHub 最新版相依套件
不相容。請重新安裝專案指定版本：

```bash
pip install -r requirements.txt --upgrade --force-reinstall
```
