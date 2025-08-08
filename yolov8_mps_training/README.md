# 在 M3 Pro 上使用 MPS 訓練 YOLOv8

本專案設定在 Apple Silicon (M3 Pro) 上使用 Metal Performance Shaders (MPS) 加速來訓練 YOLOv8 模型。

## 環境設置

1. 創建並啟動 conda 環境：
   ```bash
   conda create -n yolov8 python=3.9 -y
   conda activate yolov8
   ```

2. 安裝依賴套件：
   ```bash
   pip install -r requirements.txt
   ```

## 準備資料集

1. 將資料集整理成 YOLO 格式：
   ```
   datasets/
   ├── train/          # 訓練集
   │   ├── images/     # 存放訓練圖片
   │   └── labels/     # 存放標註文件
   └── val/            # 驗證集
       ├── images/     # 存放驗證圖片
       └── labels/     # 存放標註文件
   ```

2. 更新 `data.yaml` 文件，設定資料集路徑和類別名稱。

## 開始訓練

執行訓練腳本：
```bash
python train.py
```

## 監控訓練過程

訓練過程和結果將保存在 `yolov8_train/exp/` 目錄下，包括：
- 訓練指標和圖表
- 模型檢查點
- 驗證結果

## 注意事項

- 根據您的 GPU 記憶體調整 `train.py` 中的批次大小 (batch size)
- 如果 MPS 可用，腳本會自動使用 MPS 加速
- 為獲得最佳效能，建議將資料集放在 SSD 上
- 訓練過程中可以按 Ctrl+C 中斷訓練，最新的模型會自動保存

## 常見問題

1. 如果遇到記憶體不足錯誤，請減小批次大小
2. 確保所有圖片都有對應的標註文件
3. 類別編號從 0 開始，請確保與標註文件中的類別 ID 一致
