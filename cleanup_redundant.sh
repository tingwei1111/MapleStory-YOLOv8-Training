#!/bin/bash

echo "🧹 開始清理多餘檔案..."

# 計算清理前的總大小
echo "📊 清理前的資料夾大小:"
du -sh .

echo ""
echo "🗑️ 清理以下項目:"

# 1. 清理多餘的dataset資料夾
echo "  ├── 刪除中間處理資料夾 (datasets/augmented - 2.2GB)"
rm -rf datasets/augmented/

echo "  ├── 刪除中間處理資料夾 (datasets/integrated - 1.6GB)"  
rm -rf datasets/integrated/

echo "  ├── 刪除中間處理資料夾 (datasets/merged - 137MB)"
rm -rf datasets/merged/

# 2. 清理舊的訓練結果
echo "  ├── 刪除舊訓練結果 (runs/train/yolov8n_optimized - 25MB)"
rm -rf runs/train/yolov8n_optimized/

echo "  ├── 刪除測試訓練結果 (runs/train/yolov8n_test - 4KB)"
rm -rf runs/train/yolov8n_test/

# 3. 清理.DS_Store檔案
echo "  ├── 刪除 .DS_Store 檔案"
find . -name ".DS_Store" -delete

# 4. 清理多餘的處理腳本
echo "  ├── 刪除資料處理腳本"
rm -f augment_dataset.py
rm -f integrate_all_datasets.py  
rm -f merge_datasets.py
rm -f optimize_classes.py
rm -f split_val_from_train.py
rm -f split_val_from_optimized.py
rm -f train_fast.py
rm -f train_lightning.py

# 5. 清理原始清理腳本
echo "  └── 刪除舊的清理腳本"
rm -f cleanup.sh

echo ""
echo "✅ 清理完成!"

# 計算清理後的總大小
echo "📊 清理後的資料夾大小:"
du -sh .

echo ""
echo "🎉 清理總結:"
echo "   保留了:"
echo "   ├── 最終訓練模型和權重"
echo "   ├── 最佳資料集 (datasets/optimized)"
echo "   ├── 核心訓練腳本"
echo "   ├── 訓練日誌"
echo "   └── 配置檔案"
echo ""
echo "   節省了約 3.9GB 的存儲空間!" 