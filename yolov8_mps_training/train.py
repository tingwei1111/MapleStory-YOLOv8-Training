from ultralytics import YOLO
import torch
import os
import argparse
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description='訓練 YOLOv8 最小模型')
    parser.add_argument('--data', type=str, default='data.yaml', help='數據集配置文件路徑')
    parser.add_argument('--epochs', type=int, default=50, help='訓練週期數')
    parser.add_argument('--imgsz', type=int, default=320, help='輸入圖像大小')
    parser.add_argument('--batch', type=int, default=4, help='批次大小')
    parser.add_argument('--workers', type=int, default=2, help='數據加載進程數')
    parser.add_argument('--device', type=str, default='', help='訓練設備，例如：0 或 0,1,2,3 或 cpu')
    parser.add_argument('--project', type=str, default='runs/train', help='保存訓練結果的項目目錄')
    parser.add_argument('--name', type=str, default='yolov8n', help='實驗名稱')
    parser.add_argument('--exist-ok', action='store_true', help='允許覆蓋現有實驗')
    parser.add_argument('--resume', type=str, default='', help='從檢查點恢復訓練，例如：runs/train/exp/weights/last.pt')
    return parser.parse_args()

def check_device():
    """檢查可用的訓練設備"""
    print("\n=== 系統檢查 ===")
    print(f"PyTorch 版本: {torch.__version__}")
    
    # 檢查 CUDA 可用性
    cuda_available = torch.cuda.is_available()
    print(f"CUDA 可用: {cuda_available}")
    if cuda_available:
        print(f"CUDA 設備數量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  設備 {i}: {torch.cuda.get_device_name(i)}")
    
    # 檢查 MPS 可用性 (Apple Silicon)
    mps_available = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    print(f"MPS 可用: {mps_available}")
    if mps_available:
        print(f"MPS 已建置: {torch.backends.mps.is_built()}")
    
    # 自動選擇設備
    if cuda_available:
        device = '0'  # 使用第一個 CUDA 設備
    elif mps_available:
        device = 'mps'  # 使用 Apple MPS
    else:
        device = 'cpu'  # 使用 CPU
    
    print(f"\n使用設備: {device.upper()}")
    return device

def train(args):
    """訓練 YOLOv8 模型"""
    print("\n=== 訓練配置 ===")
    print(f"模型: YOLOv8n (最小模型)")
    print(f"數據集: {args.data}")
    print(f"圖像大小: {args.imgsz}")
    print(f"批次大小: {args.batch}")
    print(f"訓練週期: {args.epochs}")
    print(f"工作進程: {args.workers}")
    print(f"輸出目錄: {args.project}/{args.name}")
    
    # 載入模型 (使用最小的 YOLOv8n 模型或從檢查點恢復)
    if args.resume and os.path.isfile(args.resume):
        print(f"\n正在從檢查點恢復訓練: {args.resume}")
        model = YOLO(args.resume)
        # 從檢查點路徑獲取實驗名稱
        exp_name = os.path.basename(os.path.dirname(os.path.dirname(args.resume)))
        args.name = exp_name  # 使用檢查點的實驗名稱
    else:
        print("\n正在載入 YOLOv8n 模型...")
        model = YOLO('yolov8n.pt')
    
    # 訓練模型
    print("\n=== 開始訓練 ===")
    
    # 準備訓練參數
    train_kwargs = {
        'data': args.data,
        'epochs': args.epochs,
        'imgsz': args.imgsz,
        'batch': args.batch,
        'workers': args.workers,
        'device': args.device or None,  # 如果為空字符串則使用自動選擇的設備
        'project': args.project,
        'name': args.name,
        'exist_ok': args.exist_ok,
        'verbose': True,
    }
    
    # 如果提供了檢查點，添加 resume 參數
    if args.resume and os.path.isfile(args.resume):
        train_kwargs['resume'] = True
    
    # 添加額外訓練參數
    train_kwargs.update({
        'cos_lr': True,           # 使用餘弦學習率調度
        'lr0': 0.01,              # 初始學習率
        'lrf': 0.01,              # 最終學習率 = lr0 * lrf
        'momentum': 0.9,          # 優化器動量
        'weight_decay': 0.0005,   # 權重衰減
        'warmup_epochs': 3,       # 學習率預熱週期
        'warmup_momentum': 0.8,   # 預熱動量
        'warmup_bias_lr': 0.1,    # 預熱偏置學習率
        'box': 7.5,               # 邊界框損失權重
        'cls': 0.5,               # 分類損失權重
        'dfl': 1.5,               # 分佈焦點損失權重
        'hsv_h': 0.015,           # 圖像 HSV-Hue 增強
        'hsv_s': 0.7,             # 圖像 HSV-Saturation 增強
        'hsv_v': 0.4,             # 圖像 HSV-Value 增強
        'degrees': 0.0,           # 圖像旋轉角度
        'translate': 0.1,         # 圖像平移
        'scale': 0.5,             # 圖像縮放
        'shear': 0.0,             # 圖像剪切
        'perspective': 0.0,       # 圖像透視變換
        'flipud': 0.0,            # 圖像上下翻轉
        'fliplr': 0.5,            # 圖像左右翻轉
        'mosaic': 1.0,            # 馬賽克數據增強
        'mixup': 0.0,             # 混合數據增強
        'copy_paste': 0.0,        # 複製粘貼數據增強
        'erasing': 0.4,           # 隨機擦除數據增強
        'auto_augment': 'randaugment',  # 自動數據增強
        'single_cls': False,       # 單類別訓練
        'optimizer': 'SGD',        # 優化器
        'seed': 42,                # 隨機種子
        'deterministic': True,     # 確定性訓練
        'amp': True,              # 自動混合精度訓練
    })
    
    # 開始訓練
    results = model.train(**train_kwargs)
    
    print("\n=== 訓練完成 ===")
    print(f"訓練結果已保存到: {args.project}/{args.name}")
    
    # 導出模型為 ONNX 格式
    try:
        print("\n正在導出模型為 ONNX 格式...")
        model.export(format='onnx', imgsz=args.imgsz, simplify=True)
        print(f"ONNX 模型已導出到: {args.project}/{args.name}/weights/best.onnx")
    except Exception as e:
        print(f"導出 ONNX 模型時出錯: {e}")
    
    return results

def main():
    # 解析命令行參數
    args = parse_args()
    
    # 檢查並設置設備
    if not args.device:
        args.device = check_device()
    
    # 創建必要目錄
    os.makedirs(args.project, exist_ok=True)
    
    # 顯示數據集信息
    data_path = Path(args.data)
    if data_path.exists():
        print(f"\n使用數據集配置文件: {data_path.absolute()}")
    else:
        print(f"\n警告: 數據集配置文件 {data_path} 不存在")
        print("請確保 data.yaml 文件存在並包含正確的數據集路徑和類別信息")
    
    # 開始訓練
    train(args)

if __name__ == '__main__':
    main()
