#!/usr/bin/env python3
"""
重新導出ONNX模型腳本
"""

from ultralytics import YOLO
import os

def export_to_onnx():
    """導出訓練好的模型為ONNX格式"""
    
    # 檢查最佳權重文件是否存在
    best_weights_path = "runs/train/yolov8n_optimized_batch32/weights/best.pt"
    
    if not os.path.exists(best_weights_path):
        print(f"❌ 找不到權重文件: {best_weights_path}")
        return False
    
    try:
        print("🚀 開始導出ONNX模型...")
        print(f"📁 使用權重文件: {best_weights_path}")
        
        # 載入訓練好的模型
        model = YOLO(best_weights_path)
        
        # 導出為ONNX格式
        success = model.export(
            format='onnx',
            imgsz=320,  # 使用訓練時的圖像大小
            optimize=True,
            half=False,  # 不使用半精度，確保兼容性
            dynamic=False,  # 固定輸入大小
            simplify=True,  # 簡化模型
            opset=11  # 使用ONNX opset 11確保兼容性
        )
        
        if success:
            onnx_path = best_weights_path.replace('.pt', '.onnx')
            print(f"✅ ONNX模型導出成功!")
            print(f"📄 ONNX文件位置: {onnx_path}")
            
            # 檢查文件大小
            if os.path.exists(onnx_path):
                file_size = os.path.getsize(onnx_path) / (1024 * 1024)  # MB
                print(f"📊 文件大小: {file_size:.1f} MB")
            
            return True
        else:
            print("❌ ONNX導出失敗")
            return False
            
    except Exception as e:
        print(f"❌ 導出過程中發生錯誤: {str(e)}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("🔄 重新導出ONNX模型")
    print("=" * 50)
    
    success = export_to_onnx()
    
    if success:
        print("\n🎉 導出完成!")
        print("現在您可以使用ONNX模型進行推理了。")
    else:
        print("\n❌ 導出失敗，請檢查錯誤信息。") 