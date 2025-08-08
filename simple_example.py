#!/usr/bin/env python3
"""
簡單使用範例 - 快速開始使用您的YOLOv8模型
"""

from ultralytics import YOLO

def quick_start():
    """快速開始使用您的模型"""
    
    # 1. 載入您訓練好的模型
    model = YOLO("runs/train/yolov8n_optimized_batch32/weights/best.pt")
    
    # 2. 檢測圖片 (替換成您的圖片路徑)
    # results = model("path/to/your/image.jpg")
    
    # 3. 顯示結果
    # results[0].show()  # 顯示圖片
    # results[0].save("result.jpg")  # 保存結果
    
    print("✅ 模型載入成功！")
    print("📋 可檢測的類別:")
    print("  0: character (角色)")
    print("  1: environment (環境)")
    print("  2: item (物品)")
    print("  3: mob (怪物)")
    print("  4: npc (NPC)")
    print("  5: ui (介面)")
    
    return model

def detect_single_image(model, image_path):
    """檢測單張圖片"""
    try:
        # 執行檢測
        results = model(image_path, conf=0.5)  # conf=信心度閾值
        
        # 獲取檢測結果
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    class_names = ['character', 'environment', 'item', 'mob', 'npc', 'ui']
                    class_name = class_names[class_id]
                    
                    detections.append({
                        'class': class_name,
                        'confidence': f"{confidence:.2f}",
                        'bbox': [int(x1), int(y1), int(x2), int(y2)]
                    })
        
        # 顯示結果
        print(f"\n🔍 檢測結果 ({len(detections)} 個物件):")
        for i, det in enumerate(detections):
            print(f"  {i+1}. {det['class']} (信心度: {det['confidence']})")
        
        # 保存結果圖片
        results[0].save(f"result_{image_path.split('/')[-1]}")
        print(f"📸 結果已保存為: result_{image_path.split('/')[-1]}")
        
        return detections
        
    except Exception as e:
        print(f"❌ 檢測失敗: {e}")
        return []

if __name__ == "__main__":
    print("🚀 YOLOv8 模型快速使用範例")
    print("="*40)
    
    # 載入模型
    model = quick_start()
    
    print("\n💡 使用方法:")
    print("1. 將您的圖片放在此資料夾中")
    print("2. 修改下面的圖片路徑")
    print("3. 運行此腳本")
    
    # 範例使用 (請替換成您的圖片路徑)
    # image_path = "your_image.jpg"
    # detections = detect_single_image(model, image_path) 