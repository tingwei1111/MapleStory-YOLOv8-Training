#!/usr/bin/env python3
"""
YOLOv8 訓練模型應用指南
使用您訓練好的模型進行物件檢測
"""

from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import os

# 模型路徑配置
MODEL_PATH = "runs/train/yolov8n_optimized_batch32/weights/best.pt"
ONNX_MODEL_PATH = "runs/train/yolov8n_optimized_batch32/weights/best.onnx"

# 類別名稱 (根據您的訓練資料)
CLASS_NAMES = ['character', 'environment', 'item', 'mob', 'npc', 'ui']

class YOLOv8Detector:
    """YOLOv8 檢測器類別"""
    
    def __init__(self, model_path=MODEL_PATH, use_onnx=False):
        """
        初始化檢測器
        Args:
            model_path: 模型檔案路徑
            use_onnx: 是否使用ONNX模型 (更快的推理速度)
        """
        self.model_path = model_path if not use_onnx else ONNX_MODEL_PATH
        self.model = YOLO(self.model_path)
        self.class_names = CLASS_NAMES
        print(f"✅ 模型載入成功: {self.model_path}")
    
    def detect_image(self, image_path, conf_threshold=0.5, save_result=False):
        """
        檢測單張圖片
        Args:
            image_path: 圖片路徑
            conf_threshold: 信心度閾值
            save_result: 是否保存結果圖片
        Returns:
            results: 檢測結果
        """
        # 執行檢測
        results = self.model(image_path, conf=conf_threshold)
        
        # 處理結果
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # 獲取邊界框座標
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    # 獲取信心度和類別
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.class_names[class_id]
                    
                    detections.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(confidence),
                        'class_id': class_id,
                        'class_name': class_name
                    })
        
        # 保存結果圖片
        if save_result:
            result_path = f"result_{os.path.basename(image_path)}"
            results[0].save(result_path)
            print(f"📸 結果已保存: {result_path}")
        
        return detections
    
    def detect_video(self, video_path, output_path=None, conf_threshold=0.5):
        """
        檢測影片
        Args:
            video_path: 影片路徑
            output_path: 輸出影片路徑
            conf_threshold: 信心度閾值
        """
        cap = cv2.VideoCapture(video_path)
        
        # 獲取影片資訊
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # 設定輸出影片
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 執行檢測
            results = self.model(frame, conf=conf_threshold)
            
            # 繪製結果
            annotated_frame = results[0].plot()
            
            # 保存或顯示
            if output_path:
                out.write(annotated_frame)
            else:
                cv2.imshow('YOLOv8 Detection', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"處理第 {frame_count} 幀")
        
        cap.release()
        if output_path:
            out.release()
            print(f"🎬 影片結果已保存: {output_path}")
        cv2.destroyAllWindows()
    
    def detect_realtime(self, camera_id=0, conf_threshold=0.5):
        """
        即時攝影機檢測
        Args:
            camera_id: 攝影機ID (通常是0)
            conf_threshold: 信心度閾值
        """
        cap = cv2.VideoCapture(camera_id)
        
        print("📹 開始即時檢測，按 'q' 退出")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 執行檢測
            results = self.model(frame, conf=conf_threshold)
            
            # 繪製結果
            annotated_frame = results[0].plot()
            
            # 顯示結果
            cv2.imshow('YOLOv8 Real-time Detection', annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def batch_detect(self, image_folder, output_folder=None, conf_threshold=0.5):
        """
        批量檢測資料夾中的圖片
        Args:
            image_folder: 圖片資料夾路徑
            output_folder: 輸出資料夾路徑
            conf_threshold: 信心度閾值
        """
        if output_folder and not os.path.exists(output_folder):
            os.makedirs(output_folder)
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = [f for f in os.listdir(image_folder) 
                      if any(f.lower().endswith(ext) for ext in image_extensions)]
        
        print(f"🔍 開始批量檢測 {len(image_files)} 張圖片")
        
        all_results = []
        for i, image_file in enumerate(image_files):
            image_path = os.path.join(image_folder, image_file)
            detections = self.detect_image(image_path, conf_threshold)
            
            # 保存結果
            if output_folder:
                results = self.model(image_path, conf=conf_threshold)
                output_path = os.path.join(output_folder, f"result_{image_file}")
                results[0].save(output_path)
            
            all_results.append({
                'image': image_file,
                'detections': detections
            })
            
            if (i + 1) % 10 == 0:
                print(f"已處理 {i + 1}/{len(image_files)} 張圖片")
        
        print("✅ 批量檢測完成")
        return all_results

def main():
    """主函數 - 使用範例"""
    
    # 初始化檢測器
    print("🚀 初始化YOLOv8檢測器...")
    detector = YOLOv8Detector(use_onnx=False)  # 設為True使用ONNX模型
    
    print("\n📋 可用的檢測類別:")
    for i, class_name in enumerate(CLASS_NAMES):
        print(f"  {i}: {class_name}")
    
    print("\n" + "="*50)
    print("🎯 使用範例:")
    print("="*50)
    
    # 範例1: 檢測單張圖片
    print("\n1️⃣ 單張圖片檢測範例:")
    print("detector.detect_image('path/to/image.jpg', conf_threshold=0.5, save_result=True)")
    
    # 範例2: 即時檢測
    print("\n2️⃣ 即時攝影機檢測範例:")
    print("detector.detect_realtime(camera_id=0, conf_threshold=0.5)")
    
    # 範例3: 影片檢測
    print("\n3️⃣ 影片檢測範例:")
    print("detector.detect_video('input.mp4', 'output.mp4', conf_threshold=0.5)")
    
    # 範例4: 批量檢測
    print("\n4️⃣ 批量檢測範例:")
    print("detector.batch_detect('images_folder/', 'results_folder/', conf_threshold=0.5)")

if __name__ == "__main__":
    main() 