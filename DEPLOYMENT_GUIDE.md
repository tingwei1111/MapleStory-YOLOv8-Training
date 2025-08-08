# 🚀 YOLOv8 模型部署指南

## 📋 模型資訊

- **模型類型**: YOLOv8n (nano版本)
- **訓練完成**: 50 epochs
- **mAP@0.5**: 71.4%
- **檢測類別**: 6個類別
- **模型大小**: 
  - PyTorch (.pt): 6.2MB
  - ONNX (.onnx): 11.6MB

## 🎯 可檢測的類別

| ID | 類別名稱 | 說明 |
|----|----------|------|
| 0 | character | 角色、玩家 |
| 1 | environment | 環境物件 (平台、梯子、傳送門等) |
| 2 | item | 物品 (金幣、道具、掉落物等) |
| 3 | mob | 怪物 |
| 4 | npc | NPC角色 |
| 5 | ui | 使用者介面元素 |

## 📁 需要的檔案

將以下檔案複製到您的專案中：

```
your_project/
├── models/
│   ├── best.pt          # PyTorch模型 (推薦)
│   └── best.onnx        # ONNX模型 (更快推理)
├── model_usage_guide.py # 完整使用指南
├── simple_example.py    # 簡單範例
└── requirements.txt     # 依賴套件
```

## 🔧 環境設置

### 1. 安裝依賴套件

```bash
pip install ultralytics opencv-python pillow numpy
```

### 2. 驗證安裝

```python
from ultralytics import YOLO
import cv2
print("✅ 環境設置完成")
```

## 💻 使用方式

### 🚀 快速開始

```python
from ultralytics import YOLO

# 載入模型
model = YOLO("models/best.pt")

# 檢測圖片
results = model("your_image.jpg", conf=0.5)

# 顯示結果
results[0].show()

# 保存結果
results[0].save("result.jpg")
```

### 📸 單張圖片檢測

```python
from ultralytics import YOLO

def detect_image(image_path):
    model = YOLO("models/best.pt")
    results = model(image_path, conf=0.5)
    
    # 獲取檢測結果
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = box.conf[0].cpu().numpy()
                class_id = int(box.cls[0].cpu().numpy())
                
                detections.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(confidence),
                    'class_id': class_id
                })
    
    return detections

# 使用範例
detections = detect_image("test.jpg")
print(f"檢測到 {len(detections)} 個物件")
```

### 🎬 影片檢測

```python
import cv2
from ultralytics import YOLO

def detect_video(video_path, output_path):
    model = YOLO("models/best.pt")
    
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model(frame, conf=0.5)
        annotated_frame = results[0].plot()
        out.write(annotated_frame)
    
    cap.release()
    out.release()

# 使用範例
detect_video("input.mp4", "output.mp4")
```

### 📹 即時檢測

```python
import cv2
from ultralytics import YOLO

def realtime_detection():
    model = YOLO("models/best.pt")
    cap = cv2.VideoCapture(0)  # 使用攝影機
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model(frame, conf=0.5)
        annotated_frame = results[0].plot()
        
        cv2.imshow('Detection', annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

# 使用範例
realtime_detection()
```

## ⚡ 性能優化

### 1. 使用ONNX模型 (更快推理)

```python
# 使用ONNX模型可以提升推理速度
model = YOLO("models/best.onnx")
```

### 2. 調整信心度閾值

```python
# 降低閾值可以檢測更多物件，但可能增加誤檢
results = model(image, conf=0.3)  # 預設是0.25

# 提高閾值可以減少誤檢，但可能遺漏物件
results = model(image, conf=0.7)
```

### 3. 調整圖片大小

```python
# 較小的圖片處理更快，但精度可能降低
results = model(image, imgsz=320)  # 訓練時使用的大小

# 較大的圖片精度更高，但處理較慢
results = model(image, imgsz=640)
```

## 🌐 Web應用部署

### Flask 範例

```python
from flask import Flask, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np

app = Flask(__name__)
model = YOLO("models/best.pt")

@app.route('/detect', methods=['POST'])
def detect():
    file = request.files['image']
    
    # 讀取圖片
    image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    
    # 執行檢測
    results = model(image, conf=0.5)
    
    # 處理結果
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = box.conf[0].cpu().numpy()
                class_id = int(box.cls[0].cpu().numpy())
                
                detections.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(confidence),
                    'class_id': class_id
                })
    
    return jsonify({'detections': detections})

if __name__ == '__main__':
    app.run(debug=True)
```

## 📱 移動端部署

### 1. 轉換為移動端格式

```python
from ultralytics import YOLO

# 載入模型
model = YOLO("models/best.pt")

# 轉換為TensorFlow Lite
model.export(format='tflite')

# 轉換為CoreML (iOS)
model.export(format='coreml')
```

### 2. Android 使用 (TensorFlow Lite)

```java
// Android Java 代碼範例
Interpreter tflite = new Interpreter(loadModelFile());
```

## 🐳 Docker 部署

### Dockerfile

```dockerfile
FROM ultralytics/ultralytics:latest

WORKDIR /app
COPY models/ ./models/
COPY *.py ./

EXPOSE 5000
CMD ["python", "app.py"]
```

## 🔧 故障排除

### 常見問題

1. **模型載入失敗**
   ```python
   # 確認模型路徑正確
   import os
   print(os.path.exists("models/best.pt"))
   ```

2. **記憶體不足**
   ```python
   # 使用較小的批次大小
   results = model(images, batch=1)
   ```

3. **推理速度慢**
   ```python
   # 使用ONNX模型或降低圖片解析度
   model = YOLO("models/best.onnx")
   results = model(image, imgsz=320)
   ```

## 📊 模型性能

- **mAP@0.5**: 71.4%
- **推理速度**: ~10ms (Apple M3 Pro)
- **模型大小**: 6.2MB (PyTorch)
- **支援格式**: PyTorch, ONNX, TensorFlow, CoreML

## 📞 技術支援

如果您在使用過程中遇到問題，請檢查：

1. 依賴套件版本是否正確
2. 模型檔案路徑是否正確
3. 輸入圖片格式是否支援
4. 系統記憶體是否足夠

---

🎉 **恭喜！您現在可以在任何專案中使用您訓練好的YOLOv8模型了！** 