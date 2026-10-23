# 🎬 VisionAI Studio - Nền tảng Phân tích Video AI & Computer Vision

Ứng dụng Web AI chuyên nghiệp phục vụ đồ án Niên Luận / đề tài nghiên cứu khoa học với khả năng **Upload Video**, **Cấu hình siêu tham số**, **Chạy suy luận mô hình AI (Computer Vision)** theo thời gian thực và **Hiển thị video kết quả so sánh song song**.

Giao diện được thiết kế theo phong cách **Windows 10 Square Minimalism** (tối giản, góc vuông 90° sắc nét, không bo tròn, bảng màu Metro Dark với điểm nhấn xanh Windows 10 `#0078D7`).

---

## 📁 Cấu trúc Dự án

```
NienLuanAPP/
├── backend/                       # Source code Backend FastAPI (Python)
│   ├── app/
│   │   ├── config.py              # Cấu hình upload dir, size limit, CORS
│   │   ├── main.py                # Khởi tạo FastAPI app & router
│   │   ├── routes/
│   │   │   ├── video.py           # API upload, stream video gốc, stream video kết quả
│   │   │   └── ai_model.py        # API kích hoạt inference, polling progress, lấy kết quả
│   │   ├── schemas/
│   │   │   └── video.py           # Pydantic schemas (Metadata, Detections, TaskProgress)
│   │   ├── services/
│   │   │   ├── video_service.py   # Lưu file & trích xuất metadata (FPS, frames, duration)
│   │   │   └── model_service.py   # ⭐️ VỊ TRÍ GẮN MODEL AI CỦA BẠN (YOLO, PyTorch, v.v.)
│   │   └── storage/
│   │       ├── uploads/           # Thư mục lưu video gốc người dùng upload
│   │       └── outputs/           # Thư mục lưu video đã vẽ bounding box AI
│   ├── requirements.txt           # Thư viện Python cần thiết
│   ├── run.py                     # Entrypoint chạy server FastAPI
│   └── README.md                  # Hướng dẫn chi tiết backend
│
├── frontend/                      # Source code Frontend Next.js + Tailwind CSS
│   ├── src/
│   │   ├── app/
│   │   │   ├── layout.tsx         # Root layout Windows 10 Square Dark
│   │   │   ├── page.tsx           # Trang điều khiển chính (Tối giản, không popup docs)
│   │   │   └── globals.css        # Windows 10 design tokens & square range slider
│   │   ├── components/
│   │   │   ├── Navbar.tsx         # Thanh điều hướng vuông Windows 10 với status check
│   │   │   ├── VideoUploadZone.tsx# Kéo thả upload video, preview, thông số FPS & resolution
│   │   │   ├── ModelControlPanel.tsx # Chọn model, slider confidence, frame stride, toggle switch
│   │   │   ├── TaskProgressCard.tsx  # Thanh tiến độ square real-time (% hoàn tất, frame, ETA, FPS)
│   │   │   ├── VideoPlayerView.tsx   # Trình phát video (Gốc / Video AI / So sánh song song)
│   │   │   ├── ResultsDashboard.tsx  # Bảng thống kê đối tượng, bộ lọc chip, timeline tua frame
│   │   │   └── ui/                # Bộ components vuông sắc nét (button, card, badge, progress, tabs)
│   │   └── lib/
│   │       ├── api.ts             # REST client gọi backend FastAPI
│   │       └── utils.ts           # Helper cn(), formatSeconds()
│   ├── package.json
│   └── next.config.ts
│
├── start_backend.bat              # Script 1-click khởi chạy Backend
├── start_frontend.bat             # Script 1-click khởi chạy Frontend
└── README.md
```

---

## 🚀 Hướng Dẫn Khởi Động

### Cách 1: Sử dụng File chạy nhanh `.bat` (Windows)
1. Nhấp đúp vào `start_backend.bat` để chạy Backend FastAPI (chạy tại port 8000).
2. Nhấp đúp vào `start_frontend.bat` để chạy Frontend Next.js (chạy tại port 3000).
3. Mở trình duyệt truy cập: [http://localhost:3000](http://localhost:3000).

---

### Cách 2: Chạy bằng dòng lệnh thủ công

#### 1. Khởi động Backend FastAPI:
```powershell
cd backend
# Kích hoạt môi trường ảo
.\venv\Scripts\activate
# Chạy server
python run.py
```
- Server chạy tại: `http://localhost:8000`
- Swagger API Docs tương tác: `http://localhost:8000/docs`

#### 2. Khởi động Frontend Next.js:
Mở một cửa sổ Terminal mới:
```powershell
cd frontend
npm run dev
```
- Ứng dụng web chạy tại: `http://localhost:3000`

---

## 🧠 HƯỚNG DẪN TÍCH HỢP MÔ HÌNH AI CỦA BẠN (MODEL INTEGRATION GUIDE)

Hệ thống đã có sẵn **Mock Engine** mô phỏng để giao diện chạy được ngay lập tức. Khi bạn muốn cắm mô hình AI thực tế của bạn (YOLO, PyTorch, TensorFlow, ONNX), bạn **CHỈ CẦN CAN THIỆP 1 FILE DUY NHẤT**:

👉 **`backend/app/services/model_service.py`**

Tìm đến class `UserAIModelWrapper`:

### Quy ước Định dạng Đầu vào & Đầu ra:
- **Đầu vào của hàm `predict_frame`**: `frame_bgr` là ảnh `numpy.ndarray` hệ màu BGR trích xuất từ OpenCV (`cv2.VideoCapture`).
- **Đầu ra mong muốn**: Trả về một `list[DetectionBox]` với cấu trúc:
  ```python
  DetectionBox(
      label="tên_nhãn",                 # Ví dụ: "person", "car", "helmet"
      confidence=0.92,                  # Giá trị float từ 0.0 đến 1.0
      box=[x1, y1, x2, y2]              # Tọa độ pixel góc trên-trái và góc dưới-phải
  )
  ```

---

### 1. Tích hợp YOLOv8 / YOLOv10 / YOLOv11 (Ultralytics)

Cài đặt thư viện vào virtualenv:
```powershell
cd backend
.\venv\Scripts\activate
pip install ultralytics
```

Mở file `backend/app/services/model_service.py` và sửa:
```python
from ultralytics import YOLO
from app.schemas.video import DetectionBox

class UserAIModelWrapper:
    def __init__(self, model_name: str = "custom_ai_model"):
        self.model_name = model_name
        # Tải mô hình YOLO (có thể là weights mặc định hoặc weights của bạn: best.pt)
        self.model = YOLO("yolov8n.pt") 

    def predict_frame(self, frame_bgr, conf_threshold: float = 0.5) -> list[DetectionBox]:
        # Inference trực tiếp trên frame BGR
        results = self.model(frame_bgr, conf=conf_threshold, verbose=False)[0]
        
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = self.model.names[cls_id]
            
            detections.append(DetectionBox(
                label=label,
                confidence=round(conf, 3),
                box=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
            ))
        return detections
```

---

### 2. Tích hợp Mô hình PyTorch Custom (`.pth` / `torch.nn.Module`)

Cài đặt PyTorch và torchvision:
```powershell
pip install torch torchvision
```

Sửa file `backend/app/services/model_service.py`:
```python
import torch
import torchvision.transforms as T
import cv2
from app.schemas.video import DetectionBox

class UserAIModelWrapper:
    def __init__(self, model_name: str = "custom_ai_model"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load mô hình của bạn
        self.model = torch.load("duong_dan/model_cua_ban.pth", map_location=self.device)
        self.model.eval()
        
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict_frame(self, frame_bgr, conf_threshold: float = 0.5) -> list[DetectionBox]:
        # Tiền xử lý: chuyển BGR sang RGB và đưa vào Tensor
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        
        detections = []
        with torch.no_grad():
            outputs = self.model(tensor)
            # Giả sử outputs trả về boxes, scores, labels:
            # for box, score, label in zip(outputs['boxes'], outputs['scores'], outputs['labels']):
            #     if score >= conf_threshold:
            #         detections.append(DetectionBox(
            #             label=str(label),
            #             confidence=float(score),
            #             box=box.tolist()
            #         ))
        return detections
```

---

### 3. Tích hợp ONNX Runtime

Cài đặt:
```powershell
pip install onnxruntime
```

Sửa file `backend/app/services/model_service.py`:
```python
import onnxruntime as ort
import cv2
import numpy as np
from app.schemas.video import DetectionBox

class UserAIModelWrapper:
    def __init__(self, model_name: str = "custom_ai_model"):
        self.session = ort.InferenceSession("model.onnx")

    def predict_frame(self, frame_bgr, conf_threshold: float = 0.5) -> list[DetectionBox]:
        # Resize và chuẩn hóa ảnh theo input của model ONNX
        input_image = cv2.resize(frame_bgr, (640, 640))
        input_data = input_image.transpose((2, 0, 1)).astype(np.float32) / 255.0
        input_data = np.expand_dims(input_data, axis=0)
        
        # Chạy suy luận
        outputs = self.session.run(None, {self.session.get_inputs()[0].name: input_data})
        
        # Parse kết quả và trả về list[DetectionBox]
        return detections
```

---

## 📡 Danh Sách REST API Endpoints (FastAPI)

Hệ thống cung cấp đầy đủ các REST API chuẩn hóa:

| Method | Endpoint | Mô tả | Chi tiết |
|---|---|---|---|
| `POST` | `/api/videos/upload` | Tải video lên hệ thống | Nhận multipart/form-data `file`. Trả về metadata: ID, resolution, FPS, total frames, file size. |
| `GET` | `/api/videos` | Danh sách video | Lấy toàn bộ video đã upload kèm metadata. |
| `GET` | `/api/videos/{id}` | Chi tiết video | Lấy thông số kỹ thuật của video theo ID. |
| `GET` | `/api/videos/{id}/stream` | Stream video gốc | Hỗ trợ HTTP Range requests (206 Partial Content) để tua video mượt mà. |
| `GET` | `/api/videos/{id}/processed/stream` | Stream video kết quả AI | Stream video đã được mô hình AI vẽ bounding box. |
| `GET` | `/api/videos/{id}/processed/download` | Tải file video kết quả | Tải trực tiếp file `.mp4` kết quả về máy. |
| `GET` | `/api/ai/models` | Danh sách mô hình AI | Lấy các mô hình đang được hỗ trợ trong hệ thống. |
| `POST` | `/api/ai/process/{video_id}` | Kích hoạt AI Inference | Nhận body JSON `InferenceConfig` (confidence, stride, draw_boxes). Trả về `task_id`. |
| `GET` | `/api/ai/tasks/{task_id}/status` | Theo dõi tiến độ | Trả về % tiến độ, frame hiện tại, thời gian đã chạy, ETA còn lại. |
| `GET` | `/api/ai/tasks/{task_id}/result` | Kết quả phân tích | Trả về thống kê toàn bộ đối tượng, tọa độ từng frame, thời gian thực thi, FPS. |
| `GET` | `/api/health` | Kiểm tra sức khỏe | Trả về `{"status": "ok", "app": "VisionAI Backend"}`. |

---

## 🖥️ Thiết Kế Giao Diện: Windows 10 Square Minimalism

Giao diện được xây dựng theo phong cách **Windows 10 Metro / Fluent Minimalism**:
1. **Góc vuông tuyệt đối (Strictly 0px Border-Radius)**:
   - Tất cả các nút bấm, khung viền, thẻ card, ô dropzone, tab, thanh progress, slider, switch toggle đều sử dụng `rounded-none`.
2. **Bảng màu Metro Dark**:
   - Nền chính: `#141414`
   - Bảng điều khiển / Card: `#1E1E1E` với viền phẳng 1px `#333333`
   - Điểm nhấn (Accent Color): Màu xanh Windows 10 `#0078D7`
   - Trạng thái thành công: `#107C41` (Windows 10 Green)
   - Trạng thái cảnh báo: `#D83B01` (Windows 10 Orange)
   - Trạng thái lỗi: `#E81123` (Windows 10 Crimson Red)
3. **Tối giản, tập trung vào công việc (Distraction-Free)**:
   - Toàn bộ tài liệu kỹ thuật được chuyển về `README.md`, không gây rối mắt trên màn hình ứng dụng.
   - Thao tác nhanh gọn: Kéo thả video -> Chọn mô hình & tham số -> Nhấn Chạy -> Xem kết quả & so sánh song song -> Xuất báo cáo JSON.
4. **Trình phát video thông minh**:
   - Tab chuyển đổi nhanh giữa Video gốc, Video kết quả AI và Chế độ so sánh song song (Dual Player) đồng bộ thời gian.
   - Bảng nhật ký nhận diện theo Frame cho phép nhấp vào bất kỳ dòng nào để video tự động tua tới đúng giây đó.
