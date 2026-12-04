# 🤖 AI Video Processing Backend (FastAPI)

Hệ thống Backend FastAPI chuyên nghiệp được thiết kế sẵn để bạn tích hợp mô hình AI (Computer Vision, Object Detection, Action Recognition, Tracking, v.v.) vào ứng dụng Web.

---

## ⚡ 1. Cài đặt & Khởi động nhanh

### Yêu cầu:
- Python 3.9+ (Đã kiểm tra tương thích tốt với Python 3.10, 3.11)

### Bước 1: Tạo môi trường ảo (Khuyến nghị)
```bash
cd backend
python -m venv venv
# Trên Windows:
.\venv\Scripts\activate
# Trên Linux/macOS:
source venv/bin/activate
```

### Bước 2: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

Đặt các checkpoint `audio_module.pth`, `visual_classifier_head.pth`, `concept_classifier_head.pth` và `concept_vocab.json` trong `backend/weights/`. Hai head hình ảnh được huấn luyện trên đặc trưng DINOv2 ViT-S/14; backend dùng chung một DINOv2 extractor để phân loại thể loại biểu diễn và 14 concept. Có thể đổi đường dẫn bằng `AUDIO_CHECKPOINT`, `VISUAL_HEAD_CHECKPOINT`, `CONCEPT_HEAD_CHECKPOINT` và `CONCEPT_VOCAB`. DINOv2 được tải qua `torch.hub` nếu chưa có trong cache. Cài FFmpeg để đọc audio trong video, cấu hình khóa Roboflow trong `.env`, rồi gọi `POST /api/videos/{video_id}/analyze` sau khi upload.

PyTorch, TorchVision, TorchAudio và TorchCodec được ghim ở các phiên bản tương thích. Trên Windows CPU, cài các wheel CPU đồng bộ bằng `pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 torchcodec==0.17.0 --index-url https://download.pytorch.org/whl/cpu`.

### Bước 3: Chạy server
```bash
python run.py
```
Hoặc dùng lệnh uvicorn:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Swagger UI Interactive Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **Health check:** [http://localhost:8000/api/health](http://localhost:8000/api/health)

---

## 🎯 2. Hướng dẫn tích hợp AI Model của bạn

File duy nhất bạn cần can thiệp để gắn model của mình là:
👉 **`backend/app/services/model_service.py`**

Trong file này có class **`UserAIModelWrapper`**:

```python
class UserAIModelWrapper:
    def __init__(self, model_name: str = "custom_ai_model"):
        self.model_name = model_name
        self._load_model()

    def _load_model(self):
        # NẠP MODEL CỦA BẠN TẠI ĐÂY:
        # Ví dụ với YOLOv8:
        # from ultralytics import YOLO
        # self.model = YOLO("yolov8n.pt")
        pass

    def predict_frame(self, frame_bgr: Any, conf_threshold: float = 0.5) -> list[DetectionBox]:
        # THỰC HIỆN DỰ ĐOÁN TRÊN MỖI FRAME:
        # frame_bgr là mảng numpy (H, W, 3) từ OpenCV
        #
        # Ví dụ với YOLOv8:
        # results = self.model(frame_bgr, conf=conf_threshold, verbose=False)[0]
        # detections = []
        # for box in results.boxes:
        #     x1, y1, x2, y2 = box.xyxy[0].tolist()
        #     conf = float(box.conf[0])
        #     cls_id = int(box.cls[0])
        #     label = self.model.names[cls_id]
        #     detections.append(DetectionBox(label=label, confidence=conf, box=[x1, y1, x2, y2]))
        # return detections
```

### Cách thức hoạt động:
1. Khi người dùng bấm **"Bắt đầu phân tích AI"** trên giao diện Web, backend tạo ra một background task.
2. OpenCV đọc từng frame của video gốc (`frame_bgr`).
3. Từng frame được truyền qua hàm `predict_frame` của bạn.
4. Bounding box, nhãn và độ tin cậy được lưu lại thành danh sách kết quả, đồng thời được vẽ lên frame để xuất ra video kết quả (`.mp4`).
5. Tiến độ xử lý (% hoàn thành, số frame, thời gian còn lại) được cập nhật liên tục qua API polling để giao diện web hiển thị thời gian thực!

---

## 📡 3. Danh sách REST API Endpoints

### 📹 Quản lý Video (`/api/videos`)
| Phương thức | Endpoint | Mô tả |
|---|---|---|
| `POST` | `/api/videos/upload` | Upload video (mp4, avi, mov, webm). Trả về `video_id` và metadata (độ phân giải, fps, số frame, thời lượng). |
| `GET` | `/api/videos` | Lấy danh sách tất cả video đã upload. |
| `GET` | `/api/videos/{video_id}` | Lấy chi tiết thông tin metadata của video. |
| `GET` | `/api/videos/{video_id}/stream` | Stream video gốc (hỗ trợ HTTP Range requests để tua). |
| `GET` | `/api/videos/{video_id}/processed/stream` | Stream video đã qua xử lý bởi AI (có vẽ bounding box). |
| `GET` | `/api/videos/{video_id}/processed/download` | Tải xuống file video đã qua xử lý. |

### 🧠 Tác vụ AI Inference (`/api/ai`)
| Phương thức | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/api/ai/models` | Danh sách các model / bài toán AI được hỗ trợ. |
| `POST` | `/api/ai/process/{video_id}` | Bắt đầu chạy AI trên video với tham số (confidence_threshold, frame_stride, draw_boxes). Trả về `task_id`. |
| `GET` | `/api/ai/tasks/{task_id}/status` | Theo dõi tiến độ (% hoàn tất, frame hiện tại, thời gian còn lại). |
| `GET` | `/api/ai/tasks/{task_id}/result` | Lấy kết quả phân tích đầy đủ (số lượng đối tượng theo loại, vị trí từng frame, link video kết quả). |
