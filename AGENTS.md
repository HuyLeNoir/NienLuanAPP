# AGENTS.md - Hướng Dẫn & Tổng Quan Dự Án Cho AI Agents

> Tài liệu này được biên soạn để cung cấp toàn bộ bức tranh kiến trúc, luồng dữ liệu, cấu trúc mã nguồn và quy ước phát triển cho các AI Coding Agents trong các phiên làm việc tiếp theo mà không cần thăm dò lại dự án từ đầu.

---

## 1. Tổng Quan Dự Án (Overview)
- **Tên dự án**: VisionAI Studio / Chatbot Phân tích Nghệ thuật Biểu diễn Truyền thống (Niên luận ngành KHMT - B2308360).
- **Mục tiêu**: Nền tảng AI hỗ trợ người dùng tải lên video nghệ thuật biểu diễn Việt Nam ( Đờn ca tài tử, Nhã nhạc cung đình Huế, Dân ca Quan họ Bắc ninh, Cồng chiên tây nguyên, Hát Xoan và Ca Trù), sau đó tự động phân tích đa phương thức (Multi-modal) thông qua 3 mô hình AI chuyên biệt (Âm thanh, Trang phục & Nhạc cụ, Khái niệm hình ảnh).
- **Trạng thái hiện tại**: Đã hoàn thiện pipeline xử lý thô (Inference Pipeline), trực quan hóa dữ liệu thô và thư viện ảnh bằng chứng (Evidence Mini Gallery & Lightbox). Chưa tích hợp LLM Reasoning/RAG và tính năng tương tác tự do (Chat Query).

---

## 2. Techstack & Môi Trường
- **Frontend**:
  - Framework: Next.js (App Router, React 19, TypeScript).
  - UI & Styling: Tailwind CSS v4, Lucide React, Shadcn/ui & `@base-ui/react`.
  - Port mặc định: `http://localhost:3000`.
  - Khởi động: `start_frontend.bat` hoặc `cd frontend && npm run dev`.
- **Backend**:
  - Framework: FastAPI, Uvicorn, Python 3.11+.
  - Thư viện AI / CV: PyTorch, Torchaudio, Torchvision, OpenCV (`opencv-python`), `inference-sdk` (Roboflow Serverless Workflow), `pycocotools` (decode RLE masks), PIL, NumPy.
  - Port mặc định: `http://localhost:8000`.
  - Khởi động: `start_backend.bat` hoặc `cd backend && venv\Scripts\activate && python run.py`.
  - Biến môi trường (`backend/.env`):
    - `ROBOFLOW_API_KEY`: API key của Roboflow Inference.
    - `ROBOFLOW_WORKSPACE`: `huy-le-2fltn`.
    - `ROBOFLOW_WORKFLOW`: `trangphucvadaocu-vtrangphucvadaocu-2-yolov8s-t1-logic`.
    - `FFMPEG_DLL_DIR`: Đường dẫn chứa file DLL FFmpeg full-shared (hỗ trợ `torchaudio.load` trên Windows).

---

## 3. Cấu Trúc Mã Nguồn (Directory Structure)

```text
NienLuanAPP/
├── AGENTS.md                   # Tài liệu chỉ dẫn dành cho AI Agents
├── README.md                   # Tài liệu dự án chung
├── start_backend.bat           # Script khởi chạy FastAPI Backend
├── start_frontend.bat          # Script khởi chạy Next.js Frontend
│
├── backend/
│   ├── app/
│   │   ├── main.py             # FastAPI entrypoint, cấu hình CORS, static mounts
│   │   ├── config.py           # Cấu hình đường dẫn (BASE_DIR, UPLOAD_DIR, PROCESSED_DIR,...)
│   │   ├── routes/
│   │   │   └── video.py        # Router API video: upload, analyze, stream video gốc/processed
│   │   ├── schemas/
│   │   │   └── video.py        # Pydantic schemas (VideoMetadata,...)
│   │   └── services/
│   │       ├── ai_pipeline.py  # VideoInferencePipeline (Load và chạy 3 mô hình)
│   │       └── video_service.py# Xử lý I/O video, đọc metadata (fps, duration, resolution, size)
│   ├── processed/              # Lưu các frame đã qua xử lý theo video_id
│   │   └── <video_id>/
│   │       ├── frames/         # Frame dạng ảnh JPG (frame_000000.jpg,...) đã vẽ bbox/mask
│   │       └── metadata.json   # Chi tiết phát hiện của từng frame và tổng số lượng class
│   ├── storage/
│   │   ├── uploads/            # Video gốc người dùng tải lên (<video_id>.mp4) & videos_meta.json
│   │   └── outputs/            # Video đã được ghép lại sau xử lý (nếu có)
│   ├── weights/                # Trọng số mô hình AI & Vocab
│   │   ├── audio_resnet18_checkpoint.pth # Checkpoint mô hình phân loại âm thanh
│   │   ├── classifier.pth                # Linear classifier đầu ra của DINOv2
│   │   └── concept_vocab.json            # Từ điển concept mô tả văn hóa
│   ├── pipelines/              # Các script / notebook thử nghiệm mô hình
│   └── run.py                  # Script chạy Uvicorn server (host 0.0.0.0, port 8000)
│
└── frontend/
    ├── src/
    │   ├── app/
    │   │   ├── layout.tsx      # Root Layout
    │   │   ├── globals.css     # CSS toàn cục (Tailwind v4)
    │   │   └── page.tsx        # Giao diện chính: Chat Stream + Cài đặt tham số bên phải (Sidebar)
    │   ├── components/
    │   │   ├── VideoUploadZone.tsx  # Component upload video kéo thả có progress bar
    │   │   ├── EvidenceGallery.tsx  # Mini Gallery hiển thị các frame từ processed, phóng to Lightbox
    │   │   └── ui/                  # Shadcn UI primitives (button, card, slider, badge, field,...)
    │   └── lib/
    │       ├── api.ts          # Client gọi API backend (uploadVideoApi, analyzeVideoApi,...)
    │       ├── interface.ts    # TypeScript interfaces (VideoAnalysisResult, DetectionItem,...)
    │       └── utils.ts        # Helper functions (cn, formatBytes, formatSeconds)
    ├── package.json
    └── tsconfig.json
```

---

## 4. Chi Tiết Pipeline 3 Mô Hình AI (`AIPipeline`)

File thực thi chính: [`backend/app/services/ai_pipeline.py`](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/backend/app/services/ai_pipeline.py)

1. **Mô hình 1 - Audio Classification (`_infer_audio`)**:
   - **Backbone**: `ResNet-18` tùy biến nhận đầu vào là Mel-Spectrogram 88 mels.
   - **Audio Processing**: Âm thanh được trích xuất trực tiếp bằng `torchaudio`, resample về 16kHz, chuyển sang Mel-Spectrogram + AmplitudeToDB, chia thành từng đoạn (chunk 10s, hop 5s).
   - **Đầu ra**: `predicted_class_name`, `confidence`, `predicted_class_index`, xác suất trung bình trên toàn video.

2. **Mô hình 2 - Object & Clothing Detection/Segmentation (`_infer_objects`)**:
   - **Framework**: Roboflow Inference SDK gọi Workflow `trangphucvadaocu-vtrangphucvadaocu-2-yolov8s-t1-logic`.
   - **Đầu ra**:
     - `trangphuc_output`: Bounding boxes nhận diện trang phục cổ truyền (Áo cung đình, Áo quan họ, Áo tứ thân, Áo dài, Trang phục Tây Nguyên,...).
     - `nhaccu_output`: Đa giác / RLE segmentation mask nhận diện nhạc cụ truyền thống (Đàn tranh, Đàn sến, Guitar, Trống,...).
   - **Visual Evidence Export**: Tự động vẽ bounding box màu xanh lá và đè mask màu đỏ (`cv2.addWeighted`) lên từng frame, lưu ảnh trực tiếp vào `backend/processed/<video_id>/frames/frame_XXXXXX.jpg` và ghi `metadata.json`.

3. **Mô hình 3 - Concept Classification (`_infer_concepts`)**:
   - **Backbone**: `DINOv2 ViT-S/14` (facebookresearch) đóng băng trọng số (Feature Extractor) + một lớp Linear Classifier đã train (`classifier.pth`).
   - **Vocabulary**: Khớp nối nhãn dựa vào [`concept_vocab.json`](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/backend/weights/concept_vocab.json).
   - **Đầu ra**: Mảng `predictions: [{ "concept": "<mô tả>", "confidence": float }]` lọc theo ngưỡng `threshold`.

---

## 5. Luồng Dữ Liệu (Data Flow)

1. **Upload Video**:
   - Client gửi `POST /api/videos/upload` (multipart/form-data) -> Lưu file vào `backend/storage/uploads/<video_id>.mp4`.
   - Trích xuất metadata thời lượng, fps, độ phân giải bằng OpenCV -> Cập nhật `storage/uploads/videos_meta.json`.
2. **Inference / Phân tích**:
   - Client gửi `POST /api/videos/{video_id}/analyze?frame_count=20&threshold=0.7`.
   - Backend gọi `ai_pipeline.analyze()` chạy trong threadpool để tránh chặn event loop FastAPI.
   - 3 mô hình chạy lần lượt, trích xuất `frame_count` khung hình cách đều.
   - Các frame có hoặc không có detection được lưu vào `backend/processed/<video_id>/frames/`.
   - Trả về payload JSON dạng:
     ```json
     {
       "video_id": "uuid",
       "results": {
         "audio": { "predicted_class_name": "...", "confidence": 0.95 },
         "objects": { "counts": { ... }, "frames": [ { "frame_index": 0, "image": "frames/frame_000000.jpg", "detections": { ... } } ] },
         "concepts": { "predictions": [ { "concept": "...", "confidence": 0.88 } ], "threshold": 0.7 }
       }
     }
     ```
3. **Hiển thị tại Frontend**:
   - Nhận kết quả và tạo message dạng `result`.
   - Component [`EvidenceGallery.tsx`](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/frontend/src/components/EvidenceGallery.tsx) kiểm tra: **Chỉ hiển thị khi `predictions` không rỗng**.
   - Hiển thị danh sách concept badges và dải ảnh thu nhỏ (mini gallery) lấy trực tiếp từ static route `/processed/<video_id>/frames/...`.
   - Khi bấm vào khung hình bất kỳ, mở Lightbox Modal phóng to ảnh và hiển thị chi tiết các đối tượng/trang phục đã nhận diện trên frame đó.

---

## 6. Quy Tắc & Lưu Ý Cho Các Session Sau (Rules & Guidelines)

1. **Static Files & CORS**:
   - Thư mục `processed/` được mount tại cả `/processed` và `/static/processed` trong `app/main.py`. Mọi URL trích xuất ảnh frame từ backend luôn dùng pattern `${API_BASE_URL}/processed/${videoId}/${frame.image}` (xem [`getProcessedImageUrl()`](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/frontend/src/lib/api.ts)).
2. **Thư viện UI Frontend**:
   - Sử dụng Tailwind v4. Các component mới cần tuân thủ cấu trúc của `frontend/src/components/ui/`.
   - Tránh dùng các thư viện ngoài nếu có thể dùng Lucide icons và Tailwind native.
3. **Môi trường Windows Sandbox**:
   - Lưu ý khi thao tác file trên Windows: đường dẫn có thể là `\` hoặc `/`, các file text có thể chứa CRLF (`\r\n`).
   - Lệnh `npm run build` trên máy local không có Internet có thể gặp lỗi font Google Fonts; dùng `npx tsc -p frontend/tsconfig.json --noEmit` để type-check an toàn.

---

## 7. Lộ Trình Phát Triển Tiếp Theo (Roadmap)

1. **Reasoning & Multimodal Fusion**:
   - Xây dựng module suy luận kết hợp kết quả từ cả 3 nguồn (Audio + Objects/Clothing + Concepts) để đưa ra kết luận tổng hợp (Ví dụ: Video này là Nhã nhạc cung đình huế, do có âm thanh nhã nhạc cung đình huê, trang phục cung đình và vũ công sặc sỡ, có concept cung đình và dàn nhạc công, concept dàn vũ công.).
2. **Tích hợp RAG & Knowledge Database**:
   - Lưu trữ cơ sở tri thức (Knowledge Base) về nguồn gốc, ý nghĩa của các loại nhạc cụ (đàn tranh, sến, nhị,...), trang phục và đặc trưng các loại hình nghệ thuật dân gian.
   - Truy xuất thông tin bổ trợ để làm giàu kết quả trả về.
3. **Chatbot LLM & Human Query**:
   - Tích hợp LLM (Gemini API / Local LLM) đóng vai trò trợ lý thông minh: người dùng có thể chat, đặt câu hỏi về video vừa phân tích thay vì chỉ xem JSON thô.
4. **Active Learning & Human in the Loop (HITL)**:
   - Cho phép người dùng chỉnh sửa/xác nhận lại nhãn bị AI nhận diện sai, lưu feedback vào cơ sở dữ liệu để phục vụ việc tái huấn luyện mô hình. Tuy nhiên tui rất quan ngại có thể hoàn thiện tính năng này kịp thời niên luận.
