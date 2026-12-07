# AGENTS.md - AI Agent Architecture & Development Guide

> Comprehensive overview of system architecture, data flows, codebase layout, and development conventions for AI Coding Agents to avoid redundant repository exploration.

---

## 1. Project Overview

- **Project Name**: VisionAI Studio / Traditional Performing Arts Analysis Chatbot (CS Capstone - B2308360).
- **Objective**: Multimodal AI platform for analyzing Vietnamese performing arts videos (Đờn ca tài tử, Nhã nhạc cung đình Huế, Dân ca Quan họ Bắc Ninh, Cồng chiêng Tây Nguyên, Hát Xoan, Ca Trù) using 3 specialized AI models (Audio, Costumes & Instruments, Visual Concepts).
- **Current Status**: Integrated video inference pipeline, Evidence Mini Gallery & Lightbox, and RAG chat. Users attach a video and prompt in the composer; the system uploads, analyzes, displays results, and then queries RAG.

---

## 2. Tech Stack & Environment

- **Frontend**:
    - Framework: Next.js (App Router, React 19, TypeScript).
    - UI & Styling: Tailwind CSS v4, Lucide React, Shadcn/ui & `@base-ui/react`.
    - Default Port: `http://localhost:3000`.
    - Start: `start_frontend.bat` or `cd frontend && npm run dev`.
- **Backend**:
    - Framework: FastAPI, Uvicorn, Python 3.11+.
    - AI / CV Libraries: PyTorch, Torchaudio, Torchvision, OpenCV (`opencv-python`), `inference-sdk` (Roboflow Serverless Workflow), `pycocotools` (RLE mask decoding), PIL, NumPy.
    - Default Port: `http://localhost:8000`.
    - Start: `start_backend.bat` or `cd backend && venv\Scripts\activate && python run.py`.
    - Env Vars (`backend/.env`):
        - `ROBOFLOW_API_KEY`: Roboflow Inference API key.
        - `ROBOFLOW_WORKSPACE`: `huy-le-2fltn`.
        - `ROBOFLOW_WORKFLOW`: `trangphucvadaocu-vtrangphucvadaocu-2-yolov8s-t1-logic`.
        - `FFMPEG_DLL_DIR`: Path to FFmpeg full-shared DLLs (required for `torchaudio.load` on Windows).

---

## 3. Directory Structure

```text
NienLuanAPP/
├── AGENTS.md                   # AI Agent instructions & project overview
├── README.md                   # General project documentation
├── start_backend.bat           # FastAPI backend startup script
├── start_frontend.bat          # Next.js frontend startup script
│
├── backend/
│   ├── app/
│   │   ├── main.py             # FastAPI entrypoint, CORS config, static mounts
│   │   ├── config.py           # Path constants (BASE_DIR, UPLOAD_DIR, PROCESSED_DIR, etc.)
│   │   ├── routes/
│   │   │   └── video.py        # Video API router: upload, analyze, raw/processed streaming
│   │   ├── schemas/
│   │   │   └── video.py        # Pydantic schemas (VideoMetadata, etc.)
│   │   └── services/
│   │       ├── ai_pipeline.py  # VideoInferencePipeline (loads and runs 3 AI models)
│   │       └── video_service.py# Video I/O & metadata extraction (fps, duration, resolution, size)
│   ├── processed/              # Processed frames organized by video_id
│   │   └── <video_id>/
│   │       ├── frames/         # Annotated JPG frames (frame_000000.jpg, etc.) with bbox/mask
│   │       └── metadata.json   # Per-frame detection details & total class counts
│   ├── storage/
│   │   ├── uploads/            # Raw uploaded videos (<video_id>.mp4) & videos_meta.json
│   │   └── outputs/            # Re-encoded/stitched output videos (if applicable)
│   ├── weights/                # Model checkpoints & vocabularies
│   │   ├── audio_resnet18_checkpoint.pth # Audio classification checkpoint
│   │   ├── classifier.pth                # Trained DINOv2 linear classifier head
│   │   └── concept_vocab.json            # Cultural concept label dictionary
│   ├── pipelines/              # Experimental model scripts & notebooks
│   └── run.py                  # Uvicorn server runner (host 0.0.0.0, port 8000)
│
└── frontend/
    ├── src/
    │   ├── app/
    │   │   ├── layout.tsx      # Root Layout
    │   │   ├── globals.css     # Global CSS (Tailwind v4)
    │   │   ├── page.tsx        # New chat page
    │   │   └── [video_id]/page.tsx # Video-specific chat thread
    │   ├── components/
    │   │   ├── chat/                # ChatWorkspace & MessageBubble
    │   │   ├── VideoUploadZone.tsx  # Standalone upload component (unused in chat composer)
    │   │   ├── EvidenceGallery.tsx  # Mini Gallery for processed frames & Lightbox modal
    │   │   └── ui/                  # Shadcn UI primitives (button, card, slider, badge, field, etc.)
    │   └── lib/
    │       ├── api.ts          # Backend API client (uploadVideoApi, analyzeVideoApi, etc.)
    │       ├── interface.ts    # TypeScript interfaces (VideoAnalysisResult, DetectionItem, etc.)
    │       └── utils.ts        # Helper functions (cn, formatBytes, formatSeconds)
    ├── package.json
    └── tsconfig.json
```

## 4. 4. AI Pipeline Architecture (AIPipeline)

Core implementation: backend/app/services/ai_pipeline.py

### Model 1 - Audio Classification (\_infer_audio):

Backbone: 6 final layer of MERT

Output: predicted_class_name, confidence, predicted_class_index, and video-wide averaged probabilities.

### Model 2 - Object & Clothing Detection/Segmentation (\_infer_objects):

Framework: Roboflow Inference SDK running workflow trangphucvadaocu-vtrangphucvadaocu-2-yolov8s-t1-logic.

Output:

trangphuc_output: Bounding boxes for traditional costumes (Áo cung đình, Áo quan họ, Áo tứ thân, Áo dài, Trang phục Tây Nguyên, etc.).

nhaccu_output: Polygon / RLE segmentation masks for traditional instruments (Đàn tranh, Đàn sến, Guitar, Trống, etc.).

Visual Evidence Export: Draws green bounding boxes and overlays red masks (cv2.addWeighted) per frame, saving images to backend/processed/<video_id>/frames/frame_XXXXXX.jpg and writing metadata.json.

### Model 3 - Concept Classification (\_infer_concepts):

Backbone: Frozen DINOv2 ViT-S/14 (facebookresearch) feature extractor + trained linear classifier head (classifier.pth).

Vocabulary: Maps labels using concept_vocab.json.

Output: predictions: [{ "concept": "<description>", "confidence": float }] filtered by threshold.

## 5. Data Flow

Attachment & Prompt Submission:

User selects a video in the composer, types a prompt, and submits (upload triggers only on submit).

Client calls POST /api/videos/upload (multipart/form-data) -> saves file to backend/storage/uploads/<video_id>.mp4.

OpenCV extracts duration, fps, and resolution -> updates storage/uploads/videos_meta.json.

Inference / Analysis:

Client calls POST /api/videos/{video_id}/analyze?frame_count=20&threshold=0.7.

Backend executes ai_pipeline.analyze() in a threadpool to prevent blocking the FastAPI event loop.

All 3 models run sequentially across frame_count uniformly sampled frames.

Sampled frames (with or without detections) are saved to backend/processed/<video_id>/frames/.

Response JSON structure:

```JSON
{
"video_id": "uuid",
"results": {
"audio": { "predicted_class_name": "...", "confidence": 0.95 },
"objects": { "counts": { ... }, "frames": [ { "frame_index": 0, "image": "frames/frame_000000.jpg", "detections": { ... } } ] },
"concepts": { "predictions": [ { "concept": "...", "confidence": 0.88 } ], "threshold": 0.7 }
}
}
```

Rendering & RAG Chat:

Frontend renders the user's message, displays analysis results, then calls POST /api/videos/{video_id}/chat to render the RAG response.

EvidenceGallery.tsx renders only when predictions is non-empty, displaying concept badges and a thumbnail strip loaded from /processed/<video_id>/frames/....

Clicking a thumbnail opens a Lightbox modal showing the enlarged frame and its detected objects/costumes.

Chat sends message history (user / model roles); RAG retrieves context using the user's query combined with the predicted audio display label.

## 6. Rules & Guidelines for Future Sessions

- Static Files & CORS:
  processed/ is mounted at both /processed and /static/processed in app/main.py. Always construct frame URLs using ${API_BASE_URL}/processed/${videoId}/${frame.image} (see getProcessedImageUrl()).

- Frontend UI Libraries:Use Tailwind CSS v4. New components must follow the conventions in frontend/src/components/ui/.AI UI elements must use shadcn/ui AI SDK components.Avoid adding external UI libraries when Lucide icons and native Tailwind suffice.

- Windows Sandbox Environment:Offline local npm run build may fail due to Google Fonts fetching; use npx tsc -p frontend/tsconfig.json --noEmit for safe type-checking.

- User's Rule:
  Backend functions must always declare explicit return types. Place shared types/interfaces used across pipelines in sharedInterface.
