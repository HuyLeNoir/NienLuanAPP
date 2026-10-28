"""Inference adapters for the three models described in PIPE.ipynb."""
import json
import os
from shutil import which
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from PIL import Image

from app.config import WEIGHTS_DIR


def load_dotenv() -> None:
    """Load simple KEY=VALUE entries from a local .env without extra dependencies."""
    env_file = Path(".env")
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        if separator and key.strip():
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            os.environ.setdefault(key.strip(), value)


class VideoInferencePipeline:
    def __init__(self) -> None:
        self.device = os.getenv("AI_DEVICE", "cuda" if self._cuda_available() else "cpu")
        self._loaded = False
        self._ffmpeg_dll_handle = None

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def _load_models(self) -> None:
        if self._loaded:
            return
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        import torchaudio
        from torchvision import transforms
        from torchvision.models import resnet18

        audio_path = Path(os.getenv("AUDIO_CHECKPOINT", str(WEIGHTS_DIR / "audio_resnet18_checkpoint.pth")))
        concept_path = Path(os.getenv("CONCEPT_CHECKPOINT", str(WEIGHTS_DIR / "classifier.pth")))
        vocab_path = Path(os.getenv("CONCEPT_VOCAB", str(WEIGHTS_DIR / "concept_vocab.json")))
        missing = [str(path) for path in (audio_path, concept_path, vocab_path) if not path.is_file()]
        if missing:
            raise RuntimeError("Thiếu file mô hình: " + ", ".join(missing))

        class AudioResNet18(nn.Module):
            def __init__(self, class_count: int):
                super().__init__()
                self.backbone = resnet18(weights=None)
                self.backbone.fc = nn.Linear(self.backbone.fc.in_features, class_count)

            def forward(self, value):
                if value.shape[1] == 1:
                    value = value.repeat(1, 3, 1, 1)
                return self.backbone(value)

        class ConceptClassifier(nn.Module):
            def __init__(self, class_count: int):
                super().__init__()
                self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
                for parameter in self.backbone.parameters():
                    parameter.requires_grad = False
                self.classifier = nn.Linear(self.backbone.num_features, class_count)

            def forward(self, value):
                with torch.no_grad():
                    value = self.backbone(value)
                return self.classifier(value)

        self.torch = torch
        self.functional = F
        self.torchaudio = torchaudio
        self.device = torch.device(self.device)
        audio_checkpoint = torch.load(audio_path, map_location="cpu", weights_only=False)
        self.audio_labels = audio_checkpoint["idx_to_label"]
        self.audio_model = AudioResNet18(len(audio_checkpoint["label_to_idx"]))
        self.audio_model.load_state_dict(audio_checkpoint["state_dict"])
        self.audio_model.to(self.device).eval()
        with vocab_path.open(encoding="utf-8") as file:
            self.concepts = json.load(file)
        self.concept_vocab = [item["concept_id"] for item in self.concepts]
        self.concept_model = ConceptClassifier(len(self.concept_vocab))
        self.concept_model.classifier.load_state_dict(torch.load(concept_path, map_location="cpu", weights_only=True))
        self.concept_model.to(self.device).eval()
        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        self._loaded = True

    @staticmethod
    def _extract_frames(video_path: Path, count: int = 20) -> list[np.ndarray]:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError("Không thể mở video để trích xuất frame")
        try:
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if total < 1:
                raise RuntimeError("Video không có frame hợp lệ")
            start, end = int(total * 0.1), int(total * 0.9)
            if end <= start:
                start, end = 0, total - 1
            frames = []
            for index in np.linspace(start, end, num=min(count, max(end - start + 1, 1)), dtype=int):
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = capture.read()
                if ok and frame is not None:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if not frames:
                raise RuntimeError("Không thể đọc frame từ video")
            return frames
        finally:
            capture.release()

    def _infer_audio(self, path: Path) -> dict[str, Any]:
        torch, ta = self.torch, self.torchaudio
        dll_directory = os.getenv("FFMPEG_DLL_DIR")
        if not dll_directory and os.name == "nt":
            # PATH may still point to a static/essentials ffmpeg.exe while the
            # full-shared build is installed elsewhere. Prefer the bin folder
            # that actually contains FFmpeg's shared libraries.
            path_dirs = [Path(item.strip('"')) for item in os.environ.get("PATH", "").split(os.pathsep) if item]
            dll_directory = next(
                (str(folder) for folder in path_dirs if any(folder.glob("avcodec-*.dll"))),
                None,
            )
            if not dll_directory:
                ffmpeg_executable = Path(which(os.getenv("FFMPEG_PATH", "ffmpeg")) or "")
                if ffmpeg_executable.is_file() and any(ffmpeg_executable.parent.glob("avcodec-*.dll")):
                    dll_directory = str(ffmpeg_executable.parent)
        try:
            if dll_directory and os.name == "nt" and hasattr(os, "add_dll_directory") and self._ffmpeg_dll_handle is None:
                # Keep the handle alive: deleting it immediately removes the DLL search path.
                self._ffmpeg_dll_handle = os.add_dll_directory(dll_directory)
            waveform, sample_rate = ta.load(str(path))
        except Exception as exc:
            raise RuntimeError(f"Không thể đọc audio/video bằng torchaudio. Đảm bảo thư mục bin của FFmpeg full-shared có trong PATH hoặc đặt FFMPEG_DLL_DIR: {exc}") from exc
        if sample_rate != 16000:
            waveform = ta.functional.resample(waveform, sample_rate, 16000)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        sample_rate = 16000
        mel_transform = ta.transforms.MelSpectrogram(sample_rate=16000, n_fft=512, win_length=400, hop_length=160, n_mels=88)
        db_transform = ta.transforms.AmplitudeToDB()
        chunk_size, hop = 10 * sample_rate, 5 * sample_rate
        if waveform.shape[1] < chunk_size:
            chunk_size, hop = waveform.shape[1], waveform.shape[1]
        probabilities, segments = [], []
        for start in range(0, waveform.shape[1], max(hop, 1)):
            end = min(start + chunk_size, waveform.shape[1])
            if end - start < sample_rate:
                break
            mel = db_transform(mel_transform(waveform[:, start:end])).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                probs = torch.softmax(self.audio_model(mel), dim=1).cpu().numpy()[0]
            probabilities.append(probs)
            segments.append({"start_time": round(start / sample_rate, 2), "end_time": round(end / sample_rate, 2), "probabilities": probs.tolist()})
            if end == waveform.shape[1]:
                break
        if not probabilities:
            raise RuntimeError("Audio trong video quá ngắn để phân tích")
        mean = np.mean(probabilities, axis=0)
        index = int(np.argmax(mean))
        return {"predicted_class_index": index, "predicted_class_name": self.audio_labels[index], "confidence": float(mean[index]), "mean_probabilities": mean.tolist(), "total_segments": len(segments), "segments": segments}

    def _infer_concepts(self, frames: list[np.ndarray]) -> dict[str, Any]:
        torch = self.torch
        batch = torch.stack([self.image_transform(Image.fromarray(frame)) for frame in frames]).to(self.device)
        with torch.inference_mode():
            probs = torch.sigmoid(self.concept_model(batch)).cpu()
        scores = torch.topk(probs, k=min(3, len(frames)), dim=0).values.mean(dim=0).numpy()
        
        return {"predictions": [{"concept": next((item["visual_description"] for item in self.concepts if item["concept_id"] == self.concept_vocab[i]), "Unknown"), "confidence": float(score)} for i, score in enumerate(scores) if score >= 0.7], "threshold": 0.7}

    def _infer_objects(self, frames: list[np.ndarray]) -> dict[str, Any]:
        from inference_sdk import InferenceConfiguration, InferenceHTTPClient

        api_key = os.getenv("ROBOFLOW_API_KEY")
        workspace = os.getenv("ROBOFLOW_WORKSPACE", "huy-le-2fltn")
        workflow = os.getenv("ROBOFLOW_WORKFLOW", "trangphucvadaocu-vtrangphucvadaocu-2-yolov8s-t1-logic")
        if not api_key:
            raise RuntimeError("Chưa cấu hình ROBOFLOW_API_KEY")
        client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=api_key).configure(
            InferenceConfiguration(api_key_transport="header")
        )
        detections, counts = [], {}
        for frame_index, frame in enumerate(frames):
            response = client.run_workflow(workspace_name=workspace, workflow_id=workflow, images={"image": frame}, use_cache=True)
            result = response[0] if isinstance(response, list) and response else response
            container = result.get("predictions", {}) if isinstance(result, dict) else {}
            boxes = container.get("predictions", []) if isinstance(container, dict) else container
            for box in boxes or []:
                label = box.get("class", "unknown")
                counts[label] = counts.get(label, 0) + 1
                detections.append({"frame_index": frame_index, "class": label, "confidence": float(box.get("confidence", 0))})
        return {"counts": counts, "detections": detections, "frames_analyzed": len(frames)}

    def analyze(self, video_path: Path) -> dict[str, Any]:
        frames = self._extract_frames(video_path)
        self._load_models()
        return {"audio": self._infer_audio(video_path), "objects": self._infer_objects(frames), "concepts": self._infer_concepts(frames)}

load_dotenv()
ai_pipeline = VideoInferencePipeline()
