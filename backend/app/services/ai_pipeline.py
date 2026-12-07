"""Inference pipeline coordinating Audio (MERT), Visual/Concept (DINOv2), and Object (Roboflow) models."""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import which
from typing import Any

import cv2
import numpy as np
import torch
import torchaudio as ta
from dotenv import load_dotenv
from PIL import Image
from torchvision import transforms

from app.config import (
    CLEANUP_RAW_FRAMES,
    PROCESSED_DIR,
    ROBOFLOW_MAX_WORKERS,
    WEIGHTS_DIR,
)
from app.schemas.shared_interface import (
    VISUAL_LABELS,
    AudioMetadata,
    ConceptMetadata,
    FrameMetadata,
    ObjectsMetadata,
    PersistedVideoMetadata,
    PipelineAnalysisResult,
    VisualClassifierMetadata,
)
from app.services.ai_models import (
    DINOv2Extractor,
    MERTAudioClassifier,
    VisualClassifierHead,
    build_label_maps,
)
from app.services.frame_annotator import draw_clothing_boxes, draw_object_masks
from app.services.scoring_service import build_and_save_rag_metadata

load_dotenv()

VISUAL_LABEL2IDX, VISUAL_IDX2LABEL = build_label_maps(VISUAL_LABELS)


class VideoInferencePipeline:
    """Thread-safe multimodal inference pipeline for Vietnamese performing arts videos."""

    def __init__(self) -> None:
        self.device_name = os.getenv("AI_DEVICE", "cuda" if self._cuda_available() else "cpu")
        self.device: torch.device = torch.device(self.device_name)
        self._loaded = False
        self._load_lock = threading.Lock()
        self._ffmpeg_dll_handle: Any = None
        self._roboflow_client: Any = None
        self._roboflow_lock = threading.Lock()

    @staticmethod
    def _cuda_available() -> bool:
        try:
            return torch.cuda.is_available()
        except ImportError:
            return False

    def ensure_loaded(self) -> None:
        """Lazily load all local PyTorch checkpoints once in a thread-safe manner."""
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            self._load_models()

    def _load_models(self) -> None:
        audio_path = Path(os.getenv("AUDIO_CHECKPOINT", str(WEIGHTS_DIR / "audio_module.pth")))
        visual_head_path = Path(
            os.getenv("VISUAL_HEAD_CHECKPOINT", str(WEIGHTS_DIR / "visual_classifier_head.pth"))
        )
        concept_head_path = Path(
            os.getenv(
                "CONCEPT_HEAD_CHECKPOINT",
                os.getenv("CONCEPT_CHECKPOINT", str(WEIGHTS_DIR / "concept_classifier_head.pth")),
            )
        )
        vocab_path = Path(os.getenv("CONCEPT_VOCAB", str(WEIGHTS_DIR / "concept_vocab.json")))

        missing = [
            str(path)
            for path in (audio_path, visual_head_path, concept_head_path, vocab_path)
            if not path.is_file()
        ]
        if missing:
            raise RuntimeError("Thiếu file mô hình: " + ", ".join(missing))

        self.device = torch.device(self.device_name)
        audio_module = torch.load(audio_path, map_location=self.device, weights_only=False)
        self.audio_label2idx, self.audio_idx2label = build_label_maps(audio_module["idx_to_label"])

        checkpoint_label2idx = audio_module.get("label_to_idx")
        if checkpoint_label2idx is not None:
            if not isinstance(checkpoint_label2idx, Mapping):
                raise TypeError("label_to_idx trong audio checkpoint phải là mapping")
            normalized_label2idx: dict[str, int] = {}
            for label, index in checkpoint_label2idx.items():
                if not isinstance(label, str) or not label.strip():
                    raise TypeError("Tên nhãn trong label_to_idx phải là chuỗi không rỗng")
                if isinstance(index, bool) or not isinstance(index, int):
                    raise TypeError(f"Index của nhãn {label!r} phải là số nguyên")
                normalized_label2idx[label] = index
            if normalized_label2idx != self.audio_label2idx:
                raise ValueError("label_to_idx và idx_to_label trong audio checkpoint không khớp")

        self.audio_model = MERTAudioClassifier(
            num_classes=len(self.audio_idx2label),
            device=self.device,
        )
        self.audio_model.load_state_dict(audio_module["state_dict"])
        self.audio_model.to(self.device).eval()

        with vocab_path.open(encoding="utf-8") as file:
            self.concepts = json.load(file)

        self.concept_vocab_id: list[str] = [item["concept_id"] for item in self.concepts]
        self.dino_extractor = DINOv2Extractor(device=self.device, size="S").eval()
        self.visual_label2idx = VISUAL_LABEL2IDX.copy()
        self.visual_idx2label = VISUAL_IDX2LABEL.copy()

        self.visual_model = VisualClassifierHead(
            num_class=len(self.visual_idx2label),
            input_dim=self.dino_extractor.output_dim,
            device=self.device,
        )
        self.visual_model.load_state_dict(
            torch.load(visual_head_path, map_location=self.device, weights_only=True)
        )
        self.visual_model.to(self.device).eval()

        self.concept_model = VisualClassifierHead(
            num_class=len(self.concept_vocab_id),
            input_dim=self.dino_extractor.output_dim,
            device=self.device,
        )
        self.concept_model.load_state_dict(
            torch.load(concept_head_path, map_location=self.device, weights_only=True)
        )
        self.concept_model.to(self.device).eval()

        self.image_transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        self._loaded = True

    def _get_roboflow_client(self, api_key: str) -> Any:
        if self._roboflow_client is not None:
            return self._roboflow_client
        with self._roboflow_lock:
            if self._roboflow_client is None:
                from inference_sdk import InferenceConfiguration, InferenceHTTPClient

                self._roboflow_client = InferenceHTTPClient(
                    api_url="https://serverless.roboflow.com",
                    api_key=api_key,
                ).configure(InferenceConfiguration(api_key_transport="header"))
        return self._roboflow_client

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
            frames: list[np.ndarray] = []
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

    def _ensure_windows_ffmpeg_dll(self) -> None:
        if os.name != "nt" or self._ffmpeg_dll_handle is not None or not hasattr(os, "add_dll_directory"):
            return
        dll_directory = os.getenv("FFMPEG_DLL_DIR")
        if not dll_directory:
            path_dirs = [Path(item.strip('"')) for item in os.environ.get("PATH", "").split(os.pathsep) if item]
            dll_directory = next(
                (str(folder) for folder in path_dirs if any(folder.glob("avcodec-*.dll"))),
                None,
            )
            if not dll_directory:
                ffmpeg_executable = Path(which(os.getenv("FFMPEG_PATH", "ffmpeg")) or "")
                if ffmpeg_executable.is_file() and any(ffmpeg_executable.parent.glob("avcodec-*.dll")):
                    dll_directory = str(ffmpeg_executable.parent)
        if dll_directory:
            self._ffmpeg_dll_handle = os.add_dll_directory(dll_directory)

    @torch.inference_mode()
    def _infer_audio(self, path: Path, batch_size: int = 8) -> AudioMetadata:
        self._ensure_windows_ffmpeg_dll()
        try:
            waveform, sample_rate = ta.load(str(path))
        except Exception as exc:
            raise RuntimeError(
                "Không thể đọc audio/video bằng torchaudio. Đảm bảo thư mục bin của FFmpeg "
                f"full-shared có trong PATH hoặc đặt FFMPEG_DLL_DIR: {exc}"
            ) from exc

        target_sr = 24000
        if sample_rate != target_sr:
            waveform = ta.functional.resample(waveform, sample_rate, target_sr)
        waveform = waveform.mean(dim=0)

        segment_samples = 15 * target_sr
        hop_samples = 10 * target_sr
        total_samples = waveform.shape[0]

        chunks: list[torch.Tensor] = []
        for start in range(0, total_samples, hop_samples):
            end = min(start + segment_samples, total_samples)
            chunk = waveform[start:end]
            if chunk.shape[0] < target_sr:
                break
            chunk = (chunk - chunk.mean()) / (chunk.std(unbiased=False) + 1e-7)
            if chunk.shape[0] < segment_samples:
                chunk = torch.nn.functional.pad(chunk, (0, segment_samples - chunk.shape[0]))
            chunks.append(chunk)

        if not chunks:
            raise RuntimeError("Audio quá ngắn để phân tích")

        probabilities: list[np.ndarray] = []
        for i in range(0, len(chunks), batch_size):
            batch = torch.stack(chunks[i : i + batch_size], dim=0).to(self.device)
            logits = self.audio_model(batch)
            probs = torch.softmax(logits, dim=1)
            probabilities.append(probs.cpu().numpy())

        mean_probs = np.mean(np.concatenate(probabilities, axis=0), axis=0)
        pred_idx = int(np.argmax(mean_probs))
        return {
            "predicted_class_index": pred_idx,
            "predicted_class_name": self.audio_idx2label[pred_idx],
            "confidence": float(mean_probs[pred_idx]),
            "result": [
                {"label": self.audio_idx2label[index], "confidence": float(probability)}
                for index, probability in enumerate(mean_probs.tolist())
            ],
        }

    @torch.inference_mode()
    def _extract_visual_features(self, frames: list[np.ndarray]) -> torch.Tensor:
        if not frames:
            raise RuntimeError("Không có frame để phân tích hình ảnh")
        transformed = [self.image_transform(Image.fromarray(frame)) for frame in frames]
        batch = torch.stack(transformed).to(self.device)
        return self.dino_extractor(batch)

    @torch.inference_mode()
    def _infer_visual_classifier(self, features: torch.Tensor) -> VisualClassifierMetadata:
        probabilities = torch.softmax(self.visual_model(features), dim=1)
        mean_probabilities = probabilities.mean(dim=0)
        confidence, predicted = mean_probabilities.max(dim=0)
        predicted_index = int(predicted.item())
        return {
            "pred_idx": predicted_index,
            "pred_label": self.visual_idx2label[predicted_index],
            "confidence": float(confidence.item()),
            "mean_preds": [
                {"label": self.visual_idx2label[index], "confidence": float(prob)}
                for index, prob in enumerate(mean_probabilities.tolist())
            ],
        }

    @torch.inference_mode()
    def _infer_concepts(self, features: torch.Tensor, threshold: float) -> ConceptMetadata:
        probs = torch.sigmoid(self.concept_model(features)).cpu().numpy()
        mean_probs = probs.mean(0)
        mean_probs_list = [
            {"concept_id": concept_id, "prob": float(prob)}
            for concept_id, prob in zip(self.concept_vocab_id, mean_probs)
        ]

        pred_tensor = torch.from_numpy(probs)
        # k is vary
        k = min(max(1, int(len(probs) * 0.25)), pred_tensor.size(0)) 
        topk_values_mean = torch.topk(pred_tensor, k=k, dim=0).values.mean(dim=0).cpu().numpy()
        topk_values_mean_list = [
            {"concept_id": concept_id, "prob": float(prob)}
            for concept_id, prob in zip(self.concept_vocab_id, topk_values_mean)
        ]
        positive_indices = np.where(topk_values_mean >= threshold)[0]
        positive_concepts = [self.concept_vocab_id[idx] for idx in positive_indices]

        return {
            "positive_prediction": positive_concepts,
            "mean_score": mean_probs_list,
            "topk_mean_score": topk_values_mean_list,
        }

    @staticmethod
    def _safe_video_id(video_id: str) -> str:
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(video_id)).strip("_")
        return safe_id or "video"

    @staticmethod
    def _workflow_predictions(result: dict[str, Any], output_key: str) -> list[dict[str, Any]]:
        output = result.get(output_key, {})
        predictions = output.get("predictions", [])
        return predictions if isinstance(predictions, list) else []

    def _process_single_frame_objects(
        self,
        frame_index: int,
        frame: np.ndarray,
        raws_dir: Path,
        frames_dir: Path,
        client: Any,
        workspace: str,
        workflow: str,
    ) -> tuple[FrameMetadata, list[str]]:
        filename = f"frame_{frame_index:06d}.jpg"
        raw_path = raws_dir / filename
        ok_raw = cv2.imwrite(
            str(raw_path),
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        if not ok_raw:
            raise RuntimeError(f"Không thể lưu raw frame: {raw_path}")

        response = client.run_workflow(
            workspace_name=workspace,
            workflow_id=workflow,
            images={"image": str(raw_path)},
            use_cache=False,
        )
        result = response[0] if isinstance(response, list) and response else response
        if not isinstance(result, dict):
            result = {}

        clothing_predictions = self._workflow_predictions(result, "trangphuc_output")
        object_predictions = self._workflow_predictions(result, "nhaccu_output")

        annotated = frame.copy()
        annotated, clothing_detections = draw_clothing_boxes(annotated, clothing_predictions)
        annotated, object_detections = draw_object_masks(annotated, object_predictions)

        out_path = frames_dir / filename
        saved = cv2.imwrite(
            str(out_path),
            cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        if not saved:
            raise RuntimeError(f"Không thể lưu ảnh đã xử lý: {out_path}")

        labels = [d["class"] for d in (clothing_detections + object_detections)]
        frame_meta: FrameMetadata = {
            "frame_index": frame_index,
            "image": f"frames/{filename}",
            "detections": {
                "clothing": clothing_detections,
                "objects": object_detections,
            },
        }
        return frame_meta, labels

    def _infer_objects(
        self,
        frames: list[np.ndarray],
        video_id: str,
        output_dir: str | Path | None = None,
    ) -> ObjectsMetadata:
        """Run Roboflow workflow across frames concurrently, annotate images, and return metadata."""
        api_key = os.getenv("ROBOFLOW_API_KEY")
        workspace = os.getenv("ROBOFLOW_WORKSPACE", "huy-le-2fltn")
        workflow = os.getenv(
            "ROBOFLOW_WORKFLOW",
            "trangphucvadaocu-vtrangphucvadaocu-2-yolov8s-t1-logic",
        )
        if not api_key:
            raise RuntimeError("Chưa cấu hình ROBOFLOW_API_KEY")

        safe_video_id = self._safe_video_id(video_id)
        base_dir = Path(output_dir) if output_dir is not None else PROCESSED_DIR
        video_dir = base_dir / safe_video_id
        frames_dir = video_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        raws_dir = video_dir / "raws"
        raws_dir.mkdir(parents=True, exist_ok=True)

        client = self._get_roboflow_client(api_key)
        valid_frames = [
            (idx, frame)
            for idx, frame in enumerate(frames)
            if frame is not None and frame.size > 0
        ]

        counts: dict[str, int] = {}
        frame_counts: dict[str, int] = {}
        frame_metadata: list[FrameMetadata] = []

        try:
            workers = min(ROBOFLOW_MAX_WORKERS, max(1, len(valid_frames)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        self._process_single_frame_objects,
                        idx,
                        frame,
                        raws_dir,
                        frames_dir,
                        client,
                        workspace,
                        workflow,
                    )
                    for idx, frame in valid_frames
                ]
                for future in futures:
                    meta, labels = future.result()
                    frame_metadata.append(meta)
                    for label in labels:
                        counts[label] = counts.get(label, 0) + 1
                    for label in set(labels):
                        frame_counts[label] = frame_counts.get(label, 0) + 1
        finally:
            if CLEANUP_RAW_FRAMES and raws_dir.exists():
                shutil.rmtree(raws_dir, ignore_errors=True)

        frame_metadata.sort(key=lambda item: item["frame_index"])
        return {
            "frames_analyzed": len(frame_metadata),
            "counts": counts,
            "frame_counts": frame_counts,
            "frames": frame_metadata,
        }

    def analyze(
        self,
        video_path: Path,
        frame_count: int = 20,
        threshold: float = 0.7,
        output_dir: str | Path | None = None,
        video_id: str | None = None,
    ) -> PipelineAnalysisResult:
        self.ensure_loaded()
        video_path = Path(video_path)
        frames = self._extract_frames(video_path, count=frame_count)

        resolved_video_id = video_id or video_path.stem
        safe_vid = self._safe_video_id(resolved_video_id)
        base_dir = Path(output_dir) if output_dir is not None else PROCESSED_DIR

        # Run audio inference concurrently with Roboflow object detection (mostly network I/O)
        with ThreadPoolExecutor(max_workers=2) as pool:
            audio_future = pool.submit(self._infer_audio, video_path, 8)
            objects_future = pool.submit(self._infer_objects, frames, safe_vid, base_dir)

            visual_features = self._extract_visual_features(frames)
            visual_result = self._infer_visual_classifier(visual_features)
            concepts_result = self._infer_concepts(visual_features, threshold=threshold)

            audio_result = audio_future.result()
            objects_result = objects_future.result()

        metadata_path = base_dir / safe_vid / "metadata.json"
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata: PersistedVideoMetadata = {
            "video_id": safe_vid,
            "audio": audio_result,
            "visual_classifier": visual_result,
            "concepts": concepts_result,
            "objects": objects_result,
        }
        try:
            metadata_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            print(f"Warning: Không thể ghi metadata.json: {exc}")

        try:
            build_and_save_rag_metadata(metadata, output_dir=base_dir / safe_vid)
        except Exception as exc:
            print(f"Warning: Không thể ghi rag_metadata.json: {exc}")

        return {
            "video_id": safe_vid,
            "audio": audio_result,
            "visual_classifier": visual_result,
            "objects": objects_result,
            "concepts": concepts_result,
        }


ai_pipeline = VideoInferencePipeline()
