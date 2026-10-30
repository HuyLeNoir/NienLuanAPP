"""Inference adapters for the three models described in PIPE.ipynb."""
import json
import os
import re
from dotenv import load_dotenv
from shutil import which
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from app.config import WEIGHTS_DIR


# class VideoInferencePipeline:
#     def __init__(self) -> None:
#         self.device = os.getenv("AI_DEVICE", "cuda" if self._cuda_available() else "cpu")
#         self._loaded = False
#         self._ffmpeg_dll_handle = None

#     @staticmethod
#     def _cuda_available() -> bool:
#         try:
#             import torch
#             return torch.cuda.is_available()
#         except ImportError:
#             return False

#     def _load_models(self) -> None:
#         if self._loaded:
#             return
#         import torch
#         import torch.nn as nn
#         import torch.nn.functional as F
#         import torchaudio
#         from torchvision import transforms
#         from torchvision.models import resnet18

#         audio_path = Path(os.getenv("AUDIO_CHECKPOINT", str(WEIGHTS_DIR / "audio_resnet18_checkpoint.pth")))
#         concept_path = Path(os.getenv("CONCEPT_CHECKPOINT", str(WEIGHTS_DIR / "classifier.pth")))
#         vocab_path = Path(os.getenv("CONCEPT_VOCAB", str(WEIGHTS_DIR / "concept_vocab.json")))
#         missing = [str(path) for path in (audio_path, concept_path, vocab_path) if not path.is_file()]
#         if missing:
#             raise RuntimeError("Thiếu file mô hình: " + ", ".join(missing))

#         class AudioResNet18(nn.Module):
#             def __init__(self, class_count: int):
#                 super().__init__()
#                 self.backbone = resnet18(weights=None)
#                 self.backbone.fc = nn.Linear(self.backbone.fc.in_features, class_count)

#             def forward(self, value):
#                 if value.shape[1] == 1:
#                     value = value.repeat(1, 3, 1, 1)
#                 return self.backbone(value)

#         class ConceptClassifier(nn.Module):
#             def __init__(self, class_count: int):
#                 super().__init__()
#                 self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
#                 for parameter in self.backbone.parameters():
#                     parameter.requires_grad = False
#                 self.classifier = nn.Linear(self.backbone.num_features, class_count)

#             def forward(self, value):
#                 with torch.no_grad():
#                     value = self.backbone(value)
#                 return self.classifier(value)

#         self.torch = torch
#         self.functional = F
#         self.torchaudio = torchaudio
#         self.device = torch.device(self.device)
#         audio_checkpoint = torch.load(audio_path, map_location="cpu", weights_only=False)
#         self.audio_labels = audio_checkpoint["idx_to_label"]
#         self.audio_model = AudioResNet18(len(audio_checkpoint["label_to_idx"]))
#         self.audio_model.load_state_dict(audio_checkpoint["state_dict"])
#         self.audio_model.to(self.device).eval()
#         with vocab_path.open(encoding="utf-8") as file:
#             self.concepts = json.load(file)
#         self.concept_vocab = [item["concept_id"] for item in self.concepts]
#         self.concept_model = ConceptClassifier(len(self.concept_vocab))
#         self.concept_model.classifier.load_state_dict(torch.load(concept_path, map_location="cpu", weights_only=True))
#         self.concept_model.to(self.device).eval()
#         self.image_transform = transforms.Compose([
#             transforms.Resize((224, 224)), transforms.ToTensor(),
#             transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
#         ])
#         self._loaded = True

#     @staticmethod
#     def _extract_frames(video_path: Path, count: int = 20) -> list[np.ndarray]:
#         capture = cv2.VideoCapture(str(video_path))
#         if not capture.isOpened():
#             raise RuntimeError("Không thể mở video để trích xuất frame")
#         try:
#             total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
#             if total < 1:
#                 raise RuntimeError("Video không có frame hợp lệ")
#             start, end = int(total * 0.1), int(total * 0.9)
#             if end <= start:
#                 start, end = 0, total - 1
#             frames = []
#             for index in np.linspace(start, end, num=min(count, max(end - start + 1, 1)), dtype=int):
#                 capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
#                 ok, frame = capture.read()
#                 if ok and frame is not None:
#                     frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
#             if not frames:
#                 raise RuntimeError("Không thể đọc frame từ video")
#             return frames
#         finally:
#             capture.release()

#     def _infer_audio(self, path: Path) -> dict[str, Any]:
#         torch, ta = self.torch, self.torchaudio
#         dll_directory = os.getenv("FFMPEG_DLL_DIR")
#         if not dll_directory and os.name == "nt":
#             # PATH may still point to a static/essentials ffmpeg.exe while the
#             # full-shared build is installed elsewhere. Prefer the bin folder
#             # that actually contains FFmpeg's shared libraries.
#             path_dirs = [Path(item.strip('"')) for item in os.environ.get("PATH", "").split(os.pathsep) if item]
#             dll_directory = next(
#                 (str(folder) for folder in path_dirs if any(folder.glob("avcodec-*.dll"))),
#                 None,
#             )
#             if not dll_directory:
#                 ffmpeg_executable = Path(which(os.getenv("FFMPEG_PATH", "ffmpeg")) or "")
#                 if ffmpeg_executable.is_file() and any(ffmpeg_executable.parent.glob("avcodec-*.dll")):
#                     dll_directory = str(ffmpeg_executable.parent)
#         try:
#             if dll_directory and os.name == "nt" and hasattr(os, "add_dll_directory") and self._ffmpeg_dll_handle is None:
#                 # Keep the handle alive: deleting it immediately removes the DLL search path.
#                 self._ffmpeg_dll_handle = os.add_dll_directory(dll_directory)
#             waveform, sample_rate = ta.load(str(path))
#         except Exception as exc:
#             raise RuntimeError(f"Không thể đọc audio/video bằng torchaudio. Đảm bảo thư mục bin của FFmpeg full-shared có trong PATH hoặc đặt FFMPEG_DLL_DIR: {exc}") from exc
#         if sample_rate != 16000:
#             waveform = ta.functional.resample(waveform, sample_rate, 16000)
#         if waveform.shape[0] > 1:
#             waveform = waveform.mean(dim=0, keepdim=True)
#         sample_rate = 16000
#         mel_transform = ta.transforms.MelSpectrogram(sample_rate=16000, n_fft=512, win_length=400, hop_length=160, n_mels=88)
#         db_transform = ta.transforms.AmplitudeToDB()
#         chunk_size, hop = 10 * sample_rate, 5 * sample_rate
#         if waveform.shape[1] < chunk_size:
#             chunk_size, hop = waveform.shape[1], waveform.shape[1]
#         probabilities, segments = [], []
#         for start in range(0, waveform.shape[1], max(hop, 1)):
#             end = min(start + chunk_size, waveform.shape[1])
#             if end - start < sample_rate:
#                 break
#             mel = db_transform(mel_transform(waveform[:, start:end])).unsqueeze(0).to(self.device)
#             with torch.inference_mode():
#                 probs = torch.softmax(self.audio_model(mel), dim=1).cpu().numpy()[0]
#             probabilities.append(probs)
#             segments.append({"start_time": round(start / sample_rate, 2), "end_time": round(end / sample_rate, 2), "probabilities": probs.tolist()})
#             if end == waveform.shape[1]:
#                 break
#         if not probabilities:
#             raise RuntimeError("Audio trong video quá ngắn để phân tích")
#         mean = np.mean(probabilities, axis=0)
#         index = int(np.argmax(mean))
#         return {"predicted_class_index": index, "predicted_class_name": self.audio_labels[index], "confidence": float(mean[index]), "mean_probabilities": mean.tolist(), "total_segments": len(segments)}

    
    
#     def _infer_concepts(self, frames: list[np.ndarray], threshold: float) -> dict[str, Any]:
#         torch = self.torch
#         batch = torch.stack([self.image_transform(Image.fromarray(frame)) for frame in frames]).to(self.device)
#         with torch.inference_mode():
#             probs = torch.sigmoid(self.concept_model(batch)).cpu()
#         scores = torch.topk(probs, k=min(3, len(frames)), dim=0).values.mean(dim=0).numpy()
        
#         return {"predictions": [{"concept": next((item["visual_description"] for item in self.concepts if item["concept_id"] == self.concept_vocab[i]), "Unknown"), "confidence": float(score)} for i, score in enumerate(scores) if score >= threshold], "threshold": threshold}

#     def _infer_objects(self, frames: list[np.ndarray], threshold: float = 0.5) -> dict[str, Any]:
#         from inference_sdk import InferenceConfiguration, InferenceHTTPClient

#         api_key = os.getenv("ROBOFLOW_API_KEY")
#         workspace = os.getenv("ROBOFLOW_WORKSPACE", "huy-le-2fltn")
#         workflow = os.getenv("ROBOFLOW_WORKFLOW", "trangphucvadaocu-vtrangphucvadaocu-2-yolov8s-t1-logic")
#         if not api_key:
#             raise RuntimeError("Chưa cấu hình ROBOFLOW_API_KEY")
#         client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=api_key).configure(
#             InferenceConfiguration(api_key_transport="header")
#         )
#         detections, counts = [], {}
#         for frame_index, frame in enumerate(frames):
#             response = client.run_workflow(workspace_name=workspace, workflow_id=workflow, images={"image": frame}, use_cache=True)
#             result = response[0] if isinstance(response, list) and response else response
#             container = result.get("predictions", {}) if isinstance(result, dict) else {}
#             boxes = container.get("predictions", []) if isinstance(container, dict) else container
#             for box in boxes or []:
#                 label = box.get("class", "unknown")
#                 counts[label] = counts.get(label, 0) + 1
#                 detections.append({"frame_index": frame_index, "class": label, "confidence": float(box.get("confidence", 0))})
#         return {"counts": counts, "frames_analyzed": len(frames)}

#     def analyze(self, video_path: Path, frame_count=20, threshold=0.7) -> dict[str, Any]:
#         frames = self._extract_frames(video_path, count=frame_count)
#         self._load_models()
#         return {"audio": self._infer_audio(video_path), "objects": self._infer_objects(frames, threshold), "concepts": self._infer_concepts(frames, threshold=threshold)}


label2color = {
    "den_long": (230, 50, 30),                 # Đỏ đèn lồng
    "fan": (245, 222, 179),                    # Màu quạt giấy (Wheat)
    "non_quai_thau": (210, 180, 140),          # Màu nón quai thao (Tan)
    "trangphuc_aobaba": (80, 100, 120),          # Xanh áo bà ba truyền thống
    "trangphuc_cungdinh_nam": (180, 20, 30),     # Đỏ hoàng gia nam
    "trangphuc_cungdinh_nam_2": (212, 175, 55),  # Vàng hoàng gia nam
    "trangphuc_cungdinh_vucong": (255, 105, 180), # Hồng vũ công cung đình
    "trangphuc_cungdinh_vucong_2": (255, 215, 0), # Vàng ánh kim vũ công
    "trangphuc_namhatxoan": (139, 69, 19),       # Nâu đất hát xoan
    "trangphuc_quanho_nu": (0, 128, 128),        # Xanh mớ ba quan họ nữ (Teal)
    "trangphuc_taynguyen": (165, 42, 42),        # Đỏ thổ cẩm Tây Nguyên
    "cong_chieng": (218, 165, 32),               # Vàng đồng cồng chiêng
    "dan_bau": (139, 90, 43),                    # Gỗ đàn bầu
    "dan_co": (120, 66, 18),                     # Gỗ đàn cò
    "dan_day": (160, 82, 45),                    # Gỗ đàn đáy
    "dan_nguyet": (205, 133, 63),                # Gỗ đàn nguyệt (Peru)
    "dan_sen": (222, 184, 135),                  # Gỗ sáng đàn sen (BurlyWood)
    "dan_tranh": (244, 164, 96),                 # Gỗ đàn tranh (SandyBrown)
    "dan_ty_ba": (110, 38, 14),                  # Gỗ đàn tỳ bà sẫm màu
    "guitar": (210, 105, 30),                    # Màu gỗ guitar (Chocolate)
    "trong_quan": (139, 0, 0)                    # Đỏ sẫm thân trống quân
}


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

    @staticmethod
    def _get_color(label: str, default: tuple = (0, 200, 0)) -> tuple:
        # Normalize label: strip whitespace, lowercase truoc khi lookup dict
        normalized = label.strip().lower()
        color = label2color.get(normalized)
        if color is None:
            # Partial match fallback khi prefix/suffix khac nhau
            for key, val in label2color.items():
                if key in normalized or normalized in key:
                    color = val
                    break
        return color if color is not None else default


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
        return {"predicted_class_index": index, "predicted_class_name": self.audio_labels[index], "confidence": float(mean[index]), "mean_probabilities": mean.tolist(), "total_segments": len(segments)}

    
    
    def _infer_concepts(self, frames: list[np.ndarray], threshold: float) -> dict[str, Any]:
        torch = self.torch
        batch = torch.stack([self.image_transform(Image.fromarray(frame)) for frame in frames]).to(self.device)
        with torch.inference_mode():
            probs = torch.sigmoid(self.concept_model(batch)).cpu()
        scores = torch.topk(probs, k=min(3, len(frames)), dim=0).values.mean(dim=0).numpy()
        
        return {"predictions": [{"concept": next((item["visual_description"] for item in self.concepts if item["concept_id"] == self.concept_vocab[i]), "Unknown"), "confidence": float(score)} for i, score in enumerate(scores) if score >= threshold], "threshold": threshold}

    @staticmethod
    def _safe_video_id(video_id: str) -> str:
        """Keep the identifier filesystem-safe."""
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(video_id)).strip("_")
        return safe_id or "video"

    @staticmethod
    def _workflow_predictions(result: dict, output_key: str) -> list[dict]:
        """Read predictions from one named workflow output."""
        output = result.get(output_key, {})
        predictions = output.get("predictions", [])
        return predictions if isinstance(predictions, list) else []

    @staticmethod
    def _bbox_from_prediction(box: dict, image_width: int, image_height: int) -> list[int]:
        """Convert Roboflow center-x/center-y/width/height to xyxy."""
        x = float(box.get("x", 0))
        y = float(box.get("y", 0))
        width = float(box.get("width", 0))
        height = float(box.get("height", 0))

        x1 = max(0, min(image_width - 1, int(round(x - width / 2))))
        y1 = max(0, min(image_height - 1, int(round(y - height / 2))))
        x2 = max(0, min(image_width - 1, int(round(x + width / 2))))
        y2 = max(0, min(image_height - 1, int(round(y + height / 2))))
        return [x1, y1, x2, y2]

    @staticmethod
    def _decode_rle_mask(rle: dict, image_shape: tuple[int, int]) -> np.ndarray:
        """Decode Roboflow's COCO-compressed RLE into an HxW boolean mask."""
        if not isinstance(rle, dict) or "counts" not in rle or "size" not in rle:
            raise ValueError("RLE mask không hợp lệ")

        encoded_rle = dict(rle)
        if isinstance(encoded_rle["counts"], str):
            encoded_rle["counts"] = encoded_rle["counts"].encode("utf-8")

        mask = mask_utils.decode(encoded_rle)
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        height, width = image_shape
        if mask.shape != (height, width):
            raise ValueError(
                f"Kích thước mask {mask.shape} không khớp ảnh {(height, width)}"
            )
        return mask.astype(bool)

    def _draw_clothing_boxes(
        self,
        image: np.ndarray,
        predictions: list[dict],
    ) -> tuple[np.ndarray, list[dict]]:
        """Draw clothing bounding boxes. Input/output image is RGB."""
        height, width = image.shape[:2]
        detections = []

        for box in predictions:
            confidence = float(box.get("confidence", 0.0))

            label = str(box.get("class", "unknown"))
            bbox = self._bbox_from_prediction(box, width, height)
            x1, y1, x2, y2 = bbox

            # OpenCV is drawing on an RGB array here.
            color = self._get_color(label, default=(0, 0, 255))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                image,
                f"{label} {confidence:.2f}",
                (x1, max(y1 - 8, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

            detections.append({
                "class": label,
                "confidence": confidence,
                "bbox": bbox,
                "detection_id": box.get("detection_id"),
            })

        return image, detections

    def _draw_object_masks(
        self,
        image: np.ndarray,
        predictions: list[dict],
        alpha: float = 0.40,
    ) -> tuple[np.ndarray, list[dict]]:
        """Overlay instrument segmentation masks using custom class-based RGB colors. Input/output image is RGB."""
        height, width = image.shape[:2]
        detections = []

        for box in predictions:
            confidence = float(box.get("confidence", 0.0))
            label = str(box.get("class", "unknown"))
            
            # Lấy màu từ dictionary, nếu nhãn không có sẵn thì mặc định là màu trắng (255, 255, 255)
            rgb_color = self._get_color(label, default=(0, 255, 0))
            color_np = np.array(rgb_color, dtype=np.float32)

            rle = box.get("rle_mask")
            if not rle:
                # Keep the detection metadata even if this prediction has no mask.
                bbox = self._bbox_from_prediction(box, width, height)
                detections.append({
                    "class": label,
                    "confidence": confidence,
                    "bbox": bbox,
                    "has_mask": False,
                    "detection_id": box.get("detection_id"),
                })
                continue

            try:
                binary_mask = self._decode_rle_mask(rle, (height, width))
            except Exception as exc:
                # Do not fail the whole video because one mask is malformed.
                print(f"Không decode được mask của {label}: {exc}")
                bbox = self._bbox_from_prediction(box, width, height)
                detections.append({
                    "class": label,
                    "confidence": confidence,
                    "bbox": bbox,
                    "has_mask": False,
                    "mask_error": str(exc),
                    "detection_id": box.get("detection_id"),
                })
                continue

            # Blend pixels belonging to the mask using class-specific color
            pixels = image[binary_mask].astype(np.float32)
            image[binary_mask] = (
                pixels * (1.0 - alpha) + color_np * alpha
            ).clip(0, 255).astype(np.uint8)

            contours, _ = cv2.findContours(
                binary_mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            cv2.drawContours(image, contours, -1, rgb_color, 2)

            bbox = self._bbox_from_prediction(box, width, height)
            x1, y1, _, _ = bbox
            cv2.putText(
                image,
                f"{label} {confidence:.2f}",
                (x1, max(y1 - 8, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                rgb_color,
                2,
                cv2.LINE_AA,
            )

            detections.append({
                "class": label,
                "confidence": confidence,
                "bbox": bbox,
                "has_mask": True,
                "detection_id": box.get("detection_id"),
            })

        return image, detections

    def _infer_objects(
        self,
        frames: list[np.ndarray],
        video_id: str,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Run the Roboflow workflow, annotate each frame, save it under
        processed/<video_id>/frames/, and write metadata.json.

        Frames are RGB arrays because _extract_frames converts BGR to RGB.
        """
        from inference_sdk import InferenceConfiguration, InferenceHTTPClient

        api_key = os.getenv("ROBOFLOW_API_KEY")
        workspace = os.getenv("ROBOFLOW_WORKSPACE", "huy-le-2fltn")
        workflow = os.getenv(
            "ROBOFLOW_WORKFLOW",
            "trangphucvadaocu-vtrangphucvadaocu-2-yolov8s-t1-logic",
        )
        if not api_key:
            raise RuntimeError("Chưa cấu hình ROBOFLOW_API_KEY")

        safe_video_id = self._safe_video_id(video_id)
        base_dir = Path(output_dir or os.getenv("PROCESSED_DIR", "processed"))
        video_dir = base_dir / safe_video_id
        frames_dir = video_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        raws_dir = video_dir / "raws"
        raws_dir.mkdir(parents=True, exist_ok=True)

        client = InferenceHTTPClient(
            api_url="https://serverless.roboflow.com",
            api_key=api_key,
        ).configure(
            InferenceConfiguration(api_key_transport="header")
        )

        counts: dict[str, int] = {}
        frame_metadata = []

        for frame_index, frame in enumerate(frames):

            if frame is None or frame.size == 0:
                continue
            
            filename = f"frame_{frame_index:06d}.jpg"
            image_path = raws_dir / filename

            # cv2.imwrite expects BGR, while the pipeline stores RGB frames.
            saved = cv2.imwrite(
                str(image_path),
                cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )

            response = client.run_workflow(
                workspace_name=workspace,
                workflow_id=workflow,
                images={"image": str(image_path)},
                use_cache=False,
            )
            result = response[0] if isinstance(response, list) and response else response        


            # These keys match the actual workflow output supplied:
            # trangphuc_output.predictions and nhaccu_output.predictions.
            clothing_predictions = self._workflow_predictions(
                result, "trangphuc_output"
            )
            object_predictions = self._workflow_predictions(
                result, "nhaccu_output"
            )

            annotated = frame.copy()
            annotated, clothing_detections = self._draw_clothing_boxes(
                annotated, clothing_predictions
            )
            annotated, object_detections = self._draw_object_masks(
                annotated, object_predictions
            )

            for detection in clothing_detections + object_detections:
                label = detection["class"]
                counts[label] = counts.get(label, 0) + 1

            image_path = frames_dir / filename

            # cv2.imwrite expects BGR, while the pipeline stores RGB frames.
            saved = cv2.imwrite(
                str(image_path),
                cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
            if not saved:
                raise RuntimeError(f"Không thể lưu ảnh đã xử lý: {image_path}")

            frame_metadata.append({
                "frame_index": frame_index,
                "image": f"frames/{filename}",
                "detections": {
                    "clothing": clothing_detections,
                    "objects": object_detections,
                },
            })

        metadata = {
            "object": {
                "frames_analyzed": len(frame_metadata),
                "counts": counts,
                "frames": frame_metadata,
            }
        }

        metadata_path = video_dir / "metadata.json"
        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)

        return {
            **metadata["object"],
            "metadata_path": str(metadata_path),
            "output_dir": str(video_dir),
        }

    def analyze(
        self,
        video_path: Path,
        frame_count: int = 20,
        threshold: float = 0.7,
        output_dir: str | Path | None = None,
        video_id: str | None = None,
    ) -> dict[str, Any]:
        video_path = Path(video_path)
        frames = self._extract_frames(video_path, count=frame_count)
        self._load_models()

        resolved_video_id = video_id or video_path.stem

        audio_result = self._infer_audio(video_path)
        objects_result = self._infer_objects(
            frames,
            video_id=resolved_video_id,
            output_dir=output_dir,
        )
        concepts_result = self._infer_concepts(
            frames,
            threshold=threshold,
        )

        # Cập nhật metadata.json: ghi thêm audio và concepts vào file đã tạo bởi _infer_objects
        safe_vid = self._safe_video_id(resolved_video_id)
        base_dir = Path(output_dir or os.getenv("PROCESSED_DIR", "processed"))
        metadata_path = base_dir / safe_vid / "metadata.json"
        if metadata_path.exists():
            try:
                with metadata_path.open("r", encoding="utf-8") as f:
                    existing_meta = json.load(f)
                existing_meta["video_id"] = safe_vid
                existing_meta["audio"] = audio_result
                existing_meta["concepts"] = concepts_result
                with metadata_path.open("w", encoding="utf-8") as f:
                    json.dump(existing_meta, f, ensure_ascii=False, indent=2)
            except Exception as exc:
                print(f"Warning: Không thể cập nhật metadata.json với audio/concepts: {exc}")

        return {
            "video_id": safe_vid,
            "audio": audio_result,
            "objects": objects_result,
            "concepts": concepts_result,
        }
load_dotenv()
ai_pipeline = VideoInferencePipeline()
