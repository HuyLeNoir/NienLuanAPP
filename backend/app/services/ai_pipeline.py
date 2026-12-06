"""Inference adapters for the three models described in PIPE.ipynb."""
import json
import os
import re
from collections.abc import Mapping, Sequence
from dotenv import load_dotenv
from shutil import which
from pathlib import Path
from typing import Any, NotRequired, TypedDict
import cv2
import threading
import numpy as np
from PIL import Image
from transformers import AutoModel
from pycocotools import mask as mask_utils
from app.config import WEIGHTS_DIR
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio as ta
from torchvision import transforms
from torchvision.models import resnet18

VISUAL_LABELS = (
    "DonCaTaiTu",
    "HatXoan",
    "NhaNhacCungDinhHue",
    "CongChiengTayNguyen",
    "QuanHoBacNinh",
    "CaTru",
)


def _build_label_maps(
    labels: Sequence[str] | Mapping[int | str, str],
) -> tuple[dict[str, int], dict[int, str]]:
    if isinstance(labels, Mapping):
        idx2label: dict[int, str] = {}
        for raw_index, label in labels.items():
            if isinstance(raw_index, bool) or not isinstance(raw_index, (int, str)):
                raise TypeError(f"Chỉ số nhãn phải là số nguyên: {raw_index!r}")
            try:
                index = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Chỉ số nhãn không hợp lệ: {raw_index!r}") from exc
            if index in idx2label:
                raise ValueError(f"Chỉ số nhãn bị trùng sau chuẩn hóa: {index}")
            idx2label[index] = label
    elif isinstance(labels, Sequence) and not isinstance(labels, (str, bytes)):
        idx2label = dict(enumerate(labels))
    else:
        raise TypeError("Danh sách nhãn phải là sequence hoặc mapping từ index sang label")

    if not idx2label or set(idx2label) != set(range(len(idx2label))):
        raise ValueError("Index nhãn phải liên tục và bắt đầu từ 0")
    if any(not isinstance(label, str) or not label.strip() for label in idx2label.values()):
        raise ValueError("Tên nhãn phải là chuỗi không rỗng")
    if len(set(idx2label.values())) != len(idx2label):
        raise ValueError("Tên nhãn không được trùng lặp")

    label2idx = {label: index for index, label in idx2label.items()}
    return label2idx, idx2label


VISUAL_LABEL2IDX, VISUAL_IDX2LABEL = _build_label_maps(VISUAL_LABELS)


class FullResultRecord(TypedDict):
    label: str
    confidence: float


class AudioMetadata(TypedDict):
    predicted_class_index: int
    predicted_class_name: str
    confidence: float
    result: list[FullResultRecord]


class VisualClassifierMetadata(TypedDict):
    pred_idx: int
    pred_label: str
    confidence: float
    mean_preds: list[FullResultRecord]


class ConceptScoreMetadata(TypedDict):
    concept_id: str
    prob: float


class ConceptMetadata(TypedDict):
    positive_prediction: list[str]
    mean_score: list[ConceptScoreMetadata]
    topk_mean_score: list[ConceptScoreMetadata]


DetectionMetadata = TypedDict(
    "DetectionMetadata",
    {
        "class": str,
        "confidence": float,
        "bbox": list[int],
        "has_mask": NotRequired[bool],
        "mask_error": NotRequired[str],
        "detection_id": NotRequired[str | int | None],
    },
)


class FrameDetectionsMetadata(TypedDict):
    clothing: list[DetectionMetadata]
    objects: list[DetectionMetadata]


class FrameMetadata(TypedDict):
    frame_index: int
    image: str
    detections: FrameDetectionsMetadata


class ObjectsMetadata(TypedDict):
    frames_analyzed: int
    counts: dict[str, int]
    frames: list[FrameMetadata]


class PersistedVideoMetadata(TypedDict):
    video_id: str
    audio: AudioMetadata
    visual_classifier: VisualClassifierMetadata
    concepts: ConceptMetadata
    object: ObjectsMetadata


class PipelineAnalysisResult(TypedDict):
    video_id: str
    audio: AudioMetadata
    visual_classifier: VisualClassifierMetadata
    objects: ObjectsMetadata
    concepts: ConceptMetadata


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
    "trangphuc_namhatxoan2": (205, 133, 63),      #Nam hat xoan mac do den
    "ttrangphuc_nuhatxoan": (0, 128, 0),        # ao dai nu hat xoan mau nau dat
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

class AudioClassifier(nn.Module):
    """
    Input : [B, num_layers, hidden]  (đặc trưng đã mean theo thời gian)
    - Weighted sum các layer của MERT (trọng số học được, softmax)
    - LayerNorm -> Dropout -> Linear(hidden, num_classes)
    """
    def __init__(self, num_layers=7, hidden=768, num_classes=6, dropout=0.1):  # 7 layers thay vì 12
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        w = torch.softmax(self.layer_logits, dim=0)
        x = (x * w[None, :, None]).sum(dim=1)        # [B, D]
        return self.fc(self.dropout(self.norm(x)))

class MERTLayerExtractorV0:
    """Trích xuất hidden states thủ công từ layer 6-12 bằng forward hooks"""

    def __init__(self, mert, layer_indices=range(5, 12)):  # 0-indexed: layer 6-12
        self.mert = mert
        self.layer_indices = list(layer_indices)
        self.hidden_states = {}
        self.hooks = []
        self._register_hooks()

    def _hook_fn(self, layer_idx):
        def hook(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            self.hidden_states[layer_idx] = hidden.detach()
        return hook

    def _register_hooks(self):
        # Giả định structure: mert.encoder.layer[i]
        # Nếu MERT dùng tên khác, điều chỉnh ở đây
        for idx in self.layer_indices:
            layer = self.mert.encoder.layers[idx]
            self.hooks.append(layer.register_forward_hook(self._hook_fn(idx)))

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    @torch.no_grad()
    def extract(self, wav):
        """Trả về tensor [B, num_layers, T, D]"""
        self.hidden_states.clear()
        _ = self.mert(wav)  # Forward, hooks capture hidden states

        # Kiểm tra đủ layers
        if len(self.hidden_states) != len(self.layer_indices):
            raise RuntimeError(
                f"Chỉ bắt được {len(self.hidden_states)}/{len(self.layer_indices)} layers. "
                f"Thiếu: {set(self.layer_indices) - set(self.hidden_states.keys())}"
            )

        # Stack theo thứ tự layer indices
        hs_list = [self.hidden_states[idx] for idx in self.layer_indices]
        return torch.stack(hs_list, dim=1)  # [B, L, T, D]

class MERTLayerExtractor:
    """Trích xuất hidden states của các layer chỉ định bằng forward hook cục bộ.

    Không giữ trạng thái giữa các lần gọi nên an toàn khi nhiều request chạy song song.
    """

    def __init__(self, mert, layer_indices=range(5, 12)):  # 0-indexed: layer 6-12
        self.mert = mert
        self.layer_indices = list(layer_indices)
        self._lock = threading.Lock() 

    @torch.no_grad()
    def extract(self, wav):
        """wav: [B, T] -> tensor [B, num_layers, T', D]"""
        store: dict[int, torch.Tensor] = {}
        hooks = []

        def make_hook(idx):
            def hook(module, inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                store[idx] = hidden.detach()
            return hook

        with self._lock:
            try:
                for idx in self.layer_indices:
                    layer = self.mert.encoder.layers[idx]
                    hooks.append(layer.register_forward_hook(make_hook(idx)))
                self.mert(wav)
            finally:
                for h in hooks:
                    h.remove()

        missing = set(self.layer_indices) - set(store)
        if missing:
            raise RuntimeError(
                f"Chỉ bắt được {len(store)}/{len(self.layer_indices)} layers. Thiếu: {sorted(missing)}"
            )

        return torch.stack([store[i] for i in self.layer_indices], dim=1)

class MERTAudioClassifier(nn.Module):
    """waveform [B, T] -> MERT (đóng băng) -> extract layer 6-12 -> mean theo thời gian -> AudioClassifier -> logits [B, 6]"""
    def __init__(self, mert_name="m-a-p/MERT-v1-95M",num_classes=6, device='cpu'):
        super().__init__()
        self.mert = AutoModel.from_pretrained(mert_name, trust_remote_code=True)
        for p in self.mert.parameters():
            p.requires_grad = False

        # Khởi tạo extractor cho layer 6-12
        self.extractor = MERTLayerExtractor(self.mert, layer_indices=range(5, 12))

        n_layers = 7  # Layer 6-12
        hidden = self.mert.config.hidden_size
        self.classifier = AudioClassifier(n_layers, hidden, num_classes)
        self.to(device).eval()

    @torch.no_grad()
    def forward(self, wav):
        hs = self.extractor.extract(wav)           # [B, 7, T, D]
        hs = hs.mean(dim=2)                        # [B, 7, D]
        return self.classifier(hs)

    def __del__(self):
        # Cleanup hooks khi destroy
        if hasattr(self, 'extractor'):
            self.extractor.remove_hooks()

class DINOv2Extractor(nn.Module):
    def __init__(self, device='cpu', size='S'):
        super().__init__()
        match size:
            case 'S':
                self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').eval() # ViT-S/14
            case 'B':
                self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').eval() # ViT-B/14
            case 'L':
                self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14').eval() # ViT-L/14
            case _:
                raise ValueError(f"Unsupported size: {size}")
        self.backbone.to(device)
        for param in self.backbone.parameters():
            param.requires_grad = False
        dummy = torch.rand(2, 3, 224, 224).to(device)
        self.output_dim = self.backbone(dummy).shape[-1]
    def forward(self, x):
        return self.backbone(x)

class VisualClassifierHead(nn.Module):
    def __init__(self, num_class, input_dim, dropout=0.1, device=None):
        super().__init__()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(dropout),
            nn.Linear(input_dim, num_class)
        )
    def forward(self,x):
        return self.classifier(x)

class VideoInferencePipeline:
    def __init__(self) -> None:
        self.device = os.getenv("AI_DEVICE", "cuda" if self._cuda_available() else "cpu")
        self._loaded = False
        self._ffmpeg_dll_handle = None

    @staticmethod
    def _cuda_available() -> bool:
        try:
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
        audio_path = Path(os.getenv("AUDIO_CHECKPOINT", str(WEIGHTS_DIR / "audio_module.pth")))
        visual_head_path = Path(os.getenv(
            "VISUAL_HEAD_CHECKPOINT",
            str(WEIGHTS_DIR / "visual_classifier_head.pth"),
        ))
        concept_head_path = Path(os.getenv(
            "CONCEPT_HEAD_CHECKPOINT",
            os.getenv("CONCEPT_CHECKPOINT", str(WEIGHTS_DIR / "concept_classifier_head.pth")),
        ))
        vocab_path = Path(os.getenv("CONCEPT_VOCAB", str(WEIGHTS_DIR / "concept_vocab.json")))
        missing = [
            str(path)
            for path in (audio_path, visual_head_path, concept_head_path, vocab_path)
            if not path.is_file()
        ]
        if missing:
            raise RuntimeError("Thiếu file mô hình: " + ", ".join(missing))
        
        self.device = torch.device(self.device)
        audio_module = torch.load(audio_path, map_location=self.device, weights_only=False)
        self.audio_label2idx, self.audio_idx2label = _build_label_maps(
            audio_module["idx_to_label"]
        )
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
            
        self.concept_vocab_id = [item["concept_id"] for item in self.concepts]
        self.dino_extractor = DINOv2Extractor(device=self.device, size="S").eval()
        self.visual_label2idx = VISUAL_LABEL2IDX.copy()
        self.visual_idx2label = VISUAL_IDX2LABEL.copy()
        self.visual_model = VisualClassifierHead(
            num_class=len(self.visual_idx2label),
            input_dim=self.dino_extractor.output_dim,
        )
        self.visual_model.load_state_dict(
            torch.load(visual_head_path, map_location=self.device, weights_only=True)
        )
        self.visual_model.to(self.device).eval()

        self.concept_model = VisualClassifierHead(
            num_class=len(self.concept_vocab_id),
            input_dim=self.dino_extractor.output_dim,
        )
        self.concept_model.load_state_dict(
            torch.load(concept_head_path, map_location=self.device, weights_only=True)
        )
        self.concept_model.to(self.device).eval()
        self.image_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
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

    @torch.inference_mode()
    def _infer_audio(self, path: Path, batch_size: int = 8) -> AudioMetadata:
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
        target_sr = 24000
        if sample_rate != target_sr:
            waveform = ta.functional.resample(waveform, sample_rate, target_sr)
        # Chuyển về mono dạng 1D tensor [T] để dễ chunking và padding
        waveform = waveform.mean(dim=0)

        segment_samples = 15 * target_sr
        hop_samples = 10 * target_sr

        total_samples = waveform.shape[0]

        chunks = []
        #chunking
        for start in range(0, total_samples, hop_samples):
            end = min(start + segment_samples, total_samples)
            chunk = waveform[start:end]
            # Bỏ phần còn lại nếu dưới 1 giây
            if chunk.shape[0] < target_sr:
                break
            # Normalize audio thực trước khi padding
            chunk = (chunk - chunk.mean()) / (chunk.std(unbiased=False) + 1e-7)
            # Padding nếu segment cuối chưa đủ 15 giây
            if chunk.shape[0] < segment_samples:
                pad_length = segment_samples - chunk.shape[0]

                chunk = torch.nn.functional.pad(
                    chunk, (0, pad_length)
                )
            chunks.append(chunk)

        if not chunks or len(chunks) == 0:
            raise RuntimeError("Audio quá ngắn để phân tích")

        probabilities = []
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            batch = torch.stack(batch_chunks, dim=0).to(self.device) #[B,T]
            logits = self.audio_model(batch)             # [B, num_classes]
            probs = torch.softmax(logits, dim=1)
            probabilities.append(probs.cpu().numpy())

        probabilities = np.concatenate(probabilities, axis=0)
        mean_probs = np.mean(probabilities, axis=0)
        pred_idx = int(np.argmax(mean_probs))
        result = [
            {"label": self.audio_idx2label[index], "confidence": float(probability)}
            for index, probability in enumerate(mean_probs.tolist())
        ]
        return {
            "predicted_class_index": pred_idx,
            "predicted_class_name": self.audio_idx2label[pred_idx],
            "confidence": float(mean_probs[pred_idx]),
            "result": result,
        }
    
    @torch.inference_mode()
    def _extract_visual_features(self, frames: list[np.ndarray]) -> torch.Tensor:
        if not frames:
            raise RuntimeError("Không có frame để phân tích hình ảnh")
        transformed_frames = [self.image_transform(Image.fromarray(frame)) for frame in frames]
        batch = torch.stack(transformed_frames).to(self.device)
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
                {"label": self.visual_idx2label[index], "confidence": confidence}
                for index, confidence in enumerate(mean_probabilities.tolist())
            ],
        }

    @torch.inference_mode()
    def _infer_concepts(self, features: torch.Tensor, threshold: float) -> ConceptMetadata:
        probs = torch.sigmoid(self.concept_model(features)).cpu().numpy()
        #mean of all concept
        mean_probs = probs.mean(0)
        mean_probs_list = [{"concept_id": concept_id, "prob": float(prob)} for concept_id, prob in zip(self.concept_vocab_id, mean_probs)]
        #Taking positive concept
        pred_tensor = torch.from_numpy(probs)
        k = min(max(1, int(len(probs) * 0.25)), pred_tensor.size(0))
        topk_values = torch.topk(pred_tensor, k=k, dim=0).values
        topk_values_mean = topk_values.mean(dim=0) #[num_concepts]
        topk_values_mean = topk_values_mean.cpu().numpy()
        topk_values_mean_list = [{"concept_id": concept_id, "prob": float(prob)} for concept_id, prob in zip(self.concept_vocab_id, topk_values_mean)]
        positive_indices = np.where(topk_values_mean >= threshold)[0] #positive concept's index
        positive_concepts = [self.concept_vocab_id[idx] for idx in positive_indices if topk_values_mean[idx] >= threshold] #positive concept

        return {"positive_prediction": positive_concepts, "mean_score": mean_probs_list, "topk_mean_score": topk_values_mean_list}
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
    @staticmethod
    def _draw_clothing_boxes(
        self,
        image: np.ndarray,
        predictions: list[dict[str, Any]],
    ) -> tuple[np.ndarray, list[DetectionMetadata]]:
        """Draw clothing bounding boxes. Input/output image is RGB."""
        height, width = image.shape[:2]
        detections: list[DetectionMetadata] = []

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
    @staticmethod
    def _draw_object_masks(
        self,
        image: np.ndarray,
        predictions: list[dict[str, Any]],
        alpha: float = 0.40,
    ) -> tuple[np.ndarray, list[DetectionMetadata]]:
        """Overlay instrument segmentation masks using custom class-based RGB colors. Input/output image is RGB."""
        height, width = image.shape[:2]
        detections: list[DetectionMetadata] = []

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
    ) -> ObjectsMetadata:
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
        frame_metadata: list[FrameMetadata] = []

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

        return {
                "frames_analyzed": len(frame_metadata),
                "counts": counts,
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
        video_path = Path(video_path)
        frames = self._extract_frames(video_path, count=frame_count)

        resolved_video_id = video_id or video_path.stem

        audio_result = self._infer_audio(video_path, batch_size=8)
        visual_features = self._extract_visual_features(frames)
        visual_result = self._infer_visual_classifier(visual_features)
        concepts_result = self._infer_concepts(
            visual_features,
            threshold=threshold,
        )
        objects_result = self._infer_objects(
            frames,
            video_id=resolved_video_id,
            output_dir=output_dir,
        )

        # Cập nhật metadata.json: ghi thêm audio và concepts vào file đã tạo bởi _infer_objects
        safe_vid = self._safe_video_id(resolved_video_id)
        base_dir = Path(output_dir or os.getenv("PROCESSED_DIR", "processed"))
        metadata_path = base_dir / safe_vid / "metadata.json"
        metadata: PersistedVideoMetadata = {
            "video_id": safe_vid,
            "audio": audio_result,
            "visual_classifier": visual_result,
            "concepts": concepts_result,
            "object": objects_result,
        }
        try:
            with metadata_path.open("w", encoding="utf-8") as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            print(f"Warning: Không thể cập nhật metadata.json với audio/concepts: {exc}")
        #need final prediction and reasoning
        return {
            "video_id": safe_vid,
            "audio": audio_result,
            "visual_classifier": visual_result,
            "objects": objects_result,
            "concepts": concepts_result
        }

    def getCandidate(self, analysis_result: PipelineAnalysisResult):
        """Lấy candidate từ kết quả phân tích pipeline"""
        audio_candidate = analysis_result["audio"]
        
        visual_candidate = analysis_result["visual_classifier"]
        
        
        return candidate
    def scoring(self, analysis_result: PipelineAnalysisResult):
        """Tính score cho candidate"""
        # Example scoring logic (to be replaced with actual rules)
        score = 0.0
        if analysis_result["audio"]["confidence"] > 0.8:
            score += 1.0
        if analysis_result["visual_classifier"]["confidence"] > 0.8:
            score += 1.0
        if len(analysis_result["concepts"]["positive_prediction"]) > 0:
            score += 1.0
        return {"score": score, "details": analysis_result}
load_dotenv()
ai_pipeline = VideoInferencePipeline()
ai_pipeline._load_models()  # Preload models on startup to reduce first request latency
