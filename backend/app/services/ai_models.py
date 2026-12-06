"""PyTorch model architectures and label-mapping utilities for AI inference."""
from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
from transformers import AutoModel


def build_label_maps(
    labels: Sequence[str] | Mapping[int | str, str],
) -> tuple[dict[str, int], dict[int, str]]:
    """Build bidirectional label<->index mappings with contiguous 0-based index validation."""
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


class AudioClassifier(nn.Module):
    """Weighted layer pooling + linear classifier over MERT hidden states."""

    def __init__(self, num_layers: int = 7, hidden: int = 768, num_classes: int = 6, dropout: float = 0.1):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.layer_logits, dim=0)
        x = (x * w[None, :, None]).sum(dim=1)
        return self.fc(self.dropout(self.norm(x)))


class MERTLayerExtractor:
    """Thread-safe forward-hook extractor for specified MERT encoder layers."""

    def __init__(self, mert: nn.Module, layer_indices: Sequence[int] = range(5, 12)):
        self.mert = mert
        self.layer_indices = list(layer_indices)
        self._lock = threading.Lock()

    @torch.no_grad()
    def extract(self, wav: torch.Tensor) -> torch.Tensor:
        """Return hidden states tensor of shape [B, num_layers, T', D]."""
        store: dict[int, torch.Tensor] = {}
        hooks = []

        def make_hook(idx: int):
            def hook(_module, _inputs, output):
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
    """Frozen MERT backbone + layer extractor + AudioClassifier head."""

    def __init__(
        self,
        mert_name: str = "m-a-p/MERT-v1-95M",
        num_classes: int = 6,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.mert = AutoModel.from_pretrained(mert_name, trust_remote_code=True)
        for p in self.mert.parameters():
            p.requires_grad = False

        self.extractor = MERTLayerExtractor(self.mert, layer_indices=range(5, 12))
        n_layers = 7
        hidden = self.mert.config.hidden_size
        self.classifier = AudioClassifier(n_layers, hidden, num_classes)
        self.to(device).eval()

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        hs = self.extractor.extract(wav)
        hs = hs.mean(dim=2)
        return self.classifier(hs)


class DINOv2Extractor(nn.Module):
    """Frozen DINOv2 ViT feature extractor."""

    def __init__(self, device: str | torch.device = "cpu", size: str = "S"):
        super().__init__()
        match size:
            case "S":
                self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
            case "B":
                self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").eval()
            case "L":
                self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").eval()
            case _:
                raise ValueError(f"Unsupported size: {size}")
        self.backbone.to(device)
        for param in self.backbone.parameters():
            param.requires_grad = False
        dummy = torch.rand(2, 3, 224, 224).to(device)
        self.output_dim = int(self.backbone(dummy).shape[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class VisualClassifierHead(nn.Module):
    """Linear classification head on top of DINOv2 embeddings."""

    def __init__(
        self,
        num_class: int,
        input_dim: int,
        dropout: float = 0.1,
        device: str | torch.device | None = None,
    ):
        super().__init__()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(dropout),
            nn.Linear(input_dim, num_class),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)
