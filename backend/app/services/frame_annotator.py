"""Frame annotation utilities for bounding boxes and COCO RLE segmentation masks."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from app.schemas.shared_interface import DetectionMetadata

LABEL2COLOR: dict[str, tuple[int, int, int]] = {
    "den_long": (230, 50, 30),
    "fan": (245, 222, 179),
    "non_quai_thau": (210, 180, 140),
    "trangphuc_aobaba": (80, 100, 120),
    "trangphuc_cungdinh_nam": (180, 20, 30),
    "trangphuc_cungdinh_nam_2": (212, 175, 55),
    "trangphuc_cungdinh_vucong": (255, 105, 180),
    "trangphuc_cungdinh_vucong_2": (255, 215, 0),
    "trangphuc_namhatxoan": (139, 69, 19),
    "trangphuc_namhatxoan2": (205, 133, 63),
    "ttrangphuc_nuhatxoan": (0, 128, 0),
    "trangphuc_nuhatxoan": (0, 128, 0),
    "trangphuc_quanho_nu": (0, 128, 128),
    "trangphuc_taynguyen": (165, 42, 42),
    "cong_chieng": (218, 165, 32),
    "dan_bau": (139, 90, 43),
    "dan_co": (120, 66, 18),
    "dan_day": (160, 82, 45),
    "dan_nguyet": (205, 133, 63),
    "dan_sen": (222, 184, 135),
    "dan_tranh": (244, 164, 96),
    "dan_ty_ba": (110, 38, 14),
    "guitar": (210, 105, 30),
    "trong_quan": (139, 0, 0),
}


def get_label_color(label: str, default: tuple[int, int, int] = (0, 200, 0)) -> tuple[int, int, int]:
    """Resolve an RGB color for a detection label with partial-match fallback."""
    normalized = label.strip().lower()
    color = LABEL2COLOR.get(normalized)
    if color is None:
        for key, val in LABEL2COLOR.items():
            if key in normalized or normalized in key:
                color = val
                break
    return color if color is not None else default


def bbox_from_prediction(box: dict[str, Any], image_width: int, image_height: int) -> list[int]:
    """Convert Roboflow center-x/center-y/width/height to clamped [x1, y1, x2, y2]."""
    x = float(box.get("x", 0))
    y = float(box.get("y", 0))
    width = float(box.get("width", 0))
    height = float(box.get("height", 0))

    x1 = max(0, min(image_width - 1, int(round(x - width / 2))))
    y1 = max(0, min(image_height - 1, int(round(y - height / 2))))
    x2 = max(0, min(image_width - 1, int(round(x + width / 2))))
    y2 = max(0, min(image_height - 1, int(round(y + height / 2))))
    return [x1, y1, x2, y2]


def decode_rle_mask(rle: dict[str, Any], image_shape: tuple[int, int]) -> np.ndarray:
    """Decode Roboflow COCO-compressed RLE into an HxW boolean mask."""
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
        raise ValueError(f"Kích thước mask {mask.shape} không khớp ảnh {(height, width)}")
    return mask.astype(bool)


def draw_clothing_boxes(
    image: np.ndarray,
    predictions: list[dict[str, Any]],
) -> tuple[np.ndarray, list[DetectionMetadata]]:
    """Draw clothing bounding boxes onto an RGB image and return structured detections."""
    height, width = image.shape[:2]
    detections: list[DetectionMetadata] = []

    for box in predictions:
        confidence = float(box.get("confidence", 0.0))
        label = str(box.get("class", "unknown"))
        bbox = bbox_from_prediction(box, width, height)
        x1, y1, x2, y2 = bbox

        color = get_label_color(label, default=(0, 0, 255))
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

        detections.append(
            {
                "class": label,
                "confidence": confidence,
                "bbox": bbox,
                "detection_id": box.get("detection_id"),
            }
        )

    return image, detections


def draw_object_masks(
    image: np.ndarray,
    predictions: list[dict[str, Any]],
    alpha: float = 0.40,
) -> tuple[np.ndarray, list[DetectionMetadata]]:
    """Overlay instrument segmentation masks onto an RGB image and return structured detections."""
    height, width = image.shape[:2]
    detections: list[DetectionMetadata] = []

    for box in predictions:
        confidence = float(box.get("confidence", 0.0))
        label = str(box.get("class", "unknown"))
        rgb_color = get_label_color(label, default=(0, 255, 0))
        color_np = np.array(rgb_color, dtype=np.float32)
        bbox = bbox_from_prediction(box, width, height)

        rle = box.get("rle_mask")
        if not rle:
            detections.append(
                {
                    "class": label,
                    "confidence": confidence,
                    "bbox": bbox,
                    "has_mask": False,
                    "detection_id": box.get("detection_id"),
                }
            )
            continue

        try:
            binary_mask = decode_rle_mask(rle, (height, width))
        except Exception as exc:
            print(f"Không decode được mask của {label}: {exc}")
            detections.append(
                {
                    "class": label,
                    "confidence": confidence,
                    "bbox": bbox,
                    "has_mask": False,
                    "mask_error": str(exc),
                    "detection_id": box.get("detection_id"),
                }
            )
            continue

        pixels = image[binary_mask].astype(np.float32)
        image[binary_mask] = (pixels * (1.0 - alpha) + color_np * alpha).clip(0, 255).astype(np.uint8)

        contours, _ = cv2.findContours(
            binary_mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(image, contours, -1, rgb_color, 2)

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

        detections.append(
            {
                "class": label,
                "confidence": confidence,
                "bbox": bbox,
                "has_mask": True,
                "detection_id": box.get("detection_id"),
            }
        )

    return image, detections
