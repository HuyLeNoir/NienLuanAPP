"""Unit tests for refactored shared_interface, frame_annotator, and video route helpers."""
from __future__ import annotations

import numpy as np
import pytest
from fastapi import HTTPException

from app.schemas.shared_interface import (
    format_art_name,
    format_object_name,
    normalize_objects_metadata,
)
from app.services.frame_annotator import bbox_from_prediction, draw_clothing_boxes, draw_object_masks
from app.services.video_service import validate_video_id


def test_normalize_objects_metadata_supports_canonical_and_legacy_keys():
    canonical = {"objects": {"frames_analyzed": 5, "counts": {"dan_bau": 2}}}
    legacy = {"object": {"frames_analyzed": 3, "counts": {"non_quai_thau": 1}}}

    assert normalize_objects_metadata(canonical) == {"frames_analyzed": 5, "counts": {"dan_bau": 2}}
    assert normalize_objects_metadata(legacy) == {"frames_analyzed": 3, "counts": {"non_quai_thau": 1}}
    assert normalize_objects_metadata({}) == {}


def test_format_helpers_return_vietnamese_display_names():
    assert format_art_name("NhaNhacCungDinhHue") == "Nhã nhạc cung đình Huế"
    assert format_art_name(None) == "Chưa xác định"
    assert format_object_name("dan_bau") == "Đàn bầu (`dan_bau`)"


def test_bbox_from_prediction_clamps_to_image_bounds():
    bbox = bbox_from_prediction({"x": 10, "y": 10, "width": 40, "height": 40}, 100, 100)
    assert bbox == [0, 0, 30, 30]


def test_draw_clothing_boxes_and_object_masks_do_not_raise():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    clothing_preds = [{"class": "ao_dai", "confidence": 0.9, "x": 50, "y": 50, "width": 20, "height": 40}]
    annotated, clothing_dets = draw_clothing_boxes(image.copy(), clothing_preds)
    assert annotated.shape == (100, 100, 3)
    assert len(clothing_dets) == 1
    assert clothing_dets[0]["class"] == "ao_dai"

    object_preds = [{"class": "dan_bau", "confidence": 0.85, "x": 30, "y": 30, "width": 20, "height": 20}]
    annotated2, object_dets = draw_object_masks(image.copy(), object_preds)
    assert annotated2.shape == (100, 100, 3)
    assert len(object_dets) == 1
    assert object_dets[0]["has_mask"] is False


def test_validate_video_id_rejects_path_traversal():
    assert validate_video_id("abc-123_XYZ") == "abc-123_XYZ"
    with pytest.raises(HTTPException) as exc_info:
        validate_video_id("../etc/passwd")
    assert exc_info.value.status_code == 400
