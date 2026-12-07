"""Shared type definitions, canonical constants, and metadata helpers for AI and RAG pipelines."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, NotRequired, TypedDict


VISUAL_LABELS: tuple[str, ...] = (
    "DonCaTaiTu",
    "HatXoan",
    "NhaNhacCungDinhHue",
    "CongChiengTayNguyen",
    "QuanHoBacNinh",
    "CaTru",
)

CANONICAL_LABEL_ALIASES: dict[str, str] = {
    "DonCaTaiTu": "DonCaTaiTu",
    "HatXoan": "HatXoan",
    "HatXoanPhuTho": "HatXoan",
    "NhaNhacCungDinhHue": "NhaNhacCungDinhHue",
    "CongChiengTayNguyen": "CongChiengTayNguyen",
    "CongChienTayNguyen": "CongChiengTayNguyen",
    "QuanHoBacNinh": "QuanHoBacNinh",
    "QuanHo": "QuanHoBacNinh",
    "CaTru": "CaTru",
}

CANONICAL_OBJECT_ALIASES: dict[str, str] = {
    "ttrangphuc_nuhatxoan": "trangphuc_nuhatxoan",
    "trangphuc_namhatxoan2": "trangphuc_namhatxoan",
    "ti_ba": "dan_ty_ba",
    "dan_nhi": "dan_co",
}

CANONICAL_DISPLAY_NAMES: dict[str, str] = {
    "DonCaTaiTu": "Đờn ca tài tử Nam Bộ",
    "HatXoan": "Hát Xoan Phú Thọ",
    "HatXoanPhuTho": "Hát Xoan Phú Thọ",
    "NhaNhacCungDinhHue": "Nhã nhạc cung đình Huế",
    "CongChiengTayNguyen": "Không gian văn hóa Cồng chiêng Tây Nguyên",
    "CongChienTayNguyen": "Không gian văn hóa Cồng chiêng Tây Nguyên",
    "QuanHoBacNinh": "Dân ca Quan họ Bắc Ninh",
    "QuanHo": "Dân ca Quan họ Bắc Ninh",
    "CaTru": "Ca trù",
}

OBJECT_DISPLAY_NAMES: dict[str, str] = {
    "den_long": "Đèn lồng",
    "fan": "Quạt giấy",
    "non_quai_thau": "Nón quai thao",
    "trangphuc_aobaba": "Áo bà ba",
    "trangphuc_cungdinh_nam": "Trang phục cung đình nam",
    "trangphuc_cungdinh_nam_2": "Trang phục cung đình",
    "trangphuc_cungdinh_vucong": "Trang phục vũ công cung đình",
    "trangphuc_cungdinh_vucong_2": "Trang phục vũ công cung đình",
    "trangphuc_namhatxoan": "Trang phục nam hát Xoan",
    "trangphuc_namhatxoan2": "Trang phục nam hát Xoan",
    "trangphuc_nuhatxoan": "Trang phục nữ hát Xoan",
    "ttrangphuc_nuhatxoan": "Trang phục nữ hát Xoan",
    "trangphuc_quanho_nu": "Trang phục quan họ (Nữ)",
    "trangphuc_quanho_nam": "Trang phục quan họ (Nam)",
    "trangphuc_taynguyen": "Trang phục thổ cẩm Tây Nguyên",
    "ao_tu_than": "Áo tứ thân",
    "ao_dai": "Áo dài",
    "ao_ngu_than": "Áo ngũ thân",
    "cong_chieng": "Cồng chiêng",
    "dan_bau": "Đàn bầu",
    "dan_co": "Đàn cò (nhị)",
    "dan_nhi": "Đàn nhị",
    "dan_day": "Đàn đáy",
    "dan_nguyet": "Đàn nguyệt",
    "dan_sen": "Đàn sến",
    "dan_tranh": "Đàn tranh",
    "dan_ty_ba": "Đàn tỳ bà",
    "ti_ba": "Đàn tỳ bà",
    "guitar": "Đàn guitar phím lõm",
    "trong": "Trống",
    "trong_quan": "Trống quân",
    "ken": "Kèn bóp / kèn bầu",
    "sao": "Sáo trúc",
    "phach": "Phách",
    "sinh_tien": "Sinh tiền",
}


class FullResultRecord(TypedDict):
    label: str
    confidence: float


class AudioMetadata(TypedDict, total=False):
    predicted_class_index: int
    predicted_class_name: str
    confidence: float
    result: list[FullResultRecord]


class VisualClassifierMetadata(TypedDict, total=False):
    pred_idx: int
    pred_label: str
    confidence: float
    mean_preds: list[FullResultRecord] | list[float]


class ConceptScoreMetadata(TypedDict, total=False):
    concept_id: str
    prob: float


class ConceptMetadata(TypedDict, total=False):
    positive_prediction: list[str]
    mean_score: list[ConceptScoreMetadata]
    topk_mean_score: list[ConceptScoreMetadata]


class ConceptInfo(TypedDict, total=False):
    concept_id: str
    concept_name: str
    visual_description: str
    target_art: str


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


class FrameDetectionsMetadata(TypedDict, total=False):
    clothing: list[DetectionMetadata]
    objects: list[DetectionMetadata]


class FrameMetadata(TypedDict):
    frame_index: int
    image: str
    detections: FrameDetectionsMetadata


class ObjectsMetadata(TypedDict, total=False):
    frames_analyzed: int
    counts: dict[str, int]
    frame_counts: dict[str, int]
    frames: list[FrameMetadata]
    


class Citation(TypedDict):
    chunk_id: str
    art_type: str
    source_title: str
    section: str
    score: float
    excerpt: str


class InsightSignalsSummary(TypedDict):
    audio_label: str | None
    audio_display: str
    audio_confidence: float
    visual_label: str | None
    visual_display: str
    visual_confidence: float
    positive_concepts: list[str]
    object_labels: list[str]
    final_label: NotRequired[str | None]
    final_display: NotRequired[str]
    final_score: NotRequired[float]


class InsightPayload(TypedDict, total=False):
    video_id: str
    summary: str
    citations: list[Citation]
    signals_summary: InsightSignalsSummary
    model: str
    used_fallback: bool
    generated_at: str


class ChatTurn(TypedDict):
    role: Literal["user", "model"]
    content: str


class ChatResponse(TypedDict):
    video_id: str
    answer: str
    citations: list[Citation]
    model: str
    used_fallback: bool


class FusionWeights(TypedDict):
    audio: float
    visual: float


class CandidateScoreDetail(TypedDict):
    label: str
    display_name: str
    from_audio: bool
    from_visual: bool
    audio_score: float
    visual_score: float
    concept_score: float
    object_score: float
    final_score: float
    matched_concepts: list[str]
    matched_objects: list[str]


class SupportedConceptEvidence(TypedDict):
    concept_id: str
    concept_name: str
    weight: float
    prob: float
    target_art: str


class SupportedObjectEvidence(TypedDict):
    label: str
    display_name: str
    count: int
    weight: float


class RAGMetadata(TypedDict):
    video_id: str
    final_label: str | None
    final_display: str
    final_score: float
    weights: FusionWeights
    candidate_union: list[str]
    rankings: list[CandidateScoreDetail]
    supported_concepts: list[SupportedConceptEvidence]
    supported_objects: list[SupportedObjectEvidence]
    filtered_out_concepts: list[str]
    filtered_out_objects: list[str]
    generated_at: str
    audio_label: NotRequired[str | None]
    audio_confidence: NotRequired[float]
    visual_label: NotRequired[str | None]
    visual_confidence: NotRequired[float]
    frames_analyzed: NotRequired[int]
    cultural_insight: NotRequired[InsightPayload]


class PersistedVideoMetadata(TypedDict, total=False):
    video_id: str
    audio: AudioMetadata
    visual_classifier: VisualClassifierMetadata
    concepts: ConceptMetadata
    objects: ObjectsMetadata
    object: ObjectsMetadata  # Legacy key kept for backward compatibility when reading
    cultural_insight: InsightPayload


class PipelineAnalysisResult(TypedDict):
    video_id: str
    audio: AudioMetadata
    visual_classifier: VisualClassifierMetadata
    objects: ObjectsMetadata
    concepts: ConceptMetadata


_LOWER_LABEL_ALIASES: dict[str, str] = {
    key.lower(): value for key, value in CANONICAL_LABEL_ALIASES.items()
}


def normalize_art_label(label: str | None) -> str | None:
    """Normalize an art-type label or alias to its canonical VISUAL_LABELS name."""
    if label is None:
        return None
    cleaned = label.strip()
    if not cleaned:
        return None
    if cleaned in CANONICAL_LABEL_ALIASES:
        return CANONICAL_LABEL_ALIASES[cleaned]
    return _LOWER_LABEL_ALIASES.get(cleaned.lower(), cleaned)


def normalize_object_label(label: str) -> str:
    """Normalize an object/costume label or typo alias to its canonical key."""
    cleaned = label.strip()
    return CANONICAL_OBJECT_ALIASES.get(cleaned, cleaned)


def normalize_objects_metadata(metadata: Mapping[str, Any]) -> ObjectsMetadata:
    """Return objects metadata supporting both canonical `objects` and legacy `object` keys."""
    raw = metadata.get("objects") or metadata.get("object") or {}
    return raw if isinstance(raw, dict) else {}


def format_art_name(label: str | None) -> str:
    """Map canonical art label to Vietnamese display name."""
    normalized = normalize_art_label(label)
    if not normalized:
        return "Chưa xác định"
    return CANONICAL_DISPLAY_NAMES.get(normalized, normalized)


def format_object_name(label: str) -> str:
    """Map object/clothing class label to Vietnamese display name."""
    normalized = normalize_object_label(label)
    vi = OBJECT_DISPLAY_NAMES.get(normalized) or OBJECT_DISPLAY_NAMES.get(label)
    return f"{vi} (`{normalized}`)" if vi else f"`{normalized}`"
