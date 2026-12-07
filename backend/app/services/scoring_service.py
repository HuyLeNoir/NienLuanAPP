"""Multimodal scoring and evidence filtering service for cultural heritage RAG."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from app.config import WEIGHTS_DIR
from app.schemas.shared_interface import (
    OBJECT_DISPLAY_NAMES,
    VISUAL_LABELS,
    CandidateScoreDetail,
    ConceptInfo,
    PersistedVideoMetadata,
    RAGMetadata,
    SupportedConceptEvidence,
    SupportedObjectEvidence,
    format_art_name,
    normalize_art_label,
    normalize_object_label,
    normalize_objects_metadata,
)

# 6 classes x 14 visual concepts compatibility matrix (weight in [0.0, 1.0])
CONCEPT_SCORE_MATRIX: dict[str, dict[str, float]] = {
    "DonCaTaiTu": {
        "VC05": 1.0,
        "VC10": 1.0,
    },
    "HatXoan": {
        "VC02": 0.8,
        "VC11": 1.0,
        "VC14": 1.0,
    },
    "NhaNhacCungDinhHue": {
        "VC01": 1.0,
        "VC06": 1.0,
        "VC12": 1.0,
    },
    "CongChiengTayNguyen": {
        "VC03": 1.0,
        "VC07": 1.0,
    },
    "QuanHoBacNinh": {
        "VC02": 0.8,
        "VC08": 1.0,
        "VC13": 1.0,
    },
    "CaTru": {
        "VC04": 1.0,
        "VC09": 1.0,
    },
}

# 6 classes x canonical object/costume/instrument compatibility matrix
OBJECT_SCORE_MATRIX: dict[str, dict[str, float]] = {
    "DonCaTaiTu": {
        "trangphuc_aobaba": 1.0,
        "guitar": 1.0,
        "dan_sen": 1.0,
        "dan_tranh": 0.8,
        "dan_ty_ba": 0.4,
        "dan_nguyet": 0.7,
        "dan_co": 0.7,
        "dan_bau": 0.7,
    },
    "HatXoan": {
        "fan": 0.5,
        "trangphuc_namhatxoan": 1.0,
        "trangphuc_namhatxoan2": 1.0,
        "trangphuc_nuhatxoan": 1.0,
        "trong_quan": 1.0,
        "trong": 0.6,
    },
    "NhaNhacCungDinhHue": {
        "dan_tranh": 0.7,
        "dan_ty_ba": 0.8,
        "dan_nguyet": 0.6,
        "dan_co": 0.6,
        "sao": 0.5, 
        "trangphuc_cungdinh_nam": 1.0,
        "trangphuc_cungdinh_nam_2": 1.0,
        "trangphuc_cungdinh_vucong": 1.0,
        "trangphuc_cungdinh_vucong_2": 1.0,
        "den_long": 1.0,
        "fan": 0.7,
        "trong": 0.6,
    },
    "CongChiengTayNguyen": {
        "cong_chieng": 1.0,
        "trangphuc_taynguyen": 1.0,
        "trong": 0.5,
    },
    "QuanHoBacNinh": {
        "trangphuc_quanho_nu": 1.0,
        "trangphuc_quanho_nam": 1.0,
        "non_quai_thau": 1.0,
    },
    "CaTru": {
        "trong": 0.6,
        "dan_day": 1.0,
    },
}


def _load_concept_vocab(weights_dir: Path) -> dict[str, ConceptInfo]:
    vocab_path = weights_dir / "concept_vocab.json"
    mapping: dict[str, ConceptInfo] = {}
    if not vocab_path.exists():
        return mapping
    try:
        items: list[ConceptInfo] = json.loads(vocab_path.read_text(encoding="utf-8"))
        for item in items:
            cid = item.get("concept_id")
            if cid:
                mapping[cid] = item
    except Exception as exc:
        print(f"Warning: Không thể đọc concept_vocab.json trong scoring_service: {exc}")
    return mapping


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _extract_audio_scores(
    metadata: PersistedVideoMetadata,
    top_k: int,
) -> tuple[dict[str, float], list[str]]:
    audio = metadata.get("audio") or {}
    scores: dict[str, float] = {}
    raw_result = audio.get("result") or []

    for item in raw_result:
        if not isinstance(item, dict):
            continue
        canon = normalize_art_label(str(item.get("label") or ""))
        if canon not in VISUAL_LABELS:
            continue
        conf = _clamp01(float(item.get("confidence") or 0.0))
        if canon not in scores or conf > scores[canon]:
            scores[canon] = conf

    if not scores:
        pred_canon = normalize_art_label(audio.get("predicted_class_name"))
        if pred_canon in VISUAL_LABELS:
            scores[pred_canon] = _clamp01(float(audio.get("confidence") or 0.0))

    sorted_candidates = [
        lbl for lbl, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ]
    return scores, sorted_candidates[: max(0, top_k)]


def _extract_visual_scores(
    metadata: PersistedVideoMetadata,
    top_k: int,
) -> tuple[dict[str, float], list[str]]:
    visual = metadata.get("visual_classifier") or {}
    mean_preds = visual.get("mean_preds") or []
    scores: dict[str, float] = {}

    if mean_preds and isinstance(mean_preds[0], dict):
        for item in mean_preds:
            if not isinstance(item, dict):
                continue
            canon = normalize_art_label(str(item.get("label") or ""))
            if canon not in VISUAL_LABELS:
                continue
            conf = _clamp01(float(item.get("confidence") or 0.0))
            if canon not in scores or conf > scores[canon]:
                scores[canon] = conf
    elif len(mean_preds) == len(VISUAL_LABELS):
        for lbl, raw_prob in zip(VISUAL_LABELS, mean_preds):
            scores[lbl] = _clamp01(float(raw_prob))

    if not scores:
        pred_canon = normalize_art_label(visual.get("pred_label"))
        if pred_canon in VISUAL_LABELS:
            scores[pred_canon] = _clamp01(float(visual.get("confidence") or 0.0))

    sorted_candidates = [
        lbl for lbl, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ]
    return scores, sorted_candidates[: max(0, top_k)]


def _normalize_object_counts(metadata: PersistedVideoMetadata) -> tuple[dict[str, int], dict[str, int], int]:
    objects_data = normalize_objects_metadata(metadata)
    raw_frame_counts = objects_data.get("frame_counts") or {}
    raw_counts = objects_data.get("counts") or {}
    frames_analyzed = int(objects_data.get("frames_analyzed") or 0)
    merged: dict[str, int] = {}
    merged_frame_counts: dict[str, int] = {}
    for raw_label, raw_count in raw_counts.items():
        count = int(raw_count or 0)
        if count <= 0:
            continue
        canon = normalize_object_label(str(raw_label))
        merged[canon] = merged.get(canon, 0) + raw_count
    
    
    for raw_label, raw_count in raw_frame_counts.items():
            count = int(raw_count or 0)
            if count <= 0:
                continue
            canon = normalize_object_label(str(raw_label))
            merged_frame_counts[canon] = merged_frame_counts.get(canon, 0)  + raw_count
    return merged,merged_frame_counts, frames_analyzed


#need confidence factor
def _compute_concept_score(
    positive_concepts: list[str],
    target_class: str,
) -> tuple[float, list[str]]:
    if not positive_concepts:
        return 0.0, []
    matrix_row = CONCEPT_SCORE_MATRIX.get(target_class, {})
    matched: list[str] = []
    weight_sum = 0.0
    for cid in positive_concepts:
        weight = matrix_row.get(cid, 0.0)
        if weight > 0.0:
            matched.append(cid)
            weight_sum += weight
    denom = max(1.0, float(min(len(positive_concepts), 2)))
    return min(1.0, weight_sum / denom), matched


def _compute_object_score(
    object_counts: dict[str, int],
    frames_analyzed: int,
    target_class: str,
) -> tuple[float, list[str]]:
    if not object_counts:
        return 0.0, []
    matrix_row = OBJECT_SCORE_MATRIX.get(target_class, {})
    matched: list[str] = []
    weighted_sum = 0.0
    for obj_label, count in object_counts.items():
        weight = matrix_row.get(obj_label, 0.0)
        if weight > 0.0:
            matched.append(obj_label)
            presence_factor = (
                min(1.0, count / max(1.0, frames_analyzed * 0.2))
                if frames_analyzed > 0
                else 1.0
            )
            weighted_sum += weight * presence_factor #should have confidence factor
    denom = max(1.0, float(min(len(object_counts), 2)))
    return min(1.0, weighted_sum / denom), matched


def score_and_filter_metadata(
    metadata: PersistedVideoMetadata,
    weights_dir: Path = WEIGHTS_DIR,
    top_k_audio: int = 2,
    top_k_visual: int = 2,
    w_audio: float = 0.5,
    w_visual: float = 0.5,
) -> RAGMetadata:
    """Fuse Audio + Visual Evidence Matrix scores and filter out unsupported evidence."""
    video_id = str(metadata.get("video_id") or "unknown")
    audio = metadata.get("audio") or {}
    visual = metadata.get("visual_classifier") or {}
    concepts = metadata.get("concepts") or {}

    audio_scores, audio_candidates = _extract_audio_scores(metadata, top_k=top_k_audio)
    visual_scores, visual_candidates = _extract_visual_scores(metadata, top_k=top_k_visual)

    candidate_union: list[str] = []
    for cand in [*audio_candidates, *visual_candidates]:
        if cand in VISUAL_LABELS and cand not in candidate_union:
            candidate_union.append(cand)

    raw_pos_concepts = concepts.get("positive_prediction") or []
    positive_concepts: list[str] = []
    for cid in raw_pos_concepts:
        cid_str = str(cid).strip()
        if cid_str and cid_str not in positive_concepts:
            positive_concepts.append(cid_str)

    concept_probs: dict[str, float] = {
        str(item.get("concept_id")): float(item.get("prob", 0.0))
        for item in (concepts.get("mean_score") or [])
        if isinstance(item, dict) and item.get("concept_id")
    }
    object_counts, object_frame_counts, frames_analyzed = _normalize_object_counts(metadata)

    rankings: list[CandidateScoreDetail] = []
    for cand in candidate_union:
        a_score = audio_scores.get(cand, 0.0)
        c_score, matched_concepts = _compute_concept_score(positive_concepts, cand)
        o_score, matched_objects = _compute_object_score(
            object_frame_counts, frames_analyzed, cand
        )

        #current weight for object and concept. Mot calibrate in validation set yet.
        if positive_concepts and object_counts and object_frame_counts:
            v_score = 0.5 * c_score + 0.5 * o_score
        elif positive_concepts:
            v_score = c_score
        elif object_counts:
            v_score = o_score
        else:
            v_score = 0.0

        f_score = w_audio * a_score + w_visual * v_score
        rankings.append(
            {
                "label": cand,
                "display_name": format_art_name(cand),
                "from_audio": cand in audio_candidates,
                "from_visual": cand in visual_candidates,
                "audio_score": round(a_score, 4),
                "visual_score": round(v_score, 4),
                "concept_score": round(c_score, 4),
                "object_score": round(o_score, 4),
                "final_score": round(f_score, 4),
                "matched_concepts": matched_concepts,
                "matched_objects": matched_objects,
            }
        )

    rankings.sort(
        key=lambda item: (item["final_score"], item["audio_score"], item["visual_score"]),
        reverse=True,
    )

    final_label: str | None = rankings[0]["label"] if rankings else None
    final_display = format_art_name(final_label)
    final_score = rankings[0]["final_score"] if rankings else 0.0

    concept_vocab = _load_concept_vocab(weights_dir)
    supported_concepts: list[SupportedConceptEvidence] = []
    filtered_out_concepts: list[str] = []
    concept_matrix_row = CONCEPT_SCORE_MATRIX.get(final_label, {}) if final_label else {}

    for cid in positive_concepts:
        weight = concept_matrix_row.get(cid, 0.0)
        if weight > 0.0:
            info = concept_vocab.get(cid, {})
            supported_concepts.append(
                {
                    "concept_id": cid,
                    "concept_name": str(info.get("concept_name") or cid),
                    "weight": weight,
                    "prob": round(concept_probs.get(cid, 0.0), 4),
                    "target_art": str(info.get("target_art") or final_display),
                }
            )
        else:
            filtered_out_concepts.append(cid)

    supported_objects: list[SupportedObjectEvidence] = []
    filtered_out_objects: list[str] = []
    object_matrix_row = OBJECT_SCORE_MATRIX.get(final_label, {}) if final_label else {}

    for obj_label, count in sorted(
        object_counts.items(), key=lambda pair: pair[1], reverse=True
    ):
        weight = object_matrix_row.get(obj_label, 0.0)
        if weight > 0.0:
            supported_objects.append(
                {
                    "label": obj_label,
                    "display_name": OBJECT_DISPLAY_NAMES.get(obj_label, obj_label),
                    "count": count,
                    "frame_counts": object_frame_counts.get(obj_label, 0),
                    "weight": weight,
                }
            )
        else:
            filtered_out_objects.append(obj_label)

    supported_objects.sort(key=lambda item: (item["weight"], item["count"]), reverse=True)

    raw_audio_label = normalize_art_label(audio.get("predicted_class_name"))
    raw_visual_label = normalize_art_label(visual.get("pred_label"))
    audio_conf = float(audio.get("confidence") or (audio_scores.get(raw_audio_label, 0.0) if raw_audio_label else 0.0))
    visual_conf = float(visual.get("confidence") or (visual_scores.get(raw_visual_label, 0.0) if raw_visual_label else 0.0))

    return {
        "video_id": video_id,
        "final_label": final_label,
        "final_display": final_display,
        "final_score": final_score,
        "weights": {"audio": w_audio, "visual": w_visual},
        "candidate_union": candidate_union,
        "rankings": rankings,
        "supported_concepts": supported_concepts,
        "supported_objects": supported_objects,
        "filtered_out_concepts": filtered_out_concepts,
        "filtered_out_objects": filtered_out_objects,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "audio_label": raw_audio_label,
        "audio_confidence": round(_clamp01(audio_conf), 4),
        "visual_label": raw_visual_label,
        "visual_confidence": round(_clamp01(visual_conf), 4),
        "frames_analyzed": frames_analyzed,
    }


def build_and_save_rag_metadata(
    metadata: PersistedVideoMetadata,
    output_dir: Path,
    weights_dir: Path = WEIGHTS_DIR,
) -> RAGMetadata:
    """Compute RAGMetadata from raw metadata and persist to rag_metadata.json."""
    rag_metadata = score_and_filter_metadata(metadata, weights_dir=weights_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rag_path = output_dir / "rag_metadata.json"
    rag_path.write_text(
        json.dumps(rag_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return rag_metadata
