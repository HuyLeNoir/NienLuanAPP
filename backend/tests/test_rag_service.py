"""Tests for Knowledge Base loading, ChromaDB indexing, and CulturalRAGService."""
from __future__ import annotations

import json
from pathlib import Path

from app.config import KNOWLEDGE_DIR, WEIGHTS_DIR
from app.routes.chat import VideoChatRequest
from app.services.rag_service import (
    CulturalRAGService,
    GeminiMessage,
    load_knowledge_chunks,
)


def test_video_chat_request_accepts_model_history_role():
    request = VideoChatRequest(
        message="Câu hỏi",
        history=[{"role": "model", "content": "Câu trả lời trước"}],
    )

    assert request.history[0].role == "model"


def test_knowledge_base_has_all_required_sections_and_objects():
    chunks, content_hash = load_knowledge_chunks(KNOWLEDGE_DIR)
    assert len(chunks) >= 30
    assert len(content_hash) == 64

    by_art: dict[str, list[str]] = {}
    for ch in chunks:
        by_art.setdefault(ch.art_type, []).append(ch.section)

    expected_arts = {
        "NhaNhacCungDinhHue",
        "QuanHoBacNinh",
        "CongChiengTayNguyen",
        "DonCaTaiTu",
        "HatXoan",
        "CaTru",
        "ObjectsReference",
    }
    assert expected_arts.issubset(set(by_art.keys()))

    required_sections = {
        "Tổng quan về thể loại",
        "Âm nhạc",
        "Nhạc cụ trong thể loại đó",
        "Lịch sử hình thành và phát triển",
    }
    for art in expected_arts - {"ObjectsReference"}:
        assert required_sections.issubset(set(by_art[art])), f"Thiếu mục chuẩn ở {art}"


def test_summarize_video_evidence_with_sample_metadata(tmp_path: Path):
    service = CulturalRAGService(
        knowledge_dir=KNOWLEDGE_DIR,
        vectordb_dir=tmp_path / "vectordb",
        weights_dir=WEIGHTS_DIR,
    )
    sample_metadata = {
        "video_id": "sample_01",
        "audio": {
            "predicted_class_index": 2,
            "predicted_class_name": "NhaNhacCungDinhHue",
            "confidence": 0.85,
            "result": [
                {"label": "NhaNhacCungDinhHue", "confidence": 0.85},
                {"label": "DonCaTaiTu", "confidence": 0.10},
                {"label": "CaTru", "confidence": 0.05},
            ],
        },
        "visual_classifier": {
            "pred_idx": 2,
            "pred_label": "NhaNhacCungDinhHue",
            "confidence": 0.79,
            "mean_preds": [
                {"label": "DonCaTaiTu", "confidence": 0.06},
                {"label": "HatXoan", "confidence": 0.05},
                {"label": "NhaNhacCungDinhHue", "confidence": 0.79},
                {"label": "CongChiengTayNguyen", "confidence": 0.04},
                {"label": "QuanHoBacNinh", "confidence": 0.04},
                {"label": "CaTru", "confidence": 0.02},
            ],
        },
        "concepts": {
            "positive_prediction": ["VC01", "VC06", "VC12"],
            "mean_score": [
                {"concept_id": "VC01", "prob": 0.64},
                {"concept_id": "VC06", "prob": 0.51},
                {"concept_id": "VC12", "prob": 0.58},
            ],
        },
        "object": {
            "frames_analyzed": 10,
            "counts": {
                "trangphuc_cungdinh_vucong": 8,
                "den_long": 5,
            },
        },
    }

    summary_text, hints = service.summarize_video_evidence(sample_metadata)
    assert "Nhã nhạc cung đình Huế" in summary_text
    assert "Trang phục vũ công cung đình" in summary_text
    assert "Đèn lồng" in summary_text
    assert "Nhã nhạc cung đình Huế (79.0%)" in summary_text
    assert hints["audio_label"] == "NhaNhacCungDinhHue"
    assert "trangphuc_cungdinh_vucong" in hints["object_labels"]


def test_summarize_video_evidence_accepts_legacy_visual_scores(tmp_path: Path):
    service = CulturalRAGService(
        knowledge_dir=KNOWLEDGE_DIR,
        vectordb_dir=tmp_path / "vectordb_legacy_visual_scores",
        weights_dir=WEIGHTS_DIR,
    )
    metadata = {
        "visual_classifier": {
            "pred_label": "NhaNhacCungDinhHue",
            "mean_preds": [0.06, 0.05, 0.79, 0.04, 0.04, 0.02],
        },
    }

    summary_text, _ = service.summarize_video_evidence(metadata)

    assert "Nhã nhạc cung đình Huế (79.0%)" in summary_text


def test_lexical_fallback_retrieval_without_api_key(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    service = CulturalRAGService(
        knowledge_dir=KNOWLEDGE_DIR,
        vectordb_dir=tmp_path / "vectordb_no_key",
        weights_dir=WEIGHTS_DIR,
    )
    monkeypatch.setattr(service, "_get_api_key", lambda: "")

    chunks = service.retrieve_context("Đàn đáy và cỗ phách trong Ca trù", top_k=4)
    assert len(chunks) > 0
    art_types = {c["art_type"] for c in chunks}
    assert "CaTru" in art_types or "ObjectsReference" in art_types


def test_chat_endpoint_smoke_fallback(tmp_path: Path, monkeypatch):
    service = CulturalRAGService(
        knowledge_dir=KNOWLEDGE_DIR,
        vectordb_dir=tmp_path / "vectordb_chat",
        weights_dir=WEIGHTS_DIR,
    )
    monkeypatch.setattr(service, "_get_api_key", lambda: "")
    meta = {
        "video_id": "test_vid",
        "audio": {"predicted_class_name": "CongChiengTayNguyen", "confidence": 0.91, "result": []},
        "visual_classifier": {"pred_label": "CongChiengTayNguyen", "confidence": 0.88, "mean_preds": []},
        "concepts": {"positive_prediction": ["VC07"], "mean_score": []},
        "object": {"frames_analyzed": 5, "counts": {"cong_chieng": 5, "trangphuc_taynguyen": 4}},
    }

    res = service.chat_about_video("test_vid", meta, "Cồng chiêng có ý nghĩa gì?")
    assert res["video_id"] == "test_vid"
    assert res["used_fallback"] is True
    assert len(res["citations"]) > 0
    assert json.dumps(res["citations"], ensure_ascii=False)


def test_chat_uses_message_history_and_audio_display_for_retrieval(
    tmp_path: Path, monkeypatch
):
    service = CulturalRAGService(
        knowledge_dir=KNOWLEDGE_DIR,
        vectordb_dir=tmp_path / "vectordb_structured_history",
        weights_dir=WEIGHTS_DIR,
    )
    retrieval_queries: list[str] = []
    gemini_contents: list[GeminiMessage] = []

    monkeypatch.setattr(
        service,
        "summarize_video_evidence",
        lambda metadata: ("video evidence", {"audio_display": "Cồng chiêng"}),
    )
    monkeypatch.setattr(
        service,
        "retrieve_context",
        lambda query, top_k: retrieval_queries.append(query) or [],
    )

    def capture_gemini_contents(contents: str | list[GeminiMessage]) -> tuple[str, str]:
        assert isinstance(contents, list)
        gemini_contents.extend(contents)
        return "Câu trả lời", "test-model"

    monkeypatch.setattr(service, "_call_gemini", capture_gemini_contents)

    response = service.chat_about_video(
        "test_vid",
        {},
        "Ý nghĩa của cồng chiêng?",
        [
            {"role": "user", "content": "Video này thuộc thể loại nào?"},
            {"role": "model", "content": "Có tín hiệu văn hóa Cồng chiêng."},
        ],
    )

    assert retrieval_queries == ["Ý nghĩa của cồng chiêng? (Cồng chiêng)"]
    assert gemini_contents[:2] == [
        {
            "role": "user",
            "parts": [{"text": "Video này thuộc thể loại nào?"}],
        },
        {
            "role": "model",
            "parts": [{"text": "Có tín hiệu văn hóa Cồng chiêng."}],
        },
    ]
    assert gemini_contents[2]["role"] == "user"
    assert "Ý nghĩa của cồng chiêng?" in gemini_contents[2]["parts"][0]["text"]
    assert "Video này thuộc thể loại nào?" not in gemini_contents[2]["parts"][0]["text"]
    assert response["answer"] == "Câu trả lời"


def test_summarize_video_evidence_with_rag_metadata_excludes_filtered_noise(tmp_path: Path):
    service = CulturalRAGService(
        knowledge_dir=KNOWLEDGE_DIR,
        vectordb_dir=tmp_path / "vectordb_rag_meta",
        weights_dir=WEIGHTS_DIR,
    )
    rag_metadata = {
        "video_id": "vid_filtered",
        "final_label": "NhaNhacCungDinhHue",
        "final_display": "Nhã nhạc cung đình Huế",
        "final_score": 0.925,
        "weights": {"audio": 0.5, "visual": 0.5},
        "candidate_union": ["NhaNhacCungDinhHue", "QuanHoBacNinh"],
        "rankings": [
            {
                "label": "NhaNhacCungDinhHue",
                "display_name": "Nhã nhạc cung đình Huế",
                "from_audio": True,
                "from_visual": True,
                "audio_score": 0.85,
                "visual_score": 1.0,
                "concept_score": 1.0,
                "object_score": 1.0,
                "final_score": 0.925,
                "matched_concepts": ["VC01", "VC06"],
                "matched_objects": ["trangphuc_cungdinh_vucong", "dan_ty_ba"],
            }
        ],
        "supported_concepts": [
            {
                "concept_id": "VC01",
                "concept_name": "Bối cảnh hoàng tộc Huế",
                "weight": 1.0,
                "prob": 0.74,
                "target_art": "Nhã nhạc cung đình Huế",
            },
            {
                "concept_id": "VC06",
                "concept_name": "Dàn nhạc công",
                "weight": 1.0,
                "prob": 0.65,
                "target_art": "Nhã nhạc cung đình Huế",
            },
        ],
        "supported_objects": [
            {
                "label": "trangphuc_cungdinh_vucong",
                "display_name": "Trang phục vũ công cung đình",
                "count": 8,
                "weight": 1.0,
            },
            {
                "label": "dan_ty_ba",
                "display_name": "Đàn tỳ bà",
                "count": 4,
                "weight": 0.8,
            },
        ],
        "filtered_out_concepts": ["VC08"],
        "filtered_out_objects": ["dan_day"],
        "generated_at": "2026-12-06T00:00:00+00:00",
        "audio_label": "NhaNhacCungDinhHue",
        "audio_confidence": 0.85,
        "visual_label": "NhaNhacCungDinhHue",
        "visual_confidence": 0.79,
        "frames_analyzed": 10,
    }

    summary_text, hints = service.summarize_video_evidence(rag_metadata)

    assert "Nhã nhạc cung đình Huế" in summary_text
    assert "VC01" in summary_text
    assert "trangphuc_cungdinh_vucong" in summary_text
    assert "VC08" not in summary_text
    assert "dan_day" not in summary_text
    assert "VC08" not in hints["retrieval_seed"]
    assert "dan_day" not in hints["retrieval_seed"]
    assert hints["final_label"] == "NhaNhacCungDinhHue"
    assert hints["final_display"] == "Nhã nhạc cung đình Huế"
    assert hints["positive_concepts"] == ["VC01", "VC06"]
    assert hints["object_labels"] == ["trangphuc_cungdinh_vucong", "dan_ty_ba"]


def test_chat_uses_final_display_from_rag_metadata(tmp_path: Path, monkeypatch):
    service = CulturalRAGService(
        knowledge_dir=KNOWLEDGE_DIR,
        vectordb_dir=tmp_path / "vectordb_final_display",
        weights_dir=WEIGHTS_DIR,
    )
    retrieval_queries: list[str] = []
    monkeypatch.setattr(
        service,
        "retrieve_context",
        lambda query, top_k: retrieval_queries.append(query) or [],
    )
    monkeypatch.setattr(
        service,
        "_call_gemini",
        lambda contents: ("Câu trả lời chuẩn", "test-model"),
    )

    rag_meta = {
        "video_id": "vid_quanho",
        "final_label": "QuanHoBacNinh",
        "final_display": "Dân ca Quan họ Bắc Ninh",
        "final_score": 0.72,
        "weights": {"audio": 0.5, "visual": 0.5},
        "candidate_union": ["CongChiengTayNguyen", "QuanHoBacNinh"],
        "rankings": [
            {
                "label": "QuanHoBacNinh",
                "display_name": "Dân ca Quan họ Bắc Ninh",
                "from_audio": True,
                "from_visual": True,
                "audio_score": 0.44,
                "visual_score": 1.0,
                "concept_score": 1.0,
                "object_score": 1.0,
                "final_score": 0.72,
                "matched_concepts": ["VC08"],
                "matched_objects": ["non_quai_thau"],
            }
        ],
        "supported_concepts": [
            {
                "concept_id": "VC08",
                "concept_name": "Cặp liền anh-liền chị",
                "weight": 1.0,
                "prob": 0.85,
                "target_art": "Quan họ Bắc Ninh",
            }
        ],
        "supported_objects": [
            {
                "label": "non_quai_thau",
                "display_name": "Nón quai thao",
                "count": 5,
                "weight": 1.0,
            }
        ],
        "filtered_out_concepts": [],
        "filtered_out_objects": [],
        "generated_at": "2026-12-06T00:00:00+00:00",
        "audio_label": "CongChiengTayNguyen",
        "audio_confidence": 0.48,
        "visual_label": "QuanHoBacNinh",
        "visual_confidence": 0.72,
        "frames_analyzed": 10,
    }

    res = service.chat_about_video("vid_quanho", rag_meta, "Trang phục này là gì?")
    assert retrieval_queries == ["Trang phục này là gì? (Dân ca Quan họ Bắc Ninh)"]
    assert res["answer"] == "Câu trả lời chuẩn"

