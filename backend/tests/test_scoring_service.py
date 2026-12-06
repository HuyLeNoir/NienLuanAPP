"""Unit tests for canonical label/object normalization and multimodal scoring."""
from __future__ import annotations

import json
from pathlib import Path

from app.config import WEIGHTS_DIR
from app.schemas.shared_interface import (
    PersistedVideoMetadata,
    normalize_art_label,
    normalize_object_label,
)
from app.services.scoring_service import (
    build_and_save_rag_metadata,
    score_and_filter_metadata,
)


def test_normalize_art_label_and_object_label_aliases():
    assert normalize_art_label("CongChienTayNguyen") == "CongChiengTayNguyen"
    assert normalize_art_label("HatXoanPhuTho") == "HatXoan"
    assert normalize_art_label("QuanHo") == "QuanHoBacNinh"
    assert normalize_art_label("NhaNhacCungDinhHue") == "NhaNhacCungDinhHue"
    assert normalize_art_label(None) is None
    assert normalize_art_label("   ") is None

    assert normalize_object_label("ttrangphuc_nuhatxoan") == "trangphuc_nuhatxoan"
    assert normalize_object_label("trangphuc_namhatxoan2") == "trangphuc_namhatxoan"
    assert normalize_object_label("ti_ba") == "dan_ty_ba"
    assert normalize_object_label("dan_nhi") == "dan_co"
    assert normalize_object_label("dan_day") == "dan_day"


def test_audio_visual_disagreement_resolved_by_visual_evidence_score():
    # Audio slightly favors CongChiengTayNguyen (using misspelled alias) over QuanHoBacNinh,
    # Visual classifier favors QuanHoBacNinh, and concepts/objects strongly support QuanHoBacNinh.
    metadata: PersistedVideoMetadata = {
        "video_id": "vid_disagree",
        "audio": {
            "predicted_class_name": "CongChienTayNguyen",
            "confidence": 0.48,
            "result": [
                {"label": "CongChienTayNguyen", "confidence": 0.48},
                {"label": "QuanHoBacNinh", "confidence": 0.44},
                {"label": "HatXoanPhuTho", "confidence": 0.08},
            ],
        },
        "visual_classifier": {
            "pred_label": "QuanHoBacNinh",
            "confidence": 0.72,
            "mean_preds": [
                {"label": "QuanHoBacNinh", "confidence": 0.72},
                {"label": "HatXoan", "confidence": 0.18},
                {"label": "CongChiengTayNguyen", "confidence": 0.10},
            ],
        },
        "concepts": {
            "positive_prediction": ["VC08", "VC13"],
            "mean_score": [
                {"concept_id": "VC08", "prob": 0.85},
                {"concept_id": "VC13", "prob": 0.78},
            ],
        },
        "objects": {
            "frames_analyzed": 10,
            "counts": {
                "trangphuc_quanho_nu": 6,
                "non_quai_thau": 5,
            },
        },
    }

    rag_meta = score_and_filter_metadata(metadata, weights_dir=WEIGHTS_DIR)

    assert rag_meta["final_label"] == "QuanHoBacNinh"
    assert "CongChiengTayNguyen" in rag_meta["candidate_union"]
    assert "QuanHoBacNinh" in rag_meta["candidate_union"]
    assert rag_meta["weights"] == {"audio": 0.5, "visual": 0.5}

    top_rank = rag_meta["rankings"][0]
    assert top_rank["label"] == "QuanHoBacNinh"
    assert top_rank["audio_score"] == 0.44
    assert top_rank["visual_score"] == 1.0
    assert top_rank["final_score"] == 0.72


def test_anti_hallucination_filters_unsupported_concepts_and_objects():
    # Video is NhaNhacCungDinhHue, but has noisy VC08 (Quan ho) and dan_day (Ca tru) + alias ti_ba
    metadata: PersistedVideoMetadata = {
        "video_id": "vid_noisy",
        "audio": {
            "predicted_class_name": "NhaNhacCungDinhHue",
            "confidence": 0.85,
            "result": [
                {"label": "NhaNhacCungDinhHue", "confidence": 0.85},
                {"label": "QuanHoBacNinh", "confidence": 0.10},
                {"label": "CaTru", "confidence": 0.05},
            ],
        },
        "visual_classifier": {
            "pred_label": "NhaNhacCungDinhHue",
            "confidence": 0.79,
            "mean_preds": [
                {"label": "NhaNhacCungDinhHue", "confidence": 0.79},
                {"label": "QuanHoBacNinh", "confidence": 0.15},
            ],
        },
        "concepts": {
            "positive_prediction": ["VC01", "VC06", "VC08"],
            "mean_score": [
                {"concept_id": "VC01", "prob": 0.75},
                {"concept_id": "VC06", "prob": 0.68},
                {"concept_id": "VC08", "prob": 0.71},
            ],
        },
        "objects": {
            "frames_analyzed": 10,
            "counts": {
                "trangphuc_cungdinh_vucong": 8,
                "ti_ba": 4,
                "dan_day": 1,
            },
        },
    }

    rag_meta = score_and_filter_metadata(metadata, weights_dir=WEIGHTS_DIR)

    assert rag_meta["final_label"] == "NhaNhacCungDinhHue"
    supported_cids = [c["concept_id"] for c in rag_meta["supported_concepts"]]
    assert supported_cids == ["VC01", "VC06"]
    assert rag_meta["filtered_out_concepts"] == ["VC08"]

    supported_objs = {o["label"]: o["count"] for o in rag_meta["supported_objects"]}
    assert supported_objs == {"trangphuc_cungdinh_vucong": 8, "dan_ty_ba": 4}
    assert rag_meta["filtered_out_objects"] == ["dan_day"]


def test_visual_score_handles_missing_objects_or_missing_concepts(tmp_path: Path):
    # Only concepts, no objects
    meta_only_concepts: PersistedVideoMetadata = {
        "video_id": "vid_only_concepts",
        "audio": {
            "predicted_class_name": "CaTru",
            "confidence": 0.80,
            "result": [{"label": "CaTru", "confidence": 0.80}],
        },
        "visual_classifier": {
            "pred_label": "CaTru",
            "confidence": 0.70,
            "mean_preds": [{"label": "CaTru", "confidence": 0.70}],
        },
        "concepts": {
            "positive_prediction": ["VC04", "VC09"],
            "mean_score": [],
        },
        "objects": {"frames_analyzed": 10, "counts": {}},
    }
    res1 = score_and_filter_metadata(meta_only_concepts, weights_dir=WEIGHTS_DIR)
    assert res1["final_label"] == "CaTru"
    assert res1["rankings"][0]["concept_score"] == 1.0
    assert res1["rankings"][0]["object_score"] == 0.0
    assert res1["rankings"][0]["visual_score"] == 1.0

    # Only objects, no positive concepts + test build_and_save_rag_metadata persistence
    meta_only_objects: PersistedVideoMetadata = {
        "video_id": "vid_only_objects",
        "audio": {
            "predicted_class_name": "CongChienTayNguyen",
            "confidence": 0.90,
            "result": [{"label": "CongChienTayNguyen", "confidence": 0.90}],
        },
        "visual_classifier": {
            "pred_label": "CongChiengTayNguyen",
            "confidence": 0.85,
            "mean_preds": [{"label": "CongChiengTayNguyen", "confidence": 0.85}],
        },
        "concepts": {"positive_prediction": [], "mean_score": []},
        "objects": {
            "frames_analyzed": 5,
            "counts": {"cong_chieng": 4, "trangphuc_taynguyen": 3},
        },
    }
    out_dir = tmp_path / "vid_only_objects"
    saved = build_and_save_rag_metadata(meta_only_objects, output_dir=out_dir, weights_dir=WEIGHTS_DIR)
    assert saved["final_label"] == "CongChiengTayNguyen"
    assert saved["rankings"][0]["concept_score"] == 0.0
    assert saved["rankings"][0]["object_score"] == 1.0
    assert saved["rankings"][0]["visual_score"] == 1.0

    rag_file = out_dir / "rag_metadata.json"
    assert rag_file.exists()
    persisted = json.loads(rag_file.read_text(encoding="utf-8"))
    assert persisted["final_label"] == "CongChiengTayNguyen"


def test_load_rag_metadata_builds_from_raw_and_preserves_raw_metadata(tmp_path: Path, monkeypatch):
    from app.config import KNOWLEDGE_DIR
    from app.services import video_service
    from app.services.rag_service import CulturalRAGService

    monkeypatch.setattr(video_service, "PROCESSED_DIR", tmp_path)
    video_dir = tmp_path / "vid_legacy"
    video_dir.mkdir(parents=True, exist_ok=True)
    raw_meta = {
        "video_id": "vid_legacy",
        "audio": {
            "predicted_class_name": "NhaNhacCungDinhHue",
            "confidence": 0.88,
            "result": [{"label": "NhaNhacCungDinhHue", "confidence": 0.88}],
        },
        "visual_classifier": {
            "pred_label": "NhaNhacCungDinhHue",
            "confidence": 0.81,
            "mean_preds": [{"label": "NhaNhacCungDinhHue", "confidence": 0.81}],
        },
        "concepts": {"positive_prediction": ["VC01", "VC08"], "mean_score": []},
        "objects": {"frames_analyzed": 5, "counts": {"den_long": 3, "dan_day": 1}},
    }
    raw_path = video_dir / "metadata.json"
    raw_text_before = json.dumps(raw_meta, ensure_ascii=False, indent=2)
    raw_path.write_text(raw_text_before, encoding="utf-8")

    rag_path, rag_meta = video_service.load_rag_metadata("vid_legacy")
    assert rag_path == video_dir / "rag_metadata.json"
    assert rag_path.exists()
    assert rag_meta["final_label"] == "NhaNhacCungDinhHue"
    assert rag_meta["filtered_out_concepts"] == ["VC08"]
    assert rag_meta["filtered_out_objects"] == ["dan_day"]

    service = CulturalRAGService(
        knowledge_dir=KNOWLEDGE_DIR,
        vectordb_dir=tmp_path / "vectordb",
        weights_dir=WEIGHTS_DIR,
    )
    monkeypatch.setattr(service, "retrieve_context", lambda query, top_k: [])
    monkeypatch.setattr(service, "_call_gemini", lambda contents: ("Thuyết minh test", "test-model"))

    insight = service.generate_video_insight(
        "vid_legacy",
        rag_meta,
        metadata_path=rag_path,
    )
    assert insight["summary"] == "Thuyết minh test"
    persisted_rag = json.loads(rag_path.read_text(encoding="utf-8"))
    assert persisted_rag["cultural_insight"]["summary"] == "Thuyết minh test"
    assert raw_path.read_text(encoding="utf-8") == raw_text_before


def test_video_and_chat_routes_use_rag_metadata(tmp_path: Path, monkeypatch):
    import asyncio
    from app.routes import chat as chat_route
    from app.routes import video as video_route
    from app.services import video_service

    monkeypatch.setattr(video_service, "PROCESSED_DIR", tmp_path)
    video_dir = tmp_path / "vid_route"
    video_dir.mkdir(parents=True, exist_ok=True)
    raw_meta = {
        "video_id": "vid_route",
        "audio": {
            "predicted_class_name": "CaTru",
            "confidence": 0.9,
            "result": [{"label": "CaTru", "confidence": 0.9}],
        },
        "visual_classifier": {
            "pred_label": "CaTru",
            "confidence": 0.85,
            "mean_preds": [{"label": "CaTru", "confidence": 0.85}],
        },
        "concepts": {"positive_prediction": ["VC04", "VC08"], "mean_score": []},
        "objects": {"frames_analyzed": 5, "counts": {"dan_day": 4, "guitar": 1}},
    }
    (video_dir / "metadata.json").write_text(
        json.dumps(raw_meta, ensure_ascii=False),
        encoding="utf-8",
    )

    resp = asyncio.run(video_route.get_processed_rag_metadata("vid_route"))
    body = json.loads(resp.body.decode("utf-8"))
    assert body["final_label"] == "CaTru"
    assert body["filtered_out_concepts"] == ["VC08"]
    assert body["filtered_out_objects"] == ["guitar"]

    captured: dict[str, object] = {}

    def fake_chat(video_id, rag_metadata, question, history):
        captured["video_id"] = video_id
        captured["final_label"] = rag_metadata.get("final_label")
        captured["question"] = question
        return {
            "video_id": video_id,
            "answer": "OK",
            "citations": [],
            "model": "test",
            "used_fallback": False,
        }

    monkeypatch.setattr(chat_route.rag_service, "chat_about_video", fake_chat)
    chat_res = asyncio.run(
        chat_route.chat_with_video(
            "vid_route",
            chat_route.VideoChatRequest(message="Đàn đáy là gì?", history=[]),
        )
    )
    assert chat_res["answer"] == "OK"
    assert captured["final_label"] == "CaTru"


