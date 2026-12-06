"""RAG service using ChromaDB and Google Gemini Free Tier for cultural heritage preservation."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from dotenv import load_dotenv

from app.config import KNOWLEDGE_DIR, VECTORDB_DIR, WEIGHTS_DIR
from app.schemas.shared_interface import (
    OBJECT_DISPLAY_NAMES,
    VISUAL_LABELS,
    ChatResponse,
    ChatTurn,
    Citation,
    ConceptInfo,
    FullResultRecord,
    InsightPayload,
    PersistedVideoMetadata,
    format_art_name,
    format_object_name,
    normalize_objects_metadata,
)
from app.services.knowledge_loader import KnowledgeChunk, load_knowledge_chunks

load_dotenv()

# Re-export for backwards compatibility with existing imports/tests
VideoMetadata = PersistedVideoMetadata


class RetrievalChunk(TypedDict):
    chunk_id: str
    art_type: str
    display_name: str
    source_title: str
    section: str
    source_file: str
    content: str
    score: float


class EvidenceHints(TypedDict):
    audio_label: str | None
    audio_display: str
    audio_confidence: float
    visual_label: str | None
    visual_display: str
    visual_confidence: float
    positive_concepts: list[str]
    object_labels: list[str]
    retrieval_seed: str


class IndexingResult(TypedDict):
    status: Literal["empty", "cached", "missing_api_key", "reindexed"]
    chunks: int
    indexed: bool
    collection: NotRequired[str]


class GeminiPart(TypedDict):
    text: str


class GeminiMessage(TypedDict):
    role: Literal["user", "model"]
    parts: list[GeminiPart]


SYSTEM_INSTRUCTION = """Bạn là Chuyên gia Nghiên cứu và Bảo tồn Di sản Nghệ thuật Biểu diễn Truyền thống Việt Nam.
Nhiệm vụ của bạn là phân tích, thuyết minh và giải đáp câu hỏi về video dựa trên:
1. Kết quả phân tích đa phương thức thô của hệ thống AI (âm thanh MERT, hình ảnh DINOv2, khái niệm bối cảnh VC01-VC14, và các đối tượng/nhạc cụ/trang phục nhận diện được).
2. Các đoạn tri thức di sản được truy xuất từ Cơ sở dữ liệu Văn hóa (VectorDB).

Nguyên tắc trả lời bắt buộc:
- Văn phong: Trang trọng, chuẩn xác về mặt thuật ngữ văn hóa - âm nhạc học, thể hiện tinh thần tôn vinh và bảo tồn giá trị di sản.
- Tính trung thực (Groundedness): Chỉ sử dụng số liệu thực tế có trong [NGỮ CẢNH VIDEO] và kiến thức có trong [TÀI LIỆU THAM KHẢO]. Không tự bịa đặt thông số hay chi tiết lịch sử không có căn cứ.
- Lưu ý tín hiệu thô: Hiện hệ thống chưa áp dụng bước bỏ phiếu hợp nhất cuối cùng; nếu mô hình Âm thanh và Hình ảnh cho kết quả khác nhau hoặc có độ tin cậy vừa phải, hãy trình bày khách quan cả hai tín hiệu kèm bằng chứng trang phục, nhạc cụ, bối cảnh quan sát được.
- Trích dẫn nguồn: Khi sử dụng thông tin từ tài liệu tham khảo, hãy trích dẫn ngắn gọn theo dạng `[Nguồn: <Tên tài liệu> - <Mục>]`."""


class CulturalRAGService:
    """Manages ChromaDB knowledge indexing and Gemini-powered cultural RAG."""

    COLLECTION_NAME = "vietnam_heritage_rag"

    def __init__(
        self,
        knowledge_dir: Path = KNOWLEDGE_DIR,
        vectordb_dir: Path = VECTORDB_DIR,
        weights_dir: Path = WEIGHTS_DIR,
    ) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.vectordb_dir = Path(vectordb_dir)
        self.weights_dir = Path(weights_dir)
        self.manifest_path = self.vectordb_dir / "index_manifest.json"

        self.embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
        self.chat_model = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
        self.fallback_chat_models = [
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-3.1-flash-lite",
        ]

        self._genai_client: Any = None
        self._chroma_client: Any = None
        self._collection: Any = None
        self._concept_map: dict[str, ConceptInfo] | None = None
        self._chunks_cache: list[KnowledgeChunk] = []
        self._content_hash: str = ""

    def _get_api_key(self) -> str:
        load_dotenv()
        return (os.getenv("GEMINI_API_KEY") or "").strip()

    def _get_genai_client(self) -> Any:
        api_key = self._get_api_key()
        if not api_key:
            return None
        if self._genai_client is None:
            from google import genai

            self._genai_client = genai.Client(api_key=api_key)
        return self._genai_client

    def _get_collection(self) -> Any:
        if self._collection is None:
            import chromadb

            self.vectordb_dir.mkdir(parents=True, exist_ok=True)
            self._chroma_client = chromadb.PersistentClient(path=str(self.vectordb_dir))
            self._collection = self._chroma_client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def _load_concept_map(self) -> dict[str, ConceptInfo]:
        if self._concept_map is not None:
            return self._concept_map
        vocab_path = self.weights_dir / "concept_vocab.json"
        mapping: dict[str, ConceptInfo] = {}
        if vocab_path.exists():
            try:
                items: list[ConceptInfo] = json.loads(vocab_path.read_text(encoding="utf-8"))
                for item in items:
                    cid = item.get("concept_id")
                    if cid:
                        mapping[cid] = item
            except Exception as exc:
                print(f"Warning: Không thể đọc concept_vocab.json: {exc}")
        self._concept_map = mapping
        return mapping

    def _embed_texts(self, texts: list[str], task_type: str) -> list[list[float]]:
        client = self._get_genai_client()
        if client is None:
            raise RuntimeError("Thiếu GEMINI_API_KEY trong môi trường.")

        from google.genai import types

        vectors: list[list[float]] = []
        batch_size = 20
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = client.models.embed_content(
                model=self.embedding_model,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            embeddings = getattr(response, "embeddings", None) or []
            for emb in embeddings:
                values = getattr(emb, "values", None)
                if values is None and isinstance(emb, dict):
                    values = emb.get("values")
                if not values:
                    raise RuntimeError("Gemini embedding response không chứa vector values.")
                vectors.append(list(values))
        return vectors

    def ensure_indexed(self, force: bool = False) -> IndexingResult:
        """Ensure knowledge_base markdown chunks are embedded and stored in ChromaDB."""
        chunks, content_hash = load_knowledge_chunks(self.knowledge_dir)
        self._chunks_cache = chunks
        self._content_hash = content_hash

        if not chunks:
            return {"status": "empty", "chunks": 0, "indexed": False}

        manifest_matches = False
        if not force and self.manifest_path.exists():
            try:
                manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                manifest_matches = (
                    manifest.get("content_hash") == content_hash
                    and manifest.get("embedding_model") == self.embedding_model
                    and manifest.get("chunk_count") == len(chunks)
                )
            except Exception:
                manifest_matches = False

        collection = self._get_collection()
        if manifest_matches and collection.count() == len(chunks):
            return {
                "status": "cached",
                "chunks": len(chunks),
                "indexed": True,
                "collection": self.COLLECTION_NAME,
            }

        if not self._get_api_key():
            return {
                "status": "missing_api_key",
                "chunks": len(chunks),
                "indexed": False,
            }

        texts = [c.to_embedding_text() for c in chunks]
        embeddings = self._embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

        if collection.count() > 0:
            self._chroma_client.delete_collection(name=self.COLLECTION_NAME)
            self._collection = self._chroma_client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            collection = self._collection

        collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.content for c in chunks],
            metadatas=[
                {
                    "art_type": c.art_type,
                    "display_name": c.display_name,
                    "source_title": c.source_title,
                    "section": c.section,
                    "object_tags": ",".join(c.object_tags),
                    "source_file": c.source_file,
                }
                for c in chunks
            ],
        )

        self.manifest_path.write_text(
            json.dumps(
                {
                    "content_hash": content_hash,
                    "embedding_model": self.embedding_model,
                    "chunk_count": len(chunks),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        return {
            "status": "reindexed",
            "chunks": len(chunks),
            "indexed": True,
            "collection": self.COLLECTION_NAME,
        }

    def _lexical_fallback_retrieve(self, query: str, top_k: int = 5) -> list[RetrievalChunk]:
        """Keyword-overlap fallback when VectorDB/Gemini API is unavailable."""
        if not self._chunks_cache:
            self._chunks_cache, self._content_hash = load_knowledge_chunks(self.knowledge_dir)
        terms = [t for t in re.findall(r"[\w_]+", query.lower()) if len(t) >= 2]
        scored: list[tuple[float, KnowledgeChunk]] = []
        for chunk in self._chunks_cache:
            haystack = (
                f"{chunk.display_name} {chunk.section} {' '.join(chunk.object_tags)} {chunk.content}"
            ).lower()
            hits = sum(1 for t in terms if t in haystack)
            if hits > 0:
                scored.append((hits / max(len(terms), 1), chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "chunk_id": chunk.chunk_id,
                "art_type": chunk.art_type,
                "display_name": chunk.display_name,
                "source_title": chunk.source_title,
                "section": chunk.section,
                "source_file": chunk.source_file,
                "content": chunk.content,
                "score": round(score, 4),
            }
            for score, chunk in scored[:top_k]
        ]

    def retrieve_context(self, query: str, top_k: int = 6) -> list[RetrievalChunk]:
        """Retrieve top-K relevant cultural & object chunks from ChromaDB."""
        index_info = self.ensure_indexed(force=False)
        if not index_info.get("indexed"):
            return self._lexical_fallback_retrieve(query, top_k=top_k)

        try:
            query_vector = self._embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
            collection = self._get_collection()
            count = collection.count()
            if count == 0:
                return []
            res = collection.query(
                query_embeddings=[query_vector],
                n_results=min(top_k, count),
                include=["documents", "metadatas", "distances"],
            )
            ids = (res.get("ids") or [[]])[0]
            docs = (res.get("documents") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]

            results: list[RetrievalChunk] = []
            for cid, doc, meta, dist in zip(ids, docs, metas, dists):
                meta = meta or {}
                similarity = max(0.0, min(1.0, 1.0 - float(dist)))
                results.append(
                    {
                        "chunk_id": cid,
                        "art_type": meta.get("art_type", ""),
                        "display_name": meta.get("display_name", ""),
                        "source_title": meta.get("source_title", ""),
                        "section": meta.get("section", ""),
                        "source_file": meta.get("source_file", ""),
                        "content": doc or "",
                        "score": round(similarity, 4),
                    }
                )
            return results
        except Exception as exc:
            print(f"Warning: VectorDB query lỗi, chuyển sang lexical fallback: {exc}")
            return self._lexical_fallback_retrieve(query, top_k=top_k)

    def summarize_video_evidence(self, metadata: PersistedVideoMetadata) -> tuple[str, EvidenceHints]:
        """Format raw 4-branch metadata.json signals into structured text and retrieval hints."""
        audio = metadata.get("audio") or {}
        visual = metadata.get("visual_classifier") or {}
        concepts = metadata.get("concepts") or {}
        objects_data = normalize_objects_metadata(metadata)

        audio_label = audio.get("predicted_class_name")
        audio_conf = float(audio.get("confidence") or 0.0)
        audio_scores = audio.get("result") or []
        top_audio = sorted(
            [item for item in audio_scores if isinstance(item, dict)],
            key=lambda x: float(x.get("confidence", 0.0)),
            reverse=True,
        )[:3]

        visual_label = visual.get("pred_label")
        visual_conf = float(visual.get("confidence") or 0.0)
        mean_preds = visual.get("mean_preds") or []
        top_visual: list[FullResultRecord] = []
        if mean_preds and isinstance(mean_preds[0], dict):
            visual_predictions = [p for p in mean_preds if isinstance(p, dict)]
            top_visual = sorted(
                visual_predictions,
                key=lambda p: float(p["confidence"]),
                reverse=True,
            )[:3]
        elif len(mean_preds) == len(VISUAL_LABELS):
            paired = sorted(
                zip(VISUAL_LABELS, mean_preds),
                key=lambda x: float(x[1]),
                reverse=True,
            )[:3]
            top_visual = [{"label": lbl, "confidence": float(prob)} for lbl, prob in paired]

        concept_map = self._load_concept_map()
        pos_ids = concepts.get("positive_prediction") or []
        mean_scores = {
            item.get("concept_id"): float(item.get("prob", 0.0))
            for item in (concepts.get("mean_score") or [])
            if isinstance(item, dict) and item.get("concept_id")
        }

        concept_lines: list[str] = []
        concept_keywords: list[str] = []
        for cid in pos_ids:
            info = concept_map.get(cid, {})
            cname = info.get("concept_name", cid)
            cdesc = info.get("visual_description", "")
            ctarget = info.get("target_art", "")
            prob = mean_scores.get(cid)
            prob_str = f" (mean prob: {prob:.1%})" if prob is not None else ""
            concept_lines.append(
                f"- {cid} ({cname}){prob_str} -> Gợi ý: {ctarget}. Mô tả: {cdesc}".strip()
            )
            concept_keywords.append(f"{cname} {ctarget}")

        counts: dict[str, int] = objects_data.get("counts") or {}
        frames_analyzed = int(objects_data.get("frames_analyzed") or 0)
        sorted_objects = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        object_lines = [
            f"- {format_object_name(lbl)}: xuất hiện {cnt} lần"
            + (f" (trên {frames_analyzed} khung hình)" if frames_analyzed else "")
            for lbl, cnt in sorted_objects
        ]
        object_keywords = [
            f"{OBJECT_DISPLAY_NAMES.get(lbl, lbl)} {lbl}" for lbl, _ in sorted_objects
        ]

        audio_top_str = ", ".join(
            f"{format_art_name(str(x.get('label')))} ({float(x.get('confidence', 0)):.1%})"
            for x in top_audio
        )
        visual_top_str = ", ".join(
            f"{format_art_name(x['label'])} ({x['confidence']:.1%})"
            for x in top_visual
        )

        summary_text = "\n".join(
            [
                f"Video ID: {metadata.get('video_id', 'unknown')}",
                f"1. Tín hiệu Âm thanh (MERT): Dự đoán cao nhất = {format_art_name(audio_label)} ({audio_conf:.1%}). Top-3: {audio_top_str or 'Không có'}",
                f"2. Tín hiệu Hình ảnh tổng thể (DINOv2): Dự đoán cao nhất = {format_art_name(visual_label)} ({visual_conf:.1%}). Top-3: {visual_top_str or 'Không có'}",
                "3. Khái niệm bối cảnh dương tính (Concepts):\n"
                + ("\n".join(concept_lines) if concept_lines else "- Không có concept vượt ngưỡng."),
                "4. Đối tượng, trang phục & nhạc cụ nhận diện được (Objects):\n"
                + ("\n".join(object_lines) if object_lines else "- Không phát hiện đối tượng đặc trưng."),
            ]
        )

        hints: EvidenceHints = {
            "audio_label": audio_label,
            "audio_display": format_art_name(audio_label),
            "audio_confidence": round(audio_conf, 4),
            "visual_label": visual_label,
            "visual_display": format_art_name(visual_label),
            "visual_confidence": round(visual_conf, 4),
            "positive_concepts": list(pos_ids),
            "object_labels": [lbl for lbl, _ in sorted_objects],
            "retrieval_seed": " ".join(
                [
                    format_art_name(audio_label),
                    format_art_name(visual_label),
                    *concept_keywords,
                    *object_keywords,
                ]
            ).strip(),
        }
        return summary_text, hints

    @staticmethod
    def _format_chunks_for_prompt(chunks: list[RetrievalChunk]) -> str:
        if not chunks:
            return "Không tìm thấy đoạn tài liệu phù hợp trong Cơ sở tri thức."
        return "\n\n".join(
            f"[{idx}] [Nguồn: {ch['source_title']} - {ch['section']}] (Độ liên quan: {ch['score']:.2f})\n"
            f"{ch['content']}"
            for idx, ch in enumerate(chunks, start=1)
        )

    @staticmethod
    def _to_citations(chunks: list[RetrievalChunk]) -> list[Citation]:
        return [
            {
                "chunk_id": ch["chunk_id"],
                "art_type": ch["art_type"],
                "source_title": ch["source_title"],
                "section": ch["section"],
                "score": ch["score"],
                "excerpt": ch["content"][:280] + ("..." if len(ch["content"]) > 280 else ""),
            }
            for ch in chunks
        ]

    def _call_gemini(self, contents: str | list[GeminiMessage]) -> tuple[str, str]:
        client = self._get_genai_client()
        if client is None:
            raise RuntimeError("Thiếu GEMINI_API_KEY trong file .env.")
        from google.genai import types

        candidates: list[str] = []
        for m in [self.chat_model, *self.fallback_chat_models]:
            if m and m not in candidates:
                candidates.append(m)

        last_exc: Exception | None = None
        for model_name in candidates:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.35,
                    ),
                )
                text = getattr(response, "text", None)
                if not text:
                    raise RuntimeError(f"Gemini model {model_name} không trả về nội dung văn bản.")
                return text.strip(), model_name
            except Exception as exc:
                last_exc = exc
                err_msg = str(exc)
                if "404" in err_msg or "NOT_FOUND" in err_msg or "no longer available" in err_msg:
                    continue
                raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Không có Gemini model khả dụng.")

    def generate_video_insight(
        self,
        video_id: str,
        metadata: PersistedVideoMetadata,
        metadata_path: Path | None = None,
        force: bool = False,
    ) -> InsightPayload:
        """Generate (or return cached) heritage preservation synthesis for a video."""
        cached = metadata.get("cultural_insight")
        if not force and isinstance(cached, dict) and cached.get("summary"):
            return cached

        evidence_text, hints = self.summarize_video_evidence(metadata)
        retrieval_query = (
            f"Tổng quan, âm nhạc, nhạc cụ, lịch sử hình thành và trang phục của "
            f"{hints['retrieval_seed']}"
        )
        chunks = self.retrieve_context(retrieval_query, top_k=6)
        citations = self._to_citations(chunks)

        prompt = (
            "Hãy lập một bản **Thuyết minh Bảo tồn Di sản Văn hóa** cho video vừa phân tích dựa trên "
            "ngữ cảnh tín hiệu AI thô và các tài liệu tham khảo dưới đây.\n\n"
            f"[NGỮ CẢNH VIDEO]\n{evidence_text}\n\n"
            f"[TÀI LIỆU THAM KHẢO]\n{self._format_chunks_for_prompt(chunks)}\n\n"
            "Hãy trình bày rõ ràng theo 4 mục ngắn gọn (dùng Markdown):\n"
            "1. **Tổng hợp quan sát đa phương thức**: Đối chiếu tín hiệu âm thanh, hình ảnh, khái niệm bối cảnh và trang phục/nhạc cụ ghi nhận được.\n"
            "2. **Tổng quan & Lịch sử hình thành thể loại**: Giới thiệu nguồn gốc, tiến trình phát triển và vị thế di sản.\n"
            "3. **Đặc trưng âm nhạc, nhạc cụ & trang phục trong video**: Giải thích vai trò nghệ thuật của các nhạc cụ/trang phục thực tế xuất hiện trong video.\n"
            "4. **Ý nghĩa bảo tồn di sản**: Nêu giá trị cần gìn giữ và phát huy (kèm trích dẫn `[Nguồn: ...]` đầy đủ)."
        )

        used_fallback = False
        used_model = self.chat_model
        try:
            summary, used_model = self._call_gemini(prompt)
        except Exception as exc:
            used_fallback = True
            summary = (
                f"**[Chế độ trích xuất tri thức cục bộ - Gemini API tạm thời không khả dụng: {exc}]**\n\n"
                f"### Tín hiệu nhận diện từ video\n{evidence_text}\n\n"
                "### Tri thức văn hóa liên quan\n"
                + "\n\n".join(
                    f"- **{c['source_title']} — {c['section']}**: {c['excerpt']}"
                    for c in citations
                )
            )

        insight_payload: InsightPayload = {
            "video_id": video_id,
            "summary": summary,
            "citations": citations,
            "signals_summary": {
                "audio_label": hints["audio_label"],
                "audio_display": hints["audio_display"],
                "audio_confidence": hints["audio_confidence"],
                "visual_label": hints["visual_label"],
                "visual_display": hints["visual_display"],
                "visual_confidence": hints["visual_confidence"],
                "positive_concepts": hints["positive_concepts"],
                "object_labels": hints["object_labels"],
            },
            "model": used_model,
            "used_fallback": used_fallback,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        if metadata_path is not None and not used_fallback:
            try:
                metadata["cultural_insight"] = insight_payload
                metadata_path.write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception as exc:
                print(f"Warning: Không thể lưu cultural_insight vào metadata.json: {exc}")

        return insight_payload

    def chat_about_video(
        self,
        video_id: str,
        metadata: PersistedVideoMetadata,
        question: str,
        history: list[ChatTurn] | None = None,
    ) -> ChatResponse:
        """Answer a user question grounded in the analyzed video and ChromaDB chunks."""
        evidence_text, hints = self.summarize_video_evidence(metadata)
        retrieval_query = f"{question} ({hints['audio_display']})"
        chunks = self.retrieve_context(retrieval_query, top_k=5)
        citations = self._to_citations(chunks)

        prompt = (
            f"[NGỮ CẢNH VIDEO (video_id={video_id})]\n{evidence_text}\n\n"
            f"[TÀI LIỆU THAM KHẢO TỪ VECTORDB]\n{self._format_chunks_for_prompt(chunks)}\n\n"
            f"[CÂU HỎI CỦA NGƯỜI DÙNG]\n{question}\n\n"
            "Hãy trả lời câu hỏi trên bằng tiếng Việt theo văn phong nghiên cứu - bảo tồn di sản văn hóa, "
            "bám sát dữ liệu video và tài liệu tham khảo, kèm trích dẫn `[Nguồn: ...]`."
        )
        contents: list[GeminiMessage] = [
            {
                "role": turn["role"],
                "parts": [{"text": turn["content"].strip()}],
            }
            for turn in (history or [])[-8:]
            if turn["content"].strip()
        ]
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        used_fallback = False
        used_model = self.chat_model
        try:
            answer, used_model = self._call_gemini(contents)
        except Exception as exc:
            used_fallback = True
            answer = (
                f"Hiện chưa thể kết nối Gemini API ({exc}). Dưới đây là các đoạn tri thức liên quan nhất "
                f"được truy xuất cho câu hỏi của bạn:\n\n"
                + "\n\n".join(
                    f"- **[Nguồn: {c['source_title']} - {c['section']}]**: {c['excerpt']}"
                    for c in citations
                )
            )

        return {
            "video_id": video_id,
            "answer": answer,
            "citations": citations,
            "model": used_model,
            "used_fallback": used_fallback,
        }


rag_service = CulturalRAGService()
