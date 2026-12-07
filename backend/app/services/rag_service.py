"""RAG service using ChromaDB and Google Gemini Free Tier for cultural heritage preservation."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

from dotenv import load_dotenv

from app.config import KNOWLEDGE_DIR, VECTORDB_DIR, WEIGHTS_DIR
from app.schemas.shared_interface import (
    OBJECT_DISPLAY_NAMES,
    ChatResponse,
    ChatTurn,
    Citation,
    ConceptInfo,
    InsightPayload,
    PersistedVideoMetadata,
    RAGMetadata,
    format_art_name,
    format_object_name,
)
from app.services.knowledge_loader import KnowledgeChunk, load_knowledge_chunks
from app.services.scoring_service import score_and_filter_metadata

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
    final_label: NotRequired[str | None]
    final_display: NotRequired[str]
    final_score: NotRequired[float]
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
Nhiệm vụ của bạn là giải đáp câu hỏi về video dựa trên:
1. Kết quả hợp nhất đa phương thức đã qua chấm điểm tương thích và lọc nhiễu (nhãn thể loại hợp nhất `final_label`, điểm âm thanh/hình ảnh, cùng các bằng chứng `supported_concepts` và `supported_objects` đã được kiểm chứng).
2. Các đoạn tri thức di sản được truy xuất từ Cơ sở dữ liệu Văn hóa (VectorDB).

Nguyên tắc trả lời bắt buộc:
- Văn phong: Trang trọng, chuẩn xác về mặt thuật ngữ văn hóa - âm nhạc học, thể hiện tinh thần tôn vinh và bảo tồn giá trị di sản.
- Tính trung thực (Groundedness): Chỉ sử dụng số liệu thực tế có trong [NGỮ CẢNH VIDEO] và kiến thức có trong [TÀI LIỆU THAM KHẢO]. Không tự bịa đặt thông số hay chi tiết lịch sử không có căn cứ.
- Bám sát nhãn hợp nhất và bằng chứng đã kiểm chứng: Luôn phân tích xoay quanh nhãn thể loại hợp nhất (`final_label`) và chỉ nhắc tới các khái niệm bối cảnh (`supported_concepts`) và đối tượng/nhạc cụ/trang phục (`supported_objects`) có trong [NGỮ CẢNH VIDEO]. Không suy diễn sang các thể loại hoặc nhạc cụ khác không xuất hiện trong bằng chứng đã lọc.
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

    def _ensure_rag_metadata(
        self,
        metadata: RAGMetadata | PersistedVideoMetadata,
    ) -> RAGMetadata:
        if "final_label" in metadata and "rankings" in metadata:
            return cast(RAGMetadata, metadata)
        return score_and_filter_metadata(
            cast(PersistedVideoMetadata, metadata),
            weights_dir=self.weights_dir,
        )

    def summarize_video_evidence(
        self,
        metadata: RAGMetadata | PersistedVideoMetadata,
    ) -> tuple[str, EvidenceHints]:
        """Format scored & filtered RAGMetadata into grounded context text and retrieval hints."""
        rag_meta = self._ensure_rag_metadata(metadata)
        concept_map = self._load_concept_map()

        final_label = rag_meta.get("final_label")
        final_display = rag_meta.get("final_display") or format_art_name(final_label)
        final_score = float(rag_meta.get("final_score") or 0.0)

        audio_label = rag_meta.get("audio_label")
        audio_display = format_art_name(audio_label)
        audio_conf = float(rag_meta.get("audio_confidence") or 0.0)

        visual_label = rag_meta.get("visual_label")
        visual_display = format_art_name(visual_label)
        visual_conf = float(rag_meta.get("visual_confidence") or 0.0)

        rankings = rag_meta.get("rankings") or []
        ranking_str = ", ".join(
            f"{item['display_name']} (final={item['final_score']:.1%}, audio={item['audio_score']:.1%}, visual={item['visual_score']:.1%})"
            for item in rankings
        )

        supported_concepts = rag_meta.get("supported_concepts") or []
        concept_lines: list[str] = []
        concept_keywords: list[str] = []
        supported_concept_ids: list[str] = []
        for item in supported_concepts:
            cid = item["concept_id"]
            supported_concept_ids.append(cid)
            info = concept_map.get(cid, {})
            cname = item.get("concept_name") or info.get("concept_name") or cid
            cdesc = info.get("visual_description", "")
            ctarget = item.get("target_art") or info.get("target_art") or final_display
            prob = float(item.get("prob") or 0.0)
            weight = float(item.get("weight") or 0.0)
            prob_str = f" (prob: {prob:.1%}, weight: {weight:.1f})"
            concept_lines.append(
                f"- {cid} ({cname}){prob_str} -> Hỗ trợ: {ctarget}. Mô tả: {cdesc}".strip()
            )
            concept_keywords.append(f"{cname} {ctarget}")

        supported_objects = rag_meta.get("supported_objects") or []
        frames_analyzed = int(rag_meta.get("frames_analyzed") or 0)
        object_lines: list[str] = []
        object_keywords: list[str] = []
        supported_object_labels: list[str] = []
        for obj in supported_objects:
            lbl = obj["label"]
            cnt = int(obj.get("count") or 0)
            weight = float(obj.get("weight") or 0.0)
            supported_object_labels.append(lbl)
            frame_suffix = f" (trên {frames_analyzed} khung hình)" if frames_analyzed else ""
            object_lines.append(
                f"- {format_object_name(lbl)}: xuất hiện {cnt} lần {frame_suffix} [weight: {weight:.1f}]"
            )
            object_keywords.append(f"{OBJECT_DISPLAY_NAMES.get(lbl, lbl)} {lbl}")

        summary_text = "\n".join(
            [
                f"Video ID: {rag_meta.get('video_id', 'unknown')}",
                f"Nhãn thể loại hợp nhất (Final Label): {final_display} (Điểm hợp nhất: {final_score:.1%})",
                f"Xếp hạng ứng viên (Candidate Union): {ranking_str or 'Không có'}",
                f"1. Tín hiệu Âm thanh (MERT): {audio_display} ({audio_conf:.1%})",
                f"2. Tín hiệu Hình ảnh tổng thể (DINOv2): {visual_display} ({visual_conf:.1%})",
                "3. Khái niệm bối cảnh được kiểm chứng (Supported Concepts):\n"
                + ("\n".join(concept_lines) if concept_lines else "- Không có concept phù hợp với nhãn hợp nhất."),
                "4. Đối tượng, trang phục & nhạc cụ được kiểm chứng (Supported Objects):\n"
                + ("\n".join(object_lines) if object_lines else "- Không phát hiện đối tượng phù hợp với nhãn hợp nhất."),
            ]
        )

        retrieval_parts = [
            final_display if final_label else "",
            *concept_keywords,
            *object_keywords,
        ]
        hints: EvidenceHints = {
            "final_label": final_label,
            "final_display": final_display,
            "final_score": round(final_score, 4),
            "audio_label": audio_label,
            "audio_display": audio_display,
            "audio_confidence": round(audio_conf, 4),
            "visual_label": visual_label,
            "visual_display": visual_display,
            "visual_confidence": round(visual_conf, 4),
            "positive_concepts": supported_concept_ids,
            "object_labels": supported_object_labels,
            "retrieval_seed": " ".join(part for part in retrieval_parts if part).strip(),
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
        metadata: RAGMetadata | PersistedVideoMetadata,
        metadata_path: Path | None = None,
        force: bool = False,
    ) -> InsightPayload:
        """Generate (or return cached) heritage preservation synthesis for a video."""
        cached = metadata.get("cultural_insight")
        if not force and isinstance(cached, dict) and cached.get("summary"):
            return cached

        rag_meta = self._ensure_rag_metadata(metadata)
        evidence_text, hints = self.summarize_video_evidence(rag_meta)
        retrieval_query = (
            f"Tổng quan, âm nhạc, nhạc cụ, lịch sử hình thành và trang phục của "
            f"{hints['retrieval_seed']}"
        )
        chunks = self.retrieve_context(retrieval_query, top_k=6)
        citations = self._to_citations(chunks)

        prompt = (
            "Hãy lập một bản **Thuyết minh Bảo tồn Di sản Văn hóa** cho video vừa phân tích dựa trên "
            "ngữ cảnh đã qua chấm điểm hợp nhất, lọc bằng chứng và các tài liệu tham khảo dưới đây.\n\n"
            f"[NGỮ CẢNH VIDEO]\n{evidence_text}\n\n"
            f"[TÀI LIỆU THAM KHẢO]\n{self._format_chunks_for_prompt(chunks)}\n\n"
            "Hãy trình bày rõ ràng theo 4 mục ngắn gọn (dùng Markdown):\n"
            "1. **Tổng hợp quan sát đa phương thức**: Trình bày thể loại hợp nhất (`final_label`), đối chiếu tín hiệu âm thanh, hình ảnh và các khái niệm bối cảnh/nhạc cụ/trang phục đã được kiểm chứng.\n"
            "2. **Tổng quan & Lịch sử hình thành thể loại**: Giới thiệu nguồn gốc, tiến trình phát triển và vị thế di sản.\n"
            "3. **Đặc trưng âm nhạc, nhạc cụ & trang phục trong video**: Giải thích vai trò nghệ thuật của các nhạc cụ/trang phục đã được kiểm chứng xuất hiện trong video.\n"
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
                "final_label": hints.get("final_label"),
                "final_display": hints.get("final_display", "Chưa xác định"),
                "final_score": hints.get("final_score", 0.0),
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
                persisted_target: dict[str, Any] = dict(rag_meta)
                persisted_target["cultural_insight"] = insight_payload
                metadata_path.write_text(
                    json.dumps(persisted_target, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception as exc:
                print(f"Warning: Không thể lưu cultural_insight vào rag_metadata.json: {exc}")

        return insight_payload

    def chat_about_video(
        self,
        video_id: str,
        metadata: RAGMetadata | PersistedVideoMetadata,
        question: str,
        history: list[ChatTurn] | None = None,
    ) -> ChatResponse:
        """Answer a user question grounded in the analyzed video and ChromaDB chunks."""
        evidence_text, hints = self.summarize_video_evidence(metadata)
        target_display = (
            hints.get("final_display")
            or hints.get("audio_display")
            or "Chưa xác định"
        )
        retrieval_query = f"{question} ({target_display})"
        chunks = self.retrieve_context(retrieval_query, top_k=5)
        citations = self._to_citations(chunks)

        prompt = (
            f"[NGỮ CẢNH VIDEO (video_id={video_id})]\n{evidence_text}\n\n"
            f"[TÀI LIỆU THAM KHẢO TỪ VECTORDB]\n{self._format_chunks_for_prompt(chunks)}\n\n"
            f"[CÂU HỎI CỦA NGƯỜI DÙNG]\n{question}\n\n"
            f"Hãy trả lời câu hỏi trên bằng tiếng Việt cho câu hỏi có liên quan của người dùng."
            f"Hãy từ chối các câu hỏi không liên quan đến nội dung video hoặc kiến thức di sản Việt Nam"
            f"Bám sát dữ liệu video và tài liệu tham khảo, kèm trích dẫn `[Nguồn: ...]`."
            f"Nếu không tìm thấy thông tin trong ngữ cảnh, hãy trả lời trung thực rằng không có dữ liệu đủ để giải đáp câu hỏi."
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
