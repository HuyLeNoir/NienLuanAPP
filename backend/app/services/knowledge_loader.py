"""Markdown knowledge-base parser and semantic chunker for cultural heritage RAG."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from app.config import KNOWLEDGE_DIR
from app.schemas.shared_interface import format_art_name


@dataclass
class KnowledgeChunk:
    """Single semantic chunk parsed from a Markdown knowledge file."""

    chunk_id: str
    art_type: str
    display_name: str
    source_title: str
    section: str
    object_tags: list[str]
    source_file: str
    content: str

    def to_embedding_text(self) -> str:
        tags_str = ", ".join(self.object_tags)
        return (
            f"Thể loại: {self.display_name} ({self.art_type})\n"
            f"Mục: {self.section}\n"
            f"Từ khóa đối tượng: {tags_str}\n"
            f"{self.content}"
        )


def parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    """Extract simple YAML-style key: value frontmatter if present."""
    match = re.match(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n", raw_text, flags=re.DOTALL)
    if not match:
        return {}, raw_text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
    return meta, raw_text[match.end() :]


def load_knowledge_chunks(knowledge_dir: Path = KNOWLEDGE_DIR) -> tuple[list[KnowledgeChunk], str]:
    """Read all Markdown files in knowledge_dir and split them by `##` headings."""
    if not knowledge_dir.exists():
        return [], ""

    md_files = sorted(knowledge_dir.glob("*.md"))
    hasher = hashlib.sha256()
    chunks: list[KnowledgeChunk] = []

    for file_path in md_files:
        raw_text = file_path.read_text(encoding="utf-8")
        hasher.update(file_path.name.encode("utf-8"))
        hasher.update(raw_text.encode("utf-8"))

        meta, body = parse_frontmatter(raw_text)
        art_type = meta.get("art_type", file_path.stem)
        display_name = meta.get("display_name", format_art_name(art_type))
        source_title = meta.get("source_title", display_name)
        object_tags = [t.strip() for t in meta.get("object_tags", "").split(",") if t.strip()]

        sections = re.split(r"(?m)^##\s+", body)
        section_idx = 0
        for part in sections:
            cleaned = part.strip()
            if not cleaned or cleaned.startswith("# "):
                lines = [ln for ln in cleaned.splitlines() if not ln.lstrip().startswith("# ")]
                cleaned_body = "\n".join(lines).strip()
                if not cleaned_body:
                    continue
                section_title = "Giới thiệu chung"
                section_body = cleaned_body
            else:
                lines = cleaned.splitlines()
                section_title = lines[0].strip()
                section_body = "\n".join(lines[1:]).strip()
                if not section_body:
                    continue

            chunks.append(
                KnowledgeChunk(
                    chunk_id=f"{file_path.stem}__sec_{section_idx:02d}",
                    art_type=art_type,
                    display_name=display_name,
                    source_title=source_title,
                    section=section_title,
                    object_tags=object_tags,
                    source_file=file_path.name,
                    content=section_body,
                )
            )
            section_idx += 1

    return chunks, hasher.hexdigest()
