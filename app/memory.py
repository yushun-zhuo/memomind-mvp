"""
Memory store: manages content storage, chunking, embedding, and retrieval.
Uses JSON file for persistence + numpy for similarity search.
"""
import os
import json
import uuid
import time
import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .embeddings import embed_texts, embed_query, fit_tfidf_on_corpus, USE_API

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)
STORE_PATH = DATA_DIR / "memories.json"

CHUNK_SIZE = 300  # characters per chunk
CHUNK_OVERLAP = 50


@dataclass
class Memory:
    id: str
    title: str
    content: str
    source_type: str
    created_at: float
    chunks: List[str] = field(default_factory=list)
    chunk_embeddings: List = field(default_factory=list)
    tags: List[str] = field(default_factory=list)


class MemoryStore:
    def __init__(self):
        self.memories: List[Memory] = []
        self._load()

    def _load(self):
        if STORE_PATH.exists():
            data = json.loads(STORE_PATH.read_text("utf-8"))
            self.memories = [Memory(**m) for m in data]
            # Re-index embeddings for local mode (ensures consistent vector space)
            if self.memories and not USE_API:
                self._reindex_embeddings()

    def _save(self):
        STORE_PATH.write_text(
            json.dumps([asdict(m) for m in self.memories], ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    def _reindex_embeddings(self):
        """Re-fit TF-IDF on all chunks and re-embed everything. Ensures consistency."""
        all_chunks = []
        for m in self.memories:
            all_chunks.extend(m.chunks)
        if not all_chunks:
            return
        try:
            fit_tfidf_on_corpus(all_chunks)
            for m in self.memories:
                m.chunk_embeddings = embed_texts(m.chunks)
        except Exception as e:
            print(f"Warning: reindex failed: {e}")

    def _chunk_text(self, text: str) -> List[str]:
        text = text.strip()
        if len(text) <= CHUNK_SIZE:
            return [text]
        chunks = []
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunks.append(text[start:end])
            start = end - CHUNK_OVERLAP
        return chunks

    def add_memory(self, title: str, content: str, source_type: str = "笔记", tags: List[str] = None) -> Memory:
        chunks = self._chunk_text(content)

        # For local TF-IDF mode: add first, then reindex all to keep vectors consistent
        memory = Memory(
            id=str(uuid.uuid4())[:8],
            title=title,
            content=content,
            source_type=source_type,
            created_at=time.time(),
            chunks=chunks,
            chunk_embeddings=[],  # will be set by reindex
            tags=tags or []
        )
        self.memories.append(memory)

        if USE_API:
            # API mode: just embed this one
            memory.chunk_embeddings = embed_texts(chunks)
        else:
            # Local mode: reindex all for consistency
            self._reindex_embeddings()

        self._save()
        return memory

    def delete_memory(self, memory_id: str) -> bool:
        before = len(self.memories)
        self.memories = [m for m in self.memories if m.id != memory_id]
        if len(self.memories) < before:
            if not USE_API:
                self._reindex_embeddings()
            self._save()
            return True
        return False

    def list_memories(self) -> List[Dict]:
        result = []
        for m in self.memories:
            result.append({
                "id": m.id,
                "title": m.title,
                "source_type": m.source_type,
                "created_at": m.created_at,
                "preview": m.content[:100] + "..." if len(m.content) > 100 else m.content,
                "chunk_count": len(m.chunks),
                "tags": m.tags
            })
        return sorted(result, key=lambda x: x["created_at"], reverse=True)

    def get_memory(self, memory_id: str) -> Optional[Memory]:
        for m in self.memories:
            if m.id == memory_id:
                return m
        return None

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        if not self.memories:
            return []

        query_vec = np.array(embed_query(query))
        results = []

        for m in self.memories:
            if not m.chunk_embeddings:
                continue
            for i, chunk_vec in enumerate(m.chunk_embeddings):
                chunk_arr = np.array(chunk_vec)
                norm_q = np.linalg.norm(query_vec)
                norm_c = np.linalg.norm(chunk_arr)
                if norm_q == 0 or norm_c == 0:
                    continue
                score = float(np.dot(query_vec, chunk_arr) / (norm_q * norm_c))
                results.append({
                    "memory_id": m.id,
                    "title": m.title,
                    "source_type": m.source_type,
                    "chunk_text": m.chunks[i],
                    "snippet": m.content[:300] + "..." if len(m.content) > 300 else m.content,
                    "score": max(0, score),
                    "tags": m.tags
                })

        results.sort(key=lambda x: x["score"], reverse=True)
        seen = set()
        deduped = []
        for r in results:
            if r["memory_id"] not in seen:
                seen.add(r["memory_id"])
                deduped.append(r)
            if len(deduped) >= top_k:
                break

        return deduped

    def clear_all(self):
        self.memories = []
        self._save()

    def count(self) -> int:
        return len(self.memories)
