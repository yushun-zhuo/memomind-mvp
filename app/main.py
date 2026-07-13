"""
MemoMind MVP - FastAPI Backend
Provides REST API for memory management, semantic search, and briefing generation.
"""
import os
import sys
import json
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .memory import MemoryStore
from .embeddings import (
    extract_url_content,
    generate_connection_explanation,
    generate_project_briefing,
    USE_API
)
from .seed_data import seed_if_empty

app = FastAPI(title="MemoMind MVP", version="0.1.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files
STATIC_DIR = Path(__file__).parent.parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Initialize memory store
store = MemoryStore()
seed_if_empty(store)


# ---------- Request / Response Models ----------

class TextMemoryRequest(BaseModel):
    title: str
    content: str
    source_type: str = "笔记"
    tags: List[str] = []


class URLMemoryRequest(BaseModel):
    url: str
    title: Optional[str] = None


class ProjectRequest(BaseModel):
    name: str
    description: str
    top_k: int = 5


# ---------- API Routes ----------

@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the frontend."""
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/status")
async def status():
    """Get system status."""
    return {
        "mode": "API模式（LLM已连接）" if USE_API else "本地演示模式（TF-IDF）",
        "memory_count": store.count(),
        "api_connected": USE_API
    }


@app.get("/api/memories")
async def list_memories():
    """List all memories."""
    return {"memories": store.list_memories(), "count": store.count()}


@app.post("/api/memories/text")
async def add_text_memory(req: TextMemoryRequest):
    """Add a text note as memory."""
    memory = store.add_memory(
        title=req.title,
        content=req.content,
        source_type=req.source_type,
        tags=req.tags
    )
    return {"status": "ok", "memory_id": memory.id, "message": f"已添加到记忆库：{memory.title}"}


@app.post("/api/memories/url")
async def add_url_memory(req: URLMemoryRequest):
    """Add content from a URL."""
    try:
        extracted = extract_url_content(req.url)
        title = req.title or extracted["title"]
        memory = store.add_memory(
            title=title,
            content=extracted["content"],
            source_type=extracted["source_type"],
            tags=["网页链接"]
        )
        return {
            "status": "ok",
            "memory_id": memory.id,
            "message": f"已抓取网页并添加到记忆库：{title}",
            "content_length": len(extracted["content"])
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"抓取网页失败: {str(e)}")


@app.post("/api/memories/file")
async def add_file_memory(
    file: UploadFile = File(...),
    source_type: str = Form("文档")
):
    """Upload a text/markdown file as memory."""
    try:
        content = await file.read()
        text = content.decode("utf-8")
        title = file.filename
        memory = store.add_memory(
            title=title,
            content=text,
            source_type=source_type,
            tags=["文件上传"]
        )
        return {"status": "ok", "memory_id": memory.id, "message": f"文件已添加：{title}"}
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="仅支持文本文件（.txt, .md等），PDF/Word解析将在后续版本支持")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"文件处理失败: {str(e)}")


@app.get("/api/memories/{memory_id}")
async def get_memory(memory_id: str):
    """Get full content of a single memory."""
    memory = store.get_memory(memory_id)
    if not memory:
        raise HTTPException(status_code=404, detail="未找到该记忆")
    from dataclasses import asdict
    data = asdict(memory)
    # Convert timestamp to readable format
    import time as _time
    data["created_at_str"] = _time.strftime("%Y-%m-%d %H:%M", _time.localtime(memory.created_at))
    return data


@app.delete("/api/memories/{memory_id}")
async def delete_memory(memory_id: str):
    """Delete a memory."""
    if store.delete_memory(memory_id):
        return {"status": "ok", "message": "已删除"}
    raise HTTPException(status_code=404, detail="未找到该记忆")


@app.post("/api/memories/clear")
async def clear_memories():
    """Clear all memories (for demo reset)."""
    store.clear_all()
    return {"status": "ok", "message": "记忆库已清空"}


@app.post("/api/search")
async def search_memories(req: ProjectRequest):
    """
    Core feature: Search for related memories and generate explanations.
    This is the 'memory wake-up' function.
    """
    # 1. Semantic search
    raw_results = store.search(req.description, top_k=req.top_k)

    if not raw_results:
        return {
            "project_name": req.name,
            "project_description": req.description,
            "related": [],
            "briefing": "记忆库中暂时没有相关内容。试着先添加一些笔记、文档或网页链接吧！"
        }

    # 2. Generate connection explanations
    related = []
    for r in raw_results:
        explanation = generate_connection_explanation(
            content_title=r["title"],
            content_snippet=r["chunk_text"],
            project_desc=req.description
        )
        related.append({
            "memory_id": r["memory_id"],
            "title": r["title"],
            "source_type": r["source_type"],
            "score": round(r["score"] * 100, 1),
            "relevant_snippet": r["chunk_text"][:200] + "..." if len(r["chunk_text"]) > 200 else r["chunk_text"],
            "explanation": explanation,
            "tags": r.get("tags", [])
        })

    # 3. Generate project briefing
    briefing = generate_project_briefing(
        project_name=req.name,
        project_desc=req.description,
        related_contents=related
    )

    return {
        "project_name": req.name,
        "project_description": req.description,
        "related_count": len(related),
        "related": related,
        "briefing": briefing
    }


@app.post("/api/seed")
async def reset_seed():
    """Reset to demo seed data."""
    store.clear_all()
    seed_if_empty(store)
    return {"status": "ok", "message": f"已重置为演示数据（{store.count()}条记忆）", "count": store.count()}


# ---------- Run ----------

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8765))
    print("=" * 50)
    print("🧠 MemoMind MVP - 记忆锚点")
    print(f"📊 运行模式: {'API模式' if USE_API else '本地演示模式'}")
    print(f"📚 记忆数量: {store.count()}")
    print(f"🌐 服务地址: http://0.0.0.0:{port}")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=port)
