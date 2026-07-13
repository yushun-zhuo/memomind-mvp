"""
Embedding & LLM layer.
Supports two modes:
1. API mode (OPENAI_API_KEY set): uses OpenAI-compatible API
2. Local fallback: TF-IDF + jieba for Chinese text, template-based generation
"""
import os
import re
import json
import hashlib
import numpy as np
from typing import List, Optional

# ---------- Check for API availability ----------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
USE_API = bool(OPENAI_API_KEY)

# For local embeddings
_tfidf_vectorizer = None
_tfidf_fitted = False


def _init_tfidf():
    """Initialize TF-IDF vectorizer for local mode."""
    global _tfidf_vectorizer, _tfidf_fitted
    from sklearn.feature_extraction.text import TfidfVectorizer
    import jieba
    def tokenize_zh(text):
        return list(jieba.cut(text))
    _tfidf_vectorizer = TfidfVectorizer(
        tokenizer=tokenize_zh,
        token_pattern=None,
        max_features=5000,
        ngram_range=(1, 2)
    )
    _tfidf_fitted = True


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of texts into vectors."""
    if USE_API:
        return _embed_with_api(texts)
    else:
        return _embed_with_tfidf(texts)


def embed_query(text: str) -> List[float]:
    """Embed a single query text."""
    return embed_texts([text])[0]


def _embed_with_api(texts: List[str]) -> List[List[float]]:
    """Use OpenAI-compatible API for embeddings."""
    import requests
    resp = requests.post(
        f"{OPENAI_BASE_URL}/embeddings",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
        json={"model": "text-embedding-3-small", "input": texts},
        timeout=30
    )
    resp.raise_for_status()
    data = resp.json()
    return [item["embedding"] for item in data["data"]]


def _embed_with_tfidf(texts: List[str]) -> List[List[float]]:
    """Local TF-IDF based embeddings (works for demo without API)."""
    global _tfidf_vectorizer, _tfidf_fitted
    if not _tfidf_fitted:
        _init_tfidf()
    try:
        matrix = _tfidf_vectorizer.transform(texts)
        return matrix.toarray().tolist()
    except Exception:
        # If not fitted yet (first call), fit on these texts
        _tfidf_vectorizer.fit(texts)
        matrix = _tfidf_vectorizer.transform(texts)
        return matrix.toarray().tolist()


def fit_tfidf_on_corpus(corpus: List[str]):
    """Fit TF-IDF on the full corpus (call after loading all memories)."""
    global _tfidf_vectorizer, _tfidf_fitted
    from sklearn.feature_extraction.text import TfidfVectorizer
    import jieba
    def tokenize_zh(text):
        return list(jieba.cut(text))
    _tfidf_vectorizer = TfidfVectorizer(
        tokenizer=tokenize_zh,
        token_pattern=None,
        max_features=5000,
        ngram_range=(1, 2)
    )
    _tfidf_vectorizer.fit(corpus)
    _tfidf_fitted = True


# ---------- LLM text generation ----------

def generate_connection_explanation(content_title: str, content_snippet: str, project_desc: str) -> str:
    """Generate an explanation of why a piece of content is relevant to the project."""
    if USE_API:
        return _llm_generate(
            f"请用1-2句话简要说明以下历史内容与新项目的关联。不要泛泛而谈，要具体指出内容中哪个点与项目相关。\n\n"
            f"【新项目描述】{project_desc}\n\n"
            f"【历史内容标题】{content_title}\n"
            f"【历史内容摘要】{content_snippet[:300]}\n\n"
            f"关联说明："
        )
    else:
        return _template_connection_explanation(content_title, content_snippet, project_desc)


def generate_project_briefing(project_name: str, project_desc: str, related_contents: list) -> str:
    """Generate a structured project briefing based on related contents."""
    if USE_API:
        contents_text = ""
        for i, c in enumerate(related_contents):
            contents_text += f"\n[{i+1}] {c['title']}\n{c['snippet'][:500]}\n"
        prompt = (
            f"你是用户的AI第二大脑。请基于以下与新项目相关的历史内容，生成一份结构化的项目背景简报。\n\n"
            f"【项目名称】{project_name}\n"
            f"【项目描述】{project_desc}\n\n"
            f"【相关历史内容】{contents_text}\n\n"
            f"请生成以下结构的简报（用Markdown格式）：\n"
            f"## 项目背景洞察\n"
            f"用2-3句话总结从历史内容中发现的关键洞察。\n\n"
            f"## 相关历史要点\n"
            f"列出3-5条最值得关注的历史积累，每条说明来源和价值。\n\n"
            f"## 建议关注方向\n"
            f"基于历史经验，给出2-3条启动建议。\n\n"
            f"简报："
        )
        return _llm_generate(prompt)
    else:
        return _template_briefing(project_name, project_desc, related_contents)


def _llm_generate(prompt: str) -> str:
    """Call LLM API for text generation."""
    import requests
    resp = requests.post(
        f"{OPENAI_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "你是MemoMind，用户的AI第二大脑。你擅长发现知识之间的关联，并用简洁、有洞察力的方式表达。"},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.7,
            "max_tokens": 1000
        },
        timeout=30
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _template_connection_explanation(title: str, snippet: str, project: str) -> str:
    """Template-based connection explanation for local demo mode."""
    # Extract keywords from project
    import jieba
    project_words = set(w for w in jieba.cut(project) if len(w) >= 2)
    title_words = set(w for w in jieba.cut(title + snippet) if len(w) >= 2)
    common = project_words & title_words
    if common:
        kw = "、".join(list(common)[:3])
        return f"这篇内容涉及「{kw}」，与你当前新项目的核心方向高度相关，其中提到的观点可能对你的项目规划有参考价值。"
    return f"这篇内容在语义上与你的新项目存在关联，虽然表面关键词不完全相同，但探讨的问题域有重叠，建议仔细回顾。"


def _template_briefing(project_name: str, project_desc: str, contents: list) -> str:
    """Template-based briefing for local demo mode."""
    lines = []
    lines.append(f"## 项目背景洞察\n")
    lines.append(f"在启动「{project_name}」之前，你的记忆库中有 {len(contents)} 条相关历史积累。这些内容跨越了不同时间段，涵盖了竞品分析、讨论记录和个人思考，为你提供了宝贵的经验基础。以下是关键洞察：\n")

    lines.append(f"## 相关历史要点\n")
    for i, c in enumerate(contents[:5]):
        lines.append(f"**{i+1}. {c['title']}**")
        snippet = c.get('relevant_snippet') or c.get('snippet', '')
        lines.append(f"> {snippet[:150]}...")
        lines.append(f"*来源：{c.get('source_type', '笔记')} · 关联度 {c.get('score', 0):.1f}%*\n")

    lines.append(f"## 建议关注方向\n")
    lines.append(f"1. **历史经验复用**：以上内容中已有被验证过的结论，避免重复踩坑。")
    lines.append(f"2. **知识缺口识别**：关注历史内容中提到但未深入的方向，可能是新项目的突破点。")
    lines.append(f"3. **视角整合**：不同来源的内容可能提供了不同视角（竞品、团队讨论、个人思考），建议整合后形成完整判断。")

    return "\n".join(lines)


# ---------- URL content extraction ----------

def extract_url_content(url: str) -> dict:
    """Extract title and main content from a URL."""
    import trafilatura
    downloaded = trafilatura.fetch_url(url)
    if downloaded:
        result = trafilatura.extract(downloaded, output_format='json', with_metadata=True)
        if result:
            data = json.loads(result)
            return {
                "title": data.get("title", url),
                "content": data.get("text", ""),
                "source_type": "网页"
            }
    # Fallback
    import requests
    from bs4 import BeautifulSoup
    resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    resp.encoding = resp.apparent_encoding
    soup = BeautifulSoup(resp.text, "html.parser")
    title = soup.title.string.strip() if soup.title else url
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    return {"title": title, "content": text[:5000], "source_type": "网页"}
