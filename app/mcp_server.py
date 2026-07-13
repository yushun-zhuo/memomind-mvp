"""
MemoMind MCP Server - 让 TRAE Agent 可以直接调用你的第二大脑。

提供三个MCP工具：
1. search_memory - 语义搜索记忆库
2. add_memory - 添加内容到记忆库
3. wake_up_memory - 唤醒与项目相关的记忆并生成简报

使用方式：
在 TRAE 的 MCP 配置中添加此服务器，然后在对话中直接使用。
"""
import json
import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.memory import MemoryStore
from app.embeddings import (
    generate_connection_explanation,
    generate_project_briefing,
    USE_API
)

# Initialize store
store = MemoryStore()


def send_message(msg):
    """Send JSON-RPC message to stdout."""
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def handle_request(request):
    """Handle a JSON-RPC request."""
    method = request.get("method", "")
    req_id = request.get("id")
    params = request.get("params", {})

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "memomind", "version": "0.1.0"}
            }
        }

    elif method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "search_memory",
                        "description": "在你的第二大脑（记忆库）中语义搜索相关内容。当你需要查找用户之前记录的笔记、文档、讨论、收藏时使用。",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "搜索关键词或问题描述"
                                },
                                "top_k": {
                                    "type": "integer",
                                    "description": "返回结果数量，默认5",
                                    "default": 5
                                }
                            },
                            "required": ["query"]
                        }
                    },
                    {
                        "name": "add_memory",
                        "description": "将内容保存到你的第二大脑（记忆库）中。内容可以是笔记、想法、文档摘要、网页内容等。",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string", "description": "内容标题"},
                                "content": {"type": "string", "description": "内容正文"},
                                "source_type": {
                                    "type": "string",
                                    "description": "来源类型：笔记/文档/聊天记录/收藏",
                                    "default": "笔记"
                                }
                            },
                            "required": ["title", "content"]
                        }
                    },
                    {
                        "name": "wake_up_memory",
                        "description": "启动新项目时唤醒相关记忆。搜索记忆库中与项目相关的所有内容，AI生成关联解释和项目背景简报。这是MemoMind的核心功能。",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "project_name": {"type": "string", "description": "项目名称"},
                                "project_description": {"type": "string", "description": "项目描述和方向"}
                            },
                            "required": ["project_name", "project_description"]
                        }
                    }
                ]
            }
        }

    elif method == "tools/call":
        tool_name = params.get("name", "")
        arguments = params.get("arguments", {})

        if tool_name == "search_memory":
            query = arguments.get("query", "")
            top_k = arguments.get("top_k", 5)
            results = store.search(query, top_k=top_k)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{
                        "type": "text",
                        "text": json.dumps({
                            "query": query,
                            "results": [{
                                "title": r["title"],
                                "source_type": r["source_type"],
                                "relevance": f"{r['score']:.1f}%",
                                "content": r["chunk_text"][:300]
                            } for r in results]
                        }, ensure_ascii=False, indent=2)
                    }]
                }
            }

        elif tool_name == "add_memory":
            title = arguments.get("title", "")
            content = arguments.get("content", "")
            source_type = arguments.get("source_type", "笔记")
            memory = store.add_memory(title, content, source_type)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{
                        "type": "text",
                        "text": f"✅ 已存入记忆库：{title}（ID: {memory.id}）"
                    }]
                }
            }

        elif tool_name == "wake_up_memory":
            project_name = arguments.get("project_name", "")
            project_desc = arguments.get("project_description", "")
            raw_results = store.search(project_desc, top_k=5)
            related = []
            for r in raw_results:
                explanation = generate_connection_explanation(
                    content_title=r["title"],
                    content_snippet=r["chunk_text"],
                    project_desc=project_desc
                )
                related.append({
                    "title": r["title"],
                    "source_type": r["source_type"],
                    "score": round(r["score"], 1),
                    "relevant_snippet": r["chunk_text"][:200],
                    "explanation": explanation
                })
            briefing = generate_project_briefing(project_name, project_desc, related)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{
                        "type": "text",
                        "text": f"🧠 为「{project_name}」唤醒了 {len(related)} 条相关记忆：\n\n" +
                                "\n".join([f"{i+1}. 【{r['source_type']}】{r['title']}（关联度{r['score']}%）\n   {r['explanation']}\n" for i, r in enumerate(related)]) +
                                f"\n📋 项目背景洞察：\n{briefing}"
                    }]
                }
            }

        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"}
            }

    return {"jsonrpc": "2.0", "id": req_id, "result": {}}


def main():
    """MCP server main loop (stdio transport)."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            response = handle_request(request)
            if response:
                send_message(response)
        except json.JSONDecodeError:
            continue
        except Exception as e:
            send_message({
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32603, "message": str(e)}
            })


if __name__ == "__main__":
    main()
