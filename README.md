# MemoMind · 记忆锚点

> 你不是没有知识，你只是忘了你有。

MemoMind 是 AI Native 的「第二大脑」产品，核心场景是：**在你启动新项目时，主动唤醒你遗忘的历史知识，帮你站在自己的肩膀上出发。**

## 快速启动

```bash
cd memomind-mvp
pip install -r requirements.txt
python3 -m app.main
```

然后打开浏览器访问 http://localhost:8765

## 项目结构

```
memomind-mvp/
├── app/
│   ├── main.py          # FastAPI 后端入口
│   ├── memory.py        # 记忆存储、分块、向量化、检索
│   ├── embeddings.py    # Embedding层 + LLM生成层（支持API模式和本地模式）
│   ├── seed_data.py     # 演示用种子数据（12条模拟记忆）
│   └── mcp_server.py   # MCP Server，供TRAE Agent调用
├── static/
│   └── index.html       # 单页前端应用
├── data/                # 记忆数据存储目录
├── mcp_config.json      # TRAE MCP配置示例
├── requirements.txt
└── README.md
```

## 两种运行模式

1. **本地演示模式**（默认，零配置）：使用 TF-IDF + jieba 分词进行中文语义检索，使用模板生成简报。无需任何API Key，开箱即用。

2. **API模式**：设置环境变量 `OPENAI_API_KEY` 和可选的 `OPENAI_BASE_URL`，即可使用真实的Embedding和LLM，获得更好的语义理解和更自然的简报生成。

```bash
export OPENAI_API_KEY="your-key-here"
python3 -m app.main
```

## 演示流程

1. 启动后系统已预置12条种子数据（模拟产品经理小李关于「智能客服」的知识积累）
2. 在输入框中输入新项目名称和描述（如「智能客服多轮对话升级」）
3. 点击「唤醒记忆」，AI会找到相关的历史内容并生成项目背景简报
4. 也可以通过左侧面板添加自己的笔记、网页链接、文本文件

## 核心API

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/status` | GET | 系统状态 |
| `/api/memories` | GET | 获取所有记忆列表 |
| `/api/memories/text` | POST | 添加文本记忆 |
| `/api/memories/url` | POST | 添加网页内容 |
| `/api/memories/file` | POST | 上传文件 |
| `/api/search` | POST | 核心功能：唤醒记忆 + 生成简报 |
| `/api/seed` | POST | 重置为演示数据 |

## 与TRAE生态集成

MemoMind 提供 MCP Server，可以在 TRAE IDE / Work 中作为 MCP 服务器添加，让 Agent 直接访问你的记忆库：

1. 在TRAE的MCP配置中添加 `mcp_config.json` 中的配置
2. 重启TRAE后，Agent即可使用三个工具：
   - `search_memory` - 搜索记忆库
   - `add_memory` - 添加记忆
   - `wake_up_memory` - 唤醒项目相关记忆并生成简报

## 技术架构

- **后端**：FastAPI + numpy（余弦相似度检索）
- **NLP**：jieba分词 + TF-IDF（本地模式）/ OpenAI Embedding（API模式）
- **文本生成**：模板引擎（本地模式）/ GPT-4o-mini（API模式）
- **网页抓取**：trafilatura + BeautifulSoup
- **前端**：单HTML文件，零依赖
- **MCP**：标准stdio MCP Server
