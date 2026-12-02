"""FastAPI Web 服务：在浏览器里与聊天 Agent 交互。

启动:
    .venv/Scripts/python.exe web.py
    .venv/Scripts/python.exe web.py --sqlite   # 对话持久化到 SQLite
"""

import sys

# Windows 控制台默认 GBK，强制 stdout 用 UTF-8，避免中文打印报错
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agent import build_agent, make_checkpointer

app = FastAPI(title="天气聊天 Agent")


# ===========================================================================
# 根据启动参数决定是否持久化记忆
# ===========================================================================
_use_sqlite = "--sqlite" in sys.argv
checkpointer = make_checkpointer(use_sqlite=_use_sqlite)
agent = build_agent(checkpointer)


# ===========================================================================
# 请求体模型
# ===========================================================================
class ChatRequest(BaseModel):
    message: str
    thread_id: str = "default"


# ===========================================================================
# 路由
# ===========================================================================
@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.get("/api/health")
async def health():
    return {"status": "ok", "persistent": _use_sqlite}


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    """接收用户消息，返回 Agent 回复。thread_id 用于区分不同会话。"""
    config = {"configurable": {"thread_id": req.thread_id}}
    result = agent.invoke({"messages": [("user", req.message)]}, config=config)
    reply = result["messages"][-1].content
    return {"reply": reply}


if __name__ == "__main__":
    import uvicorn

    # 生产环境同样建议用 uvicorn 命令行启动，可更精细控制 workers、端口等
    uvicorn.run(app, host="0.0.0.0", port=8000)