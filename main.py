"""命令行聊天入口（复用 agent.py 的核心逻辑）。

用法:
    .venv/Scripts/python.exe main.py
    .venv/Scripts/python.exe main.py --sqlite     # 对话持久化到 SQLite
"""

import sys

# Windows 控制台默认 GBK，强制 stdout 用 UTF-8，避免中文/emoji 打印报错
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from agent import build_agent, make_checkpointer  # noqa: E402


def main() -> None:
    use_sqlite = "--sqlite" in sys.argv
    checkpointer = make_checkpointer(use_sqlite=use_sqlite)
    agent = build_agent(checkpointer)

    print("=" * 60)
    print("聊天 Agent（模型: deepseek-v4-pro），支持天气查询")
    print(f"记忆模式: {'SQLite 持久化' if use_sqlite else '内存（重启丢失）'}")
    print("输入 q / quit / exit 退出")
    print("=" * 60)

    while True:
        try:
            question = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not question:
            continue
        if question.lower() in {"q", "quit", "exit"}:
            print("再见！")
            break

        try:
            # 命令行固定单会话，thread_id 用固定值保持多轮记忆
            result = agent.invoke(
                {"messages": [("user", question)]},
                config={"configurable": {"thread_id": "cli"}},
            )
            answer = result["messages"][-1].content
        except Exception as exc:  # noqa: BLE001
            print(f"[错误] 调用失败: {exc}")
            continue

        print(f"Agent: {answer}")


if __name__ == "__main__":
    main()