"""天气聊天 Agent 核心模块。

把模型、工具、Agent 组装逻辑集中在这里，CLI 与 Web 服务共用。
"""

import os
import sqlite3

import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()  # 优先读取同目录 .env

# ---------------------------------------------------------------------------
# 1. 模型配置（中转站 OpenAI 兼容接口）
# ---------------------------------------------------------------------------
BASE_URL = os.getenv("DOBEST_BASE_URL", "https://aicoding.dobest.com/v1")
API_KEY = os.getenv("DOBEST_API_KEY", "sk-jrrBL6yI6dHDy5ExDNJ7zkS38F8A7zWo2FGmUDrgMvH90V6W")
MODEL = os.getenv("DOBEST_MODEL", "deepseek-v4-pro")

llm = ChatOpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
    model=MODEL,
    temperature=0,
    timeout=60,
)


# ---------------------------------------------------------------------------
# 2. 天气查询工具（数据源: Open-Meteo，免费无需 API Key）
# ---------------------------------------------------------------------------
WMO_WEATHER_CODES = {
    0: "晴",
    1: "大致晴朗", 2: "局部多云", 3: "阴天",
    45: "雾", 48: "雾凇",
    51: "小毛毛雨", 53: "中等毛毛雨", 55: "大毛毛雨",
    56: "轻微冻毛毛雨", 57: "较强冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨",
    66: "轻微冻雨", 67: "较强冻雨",
    71: "小雪", 73: "中雪", 75: "大雪",
    77: "雪粒",
    80: "小阵雨", 81: "中等阵雨", 82: "强阵雨",
    85: "小阵雪", 86: "大阵雪",
    95: "雷暴", 96: "雷暴伴小冰雹", 99: "雷暴伴大冰雹",
}


@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气信息（温度、体感、湿度、风速、天气现象）。

    Args:
        city: 城市名称，中文或英文均可，例如 "北京"、"shanghai"。
    """
    # 先用地理编码把城市名转成经纬度
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"
    geo = requests.get(
        geo_url,
        params={"name": city, "count": 3, "language": "zh", "format": "json"},
        timeout=15,
    ).json()

    results = geo.get("results") or []
    if not results:
        return f"没有找到城市「{city}」，请换一个更明确的名称重试。"

    # 取第一个（最匹配）的结果
    place = results[0]
    name = place.get("name", city)
    country = place.get("country", "")
    admin = place.get("admin1", "")
    lat = place["latitude"]
    lon = place["longitude"]

    # 再拉取当前天气
    weather_url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "temperature_2m,relative_humidity_2m,apparent_temperature,"
            "weather_code,wind_speed_10m,wind_direction_10m"
        ),
        "timezone": "auto",
    }
    data = requests.get(weather_url, params=params, timeout=15).json()
    cur = data.get("current", {})

    code = cur.get("weather_code", 0)
    weather_text = WMO_WEATHER_CODES.get(code, f"未知({code})")

    location = f"{name}（{country or ''}{admin or ''}）"
    return (
        f"地点: {location}\n"
        f"天气: {weather_text}\n"
        f"气温: {cur.get('temperature_2m', 'N/A')} °C\n"
        f"体感: {cur.get('apparent_temperature', 'N/A')} °C\n"
        f"湿度: {cur.get('relative_humidity_2m', 'N/A')} %\n"
        f"风速: {cur.get('wind_speed_10m', 'N/A')} km/h\n"
        f"风向: {cur.get('wind_direction_10m', 'N/A')}°"
    )


# ---------------------------------------------------------------------------
# 3. 组装 Agent
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "你是一个乐于助人的中文聊天助手，可以陪用户闲聊、回答各种问题。"
    "当用户询问某地的天气时，必须调用 get_weather 工具获取实时数据，"
    "并基于工具返回的数据准确回答，不要编造天气数据。"
    "回答时语言简洁、自然、友好。"
)


def build_agent(checkpointer):
    """用给定 checkpointer 构建 Agent（多轮记忆）。"""
    return create_agent(
        model=llm,
        tools=[get_weather],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )


def make_checkpointer(use_sqlite: bool = False, db_path: str = "chat_history.db"):
    """创建对话记忆。use_sqlite=False 时用内存（重启丢失），True 时持久化到 SQLite。"""
    if not use_sqlite:
        return InMemorySaver()

    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)


agent = build_agent(make_checkpointer())


def chat(message: str, thread_id: str = "default") -> str:
    """把用户消息交给 Agent，返回回复文本。

    Args:
        message: 用户输入。
        thread_id: 会话 id，不同 id 拥有独立的对话历史（默认共用 "default"）。
    """
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [("user", message)]}, config=config)
    # 取最后一条 AI 消息作为回复
    return result["messages"][-1].content