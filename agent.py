"""天气聊天 Agent 核心模块。

把模型、工具、Agent 组装逻辑集中在这里，CLI 与 Web 服务共用。
"""

import datetime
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


def _geocode(city: str) -> str | dict:
    """把城市名转成经纬度信息，找不到时返回错误文案。"""
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"
    geo = requests.get(
        geo_url,
        params={"name": city, "count": 3, "language": "zh", "format": "json"},
        timeout=15,
    ).json()

    results = geo.get("results") or []
    if not results:
        return f"没有找到城市「{city}」，请换一个更明确的名称重试。"

    place = results[0]
    return {
        "name": place.get("name", city),
        "country": place.get("country", ""),
        "admin": place.get("admin1", ""),
        "lat": place["latitude"],
        "lon": place["longitude"],
    }


def _weather_text(code: int) -> str:
    """天气代码转中文描述。"""
    return WMO_WEATHER_CODES.get(code, f"未知({code})")


def _parse_dates(dates: list[str] | None) -> list[str]:
    """把用户/模型给的日期列表解析成 "YYYY-MM-DD" 列表。

    允许空字符串、None、today/今天、+N（未来第 N 天）等写法，
    也允许直接给 "2026-12-03" 这样的完整日期。
    """
    if not dates:
        return []

    today = datetime.date.today()
    parsed = []
    for raw in dates:
        raw = str(raw).strip()
        if not raw:
            continue
        lowered = raw.lower()
        if lowered in {"today", "今天", "now"}:
            parsed.append(today.isoformat())
        elif raw.startswith("+") and raw[1:].isdigit():
            parsed.append((today + datetime.timedelta(days=int(raw[1:]))).isoformat())
        else:
            # 直接尝试解析日期，失败则忽略
            try:
                parsed.append(datetime.date.fromisoformat(raw).isoformat())
            except ValueError:
                continue
    # 去重并保持顺序
    return list(dict.fromkeys(parsed))


def _build_daily_response(place: dict, data: dict) -> str:
    """按日期拼当天/预报天气的返回文本，多个日期用空行分隔。"""
    daily = data.get("daily", {})
    times = daily.get("time", [])
    if not times:
        return f"「{place['name']}」暂时取不到按日期的天气数据，请稍后再试。"

    keys = {
        "天气": ("weather_code", lambda v: _weather_text(int(v))),
        "最低温": ("temperature_2m_min", lambda v: f"{v} °C"),
        "最高温": ("temperature_2m_max", lambda v: f"{v} °C"),
        "降水概率": ("precipitation_probability_max", lambda v: f"{v} %"),
        "风速": ("wind_speed_10m_max", lambda v: f"{v} km/h"),
    }

    location = f"{place['name']}（{place.get('country', '') or ''}{place.get('admin', '') or ''}）"
    blocks = []
    for i, date_str in enumerate(times):
        block = [f"地点: {location}", f"日期: {date_str}"]
        for label, (key, fmt) in keys.items():
            values = daily.get(key)
            if values is None:
                continue
            value = values[i]
            if value is None:
                continue
            block.append(f"{label}: {fmt(value)}")
        blocks.append("\n".join(block))

    return "\n\n".join(blocks)


@tool
def get_weather(city: str, dates: list[str] | None = None) -> str:
    """查询指定城市某一天或未来多天的天气（预报）。

    参数说明:
        city: 城市名称，中文或英文均可，例如 "北京"、"hangzhou"。
        dates: 要查询的日期列表，元素为 "YYYY-MM-DD" 格式，例如 ["2026-12-03"]。
            没有当前日期可对照时：
              - 今天 = 传当前日期，或传 "+0"；
              - 明天 = 传 "+1"，后天 = "+2"，以此类推。
            查询多天时一次传多个日期，例如 ["+1", "+2", "+3"]。
            不传 dates 时返回当天实时天气。

    注意: Open-Meteo 最多提供未来约 16 天的预报，超出的日期请如实告知用户。
    """
    located = _geocode(city)
    if isinstance(located, str):
        return located

    days = _parse_dates(dates)
    weather_url = "https://api.open-meteo.com/v1/forecast"

    if not days:
        # 未指定日期 -> 返回当前实时天气
        params = {
            "latitude": located["lat"],
            "longitude": located["lon"],
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "weather_code,wind_speed_10m,wind_direction_10m"
            ),
            "timezone": "auto",
        }
        data = requests.get(weather_url, params=params, timeout=15).json()
        cur = data.get("current", {})
        location = (
            f"{located['name']}（{located.get('country', '') or ''}"
            f"{located.get('admin', '') or ''}）"
        )
        return (
            f"地点: {location}\n"
            f"天气: {_weather_text(cur.get('weather_code', 0))}\n"
            f"气温: {cur.get('temperature_2m', 'N/A')} °C\n"
            f"体感: {cur.get('apparent_temperature', 'N/A')} °C\n"
            f"湿度: {cur.get('relative_humidity_2m', 'N/A')} %\n"
            f"风速: {cur.get('wind_speed_10m', 'N/A')} km/h\n"
            f"风向: {cur.get('wind_direction_10m', 'N/A')}°"
        )

    # 指定日期 -> 拉取按日预报（未来约 16 天）
    start = min(days)
    end = max(days)
    params = {
        "latitude": located["lat"],
        "longitude": located["lon"],
        "daily": (
            "weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_probability_max,wind_speed_10m_max"
        ),
        "start_date": start,
        "end_date": end,
        "timezone": "auto",
    }
    data = requests.get(weather_url, params=params, timeout=15).json()
    return _build_daily_response(located, data)


# ---------------------------------------------------------------------------
# 3. 组装 Agent
# ---------------------------------------------------------------------------
def build_system_prompt() -> str:
    """构造系统提示，注入当前日期，方便模型把“明天/后天”换算成具体日期。"""
    today = datetime.date.today().isoformat()
    return (
        "你是一个乐于助人的中文聊天助手，可以陪用户闲聊、回答各种问题。"
        f"今天是 {today}。"
        "当用户询问某地的天气时，必须调用 get_weather 工具获取实时数据，"
        "并基于工具返回的数据准确回答，不要编造天气数据。"
        "如果用户问未来某天（如“明天”“后天”“本周五”或某个具体日期）的天气，"
        "请在调用 get_weather 时传入对应的 dates 参数："
        "今天是 +0，明天是 +1，后天是 +2，以此类推；多天查询可同时传多个日期。"
        "若用户没指定具体日期，只需查当天天气，可不传 dates。"
        "回答时语言简洁、自然、友好。"
    )


SYSTEM_PROMPT = build_system_prompt()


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