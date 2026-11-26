"""基于 LangChain + LangGraph 的天气查询 Agent。

使用中转站 OpenAI 兼容接口:
    base_url = https://aicoding.dobest.com/v1
    model    = deepseek-v4-pro
"""

import os
import sys

import requests

# Windows 控制台默认 GBK，强制 stdout 用 UTF-8，避免中文/emoji 打印报错
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

# ---------------------------------------------------------------------------
# 1. 模型配置（中转站 OpenAI 兼容接口）
# ---------------------------------------------------------------------------
BASE_URL = "https://aicoding.dobest.com/v1"
API_KEY = os.getenv("DOBEST_API_KEY", "sk-jrrBL6yI6dHDy5ExDNJ7zkS38F8A7zWo2FGmUDrgMvH90V6W")
MODEL = "deepseek-v4-pro"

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
    "你是一个乐于助人的天气查询助手。"
    "当用户询问某地天气时，调用 get_weather 工具获取实时数据，"
    "然后用简洁友好的中文回答用户。不要编造天气数据。"
)

agent = create_react_agent(
    model=llm,
    tools=[get_weather],
    prompt=SYSTEM_PROMPT,
)


def query_weather(question: str) -> str:
    """把问题交给 Agent，返回最终回答文本。"""
    result = agent.invoke({"messages": [("user", question)]})
    # 取最后一条 AI 消息作为最终答案
    return result["messages"][-1].content


def main() -> None:
    print("=" * 60)
    print("天气查询 Agent（模型: deepseek-v4-pro）")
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
            answer = query_weather(question)
        except Exception as exc:  # noqa: BLE001
            print(f"[错误] 调用失败: {exc}")
            continue

        print(f"Agent: {answer}")


if __name__ == "__main__":
    main()