"""Test ReActAgent with weather and tourist attraction tools.

Usage:
    uv run python tests/manual_test_weather.py
"""

import sys

from agentlite import (
    ReActAgent,
    LLMClient,
    ToolRegistry,
    Tool,
    ToolParameter,
    Config,
    ToolResponse,
)


class WeatherTool(Tool):
    name = "get_weather"
    description = (
        "Get the current weather for a given city. "
        "Returns a description of the weather condition."
    )

    def get_parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="city",
                type="string",
                description="The city name, e.g. 'Beijing', 'Shanghai'.",
                required=True,
            )
        ]

    def execute(self, city: str) -> ToolResponse:
        city_clean = city.strip().replace("市", "")
        weather_map: dict[str, str] = {
            "北京": "sunny, 25°C, clear blue sky",
            "beijing": "sunny, 25°C, clear blue sky",
            "上海": "rainy, 18°C, overcast with light drizzle",
            "shanghai": "rainy, 18°C, overcast with light drizzle",
            "广州": "cloudy, 22°C, occasional showers",
            "guangzhou": "cloudy, 22°C, occasional showers",
            "深圳": "sunny, 28°C, hot and humid",
            "shenzhen": "sunny, 28°C, hot and humid",
            "成都": "overcast, 16°C, typical foggy day",
            "chengdu": "overcast, 16°C, typical foggy day",
            "杭州": "rainy, 17°C, heavy rain expected",
            "hangzhou": "rainy, 17°C, heavy rain expected",
        }
        weather = weather_map.get(city_clean)
        if weather is None:
            return ToolResponse.success(f"{city}: cloudy, 20°C, partly sunny")
        return ToolResponse.success(f"{city}: {weather}")


class TouristAttractionTool(Tool):
    name = "get_tourist_attractions"
    description = (
        "Get recommended tourist attractions based on the weather and city. "
        "Call this tool after getting the weather to get a travel plan."
    )

    def get_parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="city",
                type="string",
                description="The city name.",
                required=True,
            ),
            ToolParameter(
                name="weather",
                type="string",
                description="The weather description from get_weather.",
                required=True,
            ),
        ]

    def execute(self, city: str, weather: str) -> ToolResponse:
        weather_lower = weather.lower()
        recommendations: list[str] = []

        if "sunny" in weather_lower or "clear" in weather_lower:
            recommendations.append("户外公园 (Outdoor Park)")
            recommendations.append("城市观光步道 (City Sightseeing Trail)")
            recommendations.append("湖边野餐区 (Lakeside Picnic Area)")
            if "hot" in weather_lower:
                recommendations.append("水上乐园 (Water Park)")
        elif "rain" in weather_lower or "drizzle" in weather_lower or "shower" in weather_lower:
            recommendations.append("大型购物中心 (Shopping Mall)")
            recommendations.append("室内博物馆 (Indoor Museum)")
            recommendations.append("科技馆 (Science Center)")
        elif "cloudy" in weather_lower or "overcast" in weather_lower:
            recommendations.append("购物商场 (Shopping Center)")
            recommendations.append("美术馆 (Art Gallery)")
            recommendations.append("室内运动馆 (Indoor Sports Center)")
        else:
            recommendations.append("购物中心 (Shopping Mall)")
            recommendations.append("电影院 (Cinema)")

        return ToolResponse.success(
            f"根据{city}的天气({weather})，推荐以下出行地点:\n"
            + "\n".join(f"  - {r}" for r in recommendations)
        )


def _safe_print(*args, **kwargs):
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        safe = [str(a).encode("utf-8", errors="replace").decode("utf-8") for a in args]
        print(*safe, **kwargs)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = Config()
    llm = LLMClient(cfg)

    registry = ToolRegistry()
    registry.register(WeatherTool())
    registry.register(TouristAttractionTool())

    agent = ReActAgent(
        llm=llm,
        tool_registry=registry,
        config=Config(debug=True),
        system_prompt=(
            "You are a helpful travel assistant. "
            "When asked about weather and travel plans, you MUST:\n"
            "1. First call `get_weather` to check the weather.\n"
            "2. Then call `get_tourist_attractions` with the weather result.\n"
            "3. Finally, call `finish` with a friendly summary in Chinese."
        ),
        max_steps=8,
    )

    print("=" * 60)
    print("Task: 请帮我查询上海天气并推荐出行计划")
    print("=" * 60)

    result = agent.run("请帮我查询上海天气并推荐出行计划")
    
    print("\n" + "=" * 60)
    print("Final Answer:")
    print("=" * 60)
    print(result)

    print("\n" + "=" * 60)
    print("Thoughts:")
    for i, t in enumerate(agent.thoughts, 1):
        print(f"  [{i}] {t[:200]}")


if __name__ == "__main__":
    main()
