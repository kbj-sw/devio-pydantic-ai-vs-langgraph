"""LangGraph の create_agent 相当を Pydantic AI で書いたもの。

過去記事「LiteLLMとLangGraphでプロバイダー非依存のAIエージェントを構築してみる」と
同じツール・同じ質問で動かして比較する。
"""

from pydantic_ai import Agent
from pydantic_ai.usage import UsageLimits

agent = Agent(
    "bedrock:jp.anthropic.claude-haiku-4-5-20251001-v1:0",
    instructions="ユーザーの質問にツールを使って答えてください。",
)


@agent.tool_plain
def get_weather(city: str) -> str:
    """指定された都市の現在の天気を取得します。"""
    weather_data = {
        "東京": "晴れ、気温25°C、湿度60%",
        "大阪": "曇り、気温23°C、湿度70%",
        "札幌": "雪、気温-2°C、湿度80%",
        "福岡": "晴れ、気温22°C、湿度55%",
    }
    return weather_data.get(city, f"{city}の天気データは見つかりませんでした")


@agent.tool_plain
def calculate(expression: str) -> str:
    """数式を計算します。四則演算に対応しています。"""
    allowed_chars = set("0123456789+-*/.() ")
    if not all(c in allowed_chars for c in expression):
        return "エラー: 許可されていない文字が含まれています"
    try:
        result = eval(expression)  # noqa: S307
        return str(result)
    except Exception as e:
        return f"計算エラー: {e}"


result = agent.run_sync(
    "東京と大阪の天気を調べて、気温の差を計算してください",
    usage_limits=UsageLimits(request_limit=6),
)

for msg in result.all_messages():
    for part in msg.parts:
        kind = part.part_kind
        if kind == "user-prompt":
            print(f"[user] {part.content}")
        elif kind == "text":
            print(f"[text] {part.content}")
        elif kind == "tool-call":
            print(f"[tool-call] {part.tool_name}({part.args})")
        elif kind == "tool-return":
            print(f"[tool-return] {part.content}")

print()
print(f"出力    : {result.output}")
print(f"モデル呼び出し回数: {result.usage.requests} / ツール呼び出し回数: {result.usage.tool_calls}")
