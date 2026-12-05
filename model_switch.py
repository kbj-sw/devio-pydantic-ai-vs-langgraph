"""同じエージェント定義のまま、モデルだけを差し替えて実行する。

LiteLLM を挟んで実現していた「プロバイダー非依存」が、
Pydantic AI では組み込みのモデル指定文字列だけで済むかを確認する。
"""

from pydantic_ai import Agent
from pydantic_ai.usage import UsageLimits

agent = Agent(instructions="ユーザーの質問にツールを使って答えてください。")


@agent.tool_plain
def get_weather(city: str) -> str:
    """指定された都市の現在の天気を取得します。"""
    weather_data = {
        "東京": "晴れ、気温25°C、湿度60%",
        "大阪": "曇り、気温23°C、湿度70%",
    }
    return weather_data.get(city, f"{city}の天気データは見つかりませんでした")


@agent.tool_plain
def calculate(expression: str) -> str:
    """数式を計算します。四則演算に対応しています。"""
    allowed_chars = set("0123456789+-*/.() ")
    if not all(c in allowed_chars for c in expression):
        return "エラー: 許可されていない文字が含まれています"
    try:
        return str(eval(expression))  # noqa: S307
    except Exception as e:
        return f"計算エラー: {e}"


MODELS = [
    "bedrock:jp.anthropic.claude-haiku-4-5-20251001-v1:0",
    "anthropic:claude-haiku-4-5-20251001",
    "openai:gpt-6-luna",
]

question = "東京と大阪の気温差は何度ですか"

for model in MODELS:
    result = agent.run_sync(question, model=model, usage_limits=UsageLimits(request_limit=6))
    answer = result.output.replace("\n", " ")[:60]
    print(f"{model}")
    print(f"  出力: {answer}")
    print(f"  モデル呼び出し {result.usage.requests} 回 / ツール呼び出し {result.usage.tool_calls} 回")
