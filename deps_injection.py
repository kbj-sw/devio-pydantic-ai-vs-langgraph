"""Pydantic AI の依存注入（deps_type + RunContext）。

実行ごとに変わる値を run() の引数として型付きで渡し、ツールの第1引数で受け取る。
LangChain の create_agent にも context_schema + ToolRuntime という同等の仕組みがあり、
違いは依存の型がエージェント自身の型パラメータに現れるかどうか。
"""

from dataclasses import dataclass

from pydantic_ai import Agent, RunContext
from pydantic_ai.usage import UsageLimits


@dataclass
class UserContext:
    """1 リクエストぶんの実行コンテキスト。"""

    user_id: str
    home_city: str
    plan: str


agent = Agent(
    "bedrock:jp.anthropic.claude-haiku-4-5-20251001-v1:0",
    deps_type=UserContext,
    instructions="ユーザーの居住地を踏まえて、ツールで調べた情報から簡潔に答えてください。",
)


@agent.instructions
def add_user_info(ctx: RunContext[UserContext]) -> str:
    """システムプロンプトを実行時の依存から組み立てる。"""
    return f"問い合わせ元のユーザーは {ctx.deps.user_id}、居住地は {ctx.deps.home_city}、契約プランは {ctx.deps.plan} です。"


@agent.tool
def get_weather(ctx: RunContext[UserContext], city: str | None = None) -> str:
    """都市の天気を取得します。city を省略するとユーザーの居住地を使います。"""
    target = city or ctx.deps.home_city
    weather_data = {
        "東京": "晴れ、気温25°C、湿度60%",
        "大阪": "曇り、気温23°C、湿度70%",
        "札幌": "雪、気温-2°C、湿度80%",
        "福岡": "晴れ、気温22°C、湿度55%",
    }
    return f"{target}: {weather_data.get(target, 'データなし')}"


@agent.tool
def get_alert_quota(ctx: RunContext[UserContext]) -> str:
    """契約プランに応じた通知の上限を返します。"""
    quota = {"free": 3, "pro": 50}.get(ctx.deps.plan, 0)
    return f"プラン {ctx.deps.plan} の通知上限は 1 日 {quota} 件です。"


for deps in [
    UserContext(user_id="U001", home_city="札幌", plan="free"),
    UserContext(user_id="U002", home_city="福岡", plan="pro"),
]:
    result = agent.run_sync(
        "今日の天気と、私が受け取れる通知の上限を教えてください",
        deps=deps,
        usage_limits=UsageLimits(request_limit=4),
    )
    print(f"--- {deps.user_id} ({deps.home_city} / {deps.plan}) ---")
    print(result.output)
    print(f"モデル呼び出し回数: {result.usage.requests} / ツール呼び出し回数: {result.usage.tool_calls}")
    print()
