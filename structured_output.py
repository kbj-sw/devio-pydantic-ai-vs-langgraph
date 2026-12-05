"""LangChain の with_structured_output 相当を Pydantic AI の output_type で書いたもの。

過去記事「LiteLLMとLangChainでPydanticスキーマに沿った構造化出力を実現してみる」と
同じスキーマ・同じ入力で動かして比較する。
"""

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.usage import UsageLimits


class TaskExtraction(BaseModel):
    """ユーザーの自然文からタスクを抽出する。"""

    title: str = Field(..., description="タスクの短いタイトル")
    priority: str = Field(..., description="high / medium / low のいずれか")
    due_date: str | None = Field(None, description="期限。YYYY-MM-DD 形式、なければnull")
    tags: list[str] = Field(default_factory=list, description="関連するタグ")


agent = Agent(
    "bedrock:jp.anthropic.claude-haiku-4-5-20251001-v1:0",
    output_type=TaskExtraction,
    instructions="ユーザー入力からタスク情報を抽出してください。今日は2026-09-13です。",
)

user_input = "明日までに取引先に提案書を送る、優先度高め。タグは営業と提案書"
result = agent.run_sync(user_input, usage_limits=UsageLimits(request_limit=4))
task = result.output

print("=== 構造化されたタスク ===")
print(f"  型       : {type(task).__name__}")
print(f"  title    : {task.title}")
print(f"  priority : {task.priority}")
print(f"  due_date : {task.due_date}")
print(f"  tags     : {task.tags}")
print(f"モデル呼び出し回数: {result.usage.requests}")
