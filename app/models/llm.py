from typing import Literal

from pydantic import BaseModel, Field

# Current Claude models callers may pick from (price per 1M input / output tokens):
#   claude-fable-5-2   most capable, slowest     $8  / $40
#   claude-opus-5-5    default, strong all-round $4  / $20
#   claude-sonnet-5-5  fast, everyday work       $2  / $10
#   claude-haiku-5-5   fastest, simple tasks     $0.10 / $0.50
ClaudeModel = Literal["claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]

DEFAULT_MODEL: ClaudeModel = "claude-haiku-5-5"


class AskRequest(BaseModel):
    prompt: str = Field(min_length=1, description="What to ask the model.")
    system: str | None = Field(default=None, description="Optional instructions for how the model should answer.")
    model: ClaudeModel = Field(default=DEFAULT_MODEL, description="Which Claude model answers.")


class LLMResponse(BaseModel):
    text: str
    model: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
