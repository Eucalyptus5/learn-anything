from pydantic import BaseModel


class TurnUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0
    reasoning_chars: int = 0


INPUT_USD_PER_MTOK = 0.10
CACHED_INPUT_USD_PER_MTOK = 0.002
OUTPUT_USD_PER_MTOK = 0.20


def turn_cost_usd(usage: TurnUsage) -> float:
    return (
        (usage.prompt_tokens - usage.cached_tokens) * INPUT_USD_PER_MTOK / 1e6
        + usage.cached_tokens * CACHED_INPUT_USD_PER_MTOK / 1e6
        + usage.completion_tokens * OUTPUT_USD_PER_MTOK / 1e6
    )


class UsageLedger:
    def __init__(self) -> None:
        self.turns = 0
        self.total = TurnUsage(prompt_tokens=0, completion_tokens=0)

    def add(self, usage: TurnUsage) -> None:
        self.turns += 1
        self.total = TurnUsage(
            prompt_tokens=self.total.prompt_tokens + usage.prompt_tokens,
            completion_tokens=self.total.completion_tokens + usage.completion_tokens,
            cached_tokens=self.total.cached_tokens + usage.cached_tokens,
            reasoning_chars=self.total.reasoning_chars + usage.reasoning_chars,
        )

    def cost_usd(self) -> float:
        return turn_cost_usd(self.total)
