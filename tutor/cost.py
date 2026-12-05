from pydantic import BaseModel


class TurnUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0
    reasoning_chars: int = 0


EMBER = "muse-ember-1.0"
EMBER_STEP_TOKENS = 200_000

INPUT_USD_PER_MTOK = 0.10
CACHED_INPUT_USD_PER_MTOK = 0.002
OUTPUT_USD_PER_MTOK = 0.20

SPARK_USD_PER_MTOK = (INPUT_USD_PER_MTOK, CACHED_INPUT_USD_PER_MTOK, OUTPUT_USD_PER_MTOK)
EMBER_USD_PER_MTOK = (0.10, 0.004, 0.50)
EMBER_STEPPED_USD_PER_MTOK = (0.30, 0.012, 1.50)


def turn_cost_usd(usage: TurnUsage, model: str | None = None) -> float:
    if model != EMBER:
        fresh, cached, output = SPARK_USD_PER_MTOK
    elif usage.prompt_tokens > EMBER_STEP_TOKENS:
        fresh, cached, output = EMBER_STEPPED_USD_PER_MTOK
    else:
        fresh, cached, output = EMBER_USD_PER_MTOK
    return (
        (usage.prompt_tokens - usage.cached_tokens) * fresh / 1e6
        + usage.cached_tokens * cached / 1e6
        + usage.completion_tokens * output / 1e6
    )


class UsageLedger:
    def __init__(self, model: str | None = None) -> None:
        self.model = model
        self.turns = 0
        self.total = TurnUsage(prompt_tokens=0, completion_tokens=0)
        self.usd = 0.0

    def add(self, usage: TurnUsage) -> None:
        self.turns += 1
        self.total = TurnUsage(
            prompt_tokens=self.total.prompt_tokens + usage.prompt_tokens,
            completion_tokens=self.total.completion_tokens + usage.completion_tokens,
            cached_tokens=self.total.cached_tokens + usage.cached_tokens,
            reasoning_chars=self.total.reasoning_chars + usage.reasoning_chars,
        )
        self.usd += turn_cost_usd(usage, self.model)

    def cost_usd(self) -> float:
        return self.usd
