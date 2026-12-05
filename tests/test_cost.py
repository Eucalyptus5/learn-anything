import pytest

from tests.test_reasoning import DONE, PROMPT, _delta_frame, _frame, _raw_client, _settings
from tutor.cost import (
    CACHED_INPUT_USD_PER_MTOK,
    EMBER,
    INPUT_USD_PER_MTOK,
    OUTPUT_USD_PER_MTOK,
    TurnUsage,
    UsageLedger,
    turn_cost_usd,
)
from tutor.reasoning import ReasoningClient


def _usage_frame(
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int | None = None,
) -> str:
    usage: dict[str, object] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return _frame(
        {
            "id": "c",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [],
            "usage": usage,
        }
    )


def test_uncached_turn_is_priced_at_input_and_output_rates_and_ignores_reasoning() -> None:
    usage = TurnUsage(prompt_tokens=2300, completion_tokens=150)
    assert turn_cost_usd(usage) == pytest.approx(0.00026, rel=1e-6)

    with_reasoning = TurnUsage(prompt_tokens=2300, completion_tokens=150, reasoning_chars=4000)
    assert turn_cost_usd(with_reasoning) == turn_cost_usd(usage)


def test_cached_prompt_tokens_are_billed_only_at_the_cached_rate() -> None:
    usage = TurnUsage(prompt_tokens=2300, completion_tokens=150, cached_tokens=1800)
    assert turn_cost_usd(usage) == pytest.approx(0.0000836, rel=1e-6)


def test_ledger_accumulates_across_turns() -> None:
    ledger = UsageLedger()
    assert ledger.turns == 0
    assert ledger.total == TurnUsage(prompt_tokens=0, completion_tokens=0)
    assert ledger.cost_usd() == 0.0

    turns = [
        TurnUsage(
            prompt_tokens=2300, completion_tokens=150, cached_tokens=1800, reasoning_chars=400
        ),
        TurnUsage(prompt_tokens=500, completion_tokens=80, cached_tokens=100, reasoning_chars=50),
        TurnUsage(
            prompt_tokens=1200, completion_tokens=300, cached_tokens=600, reasoning_chars=900
        ),
    ]
    for usage in turns:
        ledger.add(usage)

    assert ledger.turns == 3
    assert ledger.total.prompt_tokens == sum(t.prompt_tokens for t in turns)
    assert ledger.total.completion_tokens == sum(t.completion_tokens for t in turns)
    assert ledger.total.cached_tokens == sum(t.cached_tokens for t in turns)
    assert ledger.total.reasoning_chars == sum(t.reasoning_chars for t in turns)

    expected = sum(turn_cost_usd(t) for t in turns)
    assert ledger.cost_usd() == pytest.approx(expected)


def test_ember_is_priced_below_the_step() -> None:
    usage = TurnUsage(prompt_tokens=100_000, completion_tokens=2_000, cached_tokens=40_000)

    assert turn_cost_usd(usage, EMBER) == pytest.approx(0.00716, rel=1e-9)


def test_ember_steps_at_two_hundred_thousand() -> None:
    at_the_step = TurnUsage(prompt_tokens=200_000, completion_tokens=1_000)
    past_the_step = TurnUsage(prompt_tokens=200_001, completion_tokens=1_000)

    assert turn_cost_usd(at_the_step, EMBER) == pytest.approx(0.0205, rel=1e-9)
    assert turn_cost_usd(past_the_step, EMBER) == pytest.approx(0.0615003, rel=1e-9)


def test_spark_and_unnamed_models_price_as_before() -> None:
    usage = TurnUsage(prompt_tokens=100_000, completion_tokens=2_000, cached_tokens=40_000)
    past_the_step = TurnUsage(prompt_tokens=200_001, completion_tokens=1_000)

    for model in (None, "muse-spark-1.3-contributor"):
        assert turn_cost_usd(usage, model) == pytest.approx(0.00648, rel=1e-9)
        assert turn_cost_usd(past_the_step, model) == pytest.approx(0.0202001, rel=1e-9)
    assert turn_cost_usd(usage) == pytest.approx(0.00648, rel=1e-9)


def test_spark_prices_keep_their_names() -> None:
    fresh = TurnUsage(prompt_tokens=1_000_000, completion_tokens=0)
    cached = TurnUsage(prompt_tokens=1_000_000, completion_tokens=0, cached_tokens=1_000_000)
    written = TurnUsage(prompt_tokens=0, completion_tokens=1_000_000)

    assert turn_cost_usd(fresh) == pytest.approx(INPUT_USD_PER_MTOK, rel=1e-9)
    assert turn_cost_usd(cached) == pytest.approx(CACHED_INPUT_USD_PER_MTOK, rel=1e-9)
    assert turn_cost_usd(written) == pytest.approx(OUTPUT_USD_PER_MTOK, rel=1e-9)


def test_ledger_prices_each_request() -> None:
    ledger = UsageLedger(EMBER)
    below = TurnUsage(prompt_tokens=150_000, completion_tokens=1_000)
    above = TurnUsage(prompt_tokens=250_000, completion_tokens=1_000)

    ledger.add(below)
    ledger.add(above)

    assert ledger.total.prompt_tokens == 400_000
    assert ledger.cost_usd() == pytest.approx(0.0155 + 0.0765, rel=1e-9)
    assert turn_cost_usd(ledger.total, EMBER) == pytest.approx(0.123, rel=1e-9)


async def test_missing_usage_chunk_leaves_usage_none() -> None:
    bodies: list[dict[str, object]] = []
    body = (
        _delta_frame({"reasoning_content": "the pool is bounded"})
        + _delta_frame({"content": "the connection pool"})
        + DONE
    )
    client = ReasoningClient(_settings(), http_client=_raw_client(body, bodies))
    stream = client.start_turn(PROMPT)
    chunks = [chunk async for chunk in stream]
    await client.aclose()

    assert stream.usage is None
    assert stream.spoke is True
    assert len(chunks) == 2

    body_no_done = _delta_frame({"reasoning_content": "unfinished"})
    client_two = ReasoningClient(_settings(), http_client=_raw_client(body_no_done, bodies))
    stream_two = client_two.start_turn(PROMPT)
    assert [chunk async for chunk in stream_two]
    await client_two.aclose()

    assert stream_two.usage is None


async def test_usage_populated_after_include_usage_drain() -> None:
    bodies: list[dict[str, object]] = []
    body = (
        _delta_frame({"reasoning_content": "the pool is "})
        + _delta_frame({"reasoning_content": "bounded"})
        + _delta_frame({"content": "the connection pool"})
        + _delta_frame({"content": " holds sockets"})
        + _delta_frame({}, "stop")
        + _usage_frame(2300, 150, cached_tokens=1800)
        + DONE
    )
    client = ReasoningClient(_settings(), http_client=_raw_client(body, bodies))
    stream = client.start_turn(PROMPT)
    assert stream.usage is None

    chunks = [chunk async for chunk in stream]
    await client.aclose()

    assert chunks
    assert bodies[0]["stream_options"] == {"include_usage": True}
    assert stream.usage == TurnUsage(
        prompt_tokens=2300,
        completion_tokens=150,
        cached_tokens=1800,
        reasoning_chars=len("the pool is ") + len("bounded"),
    )
    assert turn_cost_usd(stream.usage) > 0.0

    body_no_details = _delta_frame({"content": "hello"}) + _usage_frame(10, 5) + DONE
    client_two = ReasoningClient(_settings(), http_client=_raw_client(body_no_details, bodies))
    stream_two = client_two.start_turn(PROMPT)
    assert [chunk async for chunk in stream_two]
    await client_two.aclose()

    assert bodies[1]["stream_options"] == {"include_usage": True}
    assert stream_two.usage is not None
    assert stream_two.usage.cached_tokens == 0
