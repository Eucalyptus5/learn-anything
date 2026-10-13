"""Scene build time through the real reasoning model and the real look check: each case in
--scenes goes through ``run_build`` --samples times, and the harness records the wall time from
build start to admission, the outcome, rounds, tool calls, rejections, output tokens and
list-price spend, and writes each admitted script, its scene data and its look directories under
--out. Every figure is printed with its n. No session, no page, no verdict.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.bench_turn import MeteredReasoning
from tutor.config import settings
from tutor.cost import TurnUsage, turn_cost_usd
from tutor.lesson import Scene
from tutor.motion import builder
from tutor.motion.admit import AdmitFn, admit
from tutor.motion.builder import Admitted, BuilderSettings, builder_settings, run_build
from tutor.motion.catalogue import CATALOGUE, Catalogue
from tutor.reasoning import ReasoningClient

SAMPLES = 5
OUT_DIR = REPO / "scratch" / "bench" / "builds"
DRAFTS_UNDER_CRITERIA = (
    "--drafts is for smoke runs; a run under --criteria uses approved cards only"
)
PINNED = {"model", "effort", "max_tokens", "rounds", "timeout_s"}
OUTCOMES = {
    "scene: error: truncated": "truncated",
    builder.NO_TOOL_CALL: "no_tool_call",
    builder.EMPTY_REPLY: "empty",
    "scene: error: rejected twice": "rejected_twice",
    "scene: error: spent the": "budget",
    "scene: error: timed out": "timeout",
    "scene: error: no admitted submit": "rounds",
}


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str
    profile: str
    scene: Scene


class BuildSample(BaseModel):
    scene_id: str
    n: int
    build_ms: int | None
    admitted: bool
    rounds: int
    tools: dict[str, int]
    rejections: int
    output_tokens: int
    cost_usd: float
    outcome: str


class Tally(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.rounds = 0
        self.tools: Counter[str] = Counter()
        self.rejections = 0

    def emit(self, record: logging.LogRecord) -> None:
        if record.msg.startswith("builder.round "):
            self.rounds = record.args[0]
        elif record.msg.startswith("builder.tool "):
            self.tools[record.args[1]] += 1
        elif record.msg.startswith("builder.rejected "):
            self.rejections = record.args[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--drafts", action="store_true")
    parser.add_argument("--criteria", type=Path, default=None)
    return parser


def refuse(args: argparse.Namespace) -> str | None:
    if args.drafts and args.criteria is not None:
        return DRAFTS_UNDER_CRITERIA
    if args.out.exists() and any(args.out.iterdir()):
        return f"--out {args.out} is not empty; name a fresh directory"
    return None


def check_criteria(path: Path, current: dict[str, object]) -> str | None:
    pinned = json.loads(path.read_text())["builder"]
    for key in [*current, *(key for key in pinned if key not in current)]:
        if pinned.get(key) != current.get(key):
            return f"{key} is {current.get(key)!r} in this run and {pinned.get(key)!r} in {path}"
    return None


def header(settings: dict[str, object], prompt_hash: str, scenes: Path, n: int) -> str:
    pairs = {
        **settings,
        "prompt_hash": prompt_hash,
        "scenes": scenes,
        "scenes_sha256": hashlib.sha256(scenes.read_bytes()).hexdigest(),
        "n": n,
    }
    return " ".join(f"{key}={value}" for key, value in pairs.items())


async def one_build(
    reasoning: MeteredReasoning,
    case: Case,
    n: int,
    config: BuilderSettings,
    catalogue: Catalogue,
    out: Path,
    admit_fn: AdmitFn = admit,
) -> BuildSample:
    run = out / f"{case.scene.id}-{n}"
    looked = config.model_copy(update={"look": config.look.model_copy(update={"out": run})})
    tally = Tally()
    level = builder.logger.level
    builder.logger.addHandler(tally)
    builder.logger.setLevel(logging.INFO)
    before = reasoning.ledger.total
    try:
        t0 = time.perf_counter()
        result = await run_build(
            reasoning,
            case.subject,
            case.profile,
            case.scene,
            None,
            None,
            settings=looked,
            catalogue=catalogue,
            admit_fn=admit_fn,
        )
        build_ms = int((time.perf_counter() - t0) * 1000)
    finally:
        builder.logger.removeHandler(tally)
        builder.logger.setLevel(level)
    after = reasoning.ledger.total
    usage = TurnUsage(
        prompt_tokens=after.prompt_tokens - before.prompt_tokens,
        completion_tokens=after.completion_tokens - before.completion_tokens,
        cached_tokens=after.cached_tokens - before.cached_tokens,
    )
    admitted = isinstance(result, Admitted)
    if admitted:
        run.mkdir(parents=True, exist_ok=True)
        (run / "script.motion").write_text(result.script)
        (run / "scene.json").write_text(result.data.model_dump_json())
        outcome = "admitted"
    else:
        found = [reason for prefix, reason in OUTCOMES.items() if result.startswith(prefix)]
        outcome = found[0] if found else "error"
    return BuildSample(
        scene_id=case.scene.id,
        n=n,
        build_ms=build_ms if admitted else None,
        admitted=admitted,
        rounds=tally.rounds,
        tools=dict(tally.tools),
        rejections=tally.rejections,
        output_tokens=usage.completion_tokens,
        cost_usd=turn_cost_usd(usage),
        outcome=outcome,
    )


def report(samples: list[BuildSample]) -> str:
    admitted = [s for s in samples if s.admitted]
    lines = [
        (
            "build_ms runs from the run_build call to its return and counts admitted samples "
            "only; rounds, tools, output tokens and spend count every sample. spend is the Muse "
            "Spark contributor list price in tutor/cost.py applied to the tokens whatever the "
            "model."
        ),
        f"n={len(samples)} admitted={len(admitted)}",
    ]
    if not samples:
        return "\n".join(lines)
    outcomes = Counter(s.outcome for s in samples)
    lines.append("outcomes " + " ".join(f"{k}={v}" for k, v in sorted(outcomes.items())))
    times = sorted(s.build_ms for s in admitted if s.build_ms is not None)
    if times:
        lines.append(
            f"build_ms n={len(times)} median={int(statistics.median(times))} "
            f"p90={times[math.ceil(len(times) * 0.9) - 1]} min={times[0]} max={times[-1]}"
        )
    else:
        lines.append("build_ms n=0")
    rounds = sorted(s.rounds for s in samples)
    lines.append(
        f"rounds n={len(rounds)} median={statistics.median(rounds):g} max={rounds[-1]} "
        f"rejections={sum(s.rejections for s in samples)}"
    )
    tools: Counter[str] = Counter()
    for sample in samples:
        tools.update(sample.tools)
    lines.append(
        f"tools n={len(samples)} " + " ".join(f"{k}={v}" for k, v in sorted(tools.items()))
    )
    tokens = [s.output_tokens for s in samples]
    lines.append(
        f"output tokens n={len(tokens)} median={statistics.median(tokens):g} total={sum(tokens)}"
    )
    costs = [s.cost_usd for s in samples]
    lines.append(
        f"spend usd n={len(costs)} median={statistics.median(costs):.6f} total={sum(costs):.6f}"
    )
    return "\n".join(lines)


async def main() -> int:
    args = build_parser().parse_args()
    refused = refuse(args)
    if refused is not None:
        print(f"refused: {refused}")
        return 2
    logging.basicConfig(level=logging.INFO)
    try:
        cfg = settings()
    except ValidationError:
        print("BLOCKED: REASONING_API_BASE or REASONING_API_KEY is empty in .env.")
        print("No build can be reported. Populate .env and rerun.")
        return 2
    config = builder_settings(cfg)
    pinned = config.model_dump(include=PINNED)
    if args.criteria is not None:
        differs = check_criteria(args.criteria, {**pinned, "prompt_hash": builder.prompt_hash()})
        if differs is not None:
            print(f"refused: {differs}")
            return 2
    cases = TypeAdapter(list[Case]).validate_json(args.scenes.read_bytes())
    print(header(pinned, builder.prompt_hash(), args.scenes, args.samples))
    catalogue = CATALOGUE.with_drafts() if args.drafts else CATALOGUE
    reasoning = MeteredReasoning(ReasoningClient(cfg))
    samples: list[BuildSample] = []
    try:
        for case in cases:
            for n in range(args.samples):
                sample = await one_build(reasoning, case, n, config, catalogue, args.out)
                samples.append(sample)
                print(sample.model_dump_json(), file=sys.stderr)
    finally:
        await reasoning.aclose()
    print(report(samples))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
