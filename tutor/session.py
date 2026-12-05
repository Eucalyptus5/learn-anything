import asyncio
import itertools
import json
import logging
import re
import time
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal, NamedTuple, Self

from pydantic import BaseModel, Field, ValidationError, model_validator

from tutor.adapt import Due, drop_back, fired, hold_back, not_yet_streak, table_mode, threshold_weak
from tutor.captions import CaptionLog
from tutor.chunker import Scrubber, clause_chunks, spoken_text
from tutor.endpointer import LONG_WINDOW_MS, SILENCE_WINDOW_MS
from tutor.input_path import EndOfTurn, InputPath, PartialTranscript, SpeechStarted
from tutor.ladder import (
    ANSWER_LABELS,
    LADDERED,
    WEAK,
    AskState,
    Ladder,
    PendingKind,
    Turn,
    turn_policy,
)
from tutor.lead_in import lead_in_sentence, lead_in_stages
from tutor.lesson import (
    GO_ON_TEXT,
    GREETING_TEXT,
    LEADS,
    OPENING_TEXT,
    PUMP_TEXT,
    BuiltScene,
    Cursor,
    Figure,
    LessonPlan,
    LessonState,
    Mode,
    RouteEntry,
    Scene,
    ScriptChunk,
    Step,
    lesson_block,
)
from tutor.map_cache import MapStore, map_key
from tutor.motion.builder import EMPTY_REPLY as EMPTY_REPLY_SCENE
from tutor.motion.builder import FIGURE_REFUSED, BuilderSettings, build_scene
from tutor.motion.builder import NO_TOOL_CALL as NO_TOOL_CALL_SCENE
from tutor.opening import (
    ASK_PROMPT,
    GREETING_PROMPT,
    HELLO_PROMPT,
    HOLD_PROMPT,
    LEAD_PROMPT,
    PROBE_PROMPT,
    REASKED,
    STORY_PROMPT,
    STORY_WHY,
    WAIT_PROMPT,
    AskKind,
    ask_text,
    greeting_text,
    hello_text,
    hold_text,
    lead_text,
    prediction_text,
    probe_text,
    story_text,
    wait_text,
)
from tutor.planner import (
    Commit,
    _brief,
    ask_fault,
    mode_for,
    named_paths,
    route_fault,
    route_minutes,
    scene_fault,
    write_route,
    write_scene,
)
from tutor.probe import (
    FAST_S,
    LABELS,
    LOST_STOP,
    PICKED_RIGHT,
    PROBE_CAP_QUESTIONS,
    PUTS,
    RESULTS,
    Ask,
    ProbeReport,
    ProbeState,
)
from tutor.prompt import (
    SEARCH_CODE_TOOL,
    Cut,
    Message,
    Told,
    ToolCall,
    ToolCallFunction,
    TurnPrompt,
    cut_line,
)
from tutor.reasoning import CALL_ERRORS, ReasoningClient, ToolFailure, TurnChunk, TurnStream
from tutor.record import Answered, LearnerRecord, seen
from tutor.reply import (
    BRIDGED,
    LIVE_PROMPT,
    QUIET_TEXT,
    REASKS,
    RECENT,
    RELAXED,
    STRIP,
    End,
    Missing,
    Move,
    Piece,
    Question,
    direct,
    live_text,
    read_label,
    reveals_lost,
)
from tutor.reply import Pending as VoicePending
from tutor.retrieval import (
    CATCH_UP_PROMPT,
    STEP_PROMPT,
    Aside,
    Retrieval,
    catch_up_text,
    step_text,
)
from tutor.said import (
    QUOTES,
    SENTENCE_END,
    asks,
    blanks,
    closed,
    detail_terms,
    fillers,
    first_question_end,
    grouped,
    poses,
    possessive,
    puts_again,
    questions,
    says_back,
    screen_talk,
    sentences,
    states,
    times,
    told_terms,
)
from tutor.scorer import Background, Scored, judge, read_background, score, score_input
from tutor.script import write_script
from tutor.speech import Chunk, OnPlay, OnSpoken, Speaker
from tutor.subject_map import (
    CATCH_UP_SUFFIX,
    MapCore,
    MapQuestion,
    MapView,
    PickQuestion,
    SubjectMap,
    catch_up_scene,
    check_map,
    greeting_line,
    main_chain,
    map_prompt_text,
    map_view,
    opening_scene,
    prerequisites,
    stand_in_faults,
    write_map_core,
    write_map_rest,
)
from tutor.subject_map import Piece as StoryPiece
from tutor.tags import Marker, RawTag, TagSplitter, tag_name
from tutor.tools.models import SearchBudget, SearchResult
from tutor.tools.provenance import TurnRegistry
from tutor.transcript import Transcript
from tutor.transport import Connection
from tutor.visual_tools import VOICE_VISUAL_TOOLS, dispatch_visual_tool
from tutor.visuals import (
    CLIENT_MESSAGE,
    QUESTION,
    YOUR_PREDICTION,
    Caption,
    DirectDrawn,
    ExampleFacts,
    LearnerText,
    LessonAck,
    LessonAttach,
    LessonCheckpoint,
    LessonCue,
    LessonScene,
    LessonStatePush,
    LessonSync,
    LessonSynced,
    OpeningStage,
    QuestionCard,
    SceneCue,
    ThemeMessage,
    TurnState,
    VisualChannel,
)

logger = logging.getLogger(__name__)

SearchCall = Callable[[str, Sequence[str], Path, SearchBudget], Awaitable[SearchResult]]
BuildFn = Callable[..., Awaitable[BuiltScene | str]]


class Flush(NamedTuple):
    pass


class Silence(NamedTuple):
    fell: asyncio.Event


class ProbeAsk(NamedTuple):
    ask: Ask
    story: bool = False


class GreetingAsk(NamedTuple):
    pass


class StoryAsk(NamedTuple):
    spare: bool
    n: int


class WaitAsk(NamedTuple):
    n: int


class Telling(NamedTuple):
    lines: list[str]
    ask: StoryAsk | Ask | None = None
    teaches: bool = False


class Tells(NamedTuple):
    keys: tuple[str, ...]


class Pending(NamedTuple):
    index: int
    ask: Ask
    at: float


@dataclass
class Judging:
    judged: bool = False
    drifted: bool = False
    taken: bool = False
    held: list[Callable[[], None]] = field(default_factory=list)


class Waiting(NamedTuple):
    key: str
    long: bool
    question: MapQuestion | None = None
    ladder: Ladder | None = None
    idea: str | None = None
    kind: PendingKind | None = None
    story: bool = False
    wait: bool = False


class Owed(NamedTuple):
    said: str
    label: str
    text: str
    hint: bool


class Started(NamedTuple):
    chunk: Chunk
    lead_ms: int
    # on_spoken's clock read, which its lead then counts from; None while the clause is queued
    at: float | None = None


Cue = Marker | Question | Aside | ProbeAsk | GreetingAsk | StoryAsk | WaitAsk | Tells
Item = str | RawTag | Cue | Flush | Silence
Fill = Callable[[asyncio.Queue[Item | None]], Coroutine[Any, Any, None]]
Grounded = tuple[TurnPrompt, asyncio.Queue[Item | None]]
Phase = Literal[
    "opening", "mapping", "story", "probing", "settling", "predicting", "waiting", "teaching"
]
STAGES: dict[Phase, Literal["about", "story", "check", "predict", "picture"] | None] = {
    "mapping": None,
    "opening": "about",
    "story": "story",
    "probing": "check",
    "settling": "check",
    "predicting": "predict",
    "waiting": "picture",
    "teaching": "picture",
}
STAGE_ORDER = (None, "about", "story", "check", "predict", "picture")

PICKED = ("picked_one", "picked_two")

SEARCH_CODE = "search_code"
TURN_TOOLS: list[dict[str, object]] = [SEARCH_CODE_TOOL, *VOICE_VISUAL_TOOLS]
VISUAL_TOOL_NAMES = frozenset(tool["function"]["name"] for tool in VOICE_VISUAL_TOOLS)
SPOKEN_DEPTH = 32
BAD_ARGUMENTS = "search_code takes a query string and a non-empty list of glob strings"
LESSON_SYNC_TIMEOUT_S = 5.0  # a control bound on the page's answer, not a measured latency
SCENE_REASONS = (
    (NO_TOOL_CALL_SCENE, "prose"),
    (EMPTY_REPLY_SCENE, "empty"),
    ("scene: error: truncated", "cap"),
    ("scene: error: no admitted submit", "rounds"),
    ("scene: error: rejected twice", "rejected_twice"),
    ("scene: error: spent the", "budget"),
    ("scene: error: timed out", "timeout"),
)
UNFIT_REASONS = (
    ("is in the brief set", "brief"),
    ("is outside the brief set", "start_full"),
    ("asks its predict at step", "predict"),
    ("is unsettled, so the scene must hold a check", "check"),
)
RETRY_FIRST_S = 2.0
RETRY_CAP_S = 60.0
FIGURE_TRIES = 2
SCRIPT_ANSWERS = 6
RAISED_CODES = ("timeout", "call")
FAULT_LOG_CHARS = 300
LEARNER_RUN_WORDS = 3
LEARNER_MARK = "<learner>"
# 3.5 and don't are one word each; any other mark sits between two words and is ignored.
FAULT_WORD = re.compile(r"\d+(?:[.,]\d+)+|[^\W_]+(?:['\u2019][^\W_]+)*")
WORD_MARKS = str.maketrans("", "", "',\u2019")
PROBE_RUNS = 3
ANSWER_RUNS = 3
SINGLE_RUN_KINDS = ("predict", "sure", "after_reveal")
OPEN_KINDS = ("explain_back", "after_reveal", "recall", "pair", "return")
HINT_AFTER_S = 20.0
LONG_WAIT_S = 90.0
WAIT_TEACH_S = 2.0
HOLD_GAP_S = 8.0
JUDGE_EFFORT = "minimal"
FIXED_ASKS = ("greeting", "sure")
# a say-back and a why are put in the voice's own few words, with no planned wording to drift from
UNJUDGED = ("say_back", "why")
# a hint or rung question has no best answer of its own, so it is held to the example only
HELPED = ("hint", "rung")
CHECKED_RUNGS = ("hint", "prompt", "reveal")
PUT_AGAIN_LABELS = ("side_question", "disputes", "go_on")
DRAFT_POSITION = "write no file path, symbol or line number; the scene is concept content only"


def _elapsed_ms(start: float, now: float) -> int:
    return int((now - start) * 1000)


def _scene_reason(result: str) -> str:
    return next((token for prefix, token in SCENE_REASONS if result.startswith(prefix)), "rejected")


def _unfit_reason(fault: str) -> str:
    return next((token for part, token in UNFIT_REASONS if part in fault), "other")


def _word_runs(text: str) -> list[tuple[str, ...]]:
    words = [found.group().casefold().translate(WORD_MARKS) for found in FAULT_WORD.finditer(text)]
    return [
        tuple(words[n : n + LEARNER_RUN_WORDS]) for n in range(len(words) - LEARNER_RUN_WORDS + 1)
    ]


def _logged_fault(fault: str, learner: Sequence[str]) -> str:
    said = {run for text in learner for run in _word_runs(text)}
    shared = {
        word
        for n, run in enumerate(_word_runs(fault))
        if run in said
        for word in range(n, n + LEARNER_RUN_WORDS)
    }
    kept, end = "", 0
    for n, found in enumerate(FAULT_WORD.finditer(fault)):
        if n in shared:
            if n - 1 not in shared:
                kept += fault[end : found.start()] + LEARNER_MARK
            end = found.end()
    return (kept + fault[end:])[:FAULT_LOG_CHARS]


SURE_QUESTION = MapQuestion(
    text="Are you sure of that prediction, or is it a guess?",
    expects=["asks whether they are sure or guessing"],
)
GREETING_QUESTION = MapQuestion(
    text="What brings you to the subject, and have you built or used anything like it?",
    expects=[
        "asks what brings them to the subject",
        "asks whether they have built or used anything like it",
    ],
)
TEACHING_KEY = "opening.teaching"
CARD_CHARS = 300
FACTS_MAX = 30
CARD_QUOTES = str.maketrans("\u2018\u2019\u201c\u201d", "''\"\"")


def _last_sentence(text: str) -> str:
    text = text.strip()
    ends = [found.end() for found in SENTENCE_END.finditer(text)]
    return text[ends[-1] :] if ends else text


def _carded(sentence: str) -> str:
    return closed(sentence.rstrip(".! "))


def _ahead(clause: str, sentence: str) -> str | None:
    # the chunker and SENTENCE_END cut at different marks, so either may hold the other
    if clause in sentence:
        return ""
    at = clause.rfind(sentence) if sentence else -1
    return clause[:at] if at >= 0 else None


def _whole(text: str, start: int) -> int:
    ends = [found.end() for found in SENTENCE_END.finditer(text, start)]
    return ends[-1] if ends else start


def _recut(prompt: TurnPrompt, cut: Sequence[Cut]) -> TurnPrompt:
    return prompt.model_copy(update={"user_text": f"{prompt.user_text}\n\n{cut_line(cut)}"})


def _best(question: MapQuestion, pick: PickQuestion) -> MapQuestion:
    # a hint and the judge weigh a pick by its right choice, which is its best answer
    return question.model_copy(update={"expects": [pick.choices[pick.right]]})


def _refused(ask: Ask) -> tuple[str, ...]:
    return tuple(label for label in (PICKED_RIGHT, *RESULTS) if label not in LABELS[ask.kind])


def _story_key(put: StoryAsk | WaitAsk) -> str:
    # the dot keeps a story question's key apart from any f"{scene_id}:{n}" or f"{idea}:{kind}"
    if isinstance(put, WaitAsk):
        return f"opening.wait:{put.n}"
    return f"opening.{'spare' if put.spare else 'story'}:{put.n}"


def _told_by(telling: Telling) -> Tells:
    keys = [TEACHING_KEY] if telling.teaches else []
    if isinstance(telling.ask, StoryAsk):
        keys.append(_story_key(telling.ask))
    return Tells(tuple(keys))


def _step_of(piece: Piece) -> tuple[int, bool]:
    if piece.question is not None:
        return piece.question.n, True
    return (1 if piece.cue.kind == "scene" else piece.cue.n), False


def _from_steps(scene: Scene) -> list[ScriptChunk]:
    chunks: list[ScriptChunk] = []
    for n, step in enumerate(scene.steps, start=1):
        if step.ask:
            chunks.append(ScriptChunk(step=n, question=True, text=step.ask))
        chunks.append(ScriptChunk(step=n, question=False, text=step.teach))
    return chunks


def _questions(texts: Sequence[str]) -> tuple[str, ...]:
    return tuple(question for text in texts for question in questions(text))


def _question_cut(text: str) -> tuple[int, bool]:
    end = first_question_end(text)
    if end is None:
        return len(text), False
    return end, bool(text[end:].strip())


def _raised_at(error: Exception) -> str:
    root = Path(__file__).parent
    frames = traceback.extract_tb(error.__traceback__)
    frame = next(f for f in reversed(frames) if Path(f.filename).is_relative_to(root))
    return f"{Path(frame.filename).relative_to(root.parent)}:{frame.lineno}"


def _search_arguments(text: str) -> tuple[str, list[str]] | None:
    try:
        body = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(body, dict):
        return None
    query = body.get("query")
    globs = body.get("globs")
    if not isinstance(query, str) or not query:
        return None
    if not isinstance(globs, list) or not globs:
        return None
    if not all(isinstance(glob, str) and glob for glob in globs):
        return None
    return query, globs


def _assistant_calls(calls: list[TurnChunk]) -> Message:
    return Message(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall(
                id=call.tool_call_id,
                function=ToolCallFunction(name=call.tool_name, arguments=call.text),
            )
            for call in calls
        ],
    )


async def _queued(queue: asyncio.Queue[Item | None]) -> AsyncIterator[Item]:
    while True:
        item = await queue.get()
        if item is None:
            return
        yield item


class Clause(NamedTuple):
    text: str
    markers: list[Cue]
    silence: Silence | None = None


class Played(NamedTuple):
    chunk: Chunk
    lead_ms: int
    audio_ms: int
    at: float


async def _put_all(queue: asyncio.Queue[Item | None], items: list[str | RawTag]) -> None:
    for item in items:
        if item != "":
            await queue.put(item)


class TurnLoopConfig(BaseModel):
    system: str
    subject: str
    starting_from: str = ""
    root: Path | None = None
    budget: SearchBudget = Field(default_factory=SearchBudget)
    stage_gap_ms: int = Field(default=2000, gt=0)
    tool_round_max_tokens: int = Field(default=2000, gt=0)
    history_turns: int = Field(default=10, ge=0)
    builder: BuilderSettings
    speculative_reasoning: bool = False
    planned: bool = True
    planner_model: str = "muse-spark-1.3-contributor"
    planner_effort: str = "high"
    reading_effort: str = "medium"
    planner_max_tokens: int = Field(default=33000, gt=0)
    planner_timeout_s: float = Field(default=360.0, gt=0)
    script_model: str = "muse-spark-1.3-contributor"
    script_effort: str = "high"
    script_max_tokens: int = Field(default=33000, gt=0)
    script_timeout_s: float = Field(default=300.0, gt=0)
    cue_ack_grace_s: float = Field(default=10.0, ge=0)
    lesson: LessonPlan | None = None
    state_dir: Path | None = None
    seeded_maps: bool = False
    map_max_tokens: int = Field(default=42000, gt=0)
    map_timeout_s: float = Field(default=450.0, gt=0)
    scorer_max_tokens: int = Field(default=5000, gt=0)
    scorer_timeout_s: float = Field(default=60.0, gt=0)

    @model_validator(mode="after")
    def _lesson_asks(self) -> Self:
        for scene in self.lesson.scenes if self.lesson else []:
            fault = ask_fault(scene)
            if fault is not None:
                raise ValueError(f"scene {scene.id}: {fault}")
        return self


class Speculation:
    def __init__(self, text: str) -> None:
        self.text = text
        self.claimed = False
        self.grounded: asyncio.Future[Grounded] = asyncio.get_running_loop().create_future()
        self.task: asyncio.Task[None]

    def live(self) -> bool:
        if not self.task.done():
            return not self.task.cancelling()
        return not self.task.cancelled() and self.task.exception() is None


class TurnLoop:
    def __init__(
        self,
        cfg: TurnLoopConfig,
        source: InputPath,
        search: SearchCall,
        speaker: Speaker,
        transport: Connection,
        reasoning: ReasoningClient,
        registry: TurnRegistry,
        clock: Callable[[], float] = time.perf_counter,
        pace: Callable[[float], Awaitable[None]] = asyncio.sleep,
        *,
        build: BuildFn = build_scene,
        pump_pace: Callable[[float], Awaitable[None]] = asyncio.sleep,
        captions: CaptionLog | None = None,
    ) -> None:
        self._cfg = cfg
        self._source = source
        self._search = search
        self._speaker = speaker
        self._transport = transport
        self._visuals = VisualChannel(transport)
        self._reasoning = reasoning
        self._registry = registry
        self._clock = clock
        self._pace = pace
        self._pump_pace = pump_pace
        self._build_scene = build
        self._captions = captions
        self._transcript = Transcript(cfg.history_turns)
        self._turns: set[asyncio.Task[None]] = set()
        self._drains: dict[str, asyncio.Task[Any]] = {}
        self._pumps: dict[str, asyncio.Task[None]] = {}
        self._stagers: dict[str, asyncio.Task[None]] = {}
        self._hushes: dict[str, asyncio.Task[None]] = {}
        self._staging: dict[str, tuple[asyncio.Queue[Clause | None], asyncio.Event]] = {}
        self._due: dict[str, dict[int, list[Cue]]] = {}
        self._played: dict[str, Played] = {}
        self._started: dict[str, list[Started]] = {}
        self._barriers: dict[str, int] = {}
        self._speculations: dict[str, Speculation] = {}
        self._results: dict[str, list[SearchResult]] = {}
        self._chunk_id = 0
        self._dispatched = 0
        self._lesson = LessonState()
        self._epoch = 1
        self._barrier = 0
        self._pending_barrier: int | None = None
        self._settled = asyncio.Event()
        self._settled.set()
        self._sync_wait: asyncio.Task[None] | None = None
        self._background: set[asyncio.Task[None]] = set()
        self._leads = cfg.planned and cfg.lesson is None
        self._builder: asyncio.Task[None] | None = None
        self._scripter: asyncio.Task[None] | None = None
        self._lesson_changed = asyncio.Event()
        self._scripts_changed = asyncio.Event()
        self._script_waits = asyncio.Event()
        self._build_waits = asyncio.Event()
        # A cancelled turn is not awaited, so its hold can still be unwinding when the next starts.
        self._holds = 0
        self._published_wait: Literal["map", "start", "picture"] | None = None
        self._published_voiced: Literal["start", "picture"] | None = None
        self._closing = False
        self._hearing = False
        self._asks: dict[tuple[str, int], AskState] = {}
        self._overruled: AskState | None = None
        self._asking: dict[tuple[str, int], float] = {}
        self._phase: Phase = "mapping"
        self._staged: OpeningStage | None = None
        self._store = None if cfg.state_dir is None else MapStore(cfg.state_dir / "maps")
        self._map: SubjectMap | None = None
        self._view: MapView | None = None
        self._map_key: str | None = None
        self._core: MapCore | None = None
        self._reading: Background | None = None
        self._reader: asyncio.Task[None] | None = None
        self._path: Literal["new", "check"] | None = None
        # when the clause that put the greeting's question stops playing; None until it is spoken
        self._greeting_put: float | None = None
        self._mapped = asyncio.Event()
        self._rested = asyncio.Event()
        # work that reads the map's rest, held until the rest lands
        self._resting: list[Callable[[], None]] = []
        # the commit's held catch-ups, fired once the rest lands unless a drop-back cancels them
        self._held_dues: list[Due] = []
        self._attempts: dict[str, int] = {}
        self._probe: ProbeState | None = None
        self._record = LearnerRecord()
        self._opening_heard: list[str] = []
        self._hold_said = False
        self._pending: Pending | None = None
        self._unclear: str | None = None
        self._first_asked: float | None = None
        self._played_end: float | None = None
        self._audio_end: float | None = None
        # set once a barge-in drops the audio _audio_end closes, so none of it is still to play
        self._flushed = False
        # a barge-in cut speech and its interrupted state has not gone out yet
        self._barged = False
        self._lag: float | None = None
        self._onset_turn: str | None = None
        self._onset_question = False
        self._window = SILENCE_WINDOW_MS
        self._pump_timer: asyncio.Task[None] | None = None
        self._held_hint: (
            tuple[str, asyncio.Queue[Item | None], asyncio.Task[str], asyncio.Future[str]] | None
        ) = None
        self._hinted: set[str] = set()
        self._lost = False
        self._done_questions: list[str] = []
        self._clues: dict[str, list[str]] = {}
        # every spoken text that put a question on a key, which no rung may put again
        self._put_on: dict[str, list[str]] = {}
        # each lost or re-ask reply that taught before it put its question again, by key
        self._retaught: dict[str, list[str]] = {}
        self._hint_given: tuple[str, str] | None = None
        self._answer_hint: tuple[str, str] | None = None
        self._voiced_ups: set[str] = set()
        self._waited: set[str] = set()
        # the silence queued after the last wait line, and when it fell
        self._wait_said: Silence | None = None
        self._wait_ended = 0.0
        self._wait_lines: list[str] = []
        # the silence queued after a hold's wait line falls once that line has played
        self._hush: Silence | None = None
        self._hushed = False
        self._stopped: str | None = None
        self._card: tuple[str, bool] | None = None
        # the card a turn's question owes until the first clause of that question starts
        self._owed: dict[str, Owed] = {}
        self._terms: list[str] = []
        # by turn or hint call, the details its queued sentences name
        self._named: dict[str, list[str]] = {}
        self._told = Told()
        # the example card's facts in the order told, the protagonist by name and a detail as its
        # card line, each with whether the registry admits it
        self._facts: dict[str, bool] = {}
        # each clause that told something, by its turn and when its audio ends, which a barge-in
        # before then leaves untold
        self._telling: list[tuple[str, float, str, list[str], list[str]]] = []
        self._judged: dict[str, Judging] = {}
        self._start: str | None = None
        self._bracket: list[tuple[str, str]] | None = None
        self._launched = False
        self._routes: dict[str, asyncio.Task[Commit]] = {}
        self._report: ProbeReport | None = None
        self._committed = False
        self._new_route: asyncio.Task[None] | None = None
        # story and spare pieces whose question is closed, and the question now open with when
        # its clause stops playing
        self._piece = 0
        self._spares = 0
        self._open: tuple[StoryAsk, float] | None = None
        # the either-or question a wait line put, open the same way, and how many were put
        self._wait_open: tuple[WaitAsk, float] | None = None
        self._wait_asks = 0
        # a wait question's card is owed or shown and its clause has not yet opened it
        self._wait_carded = False
        self._teaching: str | None = None
        # when the naming sentence's clause stops playing, or the teaching turn's last clause
        # where none said the term; None until the teaching is said
        self._taught: float | None = None
        # the last piece's right pick on path check, whose why opens the check ahead of the teaching
        self._story_why = False
        self._knows = False
        # the opening picture's step the story has reached, and the tellings that moved it there
        self._reached = 0
        self._drawn: set[str] = set()
        self._chained = False
        self._versions: dict[str, int] = {}
        self._later: asyncio.Task[None] | None = None
        self._retrieval: Retrieval | None = None
        self._early_fronts: list[str] = []
        self._ended = 0
        self._decided = 0
        self._aside: tuple[Aside, AskState] | None = None
        self._aside_at = 0.0
        self._catch_ups_due: list[Due] = []
        # route boundaries whose step (4) has run, and the idea each one opened
        self._stepped = 0
        self._opened: dict[int, str | None] = {}
        self._caught: set[str] = set()
        self._returned: dict[str, AskState] = {}
        self._retests: dict[str, bool] = {}
        self._drop_back: tuple[str, Scene | None] | None = None
        transport.on_json(self._on_json)

    def _on_json(self, payload: dict[str, object]) -> None:
        try:
            message = CLIENT_MESSAGE.validate_python(payload)
        except ValidationError:
            kind = payload.get("type")
            logger.warning(
                "client.message_rejected type=%s", kind if isinstance(kind, str) else "unknown"
            )
            return
        if isinstance(message, ThemeMessage):
            logger.debug("session.theme theme=%s", message.theme)
            return
        if isinstance(message, LessonAck):
            self._on_ack(message)
            return
        if isinstance(message, LessonSynced):
            self._on_synced(message)
            return
        if isinstance(message, LessonCheckpoint):
            self._on_checkpoint(message)
            return
        if isinstance(message, DirectDrawn):
            logger.warning("client.message_rejected type=%s", message.type)
            return
        self._interrupt()
        self._dispatch(message.text)

    def _on_ack(self, ack: LessonAck) -> None:
        if ack.epoch != self._epoch:
            logger.info("lesson.ack_ignored epoch=%d cue_id=%d", ack.epoch, ack.cue_id)
            return
        head = self._lesson.sent[0] if self._lesson.sent else None
        self._lesson.acknowledge(ack)
        if head is None or head.cue_id != ack.cue_id:
            return
        logger.info(
            "lesson.ack cue_id=%d outcome=%s reason=%s", ack.cue_id, ack.outcome, ack.reason
        )
        if ack.outcome == "failed":
            self._resync("failed")
        if ack.outcome != "fired":
            self._release_waits()
            return
        if self._lesson.sent[:1] == [head]:
            return
        if isinstance(head.tag, SceneCue):
            logger.info(
                "cursor.scene scene_id=%s n=%d cue_id=%d", head.tag.scene_id, head.tag.n, ack.cue_id
            )
            self._publish()
            self._wake()
            return
        logger.info("cursor.step scene_id=%s n=%d cue_id=%d", ack.scene_id, head.tag.n, ack.cue_id)

    def _on_synced(self, message: LessonSynced) -> None:
        if message.epoch != self._epoch or message.barrier != self._pending_barrier:
            logger.info("lesson.synced_ignored epoch=%d barrier=%d", message.epoch, message.barrier)
            return
        self._pending_barrier = None
        self._lesson.synced(message)
        self._wake()
        self._release_waits()
        self._settled.set()
        if self._sync_wait is not None:
            self._sync_wait.cancel()
            self._sync_wait = None
        logger.info(
            "lesson.synced epoch=%d barrier=%d scene_id=%s step=%d revision=%d last_cue=%d",
            message.epoch,
            message.barrier,
            message.scene_id,
            message.step,
            message.revision,
            message.last_cue,
        )

    def _on_checkpoint(self, message: LessonCheckpoint) -> None:
        if message.epoch != self._epoch:
            logger.info("lesson.checkpoint_ignored epoch=%d", message.epoch)
            return
        before = (self._lesson.acked, self._lesson.revision)
        self._lesson.retain(message)
        at = self._lesson.acked
        if self._lesson.checkpoint is message and (at, self._lesson.revision) != before:
            # a settle matches the last ack; a restored page replays from an earlier step, so the
            # questions it moves back past are asked afresh
            plan = self._lesson.plan
            n = {scene.id: k for k, scene in enumerate(plan.scenes if plan else [], start=1)}
            for (scene_id, step), state in self._asks.items():
                if scene_id in n and (n[scene_id], step - 1) >= (at.scene, at.step):
                    state.resolved = False
        self._wake()
        self._release_waits()
        self._resync("restore")

    async def run(self) -> None:
        self._keep(self._visuals.push(LessonAttach(epoch=self._epoch)), "lesson-attach")
        if self._cfg.planned:
            self._start_planned()
        if self._leads:
            await self._connect()
        elif self._cfg.lesson is not None:
            self._adopt(self._cfg.lesson)
            # A seeded run starts with its turns already dispatched.
            if self._dispatched == 0:
                self._dispatch(OPENING_TEXT)
        async for event in self._source.events():
            if isinstance(event, SpeechStarted):
                self._hearing = True
                self._stop_pump()
                onset = "none"
                if self._played_end is not None:
                    self._lag = self._clock() - self._played_end
                    onset = str(int(self._lag * 1000))
                asked = "true" if self._onset_question else "false"
                logger.info("turn.onset ms=%s question=%s", onset, asked)
                self._onset_question = False
                self._interrupt()
            elif isinstance(event, PartialTranscript):
                if self._cfg.speculative_reasoning and event.text:
                    self._prime(event.text)
            elif isinstance(event, EndOfTurn):
                self._hearing = False
                if any(not turn.cancelling() for turn in self._turns):
                    self._interrupt()
                self._dispatch(event.text)
        self._closing = True
        self._stop_pump()
        pending = [speculation.task for speculation in self._speculations.values()]
        pending += [
            task for task in (self._builder, self._scripter, self._later) if task is not None
        ]
        for task in pending:
            task.cancel()
        await asyncio.gather(*self._turns, *pending, return_exceptions=True)

    def _start_planned(self) -> None:
        self._scripter = asyncio.create_task(self._script_loop(), name="lesson-scripter")
        self._scripter.add_done_callback(self._scripter_done)
        self._builder = asyncio.create_task(self._build_loop(), name="lesson-builder")
        self._builder.add_done_callback(lambda _: self._release_build_waits())

    def _scripter_done(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and task.exception() is not None:
            logger.error("script.task_failed error=%s", type(task.exception()).__name__)
        self._release_script_waits()

    def _adopt(self, plan: LessonPlan) -> None:
        self._lesson.adopt(plan)
        logger.info("lesson.planned scenes=%d", len(plan.scenes))
        self._publish()
        self._wake()

    async def _connect(self) -> None:
        self._push_stage()
        self._map_key = map_key(self._cfg.subject, map_prompt_text())
        start = self._clock()
        cached = None
        if self._cfg.seeded_maps and self._store is not None:
            cached = await self._store.load(self._map_key)
        if cached is not None:
            self._map, self._view = cached, map_view(cached)
            self._landed(self._view)
            # a seeded map lands before the greeting is put, so its picture is built on no answer
            self._start_opening("")
            logger.info("map.result source=cache ms=%d", _elapsed_ms(start, self._clock()))
        self._publish()
        self._go()

    def _landed(self, core: MapCore) -> None:
        self._core = core
        self._terms = detail_terms(core.example, core.details, core.protagonist, core.terms)
        self._told.protagonist = core.protagonist
        self._told.terms = list(core.terms)
        self._told.figures = list(core.figures)
        self._probe = ProbeState(core)
        self._source.set_keyterms(list(core.terms))
        self._mapped.set()
        self._release_waits()

    def _map_limits(self) -> dict[str, Any]:
        return {
            "model": self._cfg.planner_model,
            "effort": self._cfg.planner_effort,
            "max_tokens": self._cfg.map_max_tokens,
            "timeout_s": self._cfg.map_timeout_s,
        }

    async def _write_map(self, answer: str) -> None:
        start = self._clock()
        subject, folder = self._cfg.subject, self._cfg.root is not None
        event = "map.attempt_failed call=core"
        logger.info("map.started")
        write = partial(
            write_map_core, self._reasoning, subject, folder, answer=answer, **self._map_limits()
        )
        core = await self._until_valid(event, write)
        self._landed(core)
        self._start_opening(answer)
        logger.info(
            "map.result source=fresh ms=%d attempts=%d",
            _elapsed_ms(start, self._clock()),
            self._attempts[event],
        )
        self._publish()
        start = self._clock()
        event = "map.attempt_failed call=rest"
        joined = await self._until_valid(
            event,
            partial(write_map_rest, self._reasoning, subject, folder, core, **self._map_limits()),
        )
        self._map, self._view = joined, map_view(joined)
        logger.info(
            "map.rest ms=%d attempts=%d", _elapsed_ms(start, self._clock()), self._attempts[event]
        )
        self._rested.set()
        self._release_waits()
        resting, self._resting = self._resting, []
        for then in resting:
            then()
        self._keep(self._check(joined), "map-check")

    def _fault_line(self, fault: str) -> str:
        return _logged_fault(
            fault, [*self._transcript.learner_lines(), self._cfg.subject, self._cfg.starting_from]
        )

    async def _check(self, m: SubjectMap) -> None:
        start = self._clock()
        verdict = await check_map(self._reasoning, self._cfg.subject, m, **self._map_limits())
        if isinstance(verdict, str):
            reason, _, fault = verdict.partition(":")
            logger.warning(
                "map.check_failed reason=%s fault=%r", reason, self._fault_line(fault.strip())
            )
            return
        found = await asyncio.to_thread(stand_in_faults, m)
        # model_copy skips the faults cap, which a long review plus stand-in hits can pass.
        verdict = verdict.model_copy(update={"faults": [*verdict.faults, *found]})
        if self._store is not None:
            await self._store.keep(self._map_key, self._cfg.subject, m, verdict)
        logger.info(
            "map.checked passed=%s faults=%d ms=%d",
            verdict.passed(),
            len(verdict.faults),
            _elapsed_ms(start, self._clock()),
        )

    async def _background_read(self, greeted: str, answer: str, chained: bool) -> Background | None:
        chain = self._probe.chain if chained else []
        return await read_background(
            self._reasoning,
            self._cfg.subject,
            greeted,
            answer,
            self._cfg.starting_from,
            [(idea, self._core.idea(idea).title) for idea in chain],
            model=self._cfg.planner_model,
            effort=self._cfg.reading_effort,
            max_tokens=self._cfg.scorer_max_tokens,
            timeout_s=self._cfg.scorer_timeout_s,
        )

    async def _read(self, answer: str, history: list[Message], seeded: bool) -> None:
        greeted = next(
            (
                said.content
                for asked, said in itertools.pairwise(history)
                if asked.content == GREETING_TEXT and said.role == "assistant"
            ),
            "",
        )
        first = self._reading = await self._background_read(greeted, answer, seeded)
        await self._mapped.wait()
        built = answer != "" and first is not None and first.built
        self._path = "check" if built else "new"
        logger.info("learner.path path=%s", self._path)
        opening = self._core.opening
        logger.info("story.right piece=%d pick=%d", len(opening.pieces), opening.right + 1)
        if not built:
            self._launch_new()
            return
        placing = first
        # a fresh core's first reading saw no chain, so a learner with background is read again
        if not seeded:
            placing = await self._background_read(greeted, self._background_answer, True)
        if placing is not None:
            self._probe.placed = placing.reaches
            logger.info("probe.placed idea=%s", placing.reaches or "none")

    async def _until_valid[T](
        self,
        event: str,
        attempt: Callable[[str | None], Awaitable[T | ToolFailure]],
        fault: str | None = None,
    ) -> T:
        backoff = RETRY_FIRST_S
        n = 0
        while True:
            n += 1
            # gather returns any raise as the value, a cancel inside the attempt included.
            (result,) = await asyncio.gather(attempt(fault), return_exceptions=True)
            if isinstance(result, BaseException) and not isinstance(result, Exception):
                raise result
            if isinstance(result, ToolFailure) and result.code not in RAISED_CODES:
                logger.info(
                    "%s attempt=%d reason=%s fault=%r",
                    event,
                    n,
                    result.code,
                    self._fault_line(result.detail),
                )
                fault, backoff = result.detail, RETRY_FIRST_S
                continue
            if isinstance(result, ToolFailure | Exception):
                if isinstance(result, ToolFailure):
                    logger.warning(
                        "%s attempt=%d reason=%s fault=%r",
                        event,
                        n,
                        result.code,
                        self._fault_line(result.detail),
                    )
                else:
                    # an exception's message may hold a prompt or a key, so only its type is logged
                    logger.warning("%s attempt=%d reason=%s", event, n, type(result).__name__)
                await self._pace(backoff)
                backoff = min(backoff * 2, RETRY_CAP_S)
                continue
            self._attempts[event] = n
            return result

    def _enter(self, phase: Phase) -> None:
        if phase == self._phase:
            return
        logger.info("lead.phase from=%s to=%s", self._phase, phase)
        self._phase = phase
        self._push_stage()

    def _push_stage(self) -> None:
        stage = STAGES[self._phase]
        filled = 0 if self._probe is None else min(self._probe.answers, PROBE_CAP_QUESTIONS)
        # the story's why is the check's first question, and the strip stays on the story until
        # it is answered
        if self._story_why and stage == "check" and not self._probe.answers:
            stage = "story"
        if self._staged is not None:
            # The strip only moves on, so a rolled-back prediction leaves it where it was
            stage = max(stage, self._staged.stage, key=STAGE_ORDER.index)
            filled = max(filled, self._staged.filled)
        staged = OpeningStage(stage=stage, filled=filled)
        if staged == self._staged:
            return
        self._staged = staged
        self._keep(self._visuals.push(staged), "opening-stage")

    def _card_line(self, line: str) -> str | None:
        line = possessive(line, self._told.protagonist).translate(CARD_QUOTES)
        return line if line.isascii() and 1 <= len(line) <= CARD_CHARS else None

    def _open_card(
        self, turn_id: str, owed: Owed, before: Sequence[str], lead_ms: int
    ) -> QuestionCard:
        setup = self._card_line(_last_sentence(" ".join(before)))
        if setup is None or not self._admits(turn_id, setup, "setup"):
            setup = ""
        self._card = (owed.label, owed.hint)
        return QuestionCard(
            label=owed.label,
            setup=setup,
            text=owed.text,
            hint=owed.hint,
            turn_id=turn_id,
            lead_ms=lead_ms,
        )

    def _spoken_card(
        self, turn_id: str, label: str, hint: bool, said: str, again: bool = False
    ) -> None:
        text = self._card_line(_carded(said) if again else said)
        if text is None:
            logger.info("card.refused turn_id=%s", turn_id)
            return
        if not self._admits(turn_id, text, "card"):
            return
        # the hook's clauses are scrubbed and have the possessive rewritten, so the sentence is too
        scrubber = Scrubber()
        voiced = (scrubber.feed(said) + scrubber.flush()).strip()
        owed = Owed(possessive(voiced, self._told.protagonist), label, text, hint)
        # markup hides a path from the scan of the written form, and the speech then withholds it
        if not self._admits(turn_id, owed.said, "card_said"):
            return
        started = self._started.get(turn_id, [])
        heads = [_ahead(clause.chunk.text, owed.said) for clause in started]
        first = next((n for n, head in enumerate(heads) if head is not None), None)
        if first is None:
            self._owed[turn_id] = owed
            return
        # a turn whose barrier has moved has its markers discarded, so its card goes too
        if self._barriers.get(turn_id) != self._barrier:
            return
        clause = started[first]
        played = self._played.get(turn_id)
        left = clause.lead_ms
        if clause.at is not None:
            left = max(clause.lead_ms - _elapsed_ms(clause.at, self._clock()), 0)
        elif played is not None:
            # a clause still being queued sounds once the audio before it has played
            left = max(played.lead_ms + played.audio_ms - _elapsed_ms(played.at, self._clock()), 0)
        before = [*(earlier.chunk.text for earlier in started[:first]), heads[first]]
        card = self._open_card(turn_id, owed, before, left)
        self._keep(self._visuals.push(card), "question-card")

    async def _recard(self, turn_id: str, queue: asyncio.Queue[Item | None], said: str) -> None:
        sentence = _last_sentence(said)
        if self._card is not None and poses(sentence):
            label, hint = self._card
            self._spoken_card(turn_id, label, hint, sentence, again=True)
            # the chunker keeps a line's last clause until an item follows
            await queue.put(Flush())

    def _probe_card(self, turn_id: str, ask: Ask, said: str, new: bool) -> None:
        if self._story_why and not self._probe.answers:
            self._spoken_card(turn_id, QUESTION, True, said, again=not new)
            return
        # a new pick is counted once its marker is heard, after its card is owed; a why keeps its
        # pick's number
        n = self._probe.questions + (new and ask.kind == "pick")
        self._spoken_card(turn_id, f"{QUESTION} {n}", True, said, again=not new)

    def _close_card(self) -> None:
        self._card = None
        self._owed.clear()
        self._keep(self._visuals.push(QuestionCard()), "question-card")

    def _go(self) -> None:
        if self._turns or self._hearing or self._closing:
            return
        if self._phase == "mapping" and self._leads:
            self._enter("opening")
            logger.info("lead.greeting")
            self._dispatch(GREETING_TEXT)
        elif self._wait_asked():
            # nothing new is put over a wait's open question: its answer or second silence goes on
            return
        elif self._phase == "settling" and (self._start is not None or self._ready() is not None):
            self._dispatch(GO_ON_TEXT)
        elif self._starts_one():
            self._enter("teaching")
            self._publish()
            self._dispatch(OPENING_TEXT)

    def _starts_one(self) -> bool:
        told = self._path == "new" and self._taught is not None and self._open is None
        return (self._phase == "waiting" or (self._phase == "story" and told)) and self._ready_one()

    def _wait_asked(self) -> bool:
        # a spare piece's question is open outside the story only when a wait told the piece
        return self._wait_open is not None or (self._open is not None and self._phase != "story")

    def _close_wait(self) -> None:
        if self._open is not None:
            self._close_story()
        elif self._wait_open is not None or self._wait_carded:
            # a question still to be spoken is closed too: its card is withdrawn, and its marker
            # then opens nothing
            self._wait_open, self._wait_carded = None, False
            self._close_card()

    def _ready_one(self) -> bool:
        scene = self._lesson.scene_at(1)
        if scene is None:
            return False
        return scene.id in self._lesson.scripts or scene.id in self._lesson.built

    def _loose_one(self) -> Scene | None:
        scene = self._lesson.scene_at(1)
        if not self._leads or scene is None or scene.id in self._lesson.scripts:
            return None
        return scene if scene.id in self._lesson.built else None

    @property
    def _background_answer(self) -> str:
        return " ".join(self._opening_heard)

    @property
    def _example(self) -> str:
        # the greeting's follow-ups and judge run before the map lands; a seeded lesson has none
        return "" if self._core is None else self._core.example

    def _first(self) -> Ask:
        return self._probe.first()

    def _ready(self) -> Ask | None:
        if self._pending is not None or self._stopped is not None:
            return None
        if not self._probe.questions:
            return self._first()
        return self._probe.next_ask(self._clock())

    def _stopping(self) -> None:
        if self._pending is not None or self._first_asked is None:
            return
        now = self._clock()
        if self._stopped is None and (stopped := self._probe.stopped(now)) is not None:
            self._stopped = stopped
            logger.info(
                "probe.stopped reason=%s questions=%d s=%d",
                stopped,
                self._probe.questions,
                now - self._first_asked,
            )
            if stopped == "lost":
                self._set_lost(True, "probe")
        if self._stopped is not None and self._start is None:
            self._start = self._probe.start(now)
            if self._start is not None:
                logger.info("probe.start idea=%s", self._start)
                self._report = self._probe.report()
                self._commit()

    def _bracketing(self) -> None:
        start = self._probe.label_start()
        if self._bracket is not None or start is None:
            return
        self._bracket = [(start, "label")]
        below = self._probe.chain.index(start) - 1
        if not self._probe.bracket_settled() and below >= 0:
            self._bracket.append((self._probe.chain[below], "down"))
        self._launch()

    def _launch(self) -> None:
        if self._bracket is None or self._launched or self._start is not None:
            return
        self._launched = True
        report = self._probe.report()
        for start, why in self._bracket:
            self._routes[start] = self._route(start, why, report)

    def _launch_new(self) -> None:
        # the story teaches the chain's first idea, so a new learner's route starts at the second
        start = self._probe.chain[1]
        self._report = ProbeReport([], [], [], [])
        self._committed = True
        self._routes[start] = self._route(start, "new", self._report)
        self._new_route = self._keep(self._choose(start, self._report), "commit")

    def _drop_new(self) -> None:
        routes, self._routes = self._routes, {}
        for start, task in routes.items():
            task.cancel()
            logger.info("commit.dropped start=%s", start)
        self._new_route.cancel()
        self._new_route = None
        self._report, self._committed = None, False
        if self._lesson.route is None:
            return
        for task in (self._later, self._builder, self._scripter):
            task.cancel()
        self._later = None
        self._lesson.drop_plan()
        self._start_planned()
        self._publish()

    def _predicted(self) -> bool:
        return self._path != "new" and self._stopped != "lost"

    def _route(
        self, start: str, why: str, report: ProbeReport, fault: str | None = None
    ) -> asyncio.Task[Commit]:
        logger.info("commit.started start=%s why=%s", start, why)
        write = self._write_route(start, report, fault)
        return asyncio.create_task(write, name=f"commit-{start}")

    def _plan_limits(self) -> dict[str, Any]:
        return {
            "model": self._cfg.planner_model,
            "effort": self._cfg.planner_effort,
            "max_tokens": self._cfg.planner_max_tokens,
            "timeout_s": self._cfg.planner_timeout_s,
        }

    async def _write_route(self, start: str, report: ProbeReport, fault: str | None) -> Commit:
        await asyncio.wait([self._reader])
        began = self._clock()
        event = f"commit.attempt_failed start={start}"
        write = partial(
            write_route,
            self._reasoning,
            self._cfg.subject,
            self._cfg.root is not None,
            self._core,
            report,
            self._reading,
            start,
            mode_for(self._probe.chain, start),
            predicted=self._predicted(),
            taught=self._probe.chain[0] if self._path == "new" else None,
            **self._plan_limits(),
        )
        commit = await self._until_valid(event, write, fault)
        logger.info(
            "commit.result start=%s ms=%d attempts=%d",
            start,
            _elapsed_ms(began, self._clock()),
            self._attempts[event],
        )
        return commit

    def _commit(self) -> None:
        if self._report is None or self._committed:
            return
        self._committed = True
        self._held_dues = [Due(idea, True, "held") for idea in self._report.held]
        self._after_rest(self._fire_held)
        self._keep(self._choose(self._start, self._report), "commit")

    def _fire_held(self) -> None:
        held, self._held_dues = self._held_dues, []
        for due in held:
            self._fire(due)

    def _after_rest(self, then: Callable[[], None]) -> None:
        if self._view is None:
            self._resting.append(then)
        else:
            then()

    def _catch_up(self, idea: str) -> None:
        def then() -> None:
            if self._lesson.queue(idea, catch_up_scene(self._view, idea)):
                logger.info("catch_up.queued idea=%s", idea)
                self._wake()

        self._after_rest(then)

    def _probe_catch_up(self, idea: str) -> None:
        full = any(entry.idea == idea and entry.depth == "full" for entry in self._lesson.route)
        if self._record.weak(idea) and idea not in self._report.held and not full:
            self._catch_up(idea)

    async def _choose(self, start: str, report: ProbeReport) -> None:
        kept = self._routes.pop(start, None)
        dropped, self._routes = self._routes, {}
        for other, task in dropped.items():
            task.cancel()
            logger.info("commit.dropped start=%s", other)
        await asyncio.gather(*dropped.values(), return_exceptions=True)
        if kept is None:
            self._routes[start] = self._route(start, "fresh", report)
        else:
            logger.info("commit.kept start=%s", start)
            self._routes[start] = kept
            fault = await self._unfit(start, report, await kept)
            if fault is not None:
                self._routes[start] = self._route(start, "mended", report, fault)
        self._adopt_route(start, await self._routes[start])

    async def _unfit(self, start: str, report: ProbeReport, commit: Commit) -> str | None:
        brief = _brief(report, start, main_chain(self._core)[-1])
        fault = route_fault(self._core, commit.route, start, brief, None, None)
        if fault is None:
            depth = next(entry.depth for entry in commit.route if entry.idea == start)
            fault = await asyncio.to_thread(
                scene_fault,
                commit.scene,
                self._core,
                depth,
                [],
                True,
                start in brief,
                self._predicted(),
            )
        if fault is not None:
            logger.info(
                "route.unfit start=%s reason=%s fault=%r",
                start,
                _unfit_reason(fault),
                self._fault_line(fault),
            )
        return fault

    def _held_skipped(self, route: list[RouteEntry]) -> list[RouteEntry]:
        held = set(self._report.held)
        return [
            RouteEntry(idea=entry.idea, depth="skip") if entry.idea in held else entry
            for entry in route
        ]

    def _adopt_route(self, start: str, commit: Commit) -> None:
        if self._closing:
            return
        route = self._held_skipped(commit.route)
        self._lesson.route = route
        for result in self._report.results:
            self._probe_catch_up(result.idea)
        self._lesson.mode = mode_for(self._probe.chain, start)
        self._lesson.titles = {idea.id: idea.title for idea in self._core.ideas}
        logger.info(
            "commit.adopted start=%s route_minutes=%.1f mode=%s",
            start,
            route_minutes(route),
            self._lesson.mode,
        )
        self._after_rest(self._retrieve)
        self._adopt(LessonPlan(profile=commit.profile, scenes=[commit.scene]))
        self._start_later()
        self._go()

    def _retrieve(self) -> None:
        self._retrieval = Retrieval(self._view, self._clock())
        for idea in self._early_fronts:
            self._retrieval.front(idea)

    def _start_later(self) -> None:
        self._later = asyncio.create_task(self._write_later(), name="lesson-later")
        self._later.add_done_callback(self._later_done)

    def _later_done(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and task.exception() is not None:
            logger.error("later.task_failed error=%s", type(task.exception()).__name__)
        self._release_script_waits()

    def _later_idea(self) -> str | None:
        if self._drop_back is None:
            return self._lesson.next_idea()
        need, scene = self._drop_back
        return need if scene is None else None

    def _shown_attempt[T](
        self, write: Callable[..., Awaitable[T]], fault: str | None
    ) -> Awaitable[T]:
        reached = self._lesson.plan.scenes[: self._lesson.acked.scene]
        built = [self._lesson.built[s.id] for s in reached if s.id in self._lesson.built]
        names = [n for b in built for o in b.data.objects for n in (o.kind, o.pattern) if n]
        return write(fault, shown=list(dict.fromkeys(names)))

    async def _write_later(self) -> None:
        if self._view is None:
            await self._rested.wait()
        while (idea := self._later_idea()) is not None:
            logger.info("later.started idea=%s", idea)
            began = self._clock()
            event = f"later.attempt_failed idea={idea}"
            write = partial(
                write_scene,
                self._reasoning,
                self._cfg.subject,
                self._cfg.root is not None,
                self._view,
                self._lesson.route,
                self._lesson.mode,
                self._lesson.plan,
                self._record,
                self._report,
                idea,
                **self._plan_limits(),
            )
            update = await self._until_valid(event, partial(self._shown_attempt, write))
            logger.info(
                "later.result idea=%s ms=%d attempts=%d",
                idea,
                _elapsed_ms(began, self._clock()),
                self._attempts[event],
            )
            if update.route is not None:
                self._lesson.route = self._held_skipped(update.route)
                if self._drop_back is not None:
                    self._lesson.route = self._moved(self._lesson.route, self._drop_back[0])
            if update.mode is not None:
                self._lesson.mode = update.mode
            if self._drop_back == (idea, None):
                self._drop_back = (idea, update.scene)
            else:
                self._lesson.append(update.scene)
            self._publish()
            self._wake()
            self._release_script_waits()

    def _score(
        self,
        idea: str,
        question: MapQuestion,
        answer: str,
        runs: int,
        then: Callable[[Scored], None],
        *,
        confidence: str | None = None,
        hint: str | None = None,
        blank: str | None = None,
        put: Sequence[str] = (),
    ) -> None:
        item = score_input(
            self._core, idea, question, answer, hint, blank, told=self._told.details, put=put
        )
        item.confidence_reply = confidence

        async def scoring() -> None:
            scored = await score(
                self._reasoning,
                item,
                runs,
                model=self._cfg.planner_model,
                effort=self._cfg.planner_effort,
                max_tokens=self._cfg.scorer_max_tokens,
                timeout_s=self._cfg.scorer_timeout_s,
            )
            then(scored)

        self._keep(scoring(), "score")

    def _confirmed(self, asked: Pending, start: float, scored: Scored) -> None:
        logger.info(
            "probe.scored idea=%s status=%s agreed=%s ms=%d",
            asked.ask.idea,
            scored.status,
            scored.agreed,
            _elapsed_ms(start, self._clock()),
        )
        self._probe.confirmed(asked.index, scored)
        self._record.apply(asked.ask.idea, scored, asked.at)
        self._bracketing()
        self._stopping()
        self._go()

    def _in_play(self) -> str | None:
        if self._pending is not None:
            return self._pending.ask.idea
        scene = self._lesson.current()
        ideas = set() if self._core is None else {idea.id for idea in self._core.ideas}
        return scene.id if scene is not None and scene.id in ideas else None

    def _dispute(self, text: str, idea: str | None) -> None:
        store = self._store
        if store is None or self._core is None:
            return

        async def keeping() -> None:
            await store.dispute(self._map_key, text, idea, datetime.now(UTC))
            logger.info("dispute.logged idea=%s", idea)

        self._keep(keeping(), "dispute")

    def _wait(self) -> Literal["map", "start", "picture"] | None:
        if self._holds:
            return "picture"
        if not self._leads:
            return None
        if self._core is None:
            return "map"
        if self._lesson.scene_at(1) is None:
            return "start"
        if self._phase == "waiting" and not self._ready_one():
            return "picture"
        return None

    def _wait_voiced(self) -> Literal["start", "picture"] | None:
        wait = self._wait()
        if wait == "start" and self._phase in ("waiting", "teaching"):
            return "picture"
        # once the probe has begun, a start line would close a turn whose question is still open
        if wait == "picture" or (wait == "start" and self._phase not in ("probing", "settling")):
            return wait
        return None

    def _wake(self) -> None:
        self._lesson_changed.set()
        self._scripts_changed.set()

    def _release_script_waits(self) -> None:
        self._script_waits.set()
        self._script_waits.clear()

    def _release_build_waits(self) -> None:
        self._build_waits.set()
        self._build_waits.clear()

    def _release_waits(self) -> None:
        self._release_build_waits()
        self._release_script_waits()

    def _behind(self, n: int) -> bool:
        return self._lesson.position().scene < n - 1

    def _publish(self) -> None:
        scenes, current = self._lesson.statuses()
        wait = self._wait()
        if wait is not None and wait != self._published_wait:
            logger.info("lead.wait kind=%s", wait)
        self._published_wait = wait
        # the lines said in one voiced wait stay listed until that wait ends
        voiced = self._wait_voiced()
        if voiced != self._published_voiced:
            self._wait_lines = []
        self._published_voiced = voiced
        self._keep(
            self._visuals.push(LessonStatePush(scenes=scenes, current=current, wait=wait)),
            "lesson-state",
        )

    def _dispatch(self, text: str) -> None:
        self._stop_pump()
        self._wait_said = None
        self._hush, self._hushed = None, False
        self._dispatched += 1
        turn_id = f"turn-{self._dispatched}"
        # a cut turn still stopping would send it after this line's transcript
        if self._barged:
            self._clear_page()
        self._transcript.learner(turn_id, text)
        if text not in LEADS:
            self._answer_hint, self._hint_given = self._hint_given, None
            self._keep(self._visuals.push(LearnerText(turn_id=turn_id, text=text)), "learner-text")
            if self._captions is not None:
                self._captions.add("learner", turn_id, text)
        turn = asyncio.create_task(self._turn(turn_id, text), name=turn_id)
        self._turns.add(turn)
        turn.add_done_callback(self._turn_done)

    def _splitting(self) -> bool:
        if self._lesson.plan is None:
            return False
        if self._aside is not None or self._decided < self._ended:
            return True
        return not self._lesson.done() or self._lesson.next_idea() is not None

    def _prime(self, text: str) -> None:
        if self._splitting() or (self._leads and self._phase != "teaching"):
            return
        turn_id = f"turn-{self._dispatched + 1}"
        previous = self._speculations.get(turn_id)
        if previous is not None and previous.text == text and previous.live():
            return
        if previous is not None and not previous.task.cancelling():
            previous.task.cancel()
        speculation = Speculation(text)
        speculation.task = asyncio.create_task(
            self._speculate(turn_id, speculation, None if previous is None else previous.task),
            name=f"{turn_id}-speculation",
        )
        speculation.task.add_done_callback(lambda _: self._speculation_done(turn_id, speculation))
        self._speculations[turn_id] = speculation

    def _speculation_done(self, turn_id: str, speculation: Speculation) -> None:
        task = speculation.task
        if task.cancelled():
            return
        error = task.exception()
        if error is not None and not (speculation.claimed and speculation.grounded.done()):
            logger.error(
                "turn.speculation_failed turn_id=%s error=%s", turn_id, type(error).__name__
            )

    def _keep(self, work: Coroutine[Any, Any, None], name: str) -> asyncio.Task[None]:
        task = asyncio.create_task(work, name=name)
        self._background.add(task)
        task.add_done_callback(self._kept)
        return task

    def _kept(self, task: asyncio.Task[None]) -> None:
        self._background.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.warning(
                "lesson.send_failed task=%s error=%s",
                task.get_name(),
                type(task.exception()).__name__,
            )

    def _sync(self, reason: str) -> None:
        self._barrier += 1
        sync = LessonSync(epoch=self._epoch, barrier=self._barrier)
        if not self._visuals.push_nowait(sync):
            self._keep(self._visuals.push(sync), "lesson-sync")
        waiting = (
            bool(self._lesson.sent) or self._lesson.resync or self._pending_barrier is not None
        )
        if waiting:
            self._arm(self._barrier)
        logger.info(
            "lesson.sync epoch=%d barrier=%d waiting=%s reason=%s",
            self._epoch,
            self._barrier,
            waiting,
            reason,
        )

    def _resync(self, reason: str) -> None:
        if self._lesson.resync and self._pending_barrier is None:
            self._sync(reason)

    def _interrupt(self) -> None:
        self._sync("barge_in")
        now = self._clock()
        if self._asking:
            self._lesson.asked.difference_update(
                key
                for key, end in self._asking.items()
                if end > now and not self._asks[key].resolved
            )
            self._asking.clear()
        for turn_id, end, sentence, terms, facts in self._telling:
            if end <= now:
                continue
            for fact in facts:
                del self._facts[fact]
            if terms:
                self._told.sentences.remove(sentence)
                for term in terms:
                    self._told.details.remove(term)
                logger.info("example.untold turn_id=%s n=%d", turn_id, len(self._told.details))
        self._telling.clear()
        self._keep(self._visuals.push(self._fact_list(0)), "example-facts")
        if self._aside is not None and self._aside_at > self._clock():
            self._aside = None
        if self._greeting_put is not None and self._greeting_put > now:
            self._greeting_put = None
        if self._pending is not None and self._pending.at > self._clock():
            self._probe.unheard(self._pending.index)
            self._pending = None
            if not self._probe.questions:
                self._first_asked = None
        if self._open is not None and self._open[1] > now:
            self._open = None
        if self._wait_carded or (self._wait_open is not None and self._wait_open[1] > now):
            # no later turn puts a wait's own question again, so its card goes with it
            self._wait_open, self._wait_carded = None, False
            self._close_card()
        unasked = self._phase == "probing" and self._pending is None
        # the check's first question is put by the turn that teaches, or after the story's why by
        # the turn that answers it
        first = unasked and not self._probe.questions
        told = first or self._phase == "story" or self._story_why
        if told and self._taught is not None and self._taught > now:
            self._taught = None
        # a bridge cut before its question was recorded leaves nothing asked, and one cut before
        # its naming sentence leaves the teaching to the story's next turn
        if unasked:
            untaught = first and self._taught is None and not self._knows
            self._enter("story" if untaught else "settling")
        if self._phase == "predicting" and (self._start, 1) not in self._lesson.asked:
            self._enter("settling")
        for speculation in self._speculations.values():
            if not speculation.task.cancelling():
                speculation.task.cancel()
        playing = self._audio_end is not None and not self._flushed and self._audio_end > now
        live = [turn for turn in self._turns if not turn.cancelling()]
        for turn in live:
            drain = self._drains.get(turn.get_name())
            if drain is not None:
                drain.cancel()
            turn.cancel()
        # Playout outlives the turn task, so what is queued drops even with no turn in flight.
        self._transport.flush_playout()
        self._flushed = True
        self._barged = self._barged or playing or bool(live)
        # a turn still stopping sends it once nothing more of its own can follow
        if self._barged and not self._turns:
            self._clear_page()

    def _clear_page(self) -> None:
        self._barged = False
        self._keep(self._visuals.push(self._state("listening", interrupted=True)), "interrupted")

    def _arm(self, barrier: int) -> None:
        self._pending_barrier = barrier
        self._settled.clear()
        if self._sync_wait is not None:
            self._sync_wait.cancel()
        self._sync_wait = asyncio.create_task(self._sync_bound(barrier), name="lesson-sync-bound")

    async def _sync_bound(self, barrier: int) -> None:
        await self._pace(LESSON_SYNC_TIMEOUT_S)
        if self._pending_barrier != barrier:
            return
        self._pending_barrier = None
        self._lesson.forget()
        self._release_waits()
        self._settled.set()
        logger.warning("lesson.sync_timeout epoch=%d barrier=%d", self._epoch, barrier)

    def _turn_done(self, turn: asyncio.Task[None]) -> None:
        self._turns.discard(turn)
        # a turn cancelled before its try has no handler to send the interrupted state
        if self._barged and not self._turns:
            self._clear_page()
        # a turn cancelled before its try skips _stop_turn, which would leave a held hint running
        drain = self._drains.pop(turn.get_name(), None)
        if drain is not None:
            self._discard(drain)
        self._go()
        if turn.cancelled():
            return
        error = turn.exception()
        if error is not None:
            logger.error("turn.failed turn_id=%s error=%s", turn.get_name(), type(error).__name__)

    async def aclose(self) -> None:
        self._closing = True
        pump = self._pump_timer
        self._stop_pump()
        lesson = [
            task for task in (pump, self._builder, self._scripter, self._later) if task is not None
        ]
        for task in lesson:
            task.cancel()
        await asyncio.gather(*lesson, return_exceptions=True)
        tasks = [*self._turns, *(speculation.task for speculation in self._speculations.values())]
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        background = [*self._background, *self._routes.values()]
        if self._sync_wait is not None:
            background.append(self._sync_wait)
        for task in background:
            task.cancel()
        await asyncio.gather(*background, return_exceptions=True)

    async def _speculate(
        self, turn_id: str, speculation: Speculation, previous: asyncio.Task[None] | None
    ) -> None:
        if previous is not None:
            await asyncio.gather(previous, return_exceptions=True)
        await self._settled.wait()
        start = self._clock()
        self._registry.open_turn(turn_id)
        try:
            prompt = self._prompt([], speculation.text, turn_id)
            queue: asyncio.Queue[Item | None] = asyncio.Queue(SPOKEN_DEPTH)
            speculation.grounded.set_result((prompt, queue))
            logger.info(
                "turn.speculation turn_id=%s ms=%d", turn_id, _elapsed_ms(start, self._clock())
            )
            tools = [SEARCH_CODE_TOOL] if self._cfg.root is not None else []
            await self._drain(turn_id, prompt, queue, tools)
        except asyncio.CancelledError:
            if not speculation.claimed:
                self._registry.abandon(turn_id)
            raise
        finally:
            if not speculation.grounded.done():
                speculation.grounded.cancel()
            if not speculation.claimed:
                self._results.pop(turn_id, None)

    async def _claim(self, turn_id: str, user_text: str) -> asyncio.Future[Grounded] | None:
        speculation = self._speculations.pop(turn_id, None)
        if (
            speculation is not None
            and speculation.live()
            and user_text.startswith(speculation.text)
            and not self._splitting()
        ):
            speculation.claimed = True
            self._drains[turn_id] = speculation.task
            return speculation.grounded
        if speculation is not None:
            if not speculation.task.cancelling():
                speculation.task.cancel()
            await asyncio.gather(speculation.task, return_exceptions=True)
        self._registry.open_turn(turn_id)
        return None

    def _prompt(self, results: list[SearchResult], user_text: str, turn_id: str) -> TurnPrompt:
        starting = (
            f"Starting from: {self._cfg.starting_from}\n\n" if self._cfg.starting_from else ""
        )
        block = lesson_block(self._lesson)
        system = f"{self._cfg.system}\n\nSubject: {self._cfg.subject}\n\n{starting}{block}"
        return TurnPrompt(
            system=system,
            history=[m for m in self._transcript.history(before=turn_id) if m.content not in LEADS],
            tool_context=results,
            user_text=user_text,
        )

    def _state(
        self,
        state: Literal["listening", "thinking", "speaking"],
        interrupted: bool = False,
        lead_ms: int = 0,
    ) -> TurnState:
        return TurnState(state=state, interrupted=interrupted, lead_ms=lead_ms)

    def _caption(self, turn_id: str) -> OnPlay:
        first = True

        async def on_play(chunk: Chunk, lead_ms: int) -> None:
            nonlocal first
            logger.info(
                "chunk.started turn_id=%s chunk_id=%d lead_ms=%d", turn_id, chunk.id, lead_ms
            )
            if self._captions is not None:
                self._captions.add("tutor", turn_id, chunk.text)
            markers = self._due.get(turn_id, {}).get(chunk.id, [])
            scenes = [m.n for m in markers if isinstance(m, Marker) and m.kind == "scene"]
            opened = self._lesson.scene_at(scenes[0]) if scenes else None
            scene_id = None if opened is None else opened.id
            if first or self._hushed:
                first = self._hushed = False
                await self._visuals.push(self._state("speaking", lead_ms=lead_ms))
            started = self._started[turn_id]
            owed = self._owed.get(turn_id)
            if owed is not None and (ahead := _ahead(chunk.text, owed.said)) is not None:
                del self._owed[turn_id]
                # a turn whose barrier has moved has its markers discarded, so its card goes too
                if self._barriers.get(turn_id) == self._barrier:
                    before = [*(clause.chunk.text for clause in started), ahead]
                    await self._visuals.push(self._open_card(turn_id, owed, before, lead_ms))
            started.append(Started(chunk, lead_ms))
            await self._visuals.push(
                Caption(turn_id=turn_id, text=chunk.text, lead_ms=lead_ms, scene_id=scene_id)
            )
            head = markers[0] if markers else None
            # a scene cue never reads audio_ms, so the first picture need not wait out the synthesis
            if isinstance(head, Marker) and head.kind == "scene" and head.n == 1:
                del markers[0]
                heard_at = self._clock() + lead_ms / 1000
                await self._send_cues(turn_id, [head], chunk.id, lead_ms, 0, heard_at)

        return on_play

    def _spoken(self, turn_id: str, timed: bool) -> OnSpoken:
        async def on_spoken(chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
            logger.info(
                "chunk.played turn_id=%s chunk_id=%d lead_ms=%d audio_ms=%d",
                turn_id,
                chunk.id,
                lead_ms,
                audio_ms,
            )
            told = self._tell(turn_id, chunk.text)
            facts = self._listed(turn_id, chunk.text, told)
            played = Played(chunk, lead_ms, audio_ms, self._clock())
            self._played[turn_id] = played
            started = self._started.get(turn_id)
            # a clause that gave no audio never reached on_play
            if started and started[-1].chunk == chunk:
                started[-1] = Started(chunk, lead_ms, played.at)
            end = played.at + (lead_ms + audio_ms) / 1000
            self._audio_end, self._flushed = end, False
            if turn_id == self._teaching and self._names(chunk.text):
                self._teaching, self._taught = None, end
                logger.info("lead.teach turn_id=%s", turn_id)
            early = self._early(chunk.text)
            if early:
                logger.info("term.early turn_id=%s n=%d", turn_id, early)
            if told or facts:
                self._telling.append((turn_id, end, chunk.text, told, facts))
            # a pump turn leaves the clock on the question, so the answer after it is never fast
            if timed:
                self._played_end = end
                if turn_id != self._onset_turn:
                    self._onset_turn, self._onset_question = turn_id, False
            if chunk.text.rstrip().endswith("?"):
                self._onset_question = True
            if any(self._facts[fact] for fact in facts):
                await self._visuals.push(self._fact_list(lead_ms + audio_ms))
            markers = self._due.get(turn_id, {}).pop(chunk.id, [])
            await self._send_cues(
                turn_id,
                markers,
                chunk.id,
                lead_ms,
                audio_ms,
                played.at + lead_ms / 1000,
            )

        return on_spoken

    async def _trailing(
        self,
        turn_id: str,
        markers: list[Cue],
        silence: Silence | None,
    ) -> None:
        played = self._played.get(turn_id)
        remaining = 0
        if played is not None:
            elapsed = _elapsed_ms(played.at, self._clock())
            remaining = max(played.lead_ms + played.audio_ms - elapsed, 0)
        if silence is not None:
            self._keep(self._fall_silent(silence, remaining), "speech-silence")
        if not markers:
            return
        if played is None:
            logger.info("tag.discarded turn_id=%s count=%d reason=no_chunk", turn_id, len(markers))
            return
        await self._send_cues(
            turn_id,
            markers,
            played.chunk.id,
            remaining,
            0,
            played.at + played.lead_ms / 1000,
        )

    async def _fall_silent(self, silence: Silence, remaining_ms: int) -> None:
        if remaining_ms:
            await self._pace(remaining_ms / 1000)
        silence.fell.set()
        if silence is self._wait_said:
            self._wait_ended = self._clock()
        self._release_waits()

    async def _send_cues(
        self,
        turn_id: str,
        markers: list[Cue],
        chunk_id: int,
        lead_ms: int,
        audio_ms: int,
        heard_at: float,
    ) -> None:
        for at, marker in enumerate(markers):
            if self._barriers.get(turn_id) != self._barrier:
                logger.info(
                    "tag.discarded turn_id=%s count=%d reason=barrier", turn_id, len(markers) - at
                )
                return
            if isinstance(marker, WaitAsk) and not (
                self._wait_carded and marker.n == self._wait_asks
            ):
                # the lesson went on before this wait question was spoken
                continue
            if isinstance(marker, Question | Aside | ProbeAsk | StoryAsk | WaitAsk):
                self._onset_question = True
            if isinstance(marker, Question):
                key = (marker.scene_id, marker.n)
                self._lesson.asked.add(key)
                self._asking[key] = heard_at
                if key not in self._asks:
                    self._asks[key] = self._ask_state(key)
                self._set_window(self._waiting())
                continue
            if isinstance(marker, Aside):
                ideas = [marker.idea]
                if marker.kind == "pair":
                    ideas = list(self._view.pairs[marker.pair].ideas)
                state = AskState(marker.kind, ideas, marker.question, Ladder(), [], None, {})
                self._aside, self._aside_at = (marker, state), heard_at
                self._set_window(self._waiting())
                continue
            if isinstance(marker, ProbeAsk):
                self._asked(marker.ask, heard_at)
                if marker.story:
                    logger.info("story.why turn_id=%s", turn_id)
                self._set_window(self._waiting())
                continue
            if isinstance(marker, GreetingAsk):
                self._greeting_put = self._audio_end
                continue
            if isinstance(marker, StoryAsk):
                self._open = (marker, self._audio_end)
                if marker.spare:
                    logger.info("lead.spare turn_id=%s n=%d", turn_id, marker.n)
                else:
                    logger.info("lead.story turn_id=%s piece=%d", turn_id, marker.n)
                self._set_window(self._waiting())
                continue
            if isinstance(marker, WaitAsk):
                self._wait_open, self._wait_carded = (marker, self._audio_end), False
                self._set_window(self._waiting())
                continue
            if isinstance(marker, Tells):
                if not self._lesson.position().scene:
                    # a piece told again after a barge-in moves the picture no further
                    if self._drawn.isdisjoint(marker.keys):
                        self._reached = min(self._reached + 1, len(self._lesson.opening.steps))
                    self._drawn.update(marker.keys)
                    await self._show_opening(turn_id, chunk_id, lead_ms, audio_ms)
                continue
            if marker.kind == "step":
                reason = self._lesson.step_tag(marker.n)
            else:
                reason = self._lesson.scene_tag(marker.n)
            if reason is not None:
                continue
            await self._push_cue(turn_id, marker.kind, chunk_id, lead_ms, audio_ms)

    async def _push_cue(
        self, turn_id: str | None, kind: str, chunk_id: int, lead_ms: int, audio_ms: int
    ) -> None:
        entry = self._lesson.sent[-1]
        await self._visuals.push(
            LessonCue(
                epoch=self._epoch,
                barrier=self._barrier,
                cue_id=entry.cue_id,
                chunk_id=chunk_id,
                scene_id=entry.scene_id,
                revision=entry.revision,
                lead_ms=lead_ms,
                audio_ms=audio_ms,
                tag=entry.tag,
            )
        )
        logger.info(
            "lesson.cue turn_id=%s cue_id=%d kind=%s n=%d chunk_id=%d lead_ms=%d",
            turn_id,
            entry.cue_id,
            kind,
            entry.tag.n,
            chunk_id,
            lead_ms,
        )
        if self._cfg.cue_ack_grace_s:
            self._keep(
                self._watch_cue(self._epoch, entry.cue_id, kind, entry.tag.n, lead_ms),
                "lesson-cue-watch",
            )

    async def _show_opening(
        self, turn_id: str | None, chunk_id: int, lead_ms: int, audio_ms: int
    ) -> None:
        lesson = self._lesson
        # the page opens a scene at its first step, so a later step follows as a second cue
        for _ in range(2):
            at = lesson.position()
            if lesson.opening.id not in lesson.built or at.scene or at.step >= self._reached:
                return
            lesson.opening_tag(self._reached if at.step else 1)
            await self._push_cue(turn_id, "opening", chunk_id, lead_ms, audio_ms)

    def _start_opening(self, answer: str) -> None:
        self._lesson.opening = opening_scene(self._core)
        self._keep(self._build_opening(greeting_line(self._cfg.subject, answer)), "opening-build")

    async def _build_opening(self, profile: str) -> None:
        await self._build(self._lesson.opening, profile)
        # a sync the page still owes would clear the cues sent ahead of its answer
        await self._settled.wait()
        await self._show_opening(None, 0, 0, 0)

    def _scene(self, scene_id: str) -> Scene:
        return next(scene for scene in self._lesson.plan.scenes if scene.id == scene_id)

    def _step(self, key: tuple[str, int]) -> Step:
        return self._scene(key[0]).steps[key[1] - 1]

    def _ask_state(self, key: tuple[str, int]) -> AskState:
        scene_id = key[0]
        if self._phase == "predicting":
            question = self._core.idea(scene_id).predict
            return AskState("predict", [scene_id], question, Ladder(), [], None, {})
        step = self._step(key)
        question = MapQuestion(text=step.ask, expects=step.expects)
        return AskState(step.kind, [step.idea], question, Ladder(), [], None, {})

    def _take(self, turn_id: str, key: str, state: AskState, label: str, text: str) -> Turn:
        fast = self._lag is not None and self._lag <= FAST_S
        self._lag = None
        logger.info("answer.labelled key=%s kind=%s label=%s fast=%s", key, state.kind, label, fast)
        if label == "go_on" and state.kind in LADDERED:
            if self._lost:
                # the lost ladder reveals on tell_me, so going on gets the answer
                label = "tell_me"
            elif state.reasks < REASKS:
                state.reasks += 1
            else:
                logger.info("reply.reveal_after_reasks turn_id=%s key=%s", turn_id, key)
                state.ladder.reveal_next()
                label = "tell_me"
        if label in ("answered_right", "answered_partly"):
            self._set_lost(False, label)
        kind = state.kind
        turn = turn_policy(kind, label, state.ladder, said_back=state.said_back, lost=self._lost)
        if turn.rung == "hint":
            self._hinted.add(key)
        if turn.outcome == "resolve":
            state.resolved = True
            self._close_card()
        if turn.rung == "reveal" or (
            turn.outcome == "resolve" and kind in LADDERED and label == "answered_right"
        ):
            self._question_done(state)
        if label == "unclear" and state.held is None:
            state.held = text
        entry = None
        judging = self._judged.get(key)
        if label in ANSWER_LABELS:
            state.reasks = 0
            if judging is not None:
                judging.taken = True
            if kind != "sure" and text != PUMP_TEXT:
                held = state.held
                state.attempts.append(text if held is None else f"{held}\nConfirmation: {text}")
                state.held = None
            if kind not in ("predict", "sure"):
                entry = Answered(list(state.ideas), kind, label in ("not_yet", "tell_me"), fast)
                self._record.answers.append(entry)
                self._set_mode(table_mode(self._record.answers, self._lesson.mode))
                if self._lesson.route is not None and not_yet_streak(self._record.answers):
                    self._set_lost(True, "not_yet_streak")
                    self._drop(entry.ideas[0])
        if turn.rung is not None:
            logger.info(
                "ladder.rung key=%s rung=%s attempts=%d",
                key,
                turn.rung,
                state.ladder.failed + 1,
            )
        if turn.kind is not None:
            state.kind = turn.kind
        if turn.scored and self._core is not None and text != PUMP_TEXT:
            confidence = text if kind == "sure" else None
            self._score_answer(key, label, state, kind, entry, confidence, judging)
        return turn

    async def _rung_asked(
        self,
        turn_id: str,
        queue: asyncio.Queue[Item | None],
        key: str,
        state: AskState,
        turn: Turn,
        said: str,
    ) -> str:
        if turn.rung == "hint" and not asks(said):
            put = tuple(self._put_on.get(key, ()))
            said = await self._end_on_question(
                turn_id, queue, said, "rung", key, state.question, "hint_again", put=put
            )
            await self._recard(turn_id, queue, said)
        elif turn.rung is not None and poses(_last_sentence(said)):
            logger.info("question.asked turn_id=%s kind=rung key=%s", turn_id, key)
            self._put_on.setdefault(key, []).append(said)
            self._judge(turn_id, "rung", key, state.question, said)
            await self._recard(turn_id, queue, said)
        elif turn.rung == "reveal" and turn.outcome == "hold":
            # the answer is out, but _card stays set for the say-back that may follow
            self._keep(self._visuals.push(QuestionCard()), "question-card")
        if turn.rung == "hint":
            self._clues.setdefault(state.ideas[0], []).append(said)
        return said

    def _blank(self, state: AskState, turn: Turn, said: str) -> None:
        sentence = _last_sentence(said)
        state.blank = sentence if turn.rung == "prompt" and poses(sentence) else None

    def _set_lost(self, lost: bool, why: str) -> None:
        if lost == self._lost:
            return
        self._lost = lost
        logger.info("lesson.lost on=%s why=%s", lost, why)

    def _set_mode(self, mode: Mode | None) -> None:
        if mode == self._lesson.mode:
            return
        logger.info("table.mode from=%s to=%s", self._lesson.mode, mode)
        self._lesson.mode = mode

    def _drop(self, idea: str) -> None:
        record = self._record.ideas
        need = next(
            (
                n
                for n in self._core.idea(idea).needs
                if n not in record or record[n].status != "secure"
            ),
            None,
        )
        found = None
        if self._drop_back is None:
            found = drop_back(self._core, self._record, self._lesson.route, idea)
        action = "none" if found is None else found[1]
        if action == "catch_up" and need in self._lesson.used:
            action = "none"
        if action != "none" and self._ended == 0:
            cancelled = [*self._held_dues, *(d for d in self._catch_ups_due if d.hold)]
            self._held_dues = []
            self._catch_ups_due = [d for d in self._catch_ups_due if not d.hold]
            for due in cancelled:
                logger.info("catch_up.cancelled idea=%s why=drop_back", due.idea)
        if action == "catch_up":
            self._fire(Due(need, False, "drop_back"))
        logger.info("table.drop_back idea=%s need=%s action=%s", idea, need, action)
        if action != "full":
            return
        self._lesson.route = self._moved(self._lesson.route, need)
        self._drop_back = (need, None)
        self._publish()
        if self._later.done() and not self._closing:
            self._start_later()

    def _moved(self, route: list[RouteEntry], need: str) -> list[RouteEntry]:
        rest = [entry for entry in route if entry.idea != need]
        at = next(
            (
                k
                for k, entry in enumerate(rest)
                if entry.depth != "skip" and need in prerequisites(self._core, entry.idea)
            ),
            len(rest),
        )
        return [*rest[:at], RouteEntry(idea=need, depth="full"), *rest[at:]]

    def _score_answer(
        self,
        key: str,
        label: str,
        state: AskState,
        kind: PendingKind,
        entry: Answered | None,
        confidence: str | None,
        judging: Judging | None,
    ) -> None:
        if judging is not None and judging.drifted:
            logger.info("answer.voided key=%s", key)
            return
        at, index, scene = self._clock(), len(state.attempts) - 1, self._ended
        stepped = self._stepped
        runs = 1 if kind in SINGLE_RUN_KINDS else ANSWER_RUNS

        def landed(scored: Scored) -> None:
            if judging is not None and not judging.judged:
                logger.info("answer.held key=%s", key)
                judging.held.append(partial(landed, scored))
                return
            if judging is not None and judging.drifted:
                logger.info("answer.voided key=%s", key)
                return
            state.scores[index] = scored
            for idea in state.ideas:
                self._record.apply(
                    idea, scored, at, scene=scene, after_reveal=kind == "after_reveal"
                )
            if entry is not None:
                entry.status = scored.status
                self._set_mode(table_mode(self._record.answers, self._lesson.mode))
            misconceived = seen(scored, [result.misconception for result in scored.results])
            if misconceived and not state.resolved and state.ideas[0] in self._lesson.used:
                logger.info("ladder.revealed key=%s why=misconception", key)
                state.ladder.reveal_next()
            if self._committed and scored.status in ("partial", "wrong"):
                for idea in state.ideas:
                    self._catch_up(idea)
            sure = all(result.confidence == "sure" for result in scored.results)
            wrong = scored.status == "wrong" and sure
            if kind in ("predict", "sure") and wrong:
                if self._retrieval is None:
                    self._early_fronts.append(state.ideas[0])
                else:
                    self._retrieval.front(state.ideas[0])
            logger.info(
                "answer.scored idea=%s kind=%s status=%s agreed=%s runs=%d ms=%d",
                state.ideas[0],
                kind,
                scored.status,
                scored.agreed,
                runs,
                _elapsed_ms(at, self._clock()),
            )
            if self._lesson.route is not None:
                self._after_rest(partial(self._adapt, state, index, scored, runs, stepped))
            if scored.status == "solid" and kind in LADDERED and not state.resolved:
                self._overrule(key, label, state)

        answer = state.answer_text()
        self._score(
            state.ideas[0],
            state.question,
            answer,
            runs,
            landed,
            confidence=confidence,
            blank=state.blank,
        )

    def _overrule(self, key: str, label: str, state: AskState) -> None:
        aside = self._aside is not None and self._aside[1] is state
        if not aside and all(each is not state for each in self._asks.values()):
            return
        state.resolved, state.blank = True, None
        self._close_card()
        self._question_done(state)
        self._overruled = state
        logger.info("answer.overruled key=%s label=%s status=solid", key, label)

    def _adapt(self, state: AskState, index: int, scored: Scored, runs: int, stepped: int) -> None:
        idea = state.ideas[0]
        last = state.resolved and index == len(state.attempts) - 1
        if last and self._returned.get(idea) is state:
            self._retest(idea, state)
        if runs == 1:
            return
        if index == 0 or index - 1 in state.scores:
            self._fire(fired(idea, state.scores.get(index - 1), scored))
        if index + 1 in state.scores:
            self._fire(fired(idea, scored, state.scores[index + 1]))
        late = self._stepped > stepped
        if last and self._closes_scene(state) and threshold_weak(scored, False):
            self._threshold(idea, late)
        if not late:
            return
        following = self._opened.get(stepped + 1)
        for due in hold_back(self._view, self._record, following, self._lesson.used):
            if due.idea in state.ideas:
                self._fire(due, late=True)

    def _fire(self, due: Due | None, *, late: bool = False) -> None:
        if due is None or due.idea in self._lesson.used:
            return
        at = next((k for k, d in enumerate(self._catch_ups_due) if d.idea == due.idea), None)
        if at is not None and (self._catch_ups_due[at].hold or not due.hold):
            return
        if at is None:
            self._catch_ups_due.append(due)
        else:
            self._catch_ups_due[at] = due
        logger.info("catch_up.fired idea=%s why=%s hold=%s", due.idea, due.why, due.hold)
        if late:
            logger.info("catch_up.late idea=%s why=%s", due.idea, due.why)
        self._catch_up(due.idea)

    def _closes_scene(self, state: AskState) -> bool:
        key = next((key for key, each in self._asks.items() if each is state), None)
        if key is None or key[0] != state.ideas[0] or not self._core.idea(key[0]).threshold:
            return False
        steps = self._scene(key[0]).steps
        return steps[key[1] - 1].kind == "explain_back" and not any(s.ask for s in steps[key[1] :])

    def _threshold(self, idea: str, late: bool) -> None:
        self._retrieval.front(idea)
        self._fire(Due(idea, True, "threshold"), late=late)

    def _resolved(self, state: AskState) -> None:
        if self._lesson.route is None or not self._closes_scene(state):
            return
        last = state.scores.get(len(state.attempts) - 1)
        revealed = state.ladder.rung == "reveal"
        if (revealed or last is not None) and threshold_weak(last, revealed):
            self._after_rest(partial(self._threshold, state.ideas[0], False))

    def _routed(self, scene_id: str) -> bool:
        return any(scene.id == scene_id for scene in self._lesson.route_scenes())

    def _retest(self, idea: str, state: AskState) -> None:
        last = state.scores.get(len(state.attempts) - 1)
        if not self._retests.get(idea) or last is None:
            return
        if not (last.agreed and last.status == "solid"):
            self._record.ideas[idea].missing = True
            logger.info("record.missing idea=%s", idea)

    def _asked(self, ask: Ask, heard_at: float) -> None:
        index = self._probe.asked(ask, heard_at)
        self._pending, self._unclear = Pending(index, ask, heard_at), None
        if self._first_asked is None:
            self._first_asked = heard_at
        logger.info("probe.asked idea=%s kind=%s n=%d", ask.idea, ask.kind, self._probe.questions)
        self._enter("probing")

    async def _watch_cue(self, epoch: int, cue_id: int, kind: str, n: int, lead_ms: int) -> None:
        grace = self._cfg.cue_ack_grace_s
        await self._pace(lead_ms / 1000 + grace)
        if epoch != self._epoch or all(cue.cue_id != cue_id for cue in self._lesson.sent):
            return
        logger.warning(
            "lesson.cue_unacked epoch=%d cue_id=%d kind=%s n=%d waited_ms=%d",
            epoch,
            cue_id,
            kind,
            n,
            lead_ms + round(grace * 1000),
        )
        # Only a parked voice is synced: mid-speech it drops cues up to the next scene opening.
        if self._holds and self._pending_barrier is None:
            self._sync("unacked")

    async def _turn(self, turn_id: str, user_text: str) -> None:
        start = self._clock()
        # PUMP_TEXT with no held hint is a silence with no hint to play, and it moves the lesson
        pumped = user_text == PUMP_TEXT and self._held_hint is not None
        await self._settled.wait()
        lead = self._leads and self._phase != "teaching"
        self._barriers[turn_id] = self._barrier
        split = self._splitting()
        grounded = await self._claim(turn_id, user_text)
        self._visuals.set_grounding(self._registry, turn_id)
        unplayed = 0
        if self._audio_end is not None and not self._flushed:
            unplayed = max(_elapsed_ms(self._clock(), self._audio_end), 0)
        await self._visuals.push(self._state("thinking", lead_ms=unplayed))
        spoken = self._spoken(turn_id, not pumped)
        # _played is popped by _stop_turn before listening is sent, so the turn keeps its last chunk
        last: Played | None = None
        hint: asyncio.Task[str] | None = None
        hinted: list[str] = []

        async def on_spoken(chunk: Chunk, lead_ms: int, audio_ms: int) -> None:
            nonlocal last
            await spoken(chunk, lead_ms, audio_ms)
            last = self._played[turn_id]
            if hint is not None:
                # kept as it plays, so a barge-in still leaves the scorer what was heard
                hinted.append(chunk.text)
                self._hint_given = (key, " ".join(hinted))

        try:
            feed: asyncio.Queue[Item | None] | Fill
            if pumped:
                key, feed, hint, released = self._held_hint
                self._held_hint = None
                logger.info("turn.pump key=%s", key)
                released.set_result(turn_id)
            elif lead:
                feed = partial(self._lead, turn_id, user_text)
            elif split:
                feed = partial(self._split, turn_id, user_text)
            elif grounded is None:
                tools = TURN_TOOLS if self._cfg.root is not None else []
                prompt = self._prompt([], user_text, turn_id)
                feed = partial(self._drain, turn_id, prompt, tools=tools)
            else:
                # A cancelled turn must not cancel the future the speculation is about to
                # resolve, or set_result() raises inside the speculation.
                _, feed = await asyncio.shield(grounded)
            await self._speaker.speak(
                self._utterance(turn_id, feed), self._caption(turn_id), on_spoken
            )
            # the voice may teach in words that never match the term, and only a barge-in leaves
            # the teaching untold
            if turn_id == self._teaching and last is not None:
                end = last.at + (last.lead_ms + last.audio_ms) / 1000
                self._teaching, self._taught = None, end
                logger.info("lead.teach turn_id=%s", turn_id)
            await self._await_drain(turn_id)
            if hint is not None and hint.exception() is None:
                self._hint_given = (key, hint.result())
        except asyncio.CancelledError:
            # The drain has to stop before the id is cleared, or a late record() finds no turn.
            await self._stop_turn(turn_id)
            self._registry.abandon(turn_id)
            if self._barged:
                self._barged = False
                try:
                    await self._visuals.push(self._state("listening", interrupted=True))
                except Exception as error:
                    logger.warning(
                        "turn.state_push_failed turn_id=%s error=%s",
                        turn_id,
                        type(error).__name__,
                        exc_info=True,
                    )
            raise
        finally:
            await self._stop_turn(turn_id)
        logger.info("turn.spoken turn_id=%s ms=%d", turn_id, _elapsed_ms(start, self._clock()))
        remaining = 0
        if last is not None:
            elapsed = _elapsed_ms(last.at, self._clock())
            remaining = max(last.lead_ms + last.audio_ms - elapsed, 0)
        await self._visuals.push(self._state("listening", lead_ms=remaining))
        waiting = self._waiting()
        self._set_window(waiting)
        if self._phase == "opening" and self._reader is None:
            waiting = Waiting("background", False)
        if (
            last is not None
            and not self._closing
            and self._leads
            and waiting is not None
            and (self._phase in ("teaching", "probing", "opening", "story") or waiting.story)
            and (waiting.key in self._hinted or (self._lost and waiting.kind in LADDERED))
        ):
            end = last.at + (last.lead_ms + last.audio_ms) / 1000
            self._pump_timer = asyncio.create_task(self._quiet_pump(end), name="quiet-pump")
        elif last is not None and not pumped and not self._closing and waiting is not None:
            if waiting.key not in self._hinted and self._leads:
                self._pump_timer = asyncio.create_task(
                    self._silence_pump(waiting), name="silence-pump"
                )
        elif (
            not self._closing
            and self._leads
            and self._phase != "opening"
            and self._wait_voiced() is not None
        ):
            self._pump_timer = asyncio.create_task(self._long_wait(), name="long-wait")

    def _waiting(self) -> Waiting | None:
        if self._open is not None and (self._phase == "story" or self._open[0].spare):
            put = self._open[0]
            return Waiting(_story_key(put), False, self._story_question(put), story=True)
        if self._wait_open is not None:
            # a wait's question is the voice's own, so its hint reads it from what was put
            return Waiting(_story_key(self._wait_open[0]), False, story=True, wait=True)
        if self._phase == "probing" and self._pending is not None:
            ask = self._pending.ask
            question = self._probe.question(ask)
            if ask.kind == "pick":
                question = _best(question, self._core.idea(ask.idea).pick)
            return Waiting(f"{ask.idea}:{ask.kind}", ask.kind == "why", question, idea=ask.idea)
        if self._aside is not None:
            aside, state = self._aside
            if state.resolved:
                return None
            long = state.kind in OPEN_KINDS
            key = f"{aside.idea}:{aside.kind}"
            return Waiting(key, long, state.question, state.ladder, aside.idea, state.kind)
        predicting = self._phase == "predicting"
        if not predicting and self._leads and self._phase != "teaching":
            return None
        key = (self._start, 1) if predicting else self._lesson.asking()
        if key not in self._lesson.asked or self._asks[key].resolved:
            return None
        state = self._asks[key]
        worked = not predicting and self._lesson.mode == "worked"
        long = state.kind in OPEN_KINDS or (state.kind == "predict" and not worked)
        return Waiting(
            f"{key[0]}:{key[1]}", long, state.question, state.ladder, state.ideas[0], state.kind
        )

    def _set_window(self, waiting: Waiting | None) -> None:
        ms = LONG_WINDOW_MS if waiting is not None and waiting.long else SILENCE_WINDOW_MS
        if ms == self._window:
            return
        self._window = ms
        self._source.set_end_window(ms)
        logger.info("turn.window ms=%d", ms)

    async def _silence_pump(self, waiting: Waiting) -> None:
        await self._pump_pace(self._played_end - self._clock())
        # before the core lands a silence gets a hold line at the hold's gap, never a hint
        if self._core is None:
            await self._pump_pace(self._played_end + HOLD_GAP_S - self._clock())
            self._pump_timer = None
            if not (self._turns or self._hearing or self._closing):
                self._dispatch(PUMP_TEXT)
            return
        # its own id, so a hint dropped for the learner's turn never logs under that turn
        call_id = f"hint-{self._dispatched + 1}"
        held: asyncio.Queue[Item | None] = asyncio.Queue(SPOKEN_DEPTH)
        released: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        # the call starts at the question's end and is held, since its first word comes too late
        hint = asyncio.create_task(self._hint(call_id, waiting, held, released), name=call_id)
        try:
            await self._pump_pace(self._played_end + HINT_AFTER_S - self._clock())
        except BaseException:
            self._discard(hint)
            raise
        self._pump_timer = None
        if self._turns or self._hearing or self._closing:
            self._discard(hint)
            return
        self._hinted.add(waiting.key)
        if waiting.ladder is not None:
            waiting.ladder.hint_given()
        self._held_hint = (waiting.key, held, hint, released)
        self._drains[f"turn-{self._dispatched + 1}"] = hint
        self._dispatch(PUMP_TEXT)

    async def _quiet_pump(self, end: float) -> None:
        await self._pump_pace(end + HINT_AFTER_S - self._clock())
        self._pump_timer = None
        if self._turns or self._hearing or self._closing:
            return
        if self._phase == "teaching" and not self._splitting():
            return
        # a spare or wait question's second silence closes it, and scene one is not kept waiting
        spare = self._phase == "story" and self._open is not None and self._open[0].spare
        if (spare or self._wait_asked()) and self._ready_one():
            self._close_wait()
            self._go()
            return
        self._dispatch(PUMP_TEXT)

    async def _hint(
        self,
        call_id: str,
        waiting: Waiting,
        queue: asyncio.Queue[Item | None],
        released: asyncio.Future[str],
    ) -> str:
        question = waiting.question
        kind: AskKind = "background_again" if question is None else "hint"
        if waiting.story:
            kind = "wait_again" if waiting.wait else "story_again"
        clues = [] if waiting.idea is None else self._clues.setdefault(waiting.idea, [])
        put = tuple(self._put_on.get(waiting.key, ()))
        done = self._done_for(question)
        try:
            history = self._transcript.history(before=call_id)
            text = ask_text(
                self._cfg.subject,
                self._example,
                kind,
                question,
                history,
                None if waiting.ladder is None else waiting.ladder.rung,
                told=self._told,
                clues=tuple(clues),
                puts=_questions(put),
                done=done,
            )
            prompt = TurnPrompt(system=ASK_PROMPT, user_text=text)
            said, cuts = await self._voice(
                call_id, prompt, queue, asked=() if waiting.story else put, done=done
            )
            # a hint that asks nothing is closed by a question alone, never a second hint
            said = await self._end_on_question(
                call_id,
                queue,
                said,
                "hint",
                waiting.key,
                question,
                "wait_again" if waiting.wait else "again" if waiting.story else "hint_again",
                asked=False,
                put=() if waiting.story else put,
                cuts=cuts,
            )
            turn_id = await released
            await self._recard(turn_id, queue, said)
            clues.append(said)
            self._put_on.setdefault(waiting.key, []).append(said)
            logger.info("question.asked turn_id=%s kind=hint key=%s", turn_id, waiting.key)
            # a story question has no planned answer for a hint to drift from
            if question is not None and not waiting.story:
                self._judge(turn_id, "hint", waiting.key, question, said)
        except BaseException:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(None)
            raise
        finally:
            self._named.pop(call_id, None)
        await queue.put(None)
        return said

    def _discard(self, task: asyncio.Task[Any]) -> None:
        if task.cancel() or task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error(
                "turn.reasoning_failed task=%s error=%s", task.get_name(), type(error).__name__
            )

    def _wait_gap(self) -> float:
        if self._core is None:
            return HOLD_GAP_S
        # with an idea still to come, the wait stays with the learner rather than falling quiet
        return WAIT_TEACH_S if self._coming() else LONG_WAIT_S

    async def _long_wait(self) -> None:
        since = max(self._clock(), self._played_end or 0.0)
        await self._pump_pace(since + self._wait_gap() - self._clock())
        self._pump_timer = None
        if self._turns or self._hearing or self._closing or self._wait_voiced() is None:
            return
        self._dispatch(GO_ON_TEXT)

    def _stop_pump(self) -> None:
        if self._pump_timer is not None:
            self._pump_timer.cancel()
            self._pump_timer = None

    async def _await_drain(self, turn_id: str) -> None:
        drain = self._drains.get(turn_id)
        if drain is None:
            return
        if not drain.done():
            await asyncio.gather(drain, return_exceptions=True)
        del self._drains[turn_id]
        error = drain.exception()
        if error is not None:
            logger.error("turn.reasoning_failed turn_id=%s error=%s", turn_id, type(error).__name__)

    async def _stop_turn(self, turn_id: str) -> None:
        self._staging.pop(turn_id, None)
        self._due.pop(turn_id, None)
        self._played.pop(turn_id, None)
        self._started.pop(turn_id, None)
        self._owed.pop(turn_id, None)
        self._barriers.pop(turn_id, None)
        self._results.pop(turn_id, None)
        self._named.pop(turn_id, None)
        await self._stop(self._pumps, turn_id)
        await self._stop(self._stagers, turn_id)
        await self._stop(self._drains, turn_id)
        await self._stop(self._hushes, turn_id)

    async def _stop(self, tasks: dict[str, asyncio.Task[Any]], turn_id: str) -> None:
        task = tasks.pop(turn_id, None)
        if task is None or task.done():
            return
        if not task.cancelling():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def _utterance(
        self, turn_id: str, feed: asyncio.Queue[Item | None] | Fill
    ) -> AsyncIterator[Chunk]:
        if isinstance(feed, asyncio.Queue):
            queue = feed
        else:
            queue = asyncio.Queue(SPOKEN_DEPTH)
            self._drains[turn_id] = asyncio.create_task(feed(queue), name=f"{turn_id}-drain")
        spoken: asyncio.Queue[Clause | None] = asyncio.Queue(SPOKEN_DEPTH)
        demand = asyncio.Event()
        self._staging[turn_id] = (spoken, demand)
        self._due[turn_id] = {}
        self._started[turn_id] = []
        self._pumps[turn_id] = asyncio.create_task(
            self._pump(turn_id, queue, spoken, demand), name=f"{turn_id}-pump"
        )
        first = True
        passed: Silence | None = None
        while True:
            demand.set()
            clause = await spoken.get()
            if clause is None:
                return
            if not clause.text:
                passed = clause.silence or passed
                await self._trailing(turn_id, clause.markers, clause.silence)
                continue
            # a line queued behind the hush plays as it falls, so the page never thinks over it
            if passed is not None and passed is self._hush:
                self._hush = None
            passed = None
            if first:
                first = False
                logger.info("speak.first_clause turn_id=%s", turn_id)
            self._chunk_id += 1
            chunk = Chunk(self._chunk_id, clause.text)
            if clause.markers:
                self._due[turn_id][chunk.id] = clause.markers
            self._transcript.tutor(turn_id, clause.text)
            yield chunk

    def _tell(self, turn_id: str, sentence: str) -> list[str]:
        said = told_terms(sentence, self._terms)
        new = [term for term in said if term not in self._told.details]
        retold = [term for term in said if term in self._told.details]
        if retold:
            logger.info("example.retold turn_id=%s n=%d", turn_id, len(retold))
        if not new:
            return []
        self._told.sentences.append(sentence)
        for term in new:
            self._told.details.append(term)
            logger.info("example.told turn_id=%s n=%d", turn_id, len(self._told.details))
        return new

    def _early(self, sentence: str) -> int:
        core = self._core
        if core is None or self._lesson.position().scene:
            return 0
        if self._taught is None:
            return len(told_terms(sentence, list(core.terms)))
        taught = core.opening.teaching.term
        others = [term for term in core.terms if term != taught]
        # once named, the taught term is the story's to say, and so is a term said only inside it
        words = sentence.split()
        size = len(taught.split())
        outside: list[str] = []
        at = 0
        while at < len(words):
            spans = (
                n
                for n in range(1, size + 1)
                if told_terms(" ".join(words[at : at + n]), [taught])
                and not told_terms(" ".join(words[at + 1 : at + n]), [taught])
            )
            span = next(spans, 0)
            if not span:
                outside.append(words[at])
            at += span or 1
        return len(told_terms(" ".join(outside), others))

    def _listed(self, turn_id: str, sentence: str, told: list[str]) -> list[str]:
        core = self._core
        if core is None:
            return []
        new: list[str] = []
        named = told_terms(sentence, [core.protagonist])
        lines = [core.lines[core.details.index(term)] for term in told if term in core.details]
        for fact in [*named, *lines]:
            if fact in self._facts:
                continue
            self._facts[fact] = self._admits(turn_id, fact, "fact")
            if not self._facts[fact]:
                logger.info("fact.refused turn_id=%s", turn_id)
            new.append(fact)
        return new

    def _fact_list(self, lead_ms: int) -> ExampleFacts:
        facts = [fact for fact, admitted in self._facts.items() if admitted]
        # a map may hold as many details as the wire holds facts, and the protagonist is one more
        return ExampleFacts(facts=facts[:FACTS_MAX], lead_ms=lead_ms)

    def _cuts(
        self,
        text: str,
        asked: Sequence[str] = (),
        done: Sequence[str] = (),
        ask_nothing: bool = False,
        untimed: bool = False,
        named: list[str] | None = None,
    ) -> list[tuple[str, Cut | None]]:
        heard = [line for line in self._transcript.learner_lines() if line not in LEADS]
        done = [closed(text) for text in done]
        found: list[tuple[str, Cut | None]] = []
        for sentence in sentences(text):
            kind = (
                "question"
                if ask_nothing and poses(sentence)
                else "timed"
                if untimed and times(sentence)
                else "filler"
                if fillers(sentence)
                else "blank"
                if blanks(sentence)
                else "grouped"
                if grouped(sentence, self._told.protagonist)
                else "say_back"
                if any(says_back(sentence, line) for line in heard[-RECENT:])
                else "put_again"
                if puts_again(sentence, asked) or puts_again(sentence, done)
                else None
            )
            if kind is not None:
                found.append((sentence, (kind, ())))
                continue
            unheard: list[str] = []
            if named is not None:
                details = told_terms(sentence, self._terms)
                if poses(sentence):
                    told = [*self._told.details, *named]
                    unheard = [term for term in details if term not in told]
                if not unheard:
                    # a sentence that stays tells its details to the ones after it
                    named += details
            found.append((sentence, ("untold", tuple(unheard)) if unheard else None))
        return found

    def _uncut(
        self,
        turn_id: str,
        text: str,
        asked: Sequence[str] = (),
        done: Sequence[str] = (),
        ask_nothing: bool = False,
        untimed: bool = False,
    ) -> tuple[str, list[Cut]]:
        kept: list[str] = []
        cut: list[Cut] = []
        # what the turn has queued is heard before any question that follows it
        named = self._named.setdefault(turn_id, [])
        for sentence, found in self._cuts(text, asked, done, ask_nothing, untimed, named):
            if found is None:
                kept.append(sentence)
            else:
                cut.append(found)
                self._log_cut(turn_id, found, sentence)
        return "".join(kept), cut

    def _log_cut(self, turn_id: str, cut: Cut, text: str) -> None:
        kind, terms = cut
        named = f"{kind} terms={'|'.join(terms)}" if terms else kind
        # a term is a detail from the map, so it is always logged; the cut sentence's text is
        # logged only beside saved captions
        if self._captions is None:
            logger.info("said.cut turn_id=%s kind=%s", turn_id, named)
        else:
            logger.info("said.cut turn_id=%s kind=%s text=%r", turn_id, named, text)

    async def _put_scripted(
        self, turn_id: str, line: str, queue: asyncio.Queue[Item | None], spaced: bool
    ) -> tuple[str, list[Cut]]:
        kept: list[str] = []
        dropped: list[Cut] = []
        for sentence, found in self._cuts(line):
            if found is not None:
                self._log_cut(turn_id, found, sentence)
                dropped.append(found)
                continue
            await queue.put(" " + sentence if spaced and not kept else sentence)
            kept.append(sentence)
            self._named.setdefault(turn_id, []).extend(told_terms(sentence, self._terms))
        return "".join(kept), dropped

    async def _put_uncut(
        self,
        turn_id: str,
        text: str,
        tags: TagSplitter,
        queue: asyncio.Queue[Item | None],
        end: bool,
    ) -> tuple[str, list[Cut]]:
        kept, cut = self._uncut(turn_id, text)
        await _put_all(queue, [*tags.feed(kept), *(tags.finish() if end else [])])
        return kept, cut

    def _ground(self, turn_id: str, result: SearchResult) -> None:
        staging = self._staging.get(turn_id)
        if staging is None or turn_id in self._stagers:
            return
        spoken, demand = staging
        lead_in = lead_in_sentence([result])
        sentences = [lead_in, *(s for s in lead_in_stages(result) if s != lead_in)]
        self._stagers[turn_id] = asyncio.create_task(
            self._stage(turn_id, sentences, spoken, demand), name=f"{turn_id}-stager"
        )

    async def _stage(
        self,
        turn_id: str,
        sentences: list[str],
        spoken: asyncio.Queue[Clause | None],
        demand: asyncio.Event,
    ) -> None:
        # The lead-in answers the search as soon as the speaker asks; the per-match sentences
        # after it keep the gap, which runs from the speaker asking for more, not from the
        # previous put, so stage audio never piles up ahead of the model's first clause.
        staged = 0
        for n, sentence in enumerate(sentences):
            await demand.wait()
            if n:
                await self._pace(self._cfg.stage_gap_ms / 1000)
            if not self._admits(turn_id, sentence, "lead_in"):
                continue
            demand.clear()
            await spoken.put(Clause(sentence, []))
            staged += 1
            logger.info("turn.stage turn_id=%s n=%d", turn_id, staged)

    async def _pump(
        self,
        turn_id: str,
        queue: asyncio.Queue[Item | None],
        spoken: asyncio.Queue[Clause | None],
        demand: asyncio.Event,
    ) -> None:
        scrubber = Scrubber()
        items = clause_chunks(spoken_text(_queued(queue), scrubber))
        markers: list[Cue] = []
        withheld = False
        # A clause is pulled only once the speaker has asked for one, so a stalled speaker still
        # backs the model stream up at SPOKEN_DEPTH deltas rather than at the chunker's buffer.
        while True:
            await demand.wait()
            item = await anext(items, None)
            if item is None:
                break
            if isinstance(item, Flush):
                continue
            if isinstance(item, Silence):
                await spoken.put(Clause("", markers, item))
                markers = []
                continue
            if isinstance(item, RawTag):
                logger.info(
                    "tag.dropped turn_id=%s kind=%s reason=voice chars=%d",
                    turn_id,
                    tag_name(item),
                    len(item.text),
                )
                continue
            if isinstance(item, Question) and withheld:
                logger.info(
                    "question.dropped turn_id=%s scene_id=%s n=%d reason=withheld",
                    turn_id,
                    item.scene_id,
                    item.n,
                )
                continue
            if not isinstance(item, str):
                markers.append(item)
                continue
            item = possessive(item, self._told.protagonist)
            withheld = not self._admits(turn_id, item, "model")
            if withheld:
                continue
            await self._stop(self._stagers, turn_id)
            demand.clear()
            await spoken.put(Clause(item, markers))
            markers = []
        await self._stop(self._stagers, turn_id)
        if markers:
            await spoken.put(Clause("", markers))
        await spoken.put(None)
        if scrubber.dropped:
            counts = " ".join(f"{key}={count}" for key, count in sorted(scrubber.dropped.items()))
            logger.info("turn.markup_dropped turn_id=%s %s", turn_id, counts)

    def _admits(self, turn_id: str, text: str, source: str) -> bool:
        verdict = self._registry.verify_chunk(turn_id, text, source=source)
        ungrounded = verdict.ungrounded
        if self._cfg.root is None:
            ungrounded = [position for position in ungrounded if position.path]
        if not ungrounded:
            return True
        logger.warning(
            "turn.chunk_withheld turn_id=%s source=%s ungrounded=%d",
            turn_id,
            source,
            len(ungrounded),
        )
        return False

    async def _drain(
        self,
        turn_id: str,
        prompt: TurnPrompt,
        queue: asyncio.Queue[Item | None],
        tools: Sequence[dict[str, object]],
    ) -> None:
        try:
            calls: list[TurnChunk] = []
            empties = 0
            current = prompt
            while True:
                tags = TagSplitter()
                content, heard, over, said, cut = "", 0, False, "", []
                stream = self._reasoning.start_turn(
                    current, tools=list(tools) or None, max_tokens=self._cfg.tool_round_max_tokens
                )
                chunks = aiter(stream)
                try:
                    async for chunk in chunks:
                        if chunk.kind == "tool_call":
                            calls.append(chunk)
                        if chunk.kind != "spoken":
                            continue
                        content += chunk.text
                        if over:
                            continue
                        limit, over = _question_cut(content)
                        if not over:
                            limit = _whole(content, heard)
                        fresh, heard = content[heard:limit], limit
                        kept, cuts = await self._put_uncut(turn_id, fresh, tags, queue, over)
                        said, cut = said + kept, cut + cuts
                        if over and not tools:
                            break
                    if over and not tools:
                        await self._cut(turn_id, stream, chunks, len(content) - heard)
                    elif over:
                        # read to the end for its tool calls, none of its later text queued
                        logger.info("reply.cut turn_id=%s chars=%d", turn_id, len(content) - heard)
                    else:
                        kept, cuts = await self._put_uncut(
                            turn_id, content[heard:], tags, queue, True
                        )
                        said, cut = said + kept, cut + cuts
                except BaseException:
                    await chunks.aclose()
                    raise
                if said.strip() or calls:
                    break
                if cut:
                    current = _recut(prompt, cut)
                else:
                    empties += 1
                    self._empty(turn_id, empties)
            answerable = [call for call in calls if call.tool_call_id and call.tool_name]
            if len(answerable) != len(calls):
                logger.warning("turn.tool_call_incomplete turn_id=%s", turn_id)
            if answerable and first_question_end(content) is not None:
                for call in answerable:
                    await self._answer(turn_id, call, staged=False)
            elif answerable:
                await queue.put("\n")
                await self._follow_up(turn_id, current, answerable, queue)
        except BaseException:
            # Nothing consumes the queue once the turn unwinds, so the sentinel takes a slot
            # instead of waiting for one.
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(None)
            raise
        await queue.put(None)

    async def _follow_up(
        self,
        turn_id: str,
        prompt: TurnPrompt,
        calls: list[TurnChunk],
        queue: asyncio.Queue[Item | None],
    ) -> None:
        exchange = [_assistant_calls(calls)]
        for call in calls:
            answer = await self._answer(turn_id, call)
            exchange.append(Message(role="tool", content=answer, tool_call_id=call.tool_call_id))
        follow_up = prompt.model_copy(update={"tool_exchange": exchange})
        current = follow_up
        empties = 0
        while True:
            tags = TagSplitter()
            content, heard, over, said, cut = "", 0, False, "", []
            # The follow-up carries no tools, so the model cannot open a round this loop will
            # not serve.
            stream = self._reasoning.start_turn(current)
            chunks = aiter(stream)
            try:
                async for chunk in chunks:
                    if chunk.kind != "spoken":
                        continue
                    content += chunk.text
                    limit, over = _question_cut(content)
                    if not over:
                        limit = _whole(content, heard)
                    fresh, heard = content[heard:limit], limit
                    kept, cuts = await self._put_uncut(turn_id, fresh, tags, queue, over)
                    said, cut = said + kept, cut + cuts
                    if over:
                        break
                if over:
                    await self._cut(turn_id, stream, chunks, len(content) - heard)
                else:
                    kept, cuts = await self._put_uncut(turn_id, content[heard:], tags, queue, True)
                    said, cut = said + kept, cut + cuts
            except BaseException:
                await chunks.aclose()
                raise
            if said.strip():
                return
            if cut:
                current = _recut(follow_up, cut)
            else:
                empties += 1
                self._empty(turn_id, empties)

    def _empty(self, turn_id: str, n: int) -> None:
        logger.info("reply.retried turn_id=%s n=%d why=empty", turn_id, n)

    async def _split(self, turn_id: str, user_text: str, queue: asyncio.Queue[Item | None]) -> None:
        try:
            at, asking, aside = self._lesson.position(), self._lesson.asking(), self._aside
            pending = None if asking is None else asking[1]
            resolved = None
            if asking is not None and self._asks[asking].resolved:
                resolved, asking = asking, None
            ended = aside is not None and aside[1].resolved
            label, said, mode = "open", "", self._lesson.mode or "open"
            waited = self._wait_asked()
            self._close_wait()
            if waited and user_text not in LEADS:
                # a wait question's answer is replied to as before scene one, and the lesson goes on
                _, said = await self._lead_reply(turn_id, user_text, queue)
                label = "go_on"
            elif user_text not in LEADS:
                overruled, self._overruled = self._overruled, None
                held = None
                if ended:
                    held = aside[1]
                elif aside is None and resolved is not None:
                    held = self._asks[resolved]
                solid = held is not None and overruled is held
                live = (None, None) if ended else (asking, aside)
                label, said = await self._live(
                    turn_id, user_text, at, *live, mode, queue, solid=solid
                )
            elif user_text == PUMP_TEXT and not waited:
                live = (None, None) if ended else (asking, aside)
                label, said = await self._quiet(turn_id, at, *live, mode, queue)
            if label == "disputes":
                self._dispute(user_text, self._in_play())
            chosen: Move
            if label == "open" or (at.scene == 0 and asking is None and resolved is None):
                chosen = "open"
            elif aside is not None:
                if self._decided < self._ended:
                    self._retrieval.asked(aside[0], self._clock())
                    self._decided = self._ended
                if aside[0].kind == "return":
                    self._returned.setdefault(aside[0].idea, aside[1])
                if ended:
                    chosen = "go_on" if label in (*ANSWER_LABELS, "go_on") else "hold"
                    self._aside = None
                    if aside[0].kind == "return":
                        self._retest(aside[0].idea, aside[1])
                elif aside[1].resolved:
                    # a score landed while this reply streamed; the next turn says it was enough
                    chosen = "hold"
                else:
                    key = f"{aside[0].idea}:{aside[0].kind}"
                    turn = self._take(turn_id, key, aside[1], label, user_text)
                    said = await self._rung_asked(turn_id, queue, key, aside[1], turn, said)
                    self._blank(aside[1], turn, said)
                    chosen = "go_on" if turn.outcome == "resolve" else "hold"
                    if turn.outcome == "resolve":
                        self._aside = None
                        if aside[0].kind == "return":
                            self._retest(aside[0].idea, aside[1])
                    elif turn.outcome == "reask":
                        question = aside[1].question
                        said = await self._end_on_question(
                            turn_id, queue, said, aside[0].kind, key, question
                        )
                        await self._recard(turn_id, queue, said)
                    elif turn.outcome == "say_back":
                        aside[1].said_back = True
                        question = aside[1].question
                        said = await self._end_on_question(
                            turn_id, queue, said, "say_back", key, question, "say_back"
                        )
                        await self._recard(turn_id, queue, said)
                    elif label in PUT_AGAIN_LABELS:
                        await self._recard(turn_id, queue, said)
            elif asking is not None and self._asks[asking].resolved:
                # a score landed while this reply streamed; the next turn says it was enough
                chosen = "hold"
            elif resolved is not None:
                chosen = "answered" if label in (*ANSWER_LABELS, "go_on") else "hold"
            elif asking is None:
                chosen = "go_on" if label in (*ANSWER_LABELS, "go_on") else "hold"
            else:
                kind = self._asks[asking].kind
                key = f"{asking[0]}:{asking[1]}"
                turn = self._take(turn_id, key, self._asks[asking], label, user_text)
                said = await self._rung_asked(turn_id, queue, key, self._asks[asking], turn, said)
                self._blank(self._asks[asking], turn, said)
                if kind == "predict" and turn.outcome != "hold":
                    self._lesson.predicted.add(asking[0])
                if turn.outcome == "resolve":
                    self._resolved(self._asks[asking])
                    chosen = "answered"
                elif turn.outcome == "reask":
                    chosen = "go_on"
                else:
                    chosen = "hold"
                    if turn.outcome == "say_back":
                        self._asks[asking].said_back = True
                        question = self._asks[asking].question
                        said = await self._end_on_question(
                            turn_id,
                            queue,
                            said,
                            "say_back",
                            f"{asking[0]}:{asking[1]}",
                            question,
                            "say_back",
                        )
                        await self._recard(turn_id, queue, said)
                    elif turn.outcome == "ask_sure":
                        said = await self._end_on_question(
                            turn_id, queue, said, "sure", f"{asking[0]}:{asking[1]}", SURE_QUESTION
                        )
                        await self._recard(turn_id, queue, said)
                    elif label in PUT_AGAIN_LABELS:
                        await self._recard(turn_id, queue, said)
            if resolved is not None and chosen != "open":
                inside = at.scene >= 1 and self._lesson.current().id == resolved[0]
                pending = pending if inside else None
            move = chosen
            queued = 0
            redirected = False
            while True:
                plan = self._lesson.plan
                more = self._lesson.next_idea() is not None
                scripts = self._lesson.scripts
                # scene one built ahead of its script is taught from its steps until the script lands
                loose = self._loose_one()
                if loose is not None:
                    scripts = {**scripts, loose.id: _from_steps(loose)}
                pieces, ended = direct(plan, scripts, move, at, pending, more)
                stopped: int | None = None
                # a batch is one scene's, and only a scene's opening piece carries a scene cue
                opens = next(
                    (p.cue.n for p in pieces if p.cue is not None and p.cue.kind == "scene"),
                    at.scene,
                )
                voiced = opens >= 1 and plan.scenes[opens - 1].id in self._voiced_ups
                if opens != 1:
                    loose = None
                taught = False
                dropped: Question | None = None
                for piece in pieces[queued:]:
                    if piece.cue is not None:
                        if piece.cue.kind == "scene":
                            scene_id = plan.scenes[piece.cue.n - 1].id
                            # a cue for an unbuilt scene, catch-up or not, clears the page's canvas
                            held = await self._hold(turn_id, scene_id, piece.cue.n, queue)
                            if held or await self._left_behind(turn_id, piece.cue.n):
                                stopped = piece.cue.n
                                break
                        await queue.put(piece.cue)
                    line = piece.text
                    script = None if loose is None else self._lesson.scripts.get(loose.id)
                    if script is not None:
                        place = _step_of(piece)
                        line = next(c.text for c in script if (c.step, c.question) == place)
                    if piece.question is not None and self._done_ask(piece.question, line):
                        dropped = piece.question
                        logger.info(
                            "question.dropped turn_id=%s key=%s:%d why=done",
                            turn_id,
                            dropped.scene_id,
                            dropped.n,
                        )
                        break
                    if loose is not None and script is None:
                        line = await self._teach_ahead(turn_id, loose, piece, queue)
                    elif not voiced or piece.question is not None:
                        put = piece.question
                        line, cut = await self._put_scripted(turn_id, line, queue, bool(said))
                        # a dropped question is put live, so the step still asks exactly one
                        if put is not None and cut and not asks(line):
                            scene = self._scene(put.scene_id)
                            line = await self._ask_step(
                                turn_id, scene, put.n, line, queue, cuts=cut
                            )
                    elif not taught:
                        taught = True
                        first = 1 if piece.cue.kind == "scene" else piece.cue.n
                        steps = [step.teach for step in plan.scenes[opens - 1].steps[first - 1 :]]
                        text = catch_up_text(
                            self._cfg.subject,
                            self._core.example,
                            steps,
                            told=self._told,
                            answers=self._answers(),
                        )
                        prompt = TurnPrompt(system=CATCH_UP_PROMPT, user_text=text)
                        await self._voice(turn_id, prompt, queue, ask_nothing=True)
                    self._wait_said = None
                    # the lesson speaking again ends a hold, and a wait question left open with it
                    self._close_wait()
                    said = True
                    if piece.question is not None:
                        asked = piece.question
                        step = self._step((asked.scene_id, asked.n))
                        label = YOUR_PREDICTION if step.kind == "predict" else QUESTION
                        self._spoken_card(turn_id, label, False, _last_sentence(line))
                        await queue.put(piece.question)
                        self._put_on.setdefault(f"{asked.scene_id}:{asked.n}", []).append(line)
                        self._judged.pop(f"{asked.scene_id}:{asked.n}", None)
                        logger.info(
                            "question.asked turn_id=%s kind=%s key=%s:%d",
                            turn_id,
                            step.kind,
                            asked.scene_id,
                            asked.n,
                        )
                queued = len(pieces)
                if dropped is not None:
                    # a step whose question is done with goes on as if it were answered
                    ids = [scene.id for scene in plan.scenes]
                    n = ids.index(dropped.scene_id) + 1
                    at = Cursor(scene=n, step=dropped.n - 1)
                    if dropped.n == 1:
                        # a scene's opening question is answered from the end of the scene before
                        steps = len(plan.scenes[n - 2].steps) if n > 1 else 0
                        at = Cursor(scene=n - 1, step=steps)
                    move, pending, queued = "answered", dropped.n, 0
                    continue
                # a catch-up asks nothing, so opening it reaches its end
                opened = isinstance(ended, End) and move == "open"
                caught = opened and not self._routed(plan.scenes[ended.n - 1].id)
                if stopped is None and isinstance(ended, End) and (not opened or caught):
                    if await self._boundary(turn_id, ended.n, queue):
                        break
                    # a later scene's step-1 question is unspoken; scene one's is the commit ask
                    steps = len(plan.scenes[ended.n - 1].steps) if ended.n else 0
                    pending = None if ended.n else self._lesson.pending()
                    at, move, queued = Cursor(scene=ended.n, step=steps), "open", 0
                    continue
                if stopped is None and isinstance(ended, Missing) and ended.n > len(plan.scenes):
                    await queue.put(Flush())
                    later = await self._later_for(turn_id, ended.n, queue)
                    if later is not None and not await self._left_behind(turn_id, ended.n):
                        continue
                    stopped = ended.n
                elif stopped is None and isinstance(ended, Missing):
                    scene_id = plan.scenes[ended.n - 1].id
                    await queue.put(Flush())
                    logger.info("script.waiting turn_id=%s scene_id=%s", turn_id, scene_id)
                    script = await self._script_for(turn_id, ended.n, queue)
                    if script is not None and not await self._left_behind(turn_id, ended.n):
                        continue
                    stopped = ended.n
                if stopped is None or redirected or not self._behind(stopped):
                    break
                # A sync the page still owes would move the position this re-direct starts from.
                await self._settled.wait()
                redirected = True
                at, pending, queued = self._lesson.position(), self._lesson.pending(), 0
                move = chosen
                self._barriers[turn_id] = self._barrier
                logger.info(
                    "speech.redirected turn_id=%s scene=%d step=%d", turn_id, at.scene, at.step
                )
        except BaseException:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(None)
            raise
        await queue.put(None)

    async def _quiet(
        self,
        turn_id: str,
        at: Cursor,
        asking: tuple[str, int] | None,
        aside: tuple[Aside, AskState] | None,
        mode: Mode,
        queue: asyncio.Queue[Item | None],
    ) -> tuple[str, str]:
        if aside is not None:
            key = f"{aside[0].idea}:{aside[0].kind}"
        elif asking is not None:
            key = f"{asking[0]}:{asking[1]}"
        else:
            return "go_on", ""
        scripts = self._lesson.scripts
        if aside is None and any(d.idea + CATCH_UP_SUFFIX in scripts for d in self._catch_ups_due):
            logger.info("turn.pump key=%s kind=catch_up", key)
            self._asks[asking].resolved = True
            self._close_card()
            await self._insert_due(queue)
            return "open", ""
        logger.info("turn.pump key=%s kind=not_yet", key)
        _, said = await self._live(
            turn_id, QUIET_TEXT, at, asking, aside, mode, queue, solid=False, quiet=True
        )
        return "not_yet", said

    async def _boundary(self, turn_id: str, n: int, queue: asyncio.Queue[Item | None]) -> bool:
        if not self._leads or n == 0:
            return False
        # the asides and catch-ups chosen here read the map's rest, which can land after scene one
        if self._view is None:
            await self._rest_hold(turn_id, queue)
        now = self._clock()
        scene_id = self._lesson.plan.scenes[n - 1].id
        route = [scene.id for scene in self._lesson.route_scenes()]
        caught = None if scene_id in route else scene_id.removesuffix(CATCH_UP_SUFFIX)
        if caught is None and route.index(scene_id) >= self._ended:
            self._ended += 1
            self._record.taught(scene_id, now, self._ended)
            logger.info("scene.ended n=%d idea=%s", n, scene_id)
        if caught is not None and caught not in self._caught:
            self._caught.add(caught)
            self._record.taught(caught, now, self._ended)
        back = None
        if caught is not None and caught not in self._returned:
            put = self._put_on.get(f"{caught}:pick", ())
            back = self._retrieval.back(caught, self._done(), put)
        if back is not None:
            await self._put_aside(turn_id, back, queue)
            return True
        if self._decided < self._ended:
            aside = self._retrieval.pick(self._record, self._ended, now, self._done())
            logger.info(
                "retrieval.picked ended=%d idea=%s kind=%s",
                self._ended,
                "none" if aside is None else aside.idea,
                "none" if aside is None else aside.kind,
            )
            if aside is not None:
                await self._put_aside(turn_id, aside, queue)
                return True
            self._decided = self._ended
        if self._stepped < self._ended:
            self._stepped = self._ended
            following = route[self._ended] if len(route) > self._ended else self._lesson.next_idea()
            self._opened[self._ended] = following
            for due in hold_back(self._view, self._record, following, self._lesson.used):
                self._fire(due)
            if not self._catch_ups_due:
                self._fire(self._built_due(route[: self._ended]))
        if self._drop_back is not None and await self._place(turn_id, queue, self._drop_back):
            return False
        await self._insert_due(queue)
        return False

    async def _rest_hold(self, turn_id: str, queue: asyncio.Queue[Item | None]) -> None:
        silence = Silence(asyncio.Event())
        await queue.put(silence)
        shown = False
        try:
            while self._view is None:
                if silence.fell.is_set() and not shown:
                    shown = True
                    self._holds += 1
                    self._publish()
                await self._held_wait(turn_id, queue, "picture", self._script_waits, shown)
        finally:
            if shown:
                self._holds -= 1
                self._publish()

    def _built_due(self, ended: list[str]) -> Due | None:
        taught = {e.idea for e in self._lesson.route if e.depth != "skip"}
        for scene in list(self._lesson.queued):
            idea = scene.id.removesuffix(CATCH_UP_SUFFIX)
            if (
                scene.id not in self._lesson.built
                or scene.id not in self._lesson.scripts
                or idea in self._lesson.used
                or (idea in taught and idea not in ended)
            ):
                continue
            if self._record.ideas[idea].status in ("solid", "secure"):
                self._lesson.queued.remove(scene)
                logger.info("catch_up.dropped idea=%s why=solid", idea)
                continue
            return Due(idea, False, "built")
        return None

    async def _place(
        self, turn_id: str, queue: asyncio.Queue[Item | None], drop: tuple[str, Scene | None]
    ) -> bool:
        silence: Silence | None = None
        shown = False
        try:
            while drop[1] is None:
                if self._later is None or self._later.done():
                    self._drop_back = None
                    return False
                if silence is None:
                    silence = Silence(asyncio.Event())
                    await queue.put(silence)
                    continue
                if silence.fell.is_set() and not shown:
                    shown = True
                    self._holds += 1
                    self._publish()
                await self._held_wait(turn_id, queue, "picture", self._script_waits, shown)
                drop = self._drop_back
        finally:
            if shown:
                self._holds -= 1
                self._publish()
        need, scene = drop
        self._drop_back = None
        self._lesson.insert(need, scene, used=False)
        self._publish()
        self._wake()
        if self._later.done() and not self._closing:
            self._start_later()
        return True

    async def _teach_ahead(
        self, turn_id: str, scene: Scene, piece: Piece, queue: asyncio.Queue[Item | None]
    ) -> str:
        n, question = _step_of(piece)
        step = scene.steps[n - 1]
        logger.info(
            "step.live turn_id=%s scene_id=%s n=%d question=%s",
            turn_id,
            scene.id,
            n,
            str(question).lower(),
        )
        if question:
            return await self._ask_step(turn_id, scene, n, "", queue)
        text = step_text(
            self._cfg.subject,
            self._example,
            step.teach,
            told=self._told,
            answers=self._answers(),
            earlier=[done.teach for done in scene.steps[: n - 1]],
            points=self._core.idea(scene.id).expectations,
        )
        prompt = TurnPrompt(system=STEP_PROMPT, user_text=text)
        said, _ = await self._voice(turn_id, prompt, queue, ask_nothing=True)
        return said

    async def _ask_step(
        self,
        turn_id: str,
        scene: Scene,
        n: int,
        said: str,
        queue: asyncio.Queue[Item | None],
        *,
        cuts: Sequence[Cut] = (),
    ) -> str:
        step = scene.steps[n - 1]
        ask = MapQuestion(text=step.ask, expects=step.expects)
        again: AskKind = "predict" if step.kind == "predict" else "again"
        key = f"{scene.id}:{n}"
        return await self._end_on_question(
            turn_id, queue, said, step.kind, key, ask, again, asked=False, cuts=cuts
        )

    async def _insert_due(self, queue: asyncio.Queue[Item | None]) -> None:
        for due in self._catch_ups_due:
            scene_id = due.idea + CATCH_UP_SUFFIX
            scripted = scene_id in self._lesson.scripts
            if scripted or due.hold:
                break
        else:
            return
        self._catch_ups_due.remove(due)
        scene = catch_up_scene(self._view, due.idea)
        if not scripted:
            # the steps hold the scene's place; the voice teaches them in one call at its cue
            self._lesson.scripts[scene_id] = [
                ScriptChunk(step=k, question=False, text=step.teach)
                for k, step in enumerate(scene.steps, start=1)
            ]
            self._voiced_ups.add(scene_id)
        self._lesson.insert(due.idea, scene)
        self._retests[due.idea] = due.hold
        self._wake()
        logger.info(
            "catch_up.played idea=%s built=%s scripted=%s why=%s",
            due.idea,
            scene_id in self._lesson.built,
            scripted,
            due.why,
        )
        self._publish()

    async def _put_aside(
        self, turn_id: str, aside: Aside, queue: asyncio.Queue[Item | None]
    ) -> None:
        history = self._transcript.history(before=turn_id)
        done = self._done_for(aside.question)
        text = ask_text(
            self._cfg.subject,
            self._core.example,
            "aside",
            aside.question,
            history,
            told=self._told,
            done=done,
        )
        prompt = TurnPrompt(system=ASK_PROMPT, user_text=text)
        said, cuts = await self._voice(turn_id, prompt, queue, done=done)
        key = f"{aside.idea}:{aside.kind}"
        told = await self._end_on_question(
            turn_id, queue, said, aside.kind, key, aside.question, cuts=cuts
        )
        self._spoken_card(turn_id, QUESTION, False, _last_sentence(told))
        await queue.put(aside)

    async def _left_behind(self, turn_id: str, n: int) -> bool:
        if self._barriers[turn_id] == self._barrier:
            return False
        await self._settled.wait()
        if self._behind(n):
            return True
        self._barriers[turn_id] = self._barrier
        return False

    async def _hold(
        self, turn_id: str, scene_id: str, n: int, queue: asyncio.Queue[Item | None]
    ) -> bool:
        if scene_id in self._lesson.built:
            return False
        silence = Silence(asyncio.Event())
        await queue.put(silence)
        start = self._clock()
        behind = False
        builder = self._builder
        if builder is not None and not builder.done():
            shown = False
            try:
                while scene_id not in self._lesson.built and not builder.done():
                    if silence.fell.is_set() and self._behind(n):
                        behind = True
                        break
                    if silence.fell.is_set() and not shown:
                        shown = True
                        self._holds += 1
                        self._publish()
                    await self._held_wait(turn_id, queue, "build", self._build_waits, shown)
            finally:
                if shown:
                    self._holds -= 1
                    self._publish()
        built = scene_id in self._lesson.built
        outcome = "behind" if behind else "built" if built else "closed"
        logger.info(
            "speech.held turn_id=%s scene_id=%s ms=%d outcome=%s",
            turn_id,
            scene_id,
            _elapsed_ms(start, self._clock()),
            outcome,
        )
        return outcome != "built"

    async def _held_wait(
        self,
        turn_id: str,
        queue: asyncio.Queue[Item | None],
        awaited: Literal["picture", "build", "map"],
        waits: asyncio.Event,
        shown: bool,
    ) -> None:
        if not shown or (self._core is None and awaited != "map"):
            if shown:
                await self._hush_page()
            await waits.wait()
            return
        # one hold handing straight to the next shares the last wait line, and the next is due a
        # gap after that line has played, since its call can outlast the gap
        said = self._wait_said
        if said is not None:
            if not said.fell.is_set():
                await waits.wait()
                return
            asked = self._wait_open
            # an open wait question takes a silence's path in place of the gap: one hint, then on
            gap = self._wait_gap() if asked is None else HINT_AFTER_S
            due = max(self._wait_ended, self._played_end or 0.0) + gap
            if self._clock() < due:
                await self._hush_page()
                # a pulse can fire before this wait starts, and the map's own event stays set
                await self._woken_or_due(self._mapped if awaited == "map" else waits, due)
                return
            if asked is not None and _story_key(asked[0]) not in self._hinted:
                await self._wait_hint(turn_id, queue)
                self._hush = self._wait_said = Silence(asyncio.Event())
                await queue.put(self._hush)
                return
            self._close_wait()
        # a map line is no wait line: the live check reads wait_line as covering a start wait
        if awaited == "map":
            logger.info("lead.hold_line turn_id=%s n=%d", turn_id, len(self._wait_lines) + 1)
        else:
            logger.info("lead.wait_line kind=%s", awaited)
        history = self._transcript.history(before=turn_id)
        try:
            await self._say_wait(turn_id, queue, history)
        except CALL_ERRORS as error:
            if awaited != "map":
                raise
            logger.warning("lead.hold_failed turn_id=%s error=%s", turn_id, type(error).__name__)
        # after a failed line too, or the next call would follow it with no gap
        self._hush = self._wait_said = Silence(asyncio.Event())
        await queue.put(self._hush)

    async def _wait_hint(self, turn_id: str, queue: asyncio.Queue[Item | None]) -> None:
        key = _story_key(self._wait_open[0])
        self._hinted.add(key)
        text = ask_text(
            self._cfg.subject,
            self._example,
            "wait_again",
            None,
            self._transcript.history(before=turn_id),
            told=self._told,
            puts=_questions(self._put_on[key]),
        )
        prompt = TurnPrompt(system=ASK_PROMPT, user_text=text)
        said, cuts = await self._voice(turn_id, prompt, queue)
        said = await self._end_on_question(
            turn_id, queue, said, "hint", key, None, "wait_again", asked=False, cuts=cuts
        )
        await self._recard(turn_id, queue, said)
        self._put_on[key].append(said)
        logger.info("question.asked turn_id=%s kind=hint key=%s", turn_id, key)

    async def _hush_after(self, turn_id: str, queue: asyncio.Queue[Item | None]) -> None:
        # a line written ahead, such as a held hint, plays in a turn not yet dispatched
        if turn_id != f"turn-{self._dispatched}":
            return
        hush = Silence(asyncio.Event())
        self._hush = hush
        await queue.put(hush)
        await self._stop(self._hushes, turn_id)
        self._hushes[turn_id] = asyncio.create_task(self._hush_on(hush), name=f"{turn_id}-hush")

    async def _hush_on(self, hush: Silence) -> None:
        await hush.fell.wait()
        if self._hush is hush:
            await self._hush_page()

    async def _hush_page(self) -> None:
        if self._hushed or (self._hush is not None and not self._hush.fell.is_set()):
            return
        self._hushed = True
        await self._visuals.push(self._state("thinking"))

    async def _woken_or_due(self, waits: asyncio.Event, due: float) -> None:
        pending = [
            asyncio.ensure_future(waits.wait()),
            asyncio.ensure_future(self._pump_pace(due - self._clock())),
        ]
        try:
            await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for wait in pending:
                wait.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def _live(
        self,
        turn_id: str,
        user_text: str,
        at: Cursor,
        asking: tuple[str, int] | None,
        aside: tuple[Aside, AskState] | None,
        mode: Mode,
        queue: asyncio.Queue[Item | None],
        *,
        solid: bool,
        quiet: bool = False,
    ) -> tuple[str, str]:
        title = "none"
        if at.scene >= 1:
            scene = self._lesson.current()
            if at.step == len(scene.steps) and asking is not None:
                scene = self._lesson.next_scene()
            title = scene.title
        pending, state, shows, key = None, None, None, None
        if aside is not None:
            state, key = aside[1], f"{aside[0].idea}:{aside[0].kind}"
        elif asking is not None:
            state, key = self._asks[asking], f"{asking[0]}:{asking[1]}"
            shows = self._scene(asking[0]).steps[asking[1] - 1].show
        put = () if key is None else tuple(self._put_on.get(key, ()))
        done = self._done_for(None if state is None else state.question)
        if state is not None:
            misconceptions = (
                [] if self._core is None else self._core.idea(state.ideas[0]).misconceptions
            )
            # a silence is taken as not yet, so its reaction follows that direction alone
            labels = ("not_yet",) if quiet else WEAK
            rungs = {label: state.ladder.next(label, lost=self._lost) for label in labels}
            # going on while lost gets the answer, where a calm learner gets the question again
            if (state.reasks >= REASKS or self._lost) and not quiet:
                rungs["go_on"] = "reveal"
            pending = VoicePending(
                state.kind,
                state.question.text,
                state.question.expects,
                misconceptions,
                shows,
                rungs if state.kind in LADDERED else {},
                state.kind == "after_reveal" and not state.said_back,
                state.blank,
                self._lost,
            )
        history = self._transcript.history(before=turn_id)
        example = None if self._core is None else self._core.example
        prompt = TurnPrompt(
            system=LIVE_PROMPT,
            user_text=live_text(
                self._cfg.subject,
                example,
                title,
                mode,
                pending,
                history,
                user_text,
                solid=solid,
                told=self._told,
                clues=() if state is None else tuple(self._clues.get(state.ideas[0], ())),
                puts=_questions(put),
            ),
        )
        directed = solid or (pending is not None and ("go_on" in pending.rungs or pending.say_back))
        bridged = () if directed or quiet else BRIDGED
        tags = TagSplitter()
        content, heard, dropped, again = "", 0, 0, False
        refused = unanswered = answered = False
        cut: list[Cut] = []
        so_far: list[Cut] = []
        said: list[str] = []
        held: list[Item] = []
        named = self._named.setdefault(turn_id, [])
        before = len(named)
        status, label, end = "wait", None, 0
        call = prompt
        start = self._clock()

        def rung_of(label: str | None) -> str | None:
            return None if pending is None or label is None else pending.rungs.get(label)

        def checked(label: str | None) -> Sequence[str]:
            # a re-ask after a side question, a dispute or going on puts the question again
            after = pending is not None and pending.kind == "after_reveal"
            return (
                put
                if rung_of(label) in CHECKED_RUNGS or (after and label not in PUT_AGAIN_LABELS)
                else ()
            )

        def decide(ended: bool) -> None:
            nonlocal status, label, end
            # a fresh call after a cut keeps the first call's label
            status, read, end = read_label(content, ended)
            if again:
                return
            label = read
            ms = _elapsed_ms(start, self._clock())
            if status == "label":
                logger.info("reply.label turn_id=%s label=%s ms=%d", turn_id, label, ms)
            elif status == "none":
                logger.info("reply.unlabelled turn_id=%s ms=%d", turn_id, ms)

        async def play(items: Sequence[Item]) -> None:
            for item in items:
                if isinstance(item, RawTag):
                    logger.info(
                        "tag.dropped turn_id=%s kind=%s reason=reaction chars=%d",
                        turn_id,
                        tag_name(item),
                        len(item.text),
                    )
                elif item:
                    await queue.put(item)
                    said.append(item)

        async def speak(ended: bool) -> bool:
            nonlocal heard, dropped, refused, unanswered, answered
            text = content
            if status == "label":
                # A colon after the label can arrive in a later delta than the label itself.
                found = RELAXED.match(content)
                text = content[end if found is None else found.end() :].lstrip()
            if quiet and label != "not_yet":
                refused, dropped = True, len(text)
                return True
            lost = pending is not None and label is not None and reveals_lost(pending, label)
            # a lost reveal, and a reaction that settles the question after its reveal, ask nothing
            ask_nothing = lost or (
                pending is not None and pending.kind == "after_reveal" and label in ANSWER_LABELS
            )
            limit, over = _question_cut(text)
            if ask_nothing:
                # a line that asks nothing has its questions cut, never its tail
                limit, over = len(text), False
            if not ended and not over:
                limit = _whole(text, heard)
            if status == "label":
                fresh, heard = text[heard:limit], limit
            else:
                fresh, heard = STRIP.sub("", content[heard:limit]), limit
            dropped = len(text) - limit if over else 0
            holding = pending is not None and rung_of(label) == "reveal" and not answered
            kept, cuts = self._uncut(turn_id, fresh, checked(label), done, ask_nothing)
            cut.extend(cuts)
            items = [*tags.feed(kept), *(tags.finish() if ended or over else [])]
            if holding:
                # a reveal is held until one of its sentences gives the answer, so a refused one
                # has spoken nothing
                held.extend(items)
                answered = any(states(part, pending.expects) for part in sentences(kept))
                if not answered:
                    unanswered = over or ended
                    if unanswered:
                        dropped = len(text)
                    return unanswered
                items = held.copy()
                held.clear()
            await play(items)
            return over

        while True:
            stream = self._reasoning.start_turn(call)
            chunks, empties, over = aiter(stream), 0, False
            try:
                while True:
                    async for chunk in chunks:
                        if chunk.kind != "spoken":
                            continue
                        content += chunk.text
                        if status == "wait":
                            decide(False)
                        if label in bridged:
                            break
                        if status != "wait" and (over := await speak(False)):
                            break
                    if content:
                        break
                    empties += 1
                    await chunks.aclose()
                    self._empty(turn_id, empties)
                    stream = self._reasoning.start_turn(call)
                    chunks = aiter(stream)
                if status == "wait":
                    decide(True)
                if label in bridged:
                    await chunks.aclose()
                    await stream.cancel()
                    logger.info("reply.discarded turn_id=%s chars=%d", turn_id, len(content) - end)
                elif over:
                    await self._cut(turn_id, stream, chunks, dropped)
                else:
                    await speak(True)
            except BaseException:
                await chunks.aclose()
                raise
            if refused:
                logger.info("reply.refused turn_id=%s label=%s", turn_id, label)
                cut.append(("quiet", ()))
            if unanswered:
                logger.info("reply.unanswered turn_id=%s", turn_id)
                cut.append(("no_answer", ()))
            if not (refused or unanswered) and (not cut or "".join(said).strip()):
                return label or "other", "".join(said)
            so_far += cut
            # one cut line names every cut so far, so a retry never flips between two reasons
            call = _recut(prompt, list(dict.fromkeys(so_far)))
            # a refused label is read afresh, where any other retry keeps the first call's label
            again, label = not refused, None if refused else label
            tags, content, heard, dropped, cut, said = TagSplitter(), "", 0, 0, [], []
            held.clear()
            # a try that is thrown away spoke nothing, so the details it named were never heard
            del named[before:]
            refused = unanswered = answered = False
            status, end = "wait", 0

    async def _lead(self, turn_id: str, user_text: str, queue: asyncio.Queue[Item | None]) -> None:
        try:
            if user_text in LEADS and self._wait_asked():
                # a second silence closes a wait's question, and the lesson goes on from there
                self._close_wait()
                user_text = GO_ON_TEXT
            if user_text == GREETING_TEXT:
                await self._greet(turn_id, queue)
            elif self._phase == "story":
                await self._story(turn_id, user_text, queue)
            elif user_text == GO_ON_TEXT and self._phase == "waiting":
                await self._wait_line(turn_id, queue, again=True)
            elif user_text == GO_ON_TEXT and self._start is not None:
                await self._predict(turn_id, queue)
            elif user_text == GO_ON_TEXT:
                ask = self._ready()
                if ask is None:
                    await self._wait_line(turn_id, queue, again=True)
                else:
                    await self._put_ask(turn_id, queue, ask)
            elif user_text == PUMP_TEXT and self._phase == "probing" and self._pending is not None:
                await self._probe_quiet(turn_id, queue)
            elif self._phase == "probing" and self._pending is not None:
                await self._probe_answer(turn_id, user_text, queue)
            elif self._phase == "predicting":
                await self._prediction_answer(turn_id, user_text, queue)
            elif user_text == PUMP_TEXT and self._phase == "opening":
                logger.info("turn.pump key=background kind=no_answer")
                await self._open_story(turn_id, QUIET_TEXT, queue)
            elif self._phase == "opening" and self._reader is None and self._greeting_put is None:
                await self._ask_again(turn_id, user_text, queue)
            elif self._phase == "opening":
                await self._open_story(turn_id, user_text, queue)
            else:
                if self._open is not None:
                    label, said = await self._story_answer(turn_id, user_text, queue)
                else:
                    self._close_wait()
                    label, said = await self._lead_reply(turn_id, user_text, queue)
                await self._teach_again(turn_id, queue)
                # a spare question put again stays open, and nothing is put over it
                phase = None if self._wait_asked() else self._phase
                if phase == "settling":
                    await self._settle(turn_id, queue)
                elif phase == "waiting" and label == "go_on" and said.strip():
                    # the lead call wrote the wait line itself, so no wait call follows
                    self._wait_lines.append(said.strip())
                elif phase == "waiting" and label == "go_on":
                    if not self._ready_one():
                        await self._wait_line(turn_id, queue, again=True)
                elif phase == "waiting":
                    await self._wait_tail(turn_id, queue)
        except BaseException:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(None)
            raise
        await queue.put(None)

    async def _lead_reply(
        self, turn_id: str, user_text: str, queue: asyncio.Queue[Item | None]
    ) -> tuple[str, str]:
        history = self._transcript.history(before=turn_id)
        probe_over = self._phase not in ("mapping", "opening", "probing", "settling")
        # a wait line of the reply's own would come ahead of a teaching a cut left owed
        holding = self._phase == "waiting" and not self._teach()
        text = lead_text(
            self._cfg.subject,
            probe_over,
            history,
            user_text,
            told=self._told,
            holding=holding,
            example=self._example,
            waited=self._wait_lines,
        )
        prompt = TurnPrompt(system=LEAD_PROMPT, user_text=text)
        # go_on means "carry on" only while holding; anywhere else it would leave silence
        refuse = () if holding else ("go_on",)
        label, said = await self._reply(
            turn_id,
            prompt,
            queue,
            screened=True,
            refuse=refuse,
            done=self._done(),
        )
        if label == "disputes":
            self._dispute(user_text, self._in_play())
        return label, said

    async def _greet(self, turn_id: str, queue: asyncio.Queue[Item | None]) -> None:
        subject, starting = self._cfg.subject, self._cfg.starting_from
        hello = TurnPrompt(system=HELLO_PROMPT, user_text=hello_text(subject, starting))
        prompt = TurnPrompt(system=GREETING_PROMPT, user_text=greeting_text(subject, starting))
        held: asyncio.Queue[Item | None] = asyncio.Queue()

        async def greeting() -> tuple[str, list[Cut]]:
            try:
                return await self._voice(turn_id, prompt, held)
            finally:
                held.put_nowait(None)

        # the greeting is written while the hello plays, and held until the hello's stream ends
        written = asyncio.create_task(greeting(), name=f"{turn_id}-greeting")
        try:
            await self._voice(turn_id, hello, queue, ask_nothing=True, untimed=True)
            await self._hush_after(turn_id, queue)
            while (item := await held.get()) is not None:
                await queue.put(item)
            said, cuts = await written
        except BaseException:
            written.cancel()
            await asyncio.gather(written, return_exceptions=True)
            raise
        await self._end_on_question(
            turn_id, queue, said, "greeting", None, None, "greeting_again", cuts=cuts
        )
        await queue.put(GreetingAsk())

    async def _ask_again(
        self, turn_id: str, user_text: str, queue: asyncio.Queue[Item | None]
    ) -> None:
        logger.info("greeting.early turn_id=%s", turn_id)
        _, said = await self._lead_reply(turn_id, user_text, queue)
        await self._end_on_question(turn_id, queue, said, "greeting", None, None, "greeting_again")
        await queue.put(GreetingAsk())

    async def _open_story(
        self, turn_id: str, user_text: str, queue: asyncio.Queue[Item | None]
    ) -> None:
        if user_text.strip() and user_text != QUIET_TEXT:
            self._opening_heard.append(user_text)
        if self._reader is None:
            logger.info("greeting.answered turn_id=%s", turn_id)
            answer = "" if user_text == QUIET_TEXT else user_text
            seeded = self._core is not None
            if not seeded:
                self._keep(self._write_map(answer), "lead-map")
            history = self._transcript.history(before=turn_id)
            self._reader = self._keep(self._read(answer, history, seeded), "lead-background")
        if self._core is None:
            if not self._hold_said:
                self._hold_said = True
                logger.info("lead.hold")
                await self._held_wait(turn_id, queue, "map", self._script_waits, True)
            logger.info("lead.map_wait turn_id=%s", turn_id)
            while self._core is None:
                await self._held_wait(turn_id, queue, "map", self._script_waits, True)
            # no later hold quiets the page once the line playing at landing ends
            if self._wait_said is not None:
                await self._hush_after(turn_id, queue)
        # a seeded map lands before the answer, so the path is chosen once the reading returns
        if self._path is None:
            await asyncio.wait([self._reader])
        self._enter("story")
        await self._story_tell(turn_id, queue)

    def _story_piece(self, put: StoryAsk) -> StoryPiece:
        opening = self._core.opening
        return (opening.spare if put.spare else opening.pieces)[put.n - 1]

    def _story_question(self, put: StoryAsk) -> MapQuestion:
        piece = self._story_piece(put)
        return MapQuestion(text=piece.asks, expects=[pick.says for pick in piece.picks])

    def _names(self, clause: str) -> bool:
        return bool(told_terms(clause, [self._core.opening.teaching.term]))

    def _close_story(self) -> None:
        put, _ = self._open
        self._open = None
        self._close_card()
        if put.spare:
            self._spares += 1
        else:
            self._piece += 1

    def _to_check(self, lines: list[str], teaches: bool = False) -> Telling:
        ask = self._first()
        return Telling([*lines, self._probe.question(ask).text], ask, teaches)

    def _story_next(self, piece: int, spares: int) -> Telling:
        opening = self._core.opening
        if self._knows:
            return self._to_check([])
        if piece < len(opening.pieces):
            told = opening.pieces[piece]
            return Telling([told.tells, told.asks], StoryAsk(False, piece + 1))
        if self._story_why:
            return Telling([STORY_WHY], Ask(self._probe.chain[0], "why"))
        teaches = self._taught is None
        lines = [opening.teaching.plain, opening.teaching.names] if teaches else []
        if self._path == "check":
            return self._to_check(lines, teaches)
        if spares < len(opening.spare) and not self._ready_one():
            told = opening.spare[spares]
            return Telling([*lines, told.tells, told.asks], StoryAsk(True, spares + 1), teaches)
        return Telling(lines, None, teaches)

    def _story_history(self) -> list[Message]:
        # no turn bears this id, so the turn in flight is read too: its line and any hold line
        said = self._transcript.history(before="")
        return [m for m in said if m.content not in LEADS][-RECENT:]

    def _know(self) -> None:
        self._knows = True
        if self._path == "new":
            self._drop_new()
        self._path = "check"
        logger.info("learner.path path=check")

    async def _story(self, turn_id: str, user_text: str, queue: asyncio.Queue[Item | None]) -> None:
        if user_text not in LEADS:
            await self._story_answer(turn_id, user_text, queue)
            return
        if self._open is not None:
            put, _ = self._open
            if not put.spare:
                logger.info("story.pick turn_id=%s piece=%d pick=none", turn_id, put.n)
            self._close_story()
        await self._story_tell(turn_id, queue)

    async def _story_tell(self, turn_id: str, queue: asyncio.Queue[Item | None]) -> None:
        telling = self._story_next(self._piece, self._spares)
        said, cuts = "", []
        if telling.lines:
            if telling.teaches:
                self._teaching = turn_id
            await self._mark(queue, _told_by(telling))
            text = story_text(
                self._cfg.subject, self._core.example, self._told, None, {"": telling.lines}
            )
            prompt = TurnPrompt(system=STORY_PROMPT, history=self._story_history(), user_text=text)
            said, cuts = await self._voice(turn_id, prompt, queue, screened=True)
        await self._story_end(turn_id, queue, said, telling, cuts)

    async def _mark(self, queue: asyncio.Queue[Item | None], told: Tells) -> None:
        if told.keys:
            await queue.put(told)

    async def _story_answer(
        self, turn_id: str, user_text: str, queue: asyncio.Queue[Item | None]
    ) -> tuple[str, str]:
        put = None if self._open is None else self._open[0]
        answered = None if put is None else self._story_piece(put)
        piece = self._piece + (put is not None and not put.spare)
        # a spare piece a wait told is followed by its pick alone, and the next wait goes on
        waited = self._phase != "story"
        on = Telling([])
        if not waited:
            on = self._story_next(piece, self._spares + (put is not None and put.spare))
        after: dict[str, Telling] = {}
        if answered is not None:
            for label, pick in zip(PICKED, answered.picks, strict=True):
                after[label] = on._replace(lines=[pick.follows, *on.lines])
            # teaching first would give the why's answer away, so the right last pick gets the
            # why alone and the turn that answers it teaches
            if not put.spare and isinstance(on.ask, Ask) and on.teaches:
                right = PICKED[self._core.opening.right]
                after[right] = Telling([STORY_WHY], Ask(self._probe.chain[0], "why"))
        # a question is put again once; with scene one ready a spare question is never put again
        again = put is not None and not (
            _story_key(put) in self._hinted or (put.spare and self._ready_one())
        )
        after["other"] = after["lost"] = Telling([answered.asks]) if again else on
        asks_check = put is None and isinstance(on.ask, Ask) and not on.teaches
        marks = {label: _told_by(telling) for label, telling in after.items()}
        # a wait tells a spare piece only once the check is over, where knowing it moves nothing
        if not (waited or self._knows or asks_check):
            pieces = self._core.opening.pieces
            after["knows_it"] = self._to_check([untold.tells for untold in pieces[piece:]])
            left = range(piece + 1, len(pieces) + 1)
            marks["knows_it"] = Tells(tuple(_story_key(StoryAsk(False, n)) for n in left))
        text = story_text(
            self._cfg.subject,
            self._core.example,
            self._told,
            answered,
            {label: telling.lines for label, telling in after.items()},
        )
        prompt = TurnPrompt(system=STORY_PROMPT, history=self._story_history(), user_text=text)
        read: list[str] = []

        def labelled(label: str) -> str:
            label = label if label in after else "other"
            read.append(label)
            if label == "knows_it":
                self._know()
            stays = again and label in ("other", "lost")
            if stays:
                self._hinted.add(_story_key(put))
            elif put is not None:
                if not put.spare and label != "knows_it":
                    pick = PICKED.index(label) + 1 if label in PICKED else "none"
                    logger.info("story.pick turn_id=%s piece=%d pick=%s", turn_id, put.n, pick)
                self._close_story()
            if after[label].teaches:
                self._teaching = turn_id
            if after[label].ask == Ask(self._probe.chain[0], "why"):
                self._story_why = True
            return label

        def on_label(label: str) -> str:
            label = labelled(label)
            # a label is its reply's first word, so nothing of the turn is queued ahead of it
            if marks[label].keys:
                queue.put_nowait(marks[label])
            return label

        label, said = await self._reply(turn_id, prompt, queue, on_label, screened=True)
        if not read:
            label = labelled("other")
            await self._mark(queue, marks[label])
        if again and label in ("other", "lost"):
            question = self._story_question(put)
            told = await self._end_on_question(
                turn_id, queue, said, "story", None, question, asked=False
            )
            self._spoken_card(turn_id, QUESTION, False, _last_sentence(told), again=True)
        elif not waited:
            await self._story_end(turn_id, queue, said, after[label])
        return label, said

    async def _story_end(
        self,
        turn_id: str,
        queue: asyncio.Queue[Item | None],
        said: str,
        telling: Telling,
        cuts: Sequence[Cut] = (),
    ) -> None:
        ask = telling.ask
        if isinstance(ask, StoryAsk):
            told = await self._end_on_question(
                turn_id,
                queue,
                said,
                "story",
                None,
                self._story_question(ask),
                asked=False,
                cuts=cuts,
            )
            self._spoken_card(turn_id, QUESTION, False, _last_sentence(told))
            await queue.put(ask)
        elif ask is not None:
            told = await self._end_on_ask(turn_id, queue, said, ask, cuts=cuts)
            self._probe_card(turn_id, ask, _last_sentence(told), new=True)
            self._enter("probing")
            if not self._chained:
                self._chained = True
                built = "none" if self._reading is None else str(self._reading.built).lower()
                logger.info("probe.chain ideas=%s built=%s", ",".join(self._probe.chain), built)
            await queue.put(ProbeAsk(ask, ask.kind == "why"))
        elif self._taught is not None and not self._ready_one():
            # a new learner's spare pieces are told, so the waits take over until scene one
            self._enter("waiting")
            self._publish()
            await self._wait_tail(turn_id, queue)

    async def _end_on_ask(
        self,
        turn_id: str,
        queue: asyncio.Queue[Item | None],
        said: str,
        ask: Ask,
        *,
        fresh: bool = False,
        cuts: Sequence[Cut] = (),
    ) -> str:
        question = self._probe.question(ask)
        key = f"{ask.idea}:{ask.kind}"
        if ask.kind == "why":
            return await self._end_on_question(
                turn_id, queue, said, "why", key, question, "why", cuts=cuts
            )
        return await self._end_on_question(
            turn_id,
            queue,
            said,
            "probe",
            key,
            question,
            "probe" if fresh else "again",
            cuts=cuts,
            pick=self._core.idea(ask.idea).pick,
        )

    async def _put_ask(
        self, turn_id: str, queue: asyncio.Queue[Item | None], ask: Ask, said: str = ""
    ) -> None:
        told = await self._end_on_ask(turn_id, queue, said, ask, fresh=not said)
        self._probe_card(turn_id, ask, _last_sentence(told), new=True)
        await queue.put(ProbeAsk(ask))

    def _teach(self) -> list[str]:
        if not self._story_why or self._taught is not None:
            return []
        opening = self._core.opening
        follows = opening.pieces[-1].picks[opening.right].follows
        return [follows, opening.teaching.plain, opening.teaching.names]

    async def _teach_again(self, turn_id: str, queue: asyncio.Queue[Item | None]) -> None:
        # only a barge-in on a turn that was saying the teaching leaves it owed here
        teach = self._teach()
        if not teach:
            return
        self._teaching = turn_id
        await self._mark(queue, Tells((TEACHING_KEY,)))
        text = story_text(self._cfg.subject, self._core.example, self._told, None, {"": teach})
        prompt = TurnPrompt(system=STORY_PROMPT, history=self._story_history(), user_text=text)
        await self._voice(turn_id, prompt, queue, screened=True)

    def _asked_put(self, ask: Ask) -> tuple[str, ...]:
        # a hint, or a reply that taught before it put the question again, stays in _put_on for
        # the put-again checks but exempts no point of the answer; a hint reaches the scorer as
        # the hint
        key = f"{ask.idea}:{ask.kind}"
        left = (*self._clues.get(ask.idea, []), *self._retaught.get(key, []))
        return tuple(text for text in self._put_on.get(key, ()) if text not in left)

    def _put_on_idea(self, idea: str) -> tuple[str, ...]:
        return tuple(
            told
            for key, texts in self._put_on.items()
            if key.partition(":")[0] == idea
            for told in texts
        )

    async def _probe_quiet(self, turn_id: str, queue: asyncio.Queue[Item | None]) -> None:
        asked = self._pending
        ask = asked.ask
        logger.info("turn.pump key=%s:%s kind=passed", ask.idea, ask.kind)
        teach = self._teach()
        self._probe.answered(asked.index, "not_yet")
        self._close_card()
        self._push_stage()
        self._bracketing()
        self._pending, self._unclear = None, None
        self._enter("settling")
        self._stopping()
        said = ""
        if self._ready() is None:
            question = self._probe.question(ask)
            text = probe_text(
                self._cfg.subject,
                self._core,
                ask,
                question,
                dict.fromkeys(LABELS[ask.kind]),
                True,
                self._background_answer,
                self._transcript.history(before=turn_id),
                QUIET_TEXT,
                told=self._told,
                quiet=True,
                teach=teach,
            )
            if teach:
                self._teaching = turn_id
                await self._mark(queue, Tells((TEACHING_KEY,)))
            # a silence is no answer, so the label is never read and nothing is scored; tell_me on
            # a spent reply is what asks an empty teaching line again
            _, said = await self._reply(
                turn_id,
                TurnPrompt(system=PROBE_PROMPT, user_text=text),
                queue,
                lambda _: "tell_me",
                spent=True,
                asked=self._put_on_idea(ask.idea),
                done=self._done_for(question),
            )
        await self._settle(turn_id, queue, said)

    async def _probe_answer(
        self, turn_id: str, user_text: str, queue: asyncio.Queue[Item | None]
    ) -> None:
        asked = self._pending
        ask = asked.ask
        fast = self._lag is not None and self._lag <= FAST_S
        self._lag = None
        question = self._probe.question(ask)
        key = f"{ask.idea}:{ask.kind}"
        spent = self._probe.spent(ask)
        # a question put twice is never voided into a third asking, and a why is never judged, so
        # a hint's verdict on its key voids nothing
        judging = None if spent or ask.kind == "why" else self._judged.get(key)
        drifted = judging is not None and judging.drifted
        moves = self._probe.moves(asked.index, self._clock())
        history = self._transcript.history(before=turn_id)
        # a drifted ask is asked again on its own turn, so this reply asks nothing; not knowing
        # answers the planned question however it was worded, so drift never voids it
        due = {
            label: None
            if move is None or (drifted and RESULTS.get(label) != "not_yet")
            else self._probe.question(move)
            for label, move in moves.items()
        }
        teach = self._teach()
        text = probe_text(
            self._cfg.subject,
            self._core,
            ask,
            question,
            due,
            spent or self._probe.lost_answers + 1 >= LOST_STOP,
            self._background_answer,
            history,
            user_text,
            told=self._told,
            spent=spent,
            drifted=drifted,
            put=self._asked_put(ask),
            teach=teach,
        )
        prompt = TurnPrompt(system=PROBE_PROMPT, user_text=text)
        label_probe = partial(
            self._probe_label, turn_id, asked, question, user_text, fast, judging, drifted, teach
        )

        def on_label(label: str) -> str:
            label = label_probe(label)
            # a label is its reply's first word, so nothing of the turn is queued ahead of it
            if self._teaching == turn_id:
                queue.put_nowait(Tells((TEACHING_KEY,)))
            return label

        label, said = await self._reply(
            turn_id,
            prompt,
            queue,
            on_label,
            spent=spent,
            refuse=_refused(ask),
            done=self._done_for(question),
        )
        if label in (*REASKED, "lost") and self._pending is not None:
            told = await self._end_on_ask(turn_id, queue, said, ask)
            self._retaught.setdefault(key, []).append(told)
            self._probe_card(turn_id, ask, _last_sentence(told), new=False)
        elif label == "lost":
            await self._settle(turn_id, queue, said)
        if label not in moves or (drifted and RESULTS.get(label) != "not_yet"):
            return
        move = moves[label]
        if self._start is not None:
            await self._predict(turn_id, queue, said)
        elif move is None:
            await self._settle(turn_id, queue, said)
        else:
            await self._put_ask(turn_id, queue, move, said)

    def _probe_label(
        self,
        turn_id: str,
        asked: Pending,
        question: MapQuestion,
        text: str,
        fast: bool,
        judging: Judging | None,
        drifted: bool,
        teach: Sequence[str],
        label: str,
    ) -> str:
        ask = asked.ask
        if label in _refused(ask):
            return label
        logger.info("probe.label idea=%s label=%s fast=%s", ask.idea, label, fast)
        if label == "disputes":
            self._dispute(text, ask.idea)
        if label == "unclear" and self._unclear is None:
            self._unclear = text
        if label == "lost" and self._probe.lost(asked.index) >= LOST_STOP:
            self._close_card()
            self._pending = None
            if teach:
                self._teaching = turn_id
            self._enter("settling")
            self._stopping()
            return label
        spoken = label
        if label in (*REASKED, "lost") and self._probe.spent(ask):
            logger.info("probe.reasks_as_tell_me idea=%s n=%d", ask.idea, PUTS)
            # a lost reply has already taught and asks nothing, so only a re-ask is overruled
            spoken = "lost" if label == "lost" else "tell_me"
            label = "tell_me"
        elif label in (*REASKED, "lost"):
            self._probe.reasked(asked.index)
        if label not in LABELS[ask.kind]:
            return label
        if judging is not None and RESULTS.get(label) == "not_yet":
            judging.taken = True
            judging, drifted = None, False
        if drifted:
            logger.info("answer.voided key=%s:%s", ask.idea, ask.kind)
            self._probe.unasked(asked.index)
            self._close_card()
            self._pending, self._unclear = None, None
            if not self._probe.questions:
                self._first_asked = None
            self._enter("settling")
            return label
        # a verdict that lands after the answer is taken voids nothing
        if judging is not None:
            judging.taken = True
        answer = text if self._unclear is None else f"{self._unclear}\nConfirmation: {text}"
        self._unclear = None
        given, self._answer_hint = self._answer_hint, None
        if label == PICKED_RIGHT:
            self._probe.picked(asked.index)
            self._close_card()
            self._pending = None
            self._enter("settling")
            return spoken
        if teach:
            self._teaching = turn_id
        self._probe.answered(asked.index, RESULTS[label])
        self._close_card()
        self._push_stage()
        self._bracketing()
        self._pending = None
        self._enter("settling")
        if ask.kind == "why" and RESULTS[label] != "not_yet":
            key = f"{ask.idea}:{ask.kind}"
            hint = given[1] if given is not None and given[0] == key else None
            then = partial(self._confirmed, asked, self._clock())
            self._score(
                ask.idea, question, answer, PROBE_RUNS, then, hint=hint, put=self._asked_put(ask)
            )
        self._stopping()
        return spoken

    async def _settle(
        self, turn_id: str, queue: asyncio.Queue[Item | None], said: str = ""
    ) -> None:
        ask = self._ready()
        if self._start is None and ask is None:
            await self._wait_line(turn_id, queue)
        if self._start is not None:
            await self._predict(turn_id, queue, said)
        elif ask is not None:
            await self._put_ask(turn_id, queue, ask, said)

    async def _wait_line(
        self, turn_id: str, queue: asyncio.Queue[Item | None], again: bool = False
    ) -> None:
        wait = self._wait_voiced()
        if wait is None or (wait in self._waited and not again):
            return
        self._waited.add(wait)
        logger.info("lead.wait_line kind=%s", wait)
        history = self._transcript.history(before=turn_id)
        await self._say_wait(turn_id, queue, history)

    def _coming(self) -> bool:
        lesson = self._lesson
        scenes = [] if lesson.plan is None else lesson.plan.scenes
        written = {scene.id for scene in scenes}
        route = [] if lesson.route is None else lesson.route
        # a hold waits for the first scene not yet cued, so the cued one is already playing
        ahead = scenes[lesson.position().scene :]
        order = [scene.id.removesuffix(CATCH_UP_SUFFIX) for scene in ahead]
        order += [e.idea for e in route if e.depth != "skip" and e.idea not in written]
        if lesson.plan is None:
            # before the route lands, the idea the check starts the lesson on stands in for it
            order = [self._start]
        return bool(order) and any(idea.id == order[0] for idea in self._core.ideas)

    async def _say_wait(
        self, turn_id: str, queue: asyncio.Queue[Item | None], history: list[Message]
    ) -> None:
        if self._core is None:
            text = hold_text(
                self._cfg.subject,
                self._cfg.starting_from,
                self._opening_heard,
                history,
                waited=self._wait_lines,
            )
            prompt = TurnPrompt(system=HOLD_PROMPT, user_text=text)
            said, _ = await self._voice(turn_id, prompt, queue, screened=True, untimed=True)
            self._wait_lines.append(said.strip())
            return
        spare = self._core.opening.spare
        told = self._taught is not None or self._knows
        if told and self._phase != "teaching" and self._spares < len(spare):
            # until scene one starts, a wait goes on with the story's spare pieces
            piece = spare[self._spares]
            telling = Telling([piece.tells, piece.asks], StoryAsk(True, self._spares + 1))
            await self._mark(queue, _told_by(telling))
            text = story_text(
                self._cfg.subject, self._core.example, self._told, None, {"": telling.lines}
            )
            prompt = TurnPrompt(system=STORY_PROMPT, history=self._story_history(), user_text=text)
            said, cuts = await self._voice(turn_id, prompt, queue, screened=True)
            await self._story_end(turn_id, queue, said, telling, cuts)
            return
        text = wait_text(
            self._cfg.subject, self._core.example, history, told=self._told, waited=self._wait_lines
        )
        prompt = TurnPrompt(system=WAIT_PROMPT, user_text=text)
        said, _ = await self._voice(turn_id, prompt, queue, screened=True)
        self._wait_lines.append(said.strip())
        question = _last_sentence(said).strip()
        if poses(question):
            self._spoken_card(turn_id, QUESTION, False, question)
            self._wait_carded = True
            self._wait_asks += 1
            asked = WaitAsk(self._wait_asks)
            self._put_on[_story_key(asked)] = [question]
            await queue.put(asked)

    async def _predict(
        self, turn_id: str, queue: asyncio.Queue[Item | None], said: str = ""
    ) -> None:
        if self._stopped == "lost":
            # scene one asks the prediction once it has taught the example
            self._enter("waiting")
            self._publish()
            await self._wait_tail(turn_id, queue)
            return
        question = self._core.idea(self._start).predict
        key = f"{self._start}:1"
        told = await self._end_on_question(
            turn_id, queue, said, "predict", key, question, "predict"
        )
        self._spoken_card(turn_id, YOUR_PREDICTION, False, _last_sentence(told))
        await queue.put(Question(self._start, 1))
        self._enter("predicting")

    async def _prediction_answer(
        self, turn_id: str, user_text: str, queue: asyncio.Queue[Item | None]
    ) -> None:
        key = (self._start, 1)
        state = self._asks[key]
        history = self._transcript.history(before=turn_id)
        text = prediction_text(
            self._cfg.subject,
            state.question,
            history,
            user_text,
            sure=state.kind == "sure",
            told=self._told,
        )
        prompt = TurnPrompt(system=LIVE_PROMPT, user_text=text)
        label, said = await self._reply(
            turn_id,
            prompt,
            queue,
            asked=tuple(self._put_on.get(f"{key[0]}:{key[1]}", ())),
            done=self._done_for(state.question),
        )
        if label == "disputes":
            self._dispute(user_text, self._start)
        kind = state.kind
        turn = self._take(turn_id, f"{key[0]}:{key[1]}", state, label, user_text)
        if kind == "predict" and turn.outcome != "hold":
            self._lesson.predicted.add(self._start)
        if turn.outcome == "ask_sure":
            sure_key = f"{key[0]}:{key[1]}"
            said = await self._end_on_question(
                turn_id, queue, said, "sure", sure_key, SURE_QUESTION
            )
            await self._recard(turn_id, queue, said)
        if turn.outcome != "resolve":
            return
        self._enter("waiting")
        self._publish()
        if not said.strip() and not self._ready_one():
            await self._lead_reply(turn_id, user_text, queue)
        await self._wait_tail(turn_id, queue)

    async def _wait_tail(self, turn_id: str, queue: asyncio.Queue[Item | None]) -> None:
        if self._ready_one():
            return
        await self._wait_line(turn_id, queue)

    async def _voice(
        self,
        turn_id: str,
        prompt: TurnPrompt,
        queue: asyncio.Queue[Item | None],
        *,
        screened: bool = False,
        asked: Sequence[str] = (),
        done: Sequence[str] = (),
        ask_nothing: bool = False,
        earlier: Sequence[Cut] = (),
        untimed: bool = False,
    ) -> tuple[str, list[Cut]]:
        said: list[str] = []
        so_far: list[Cut] = []
        empties = 0
        call = _recut(prompt, earlier) if earlier else prompt
        await queue.put(Flush())
        while True:
            tags = TagSplitter()
            content, heard, over, refused, cut = "", 0, False, False, []
            stream = self._reasoning.start_turn(call)
            chunks = aiter(stream)
            try:
                async for chunk in chunks:
                    if chunk.kind != "spoken":
                        continue
                    content += chunk.text
                    limit, over = _question_cut(content)
                    # a line that asks nothing has its questions cut, never its tail
                    over = over and not ask_nothing
                    if not over:
                        # a line is checked a whole sentence at a time, before it is queued
                        limit = _whole(content, heard)
                    fresh = content[heard:limit]
                    if screened and screen_talk(fresh):
                        refused = True
                        break
                    heard = limit
                    kept, cuts = self._uncut(
                        turn_id, fresh, asked, done, ask_nothing=ask_nothing, untimed=untimed
                    )
                    cut += cuts
                    items = [*tags.feed(kept), *(tags.finish() if over else [])]
                    said += await self._put_voiced(turn_id, items, queue)
                    if over:
                        break
                tail = content[heard:]
                if over or refused:
                    await self._cut(turn_id, stream, chunks, len(tail))
                elif screened and screen_talk(tail):
                    refused = True
                else:
                    words = tail.rstrip().rstrip(QUOTES)
                    # a stream stopped by its token budget ends partway through its last sentence
                    if stream.ran_out and words and not words.endswith((".", "!", "?")):
                        self._log_cut(turn_id, ("unfinished", ()), tail)
                        cut.append(("unfinished", ()))
                        tail = ""
                    kept, cuts = self._uncut(
                        turn_id, tail, asked, done, ask_nothing=ask_nothing, untimed=untimed
                    )
                    cut += cuts
                    items = [*tags.feed(kept), *tags.finish()]
                    said += await self._put_voiced(turn_id, items, queue)
            except BaseException:
                await chunks.aclose()
                raise
            if refused:
                logger.info("said.screen turn_id=%s", turn_id)
                cut.append(("screen", ()))
            so_far += cut
            if "".join(said).strip():
                # the chunker keeps a line's last clause until an item follows, and a wait may
                # come next
                await queue.put(Flush())
                return "".join(said), so_far
            if cut:
                # one cut line names every cut so far, so a retry never stacks a second one
                call = _recut(prompt, list(dict.fromkeys([*earlier, *so_far])))
            else:
                empties += 1
                self._empty(turn_id, empties)

    async def _put_voiced(
        self, turn_id: str, items: list[str | RawTag], queue: asyncio.Queue[Item | None]
    ) -> list[str]:
        said: list[str] = []
        for item in items:
            if isinstance(item, RawTag):
                logger.info(
                    "tag.dropped turn_id=%s kind=%s reason=voice_call chars=%d",
                    turn_id,
                    tag_name(item),
                    len(item.text),
                )
            elif item:
                await queue.put(item)
                said.append(item)
        return said

    async def _end_on_question(
        self,
        turn_id: str,
        queue: asyncio.Queue[Item | None],
        said: str,
        kind: str,
        key: str | None,
        question: MapQuestion | None,
        again: AskKind = "again",
        *,
        asked: bool = True,
        put: Sequence[str] = (),
        cuts: Sequence[Cut] = (),
        pick: PickQuestion | None = None,
    ) -> str:
        told, n, seen = said, 0, list(dict.fromkeys(cuts))
        done = self._done_for(question)
        while not poses(_last_sentence(told)):
            n += 1
            logger.info("reply.followed turn_id=%s n=%d", turn_id, n)
            if told.strip():
                await self._hush_after(turn_id, queue)
            history = self._transcript.history(before=turn_id)
            text = ask_text(
                self._cfg.subject,
                self._example,
                again,
                question,
                history,
                told=self._told,
                puts=_questions(put),
                done=done,
                spoken=told,
                choices=pick is not None,
            )
            prompt = TurnPrompt(system=ASK_PROMPT, user_text=text)
            said, cut = await self._voice(
                turn_id, prompt, queue, asked=put, done=done, earlier=seen
            )
            seen = list(dict.fromkeys([*seen, *cut]))
            told = f"{told} {said}" if told else said
        if asked:
            logger.info("question.asked turn_id=%s kind=%s key=%s", turn_id, kind, key or "none")
            # the greeting's ask is the one the background hint must not put again
            self._put_on.setdefault(key or "background", []).append(told)
            if kind not in UNJUDGED:
                planned = GREETING_QUESTION if question is None else question
                if pick is not None:
                    planned = _best(question, pick)
                self._judge(turn_id, kind, key or "none", planned, told)
        return told

    def _judge(self, turn_id: str, kind: str, key: str, question: MapQuestion, told: str) -> None:
        earlier = self._judged.get(key)
        # a hint or rung asks a narrower question, so only re-asking the map question clears a drift
        judging = Judging(drifted=kind in HELPED and earlier is not None and earlier.drifted)
        if kind not in FIXED_ASKS:
            self._judged[key] = judging
        work = self._judging(turn_id, kind, key, question, told, judging)
        self._keep(work, "judge")

    async def _judging(
        self,
        turn_id: str,
        kind: str,
        key: str,
        question: MapQuestion,
        told: str,
        judging: Judging,
    ) -> None:
        start = self._clock()
        verdict = await judge(
            self._reasoning,
            question.text,
            question.expects,
            self._example,
            told,
            model=self._cfg.planner_model,
            effort=JUDGE_EFFORT,
        )
        fixed = kind in FIXED_ASKS
        late = turn_id != f"turn-{self._dispatched}" if fixed else judging.taken
        logger.info(
            "question.judged key=%s same=%s example=%s ms=%d late=%s",
            key,
            "none" if verdict is None else str(verdict.same).lower(),
            "none" if verdict is None else str(verdict.in_example).lower(),
            _elapsed_ms(start, self._clock()),
            str(late).lower(),
        )
        judging.judged = True
        # the greeting and the confidence question are never set in the example
        same = verdict is not None and (verdict.same or kind in HELPED)
        failed = verdict is not None and not (same and (fixed or verdict.in_example))
        # the turn already ended on its own question, so a second one would stack on it
        if failed and fixed:
            scene, _, n = key.partition(":")
            sure = self._asks[(scene, int(n))] if kind == "sure" and not late else None
            if sure is not None and sure.kind == "sure" and not sure.resolved:
                sure.kind = "predict"
                logger.info("prediction.reopened key=%s", key)
            return
        if failed:
            judging.drifted = True
            scene, _, n = key.partition(":")
            state = self._asks.get((scene, int(n))) if n.isdigit() else None
            logger.info(
                "question.drifted key=%s idea=%s", key, scene if state is None else state.ideas[0]
            )
        held, judging.held = judging.held, []
        for apply in held:
            apply()

    async def _cut(
        self, turn_id: str, stream: TurnStream, chunks: AsyncIterator[TurnChunk], dropped: int
    ) -> None:
        await chunks.aclose()
        await stream.cancel()
        logger.info("reply.cut turn_id=%s chars=%d", turn_id, dropped)

    async def _reply(
        self,
        turn_id: str,
        prompt: TurnPrompt,
        queue: asyncio.Queue[Item | None],
        on_label: Callable[[str], str] | None = None,
        *,
        spent: bool = False,
        screened: bool = False,
        refuse: tuple[str, ...] = (),
        asked: Sequence[str] = (),
        done: Sequence[str] = (),
    ) -> tuple[str, str]:
        tags = TagSplitter()
        content, spoken, dropped, again, empties = "", 0, 0, False, 0
        refused = mislabelled = False
        cut: list[Cut] = []
        said: list[str] = []
        status, label, end = "wait", None, 0
        call = prompt

        def decide(ended: bool) -> None:
            nonlocal status, label, end
            # a fresh call after a cut keeps the first call's label
            status, read, end = read_label(content, ended)
            if again:
                return
            label = read
            if label is not None and on_label is not None:
                label = on_label(label)

        async def speak(ended: bool) -> bool:
            nonlocal spoken, dropped, refused, mislabelled
            text = content
            if status == "label":
                # A colon after the label can arrive in a later delta than the label itself.
                found = RELAXED.match(content)
                text = content[end if found is None else found.end() :].lstrip()
            if label in refuse:
                mislabelled, dropped = True, len(text)
                return True
            limit, over = _question_cut(text)
            if not ended and not over:
                limit = _whole(text, spoken)
            begun = spoken
            if status == "label":
                fresh, spoken = text[spoken:limit], limit
            else:
                fresh, spoken = STRIP.sub("", content[spoken:limit]), limit
            dropped = len(text) - limit if over else 0
            if screened and screen_talk(fresh):
                refused, dropped = True, len(text) - begun
                return True
            kept, cuts = self._uncut(turn_id, fresh, asked, done)
            cut.extend(cuts)
            for item in [*tags.feed(kept), *(tags.finish() if ended or over else [])]:
                if isinstance(item, RawTag):
                    logger.info(
                        "tag.dropped turn_id=%s kind=%s reason=lead chars=%d",
                        turn_id,
                        tag_name(item),
                        len(item.text),
                    )
                elif item:
                    await queue.put(item)
                    said.append(item)
            return over

        while True:
            stream = self._reasoning.start_turn(call)
            chunks, over = aiter(stream), False
            try:
                while True:
                    async for chunk in chunks:
                        if chunk.kind != "spoken":
                            continue
                        content += chunk.text
                        if status == "wait":
                            decide(False)
                        if status != "wait" and (over := await speak(False)):
                            break
                    if content:
                        break
                    empties += 1
                    await chunks.aclose()
                    self._empty(turn_id, empties)
                    stream = self._reasoning.start_turn(call)
                    chunks = aiter(stream)
                if status == "wait":
                    decide(True)
                if over:
                    await self._cut(turn_id, stream, chunks, dropped)
                else:
                    await speak(True)
            except BaseException:
                await chunks.aclose()
                raise
            if refused:
                logger.info("said.screen turn_id=%s", turn_id)
                cut.append(("screen", ()))
            if mislabelled:
                logger.info("reply.refused turn_id=%s label=%s", turn_id, label)
            # a spent question's reply is the turn's one teaching line, so an empty one is asked again
            taught = spent and label == "tell_me"
            if "".join(said).strip() or not (cut or taught or mislabelled):
                return label or "other", "".join(said)
            if cut:
                call = _recut(prompt, cut)
            elif not mislabelled:
                empties += 1
                self._empty(turn_id, empties)
            # a refused label is read afresh, where any other retry keeps the first call's label
            again, label = not mislabelled, None if mislabelled else label
            tags, content, spoken, dropped, cut = TagSplitter(), "", 0, 0, []
            refused = mislabelled = False
            status, end = "wait", 0

    async def _script_for(
        self, turn_id: str, n: int, queue: asyncio.Queue[Item | None]
    ) -> list[ScriptChunk] | None:
        silence: Silence | None = None
        shown = False
        try:
            while True:
                scene = self._lesson.scene_at(n)
                if scene is None:
                    return None
                script = self._lesson.scripts.get(scene.id)
                if script is not None:
                    return script
                if self._scripter is None or self._scripter.done():
                    return None
                if silence is None:
                    silence = Silence(asyncio.Event())
                    await queue.put(silence)
                    continue
                if silence.fell.is_set() and self._behind(n):
                    return None
                if silence.fell.is_set() and not shown:
                    shown = True
                    self._holds += 1
                    self._publish()
                await self._held_wait(turn_id, queue, "picture", self._script_waits, shown)
        finally:
            if shown:
                self._holds -= 1
                self._publish()

    async def _later_for(
        self, turn_id: str, n: int, queue: asyncio.Queue[Item | None]
    ) -> Scene | None:
        idea = self._lesson.next_idea()
        start = self._clock()
        silence: Silence | None = None
        shown = False
        try:
            while (scene := self._lesson.scene_at(n)) is None:
                if self._later is None or self._later.done():
                    return None
                if silence is None:
                    silence = Silence(asyncio.Event())
                    await queue.put(silence)
                    continue
                if silence.fell.is_set() and self._behind(n):
                    return None
                if silence.fell.is_set() and not shown:
                    shown = True
                    self._holds += 1
                    self._publish()
                await self._held_wait(turn_id, queue, "picture", self._script_waits, shown)
        finally:
            if shown:
                self._holds -= 1
                self._publish()
        logger.info("later.waited idea=%s ms=%d", idea, _elapsed_ms(start, self._clock()))
        return scene

    async def _script_loop(self) -> None:
        while True:
            scene = self._lesson.next_to_script()
            if scene is None:
                self._scripts_changed.clear()
                await self._scripts_changed.wait()
                continue
            plan = self._lesson.plan
            ids = [each.id for each in plan.scenes]
            if scene.id in ids:
                n = ids.index(scene.id) + 1
            else:
                scenes = [self._lesson.current(), scene]
                plan, n = LessonPlan(profile=plan.profile, scenes=scenes), 2
            self._lesson.scripting.add(scene.id)
            self._lesson_changed.set()
            await self._script(plan, n)
            self._release_script_waits()
            self._go()

    async def _script(self, plan: LessonPlan, n: int) -> None:
        scene_id = plan.scenes[n - 1].id
        backoff = RETRY_FIRST_S
        for attempt in itertools.count(1):
            # gather returns any raise as the value, a cancel inside the attempt included.
            (written,) = await asyncio.gather(self._script_attempt(plan, n), return_exceptions=True)
            if isinstance(written, BaseException) and not isinstance(written, Exception):
                raise written
            if isinstance(written, Exception):
                logger.warning(
                    "script.attempt_failed scene_id=%s attempt=%d reason=raised error=%s at=%s",
                    scene_id,
                    attempt,
                    type(written).__name__,
                    _raised_at(written),
                )
                await self._pace(backoff)
                backoff = min(backoff * 2, RETRY_CAP_S)
                continue
            if written:
                return
            backoff = RETRY_FIRST_S
            logger.info(
                "script.attempt_failed scene_id=%s attempt=%d reason=refused", scene_id, attempt
            )

    def _answers(self) -> list[str]:
        heard = [text for text in self._transcript.learner_lines() if text not in LEADS]
        return heard[-SCRIPT_ANSWERS:]

    def _question_done(self, state: AskState) -> None:
        if state.question.text not in self._done_questions:
            self._done_questions.append(state.question.text)

    def _done(self) -> list[str]:
        if self._core is None:
            return []
        solid = {r.idea for r in self._probe.report().results if r.result == "solid"}
        # a why is the voice's own few words on its pick, so it adds no line
        probed = [
            f"{idea.title}: {idea.pick.text}"
            for idea in self._core.ideas
            if f"{idea.id}:pick" in self._put_on
            and (
                idea.id in solid
                or self._probe.spent(Ask(idea.id, "pick"))
                or self._probe.spent(Ask(idea.id, "why"))
            )
        ]
        return [*probed, *self._done_questions]

    def _done_for(self, question: MapQuestion | None) -> list[str]:
        done = self._done()
        if question is None:
            return done
        # the pending question's own say-back after its reveal is no repeat
        return [
            text
            for text in done
            if question.text not in text and not puts_again(closed(question.text), [closed(text)])
        ]

    def _done_ask(self, question: Question, line: str) -> bool:
        if (question.scene_id, question.n) in self._lesson.asked:
            return False
        done = [closed(text) for text in self._done()]
        return any(puts_again(part, done) for part in sentences(line))

    async def _script_attempt(self, plan: LessonPlan, n: int) -> bool:
        script = await write_script(
            self._reasoning,
            self._cfg.subject,
            self._cfg.starting_from,
            None if self._core is None else self._core.example,
            plan,
            n,
            told=self._told,
            answers=self._answers(),
            done=self._done(),
            model=self._cfg.script_model,
            effort=self._cfg.script_effort,
            max_tokens=self._cfg.script_max_tokens,
            timeout_s=self._cfg.script_timeout_s,
        )
        if isinstance(script, str):
            return False
        # a catch-up already playing from its steps keeps them
        self._lesson.scripts.setdefault(plan.scenes[n - 1].id, script)
        return True

    async def _build_loop(self) -> None:
        while True:
            scene = self._lesson.next_to_build()
            if scene is None:
                self._lesson_changed.clear()
                await self._lesson_changed.wait()
                continue
            await self._build(scene)

    async def _build(self, scene: Scene, profile: str | None = None) -> None:
        self._lesson.committed.add(scene.id)
        self._publish()
        # a plan holds model text, so like a cut's words it is logged only beside saved captions
        if self._captions is not None:
            logger.info(
                "scene.plan scene_id=%s plan=%s", scene.id, scene.model_dump_json(by_alias=True)
            )
        error = ""
        backoff = RETRY_FIRST_S
        figures = None if self._core is None else self._core.figures or None
        check_figures = True
        refused = 0
        for attempt in itertools.count(1):
            logger.info("scene.build scene_id=%s attempt=%d", scene.id, attempt)
            # gather returns any raise as the value, a cancel inside the attempt included.
            (failure,) = await asyncio.gather(
                self._attempt(scene, profile, error, figures, check_figures),
                return_exceptions=True,
            )
            if isinstance(failure, BaseException) and not isinstance(failure, Exception):
                raise failure
            if isinstance(failure, Exception):
                logger.warning(
                    "scene.attempt_failed scene_id=%s attempt=%d reason=raised error=%s at=%s",
                    scene.id,
                    attempt,
                    type(failure).__name__,
                    _raised_at(failure),
                )
                await self._pace(backoff)
                backoff = min(backoff * 2, RETRY_CAP_S)
                continue
            if failure is None:
                self._publish()
                self._go()
                return
            reason, error = failure
            backoff = RETRY_FIRST_S
            logger.info(
                "scene.attempt_failed scene_id=%s attempt=%d reason=%s", scene.id, attempt, reason
            )
            if error.endswith(FIGURE_REFUSED):
                refused += 1
            # builds retry without limit and no path re-plans a committed scene, so a step that
            # cannot be drawn without an unset figure would hold the voice for good
            if refused == FIGURE_TRIES and check_figures:
                check_figures = False
                logger.info("scene.figures_waived scene_id=%s", scene.id)

    async def _attempt(
        self,
        scene: Scene,
        profile: str | None,
        error: str,
        figures: list[Figure] | None,
        check_figures: bool,
    ) -> tuple[str, str] | None:
        previous = None
        if profile is None:
            plan = self._lesson.plan
            ids = [each.id for each in plan.scenes]
            position = ids.index(scene.id) if self._routed(scene.id) else 0
            previous = self._lesson.built.get(ids[position - 1]) if position else None
            profile = plan.profile
        built = await self._build_scene(
            self._reasoning,
            self._cfg.subject,
            profile,
            scene,
            previous,
            error,
            settings=self._cfg.builder,
            figures=figures,
            check_figures=check_figures,
        )
        if isinstance(built, str):
            return _scene_reason(built), built.removeprefix("scene: error: ")
        if len(built.say) != len(scene.steps):
            return "count", (
                f"write exactly {len(scene.steps)} say lines, one per step; "
                f"the draft had {len(built.say)}"
            )
        if await asyncio.to_thread(named_paths, built.say):
            return "position", DRAFT_POSITION
        await self._wait_for_the_slot(scene)
        # the page keeps a scene it holds at this version or above, so a rebuilt one goes out higher
        version = self._versions[scene.id] = self._versions.get(scene.id, 0) + 1
        await self._visuals.push(
            LessonScene(scene_id=scene.id, version=version, data=built.data, say=built.say)
        )
        self._lesson.built[scene.id] = built
        logger.info("scene.built scene_id=%s steps=%d", scene.id, len(built.say))
        self._release_build_waits()
        return None

    async def _wait_for_the_slot(self, scene: Scene) -> None:
        if scene is self._lesson.opening:
            return
        logged = False
        while True:
            ids = [each.id for each in self._lesson.plan.scenes]
            if not self._routed(scene.id):
                return
            position = ids.index(scene.id) + 1
            before = ids[position - 2] if position > 1 else None
            if before not in self._lesson.built or self._lesson.acked.scene >= position - 1:
                return
            if not logged:
                logger.info("scene.held scene_id=%s behind=%s", scene.id, before)
                logged = True
            self._lesson_changed.clear()
            await self._lesson_changed.wait()

    async def _answer(self, turn_id: str, call: TurnChunk, staged: bool = True) -> str:
        if call.tool_name in VISUAL_TOOL_NAMES:
            return await dispatch_visual_tool(call.tool_name, call.text, self._visuals)
        if call.tool_name != SEARCH_CODE:
            logger.info("turn.tool_unrouted turn_id=%s tool=%s", turn_id, call.tool_name)
            return f"{call.tool_name} is not available in this turn"
        arguments = _search_arguments(call.text)
        if arguments is None:
            logger.warning("turn.tool_arguments turn_id=%s tool=%s", turn_id, call.tool_name)
            return BAD_ARGUMENTS
        query, globs = arguments
        start = self._clock()
        result = await self._search(query, globs, self._cfg.root, self._cfg.budget)
        self._registry.record(turn_id, result)
        self._results.setdefault(turn_id, []).append(result)
        logger.info("turn.search turn_id=%s ms=%d", turn_id, _elapsed_ms(start, self._clock()))
        if staged:
            self._ground(turn_id, result)
        return result.model_dump_json()
