from collections.abc import Iterable
from itertools import groupby
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    TypeAdapter,
    field_validator,
    model_validator,
)

from tutor.direct.board import (
    ARRAY_ARROW_LABEL_CHARS_MAX,
    ARRAY_ARROWS_MAX,
    ARRAY_CELL_CHARS_MAX,
    ARRAY_CELLS_MAX,
    ARRAY_CELLS_MIN,
    CHAIN_STEP_CHARS_MAX,
    CHAIN_STEPS_MAX,
    OUTLINE_GROUP_NAME_CHARS_MAX,
    OUTLINE_GROUPS_MAX,
    OUTLINE_PART_NAME_CHARS_MAX,
    OUTLINE_PARTS_MAX,
    TABLE_COLUMNS_MAX,
    TABLE_COLUMNS_MIN,
    TABLE_HEADER_CELL_CHARS_MAX,
    TABLE_ROW_CELL_CHARS_MAX,
    TABLE_ROWS_MAX,
    ArrayPicture,
    ChainPicture,
    Part,
    Picture,
    TablePicture,
)
from tutor.direct.scene import SCENE_STEPS_MAX
from tutor.motion.schema import SceneData
from tutor.tools.models import Position
from tutor.tools.provenance import TurnRegistry
from tutor.transport import Connection


class DiagramPush(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["diagram.push"] = "diagram.push"
    id: str = Field(max_length=64)
    kind: Literal["flowchart", "sequence"]
    source: str = Field(max_length=8000)
    title: str = Field(max_length=80)


class DiagramClear(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["diagram.clear"] = "diagram.clear"


class SourceHighlight(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["source.highlight"] = "source.highlight"
    path: str = Field(max_length=4096)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    @model_validator(mode="after")
    def _end_after_start(self) -> Self:
        if self.end_line < self.start_line:
            raise ValueError("end_line precedes start_line")
        return self


class AppPush(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["app.push"] = "app.push"
    id: str = Field(max_length=64)
    html: str = Field(max_length=64000)
    title: str = Field(max_length=80)


VisualPayload = Annotated[
    DiagramPush | DiagramClear | SourceHighlight | AppPush, Field(discriminator="type")
]


class TurnState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["state"] = "state"
    state: Literal["listening", "thinking", "speaking"]
    interrupted: bool = False
    lead_ms: int = Field(default=0, ge=0)


SCENE_ID = r"^[a-z][a-z0-9-]{0,31}$"
SceneId = Annotated[str, Field(pattern=SCENE_ID)]


class Caption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["caption"] = "caption"
    turn_id: str = Field(max_length=32)
    text: str = Field(max_length=2000)
    lead_ms: int = Field(ge=0)
    scene_id: SceneId | None = None


class LearnerText(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["transcript"] = "transcript"
    turn_id: str = Field(max_length=32)
    text: str = Field(max_length=4000)


StepLine = Annotated[str, Field(min_length=1, max_length=120)]
STATUS = Literal["planned", "building", "built", "done"]
AckReason = Literal[
    "stale_epoch",
    "stale_barrier",
    "stale_revision",
    "barrier",
    "range",
    "invalid",
    "runtime",
    "layout",
    "owned",
]


class SceneStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: SceneId
    title: str = Field(max_length=80)
    status: STATUS


class LessonStatePush(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["lesson.state"] = "lesson.state"
    scenes: list[SceneStatus] = Field(max_length=12)
    current: SceneId | None
    wait: Literal["map", "start", "picture"] | None = None


class LessonAttach(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["lesson.attach"] = "lesson.attach"
    epoch: int = Field(ge=1)


class StepCue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["step"] = "step"
    n: int = Field(ge=1, le=5)


class SceneCue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["scene"] = "scene"
    n: int = Field(ge=1, le=24)
    scene_id: SceneId


CueTag = Annotated[StepCue | SceneCue, Field(discriminator="kind")]


class LessonCue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["lesson.cue"] = "lesson.cue"
    epoch: int = Field(ge=1)
    barrier: int = Field(ge=0)
    cue_id: int = Field(ge=1)
    chunk_id: int = Field(ge=0)
    scene_id: SceneId | None
    revision: int = Field(ge=0)
    lead_ms: int = Field(ge=0)
    audio_ms: int = Field(ge=0)
    tag: CueTag


class LessonSync(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["lesson.sync"] = "lesson.sync"
    epoch: int = Field(ge=1)
    barrier: int = Field(ge=1)


class LessonAck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["lesson.ack"] = "lesson.ack"
    epoch: int = Field(ge=1)
    barrier: int = Field(ge=0)
    cue_id: int = Field(ge=1)
    outcome: Literal["fired", "dropped", "failed"]
    reason: AckReason | None
    scene_id: SceneId | None
    step: int = Field(ge=0)
    revision: int = Field(ge=0)

    @model_validator(mode="after")
    def _reason_matches_outcome(self) -> Self:
        if (self.outcome == "fired") != (self.reason is None):
            raise ValueError("a fired ack has no reason; a dropped or failed one has one")
        return self


class LessonSynced(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["lesson.synced"] = "lesson.synced"
    epoch: int = Field(ge=1)
    barrier: int = Field(ge=1)
    scene_id: SceneId | None
    step: int = Field(ge=0)
    revision: int = Field(ge=0)
    last_cue: int = Field(ge=0)


class LessonCheckpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["lesson.checkpoint"] = "lesson.checkpoint"
    epoch: int = Field(ge=1)
    scene_id: SceneId | None
    version: int = Field(ge=0)
    step: int = Field(ge=0)
    revision: int = Field(ge=0)


class LessonScene(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["lesson.scene"] = "lesson.scene"
    scene_id: str = Field(pattern=SCENE_ID)
    version: int = Field(ge=1)
    data: SceneData
    say: list[StepLine] = Field(min_length=3, max_length=5)


ABOUT_YOU = "About you"
YOUR_PREDICTION = "Your prediction"
QUESTION = "Question"


class QuestionCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["question.card"] = "question.card"
    label: str = Field(default="", max_length=40)
    setup: str = Field(default="", max_length=300)
    text: str | None = Field(default=None, min_length=1, max_length=300)
    hint: bool = False
    turn_id: str = Field(default="", max_length=32)
    lead_ms: int = Field(default=0, ge=0)


class OpeningStage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["opening.stage"] = "opening.stage"
    stage: Literal["about", "story", "check", "predict", "picture"] | None
    filled: int = Field(ge=0, le=5)


class ExampleFacts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["example.facts"] = "example.facts"
    facts: list[Annotated[str, Field(min_length=1, max_length=60)]] = Field(max_length=30)
    lead_ms: int = Field(default=0, ge=0)


def _sized(texts: Iterable[str], cap: int) -> bool:
    return all(1 <= len(text) <= cap for text in texts)


def _within(numbers: Iterable[int | None], count: int) -> bool:
    return all(number is None or 1 <= number <= count for number in numbers)


class DirectOutline(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["direct.outline"] = "direct.outline"
    parts: list[Part] = Field(max_length=OUTLINE_PARTS_MAX)
    lead_ms: int = Field(default=0, ge=0)
    settle: bool = False

    @field_validator("parts")
    @classmethod
    def _inside_the_limits(cls, parts: list[Part]) -> list[Part]:
        groups = [group for group, _ in groupby(parts, lambda part: part.group)]
        named = [group for group in groups if group is not None]
        if (
            [part.n for part in parts] != list(range(1, len(parts) + 1))
            or len(groups) > OUTLINE_GROUPS_MAX
            or not _sized((part.name for part in parts), OUTLINE_PART_NAME_CHARS_MAX)
            or not _sized(named, OUTLINE_GROUP_NAME_CHARS_MAX)
        ):
            raise ValueError("an outline no board holds")
        return parts


class DirectPicture(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["direct.picture"] = "direct.picture"
    picture: Picture | None
    lead_ms: int = Field(default=0, ge=0)
    settle: bool = False

    @field_validator("picture")
    @classmethod
    def _inside_the_limits(cls, picture: Picture | None) -> Picture | None:
        match picture:
            case ArrayPicture(cells=cells, arrows=arrows, mark=mark):
                fits = (
                    ARRAY_CELLS_MIN <= len(cells) <= ARRAY_CELLS_MAX
                    and _sized(cells, ARRAY_CELL_CHARS_MAX)
                    and len(arrows) <= ARRAY_ARROWS_MAX
                    and _sized((arrow.label for arrow in arrows), ARRAY_ARROW_LABEL_CHARS_MAX)
                    and _within([mark, *(arrow.cell for arrow in arrows)], len(cells))
                )
            case TablePicture(header=header, rows=rows, mark=mark):
                fits = (
                    TABLE_COLUMNS_MIN <= len(header) <= TABLE_COLUMNS_MAX
                    and _sized(header, TABLE_HEADER_CELL_CHARS_MAX)
                    and len(rows) <= TABLE_ROWS_MAX
                    and all(len(row) == len(header) for row in rows)
                    and all(_sized(row, TABLE_ROW_CELL_CHARS_MAX) for row in rows)
                    and _within([mark], len(rows))
                )
            case ChainPicture(steps=steps, mark=mark):
                fits = (
                    len(steps) <= CHAIN_STEPS_MAX
                    and _sized(steps, CHAIN_STEP_CHARS_MAX)
                    and _within([mark], len(steps))
                )
            case None:
                fits = True
        if not fits:
            raise ValueError("a picture no board holds")
        return picture


class DirectScene(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["direct.scene"] = "direct.scene"
    scene_id: str = Field(pattern=SCENE_ID)
    version: int = Field(ge=1)
    data: SceneData
    play: int | None = Field(ge=1, le=SCENE_STEPS_MAX)
    lead_ms: int = Field(default=0, ge=0)
    settle: bool = False


class DirectNotice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["direct.notice"] = "direct.notice"
    kind: Literal["waiting", "over", "listening", "stopped"] | None


ChannelPayload = Annotated[
    DiagramPush
    | DiagramClear
    | SourceHighlight
    | AppPush
    | TurnState
    | Caption
    | LearnerText
    | LessonScene
    | LessonAttach
    | LessonCue
    | LessonSync
    | LessonStatePush
    | QuestionCard
    | OpeningStage
    | ExampleFacts
    | DirectOutline
    | DirectPicture
    | DirectScene
    | DirectNotice,
    Field(discriminator="type"),
]


class ThemeMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["theme"] = "theme"
    theme: Literal["light", "dark"]


class SayMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["say"] = "say"
    text: str = Field(min_length=1, max_length=4000)

    @field_validator("text", mode="before")
    @classmethod
    def _strip(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class DirectDrawn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["direct.drawn"] = "direct.drawn"
    seq: int = Field(ge=1)
    ok: bool


ClientMessage = Annotated[
    ThemeMessage | SayMessage | LessonAck | LessonSynced | LessonCheckpoint | DirectDrawn,
    Field(discriminator="type"),
]
CLIENT_MESSAGE = TypeAdapter(ClientMessage)


class ComposingMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["composing"] = "composing"
    on: StrictBool


DIRECT_CLIENT_MESSAGE = TypeAdapter(
    Annotated[ClientMessage | ComposingMessage, Field(discriminator="type")]
)


class UngroundedVisual(Exception):
    pass


class VisualChannel:
    def __init__(self, connection: Connection) -> None:
        self._connection = connection
        self._seq = 0
        self._unsent = 0
        self._registry: TurnRegistry | None = None
        self._turn_id = ""

    def set_grounding(self, registry: TurnRegistry, turn_id: str) -> None:
        self._registry = registry
        self._turn_id = turn_id

    async def push(self, payload: ChannelPayload) -> None:
        if isinstance(payload, SourceHighlight):
            path = payload.path.removeprefix("./")
            for line in range(payload.start_line, payload.end_line + 1):
                if self._registry is None:
                    raise UngroundedVisual(f"ungrounded highlight {path!r}:{line}")
                if not self._registry.known(self._turn_id, Position(path=path, line=line)):
                    raise UngroundedVisual(f"ungrounded highlight {path!r}:{line}")

        body = payload.model_dump(mode="json")
        self._seq += 1
        self._unsent += 1
        body["seq"] = self._seq
        try:
            await self._connection.send_json(body)
        finally:
            self._unsent -= 1

    def push_nowait(self, payload: LessonSync) -> bool:
        # The page drops any seq at or below its last, so a sync never passes one still unsent.
        if self._unsent:
            return False
        body = payload.model_dump(mode="json")
        body["seq"] = self._seq + 1
        if not self._connection.send_json_nowait(body):
            return False
        self._seq += 1
        return True
