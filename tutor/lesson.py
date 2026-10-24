import logging
from typing import Annotated, Literal, NamedTuple, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from tutor.motion.language import SCRIPT_MAX_CHARS
from tutor.motion.schema import SceneData
from tutor.visuals import (
    SCENE_ID,
    LessonAck,
    LessonCheckpoint,
    LessonSynced,
    SceneCue,
    SceneStatus,
    StepCue,
    StepLine,
)

logger = logging.getLogger(__name__)

OPENING_TEXT = "(the lesson begins)"
GREETING_TEXT = "(the session begins)"
GO_ON_TEXT = "(the tutor goes on)"
LEADS = (OPENING_TEXT, GREETING_TEXT, GO_ON_TEXT)
REPEAT = "repeat"

AskKind = Literal["predict", "check", "explain_back"]
Depth = Literal["full", "brief", "skip"]
Mode = Literal["worked", "open"]
Point = Annotated[str, StringConstraints(min_length=1, max_length=200)]


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")

    teach: str = Field(
        default="",
        max_length=300,
        description=(
            "Required on every step. One or two sentences of what the voice teaches while this "
            "step is drawn: the idea, why it holds or what follows, said about the subject and "
            "never about the picture."
        ),
    )
    show: str = Field(
        max_length=300,
        description=(
            "Required on every step, including a step that asks. One visible change to the "
            "picture, with the numbers and the case."
        ),
    )
    ask: str = Field(
        default="",
        max_length=300,
        description=(
            "Optional. A question for the learner before this step appears, answered by this "
            "step's picture and teach line; empty when they just watch."
        ),
    )
    kind: AskKind | None = Field(
        default=None,
        description="The ask's kind: predict, check or explain_back. Null on a step with no ask.",
    )
    idea: str = Field(
        default="",
        description="The id of the idea the ask targets. Empty on a step with no ask.",
    )
    expects: list[Point] = Field(
        default_factory=list,
        max_length=3,
        description=(
            "On a step that asks: one to three short points a complete answer to its question "
            "contains. Empty on a step with no ask."
        ),
    )


class RouteEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idea: str
    depth: Depth


class Scene(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_by_name=True, validate_by_alias=True)

    id: str = Field(
        pattern=SCENE_ID, description="Short, unique, lowercase: letters, digits and hyphens."
    )
    # the models leave a property named title out of their calls; stored plans keep the name
    title: str = Field(
        alias="heading",
        max_length=80,
        description="Required. The scene's title, under eight words.",
    )
    show: str = Field(
        max_length=600, description="Required. What the picture must show as a whole."
    )
    steps: list[Step] = Field(
        min_length=3, max_length=5, description="Three to five steps, never more."
    )


class LessonPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: str = Field(
        max_length=800,
        description=(
            "The learner in a few sentences: only what they said and what follows directly from it."
        ),
    )
    scenes: list[Scene] = Field(
        min_length=1,
        max_length=12,
        description="The lesson in teaching order, one to twelve scenes.",
    )

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [scene.id for scene in self.scenes]
        if len(set(ids)) != len(ids):
            raise ValueError("scene ids repeat")
        return self


class Cursor(BaseModel):
    scene: int = Field(default=0, ge=0)
    step: int = Field(default=0, ge=0)


class ScriptChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=1, le=5)
    question: bool
    text: str = Field(min_length=1)


class BuiltScene(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_id: str = Field(pattern=SCENE_ID)
    version: int = Field(ge=1)
    say: list[StepLine] = Field(min_length=3, max_length=5)
    script: str = Field(min_length=1, max_length=SCRIPT_MAX_CHARS)
    data: SceneData

    @model_validator(mode="after")
    def _one_line_per_step(self) -> Self:
        if len(self.say) != len(self.data.steps):
            raise ValueError("the say lines and the steps differ in count")
        return self

    @model_validator(mode="after")
    def _never_experimental(self) -> Self:
        if self.data.experimental:
            raise ValueError("an experimental scene never reaches a learner")
        return self


def rerun_conflict(old: LessonPlan, new: LessonPlan, protected: int) -> str | None:
    if len(new.scenes) < protected:
        return "committed_removed"
    for position in range(protected):
        if new.scenes[position] != old.scenes[position]:
            return "committed_changed"
    return None


def splice_rerun(old: LessonPlan, new: LessonPlan, protected: int) -> LessonPlan | str:
    prefix = old.scenes[:protected]
    drawn = {scene.id for scene in prefix}
    tail = [scene for scene in new.scenes if scene.id not in drawn]
    try:
        return LessonPlan.model_validate(
            {**new.model_dump(exclude={"scenes"}), "scenes": [*prefix, *tail]}
        )
    except ValidationError:
        return "splice_invalid"


class SentCue(NamedTuple):
    cue_id: int
    tag: StepCue | SceneCue
    scene_id: str | None
    revision: int
    to: Cursor


class LessonState:
    def __init__(self) -> None:
        self.plan: LessonPlan | None = None
        self.acked = Cursor()
        self.revision = 0
        self.sent: list[SentCue] = []
        self.checkpoint: LessonCheckpoint | None = None
        self.committed: set[str] = set()
        self.built: dict[str, BuiltScene] = {}
        self.resync = False
        self.opened = False
        self.first_answer_done = False
        self.planned_through: str | None = None
        self.scripts: dict[str, list[ScriptChunk]] = {}
        self.scripting: set[str] = set()
        self.asked: set[tuple[str, int]] = set()
        self.reasked: tuple[tuple[str, int], int] | None = None
        self.route: list[RouteEntry] | None = None
        self.mode: Mode | None = None
        self.predicted: set[str] = set()
        self.titles: dict[str, str] = {}
        self._cue_id = 0
        self._stale: set[int] = set()

    def adopt(self, plan: LessonPlan) -> None:
        self.plan = plan

    def append(self, scene: Scene) -> None:
        if any(s.id == scene.id for s in self.plan.scenes):
            raise ValueError(f"scene {scene.id} is already in the plan")
        self.plan = self.plan.model_copy(update={"scenes": [*self.plan.scenes, scene]})

    def next_idea(self) -> str | None:
        if self.route is None:
            return None
        written = set() if self.plan is None else {s.id for s in self.plan.scenes}
        return next(
            (e.idea for e in self.route if e.depth != "skip" and e.idea not in written), None
        )

    def accept(self, plan: LessonPlan, shown: int) -> str | None:
        if self.plan is None:
            self.adopt(plan)
            return None
        live = self.protected_count()
        note = rerun_conflict(self.plan, plan, shown)
        if note is None and rerun_conflict(self.plan, plan, live) is not None:
            note = "stale_prefix"
        if note is not None:
            logger.info("lesson.prefix_touched reason=%s", note)
        spliced = splice_rerun(self.plan, plan, max(shown, live))
        if isinstance(spliced, str):
            return spliced
        self.adopt(spliced)
        return None

    def scene_at(self, n: int) -> Scene | None:
        if self.plan is None or not 1 <= n <= len(self.plan.scenes):
            return None
        return self.plan.scenes[n - 1]

    def position(self) -> Cursor:
        return self.sent[-1].to if self.sent else self.acked

    def current(self) -> Scene | None:
        return self.scene_at(max(self.position().scene, 1))

    def next_scene(self) -> Scene | None:
        return self.scene_at(max(self.position().scene, 1) + 1)

    def asking(self) -> tuple[str, int] | None:
        at = self.position()
        scene = self.scene_at(at.scene)
        if scene is None or at.step >= len(scene.steps):
            scene, at = self.scene_at(at.scene + 1), Cursor(scene=at.scene + 1)
        if scene is None or not scene.steps[at.step].ask:
            return None
        key = (scene.id, at.step + 1)
        return key if key in self.asked else None

    def pending(self) -> int | None:
        key = self.asking()
        return None if key is None else key[1]

    def reask(self, key: tuple[str, int]) -> int:
        held = self.reasked[1] if self.reasked is not None and self.reasked[0] == key else 0
        self.reasked = (key, held + 1)
        return held

    def answered(self) -> None:
        self.reasked = None

    def done(self) -> bool:
        if self.plan is None:
            return False
        scenes = self.plan.scenes
        return self.position() == Cursor(scene=len(scenes), step=len(scenes[-1].steps))

    def step_tag(self, n: int) -> str | None:
        at = self.position()
        scene = self.scene_at(at.scene)
        if self.plan is None:
            reason = "no_plan"
        elif scene is None:
            reason = "not_open"
        elif n == at.step:
            return REPEAT
        elif n < at.step:
            reason = "not_rising"
        elif n > len(scene.steps):
            reason = "past_end"
        else:
            self._accept(StepCue(n=n), scene.id, Cursor(scene=at.scene, step=n))
            return None
        logger.info(
            "step.dropped scene_id=%s n=%d reason=%s",
            None if scene is None else scene.id,
            n,
            reason,
        )
        return reason

    def scene_tag(self, n: int) -> str | None:
        at = self.position()
        if self.plan is None:
            reason = "no_plan"
        elif n != at.scene + 1:
            reason = "not_next"
        elif n > len(self.plan.scenes):
            reason = "past_end"
        else:
            here = self.scene_at(at.scene)
            cue = SceneCue(n=n, scene_id=self.plan.scenes[n - 1].id)
            self._accept(cue, None if here is None else here.id, Cursor(scene=n, step=1))
            return None
        logger.info("scene.dropped n=%d reason=%s", n, reason)
        return reason

    def _accept(self, tag: StepCue | SceneCue, scene_id: str | None, to: Cursor) -> None:
        self._cue_id += 1
        self.sent.append(SentCue(self._cue_id, tag, scene_id, self.revision + len(self.sent), to))

    def _at(self, scene_id: str | None, step: int) -> Cursor | None:
        if scene_id is None:
            return Cursor()
        for n, scene in enumerate(self.plan.scenes if self.plan else [], start=1):
            if scene.id == scene_id:
                return Cursor(scene=n, step=step)
        logger.warning("lesson.unknown_scene scene_id=%s", scene_id)
        return None

    def acknowledge(self, ack: LessonAck) -> None:
        if ack.cue_id in self._stale:
            self._stale.discard(ack.cue_id)
            return
        if not self.sent or self.sent[0].cue_id != ack.cue_id:
            logger.info("lesson.ack_unknown cue_id=%d outcome=%s", ack.cue_id, ack.outcome)
            return
        if ack.outcome == "fired":
            at = self._at(ack.scene_id, ack.step)
            if at is None:
                return
            self.sent.pop(0)
            self.acked, self.revision = at, ack.revision
            return
        if ack.outcome == "failed":
            self.resync = True
        self._stale.update(cue.cue_id for cue in self.sent[1:])
        self.sent = []

    def synced(self, message: LessonSynced) -> None:
        at = self._at(message.scene_id, message.step)
        if at is None:
            return
        self.sent = []
        self._stale.clear()
        self.resync = False
        self.acked, self.revision = at, message.revision

    def retain(self, message: LessonCheckpoint) -> None:
        at = self._at(message.scene_id, message.step)
        if at is None or message.revision < self.revision:
            logger.info("lesson.checkpoint_ignored revision=%d", message.revision)
            return
        if (at, message.revision) != (self.acked, self.revision):
            self.resync = True
        self.checkpoint = message
        self.acked, self.revision = at, message.revision

    def forget(self) -> None:
        self.sent = []
        self._stale.clear()

    def protected_count(self) -> int:
        if self.plan is None:
            return 0
        held = self.committed | self.scripting
        drawn = [n for n, s in enumerate(self.plan.scenes, start=1) if s.id in held]
        return max([self.position().scene, *drawn])

    def _window(self) -> list[Scene]:
        if self.plan is None:
            return []
        first = max(self.acked.scene, 1)
        return self.plan.scenes[first - 1 : first + 1]

    def next_to_build(self) -> Scene | None:
        return next((s for s in self._window() if s.id not in self.committed), None)

    def next_to_script(self) -> Scene | None:
        return next((s for s in self._window() if s.id not in self.scripts), None)

    def statuses(self) -> tuple[list[SceneStatus], str | None]:
        if self.plan is None:
            return [], None
        rows: list[SceneStatus] = []
        for position, scene in enumerate(self.plan.scenes, start=1):
            if position < self.acked.scene:
                status = "done"
            elif scene.id in self.built:
                status = "built"
            elif scene.id in self.committed:
                status = "building"
            else:
                status = "planned"
            rows.append(SceneStatus(id=scene.id, title=scene.title, status=status))
        if self.route is not None:
            written = {row.id: row for row in rows}
            rows = [
                written.get(e.idea)
                or SceneStatus(id=e.idea, title=self.titles[e.idea], status="planned")
                for e in self.route
                if e.depth != "skip"
            ]
        shown = self.scene_at(self.acked.scene)
        return rows, None if shown is None else shown.id


NO_PLAN = (
    "There is no lesson plan yet. Teach from the subject and the starting-from line in words, "
    "one idea at a time, and write no tags."
)
LESSON_DONE = (
    "This was the last scene and it is done: close the lesson in a few sentences, and keep "
    "talking about whatever the learner raises. Write no tags."
)


def lesson_block(state: LessonState) -> str:
    plan = state.plan
    if plan is None:
        return NO_PLAN
    titles = [f"{n}. {scene.title}" for n, scene in enumerate(plan.scenes, start=1)]
    return "\n".join([f"Profile: {plan.profile}", "Lesson, in order:", *titles, "", LESSON_DONE])
