import hashlib
import json
import logging

import pytest
from pydantic import ValidationError

from tests.fakes import small
from tests.motion_fakes import DESCENT, descent_data
from tutor.lesson import (
    LEADS,
    LESSON_DONE,
    NO_PLAN,
    OPENING_TEXT,
    PUMP_TEXT,
    REPEAT,
    BuiltScene,
    Cursor,
    LessonPlan,
    LessonState,
    RouteEntry,
    Scene,
    ScriptChunk,
    SentCue,
    Step,
    lesson_block,
)
from tutor.motion.language import SCRIPT_MAX_CHARS
from tutor.planner import SceneDraft
from tutor.subject_map import CoreIdea, catch_up_scene, map_view, opening_scene
from tutor.visuals import (
    LessonAck,
    LessonCheckpoint,
    LessonStatePush,
    LessonSynced,
    SceneCue,
    StepCue,
)

TEACH = "The ratio says how much more likely the new policy makes the action."
STEP = {"teach": TEACH, "show": "The ratio axis from 0.5 to 2.0", "ask": ""}
ASKING = {"teach": TEACH, "show": "The clip band at 0.8 and 1.2", "ask": "Where does the band sit?"}
SAY = ["The axes and the bowl.", "The start point and the rule.", "The walk down."]


def built_scene(scene_id: str, say: list[str]) -> BuiltScene:
    return BuiltScene(scene_id=scene_id, version=1, say=say, script=DESCENT, data=descent_data())


def scene(n: int = 1, steps: int = 3) -> dict[str, object]:
    return {
        "id": f"scene-{n}",
        "title": f"Scene {n}",
        "show": "The surrogate against the ratio, epsilon 0.2",
        "steps": [STEP] * (steps - 1) + [ASKING],
    }


def plan(scenes: int = 2) -> dict[str, object]:
    return {
        "profile": "Knows policy gradients.",
        "scenes": [scene(n) for n in range(1, scenes + 1)],
    }


def shaped(*scenes: tuple[int, ...]) -> LessonPlan:
    return LessonPlan.model_validate(
        {
            **plan(len(scenes)),
            "scenes": [
                {**scene(n), "steps": [ASKING if k in asks else STEP for k in range(1, steps + 1)]}
                for n, (steps, *asks) in enumerate(scenes, start=1)
            ],
        }
    )


DIRECTED = shaped((4, 3), (3, 2, 3), (3,))
ASKS_FIRST = shaped((3, 1), (3, 1, 3))


def test_a_plan_validates_with_the_bounds() -> None:
    parsed = LessonPlan.model_validate(plan())
    assert [s.id for s in parsed.scenes] == ["scene-1", "scene-2"]
    assert parsed.scenes[0].steps[2].ask == "Where does the band sit?"
    assert parsed.scenes[0].steps[0].ask == ""
    assert LessonPlan.model_validate(plan(12)).scenes[-1].id == "scene-12"


@pytest.mark.parametrize(
    "body",
    [
        {"profile": "p", "scenes": []},
        {"profile": "p", "scenes": [scene(n) for n in range(1, 26)]},
        {"profile": "p" * 801, "scenes": [scene()]},
        {"profile": "p", "scenes": [scene()], "settled": True},
        {"profile": "p", "scenes": [scene(), scene()]},
        {"scenes": [scene()]},
    ],
)
def test_a_plan_outside_its_bounds_is_rejected(body: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        LessonPlan.model_validate(body)


@pytest.mark.parametrize(
    "body",
    [
        {**scene(), "id": "Scene-1"},
        {**scene(), "id": "s" * 33},
        {**scene(), "title": "t" * 81},
        {**scene(), "show": "s" * 601},
        {**scene(), "steps": [STEP, STEP]},
        {**scene(), "steps": [STEP] * 6},
        {**scene(), "mode": "probe"},
    ],
)
def test_a_scene_outside_its_bounds_is_rejected(body: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Scene.model_validate(body)


@pytest.mark.parametrize(
    "body",
    [
        {"show": "s" * 301, "ask": ""},
        {"show": "s", "ask": "a" * 301},
        {"show": "s", "ask": "", "check": "c"},
        {"ask": ""},
    ],
)
def test_a_step_outside_its_bounds_is_rejected(body: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Step.model_validate(body)


def test_a_step_without_teach_still_loads_and_teach_is_bounded() -> None:
    assert Step.model_validate({"show": "s", "ask": ""}).teach == ""
    with pytest.raises(ValueError):
        Step.model_validate({"teach": "t" * 301, "show": "s"})
    assert list(Step.model_validate(STEP).model_dump()) == [
        "teach",
        "show",
        "ask",
        "kind",
        "idea",
        "expects",
    ]


def test_a_step_carries_an_ask_kind() -> None:
    asking = Step(teach="t", show="s", ask="q", kind="predict", idea="clip", expects=["e"])
    stored = LessonPlan.model_validate(
        {"profile": "p", "scenes": [{**scene(), "steps": [STEP, asking.model_dump(), STEP]}]}
    )
    assert LessonPlan.model_validate_json(stored.model_dump_json()).scenes[0].steps[1] == asking
    schema = json.dumps(Step.model_json_schema(), sort_keys=True).encode()
    assert (
        hashlib.sha256(schema).hexdigest()
        == "1ad718cc2f93cd707d5dea09537ae38dd243156e01a8831e0224f1b7e73bcfca"
    )
    for wrong in [{"kind": "guess"}, {"expects": ["a", "b", "c", "d"]}, {"expects": [""]}]:
        with pytest.raises(ValidationError):
            Step.model_validate({**asking.model_dump(), **wrong})


def test_a_scene_loads_from_heading_or_title_and_stores_title() -> None:
    stored = scene()
    reply = {("heading" if key == "title" else key): value for key, value in stored.items()}
    assert Scene.model_validate(reply) == Scene.model_validate(stored)
    assert Scene.model_validate(reply).title == "Scene 1"
    assert list(Scene.model_validate(reply).model_dump()) == ["id", "title", "show", "steps"]
    assert "heading" in Scene.model_validate(stored).model_dump(by_alias=True)
    assert LessonPlan.model_validate(plan()).scenes[0].title == "Scene 1"
    with pytest.raises(ValueError):
        Scene.model_validate({**reply, "heading": "t" * 81})


def test_the_cursor_starts_at_nothing_and_never_goes_negative() -> None:
    assert Cursor().model_dump() == {"scene": 0, "step": 0}
    with pytest.raises(ValueError):
        Cursor(scene=-1, step=0)
    with pytest.raises(ValueError):
        Cursor(scene=0, step=-1)


def test_a_built_scene_holds_the_checked_data_its_script_and_one_say_line_per_step() -> None:
    data = descent_data()
    built = BuiltScene(scene_id="descent", version=1, say=SAY, script=DESCENT, data=data)

    assert BuiltScene.model_validate_json(built.model_dump_json()) == built
    assert built.say == SAY and built.version == 1 and built.data == data
    good = built.model_dump()
    for body in (
        {**good, "scene_id": "Bad"},
        {**good, "version": 0},
        {**good, "say": SAY[:2]},
        {**good, "say": [*SAY, "The next step down."]},
        {**good, "say": ["a"] * 6},
        {**good, "say": [SAY[0], "", SAY[2]]},
        {**good, "say": [SAY[0], SAY[1], "c" * 121]},
        {**good, "script": ""},
        {**good, "script": "x" * (SCRIPT_MAX_CHARS + 1)},
        {**good, "html": "<p>x</p>"},
        {**good, "steps": SAY},
        {key: value for key, value in good.items() if key != "data"},
        {key: value for key, value in good.items() if key != "version"},
    ):
        with pytest.raises(ValidationError):
            BuiltScene.model_validate(body)


def test_a_built_scene_never_carries_experimental_data() -> None:
    data = descent_data().model_copy(update={"experimental": True})
    with pytest.raises(ValidationError):
        BuiltScene(scene_id="descent", version=1, say=SAY, script=DESCENT, data=data)
    good = built_scene("descent", SAY).model_dump(mode="json")
    with pytest.raises(ValidationError):
        BuiltScene.model_validate({**good, "data": {**good["data"], "experimental": True}})


def test_the_opening_text_is_fixed() -> None:
    assert OPENING_TEXT == "(the lesson begins)" and OPENING_TEXT.isascii()


def test_the_pump_text_is_a_lead() -> None:
    assert PUMP_TEXT == "(the tutor prompts)" and PUMP_TEXT in LEADS


def three_scenes() -> LessonState:
    state = LessonState()
    state.adopt(LessonPlan.model_validate(plan(3)))
    return state


def test_dropping_the_plan_clears_its_scenes_and_route() -> None:
    state = three_scenes()
    first, second, _ = (scene.id for scene in state.plan.scenes)
    state.route = [RouteEntry(idea=first, depth="full")]
    state.mode = "worked"
    state.committed.update({first, second, "kept"})
    state.scripting.add(second)
    state.scripts[first] = [ScriptChunk(step=1, question=False, text="It starts here.")]
    state.scripts["kept"] = []
    state.published.update({first: "Old title", "kept": "Kept title"})
    state.built.update(dict.fromkeys((first, "kept"), built_scene(first, SAY)))

    state.drop_plan()

    assert (state.plan, state.route, state.mode) == (None, None, None)
    assert state.committed == {"kept"} and state.scripting == set()
    assert list(state.scripts) == ["kept"] and list(state.built) == ["kept"]
    assert state.published == {"kept": "Kept title"}
    assert state.scene_at(1) is None


def ack(
    cue_id: int,
    outcome: str = "fired",
    reason: str | None = None,
    scene_id: str | None = "scene-1",
    step: int = 1,
    revision: int = 1,
) -> LessonAck:
    return LessonAck(
        epoch=1,
        barrier=0,
        cue_id=cue_id,
        outcome=outcome,
        reason=reason,
        scene_id=scene_id,
        step=step,
        revision=revision,
    )


def opened() -> LessonState:
    state = three_scenes()
    assert state.scene_tag(1) is None
    state.acknowledge(ack(1))
    return state


def scene_one_open(*asks: int, steps: int = 3) -> LessonState:
    body = [ASKING if n in asks else STEP for n in range(1, steps + 1)]
    state = LessonState()
    state.adopt(
        LessonPlan.model_validate(
            {**plan(3), "scenes": [{**scene(n), "steps": body} for n in range(1, 4)]}
        )
    )
    assert state.scene_tag(1) is None
    state.acknowledge(ack(1))
    return state


def test_a_new_state_has_no_position_until_the_page_opens_a_scene() -> None:
    empty = LessonState()
    assert empty.plan is None and empty.acked == Cursor() and empty.revision == 0
    assert empty.current() is None and empty.statuses() == ([], None)
    assert empty.step_tag(2) == "no_plan" and empty.scene_tag(1) == "no_plan"
    state = three_scenes()
    assert state.acked == Cursor() and state.sent == [] and state.checkpoint is None
    assert state.current().id == "scene-1" and state.next_scene().id == "scene-2"
    assert state.step_tag(2) == "not_open"
    assert state.scene_tag(2) == "not_next"


def test_scene_one_opens_by_its_tag_and_the_cursor_moves_only_on_the_ack() -> None:
    state = three_scenes()
    assert state.scene_tag(1) is None
    assert state.sent == [
        SentCue(1, SceneCue(n=1, scene_id="scene-1"), None, 0, Cursor(scene=1, step=1))
    ]
    assert state.acked == Cursor() and state.position() == Cursor(scene=1, step=1)
    assert state.step_tag(2) is None
    assert state.sent[-1] == SentCue(2, StepCue(n=2), "scene-1", 1, Cursor(scene=1, step=2))
    assert state.acked == Cursor()
    state.acknowledge(ack(1, revision=1))
    assert state.acked == Cursor(scene=1, step=1) and state.revision == 1
    assert [cue.cue_id for cue in state.sent] == [2]
    state.acknowledge(ack(2, step=2, revision=2))
    assert state.acked == Cursor(scene=1, step=2) and state.revision == 2 and state.sent == []


def test_a_step_tag_must_rise_past_what_was_acked_or_sent_and_stay_in_range(caplog) -> None:
    state = scene_one_open()
    with caplog.at_level(logging.INFO, logger="tutor.lesson"):
        assert state.step_tag(1) == REPEAT
        assert state.step_tag(4) == "past_end"
        assert state.step_tag(3) is None
        assert state.step_tag(2) == "not_rising"
        assert state.step_tag(3) == REPEAT
    assert state.acked == Cursor(scene=1, step=1)
    assert [message for message in caplog.messages if message.startswith("step.")] == [
        "step.dropped scene_id=scene-1 n=4 reason=past_end",
        "step.dropped scene_id=scene-1 n=2 reason=not_rising",
    ]


def test_a_step_tag_naming_the_current_step_sends_and_drops_nothing(caplog) -> None:
    state = scene_one_open()
    with caplog.at_level(logging.INFO, logger="tutor.lesson"):
        assert state.step_tag(1) == REPEAT
        assert state.sent == []
        assert state.scene_tag(2) is None
        assert state.step_tag(1) == REPEAT
        assert state.step_tag(3) is None
        assert state.step_tag(3) == REPEAT
        assert [cue.tag for cue in state.sent] == [SceneCue(n=2, scene_id="scene-2"), StepCue(n=3)]
        assert state.step_tag(2) == "not_rising"
    assert state.position() == Cursor(scene=2, step=3)
    assert [message for message in caplog.messages if message.startswith("step.")] == [
        "step.dropped scene_id=scene-2 n=2 reason=not_rising"
    ]


def test_a_step_tag_at_the_cursor_step_with_no_plan_or_no_open_scene_is_still_dropped(
    caplog,
) -> None:
    empty = LessonState()
    empty.acked = Cursor(scene=1, step=1)
    beyond = three_scenes()
    beyond.acked = Cursor(scene=4, step=1)
    with caplog.at_level(logging.INFO, logger="tutor.lesson"):
        assert empty.step_tag(1) == "no_plan"
        assert beyond.step_tag(1) == "not_open"
    assert [message for message in caplog.messages if message.startswith("step.")] == [
        "step.dropped scene_id=None n=1 reason=no_plan",
        "step.dropped scene_id=None n=1 reason=not_open",
    ]


def test_an_asking_step_is_taken_like_any_other_step(caplog) -> None:
    state = scene_one_open(3, steps=4)
    assert state.step_tag(2) is None
    with caplog.at_level(logging.INFO, logger="tutor.lesson"):
        assert state.step_tag(3) is None
        assert state.step_tag(3) == REPEAT
        assert state.step_tag(4) is None
    assert [cue.tag for cue in state.sent] == [StepCue(n=2), StepCue(n=3), StepCue(n=4)]
    assert not any(m.startswith("step.") for m in caplog.messages)


def test_told_the_rest_every_step_past_both_asks_is_accepted(caplog) -> None:
    state = scene_one_open(2, 4, steps=5)
    with caplog.at_level(logging.INFO, logger="tutor.lesson"):
        assert state.step_tag(2) is None
        assert state.step_tag(3) is None
        assert state.step_tag(4) is None
        assert state.step_tag(5) is None
        assert state.position() == Cursor(scene=1, step=5)
        assert state.scene_tag(2) is None
    assert [cue.tag for cue in state.sent] == [
        StepCue(n=2),
        StepCue(n=3),
        StepCue(n=4),
        StepCue(n=5),
        SceneCue(n=2, scene_id="scene-2"),
    ]
    assert state.position() == Cursor(scene=2, step=1)
    assert [m for m in caplog.messages if m.startswith(("step.", "scene."))] == []


def test_a_scene_tag_names_the_next_scene_only(caplog) -> None:
    state = opened()
    with caplog.at_level(logging.INFO, logger="tutor.lesson"):
        assert state.scene_tag(1) == "not_next"
        assert state.scene_tag(3) == "not_next"
        assert state.scene_tag(2) is None
        assert state.sent[-1].tag == SceneCue(n=2, scene_id="scene-2")
        assert state.sent[-1].scene_id == "scene-1"
        assert state.step_tag(1) == REPEAT
        assert state.scene_tag(3) is None
        assert state.scene_tag(4) == "past_end"
    assert "scene.dropped n=4 reason=past_end" in caplog.messages


def test_each_cue_expects_the_acked_revision_plus_the_cues_ahead_of_it() -> None:
    state = scene_one_open()
    assert state.revision == 1
    assert state.step_tag(2) is None and state.step_tag(3) is None and state.scene_tag(2) is None
    assert [cue.revision for cue in state.sent] == [1, 2, 3]
    state.acknowledge(ack(2, step=2, revision=2))
    assert state.step_tag(2) is None
    assert state.sent[-1].scene_id == "scene-2" and state.sent[-1].revision == 4


def pictured() -> LessonState:
    state = LessonState()
    state.opening = opening_scene(small())
    return state


def two_steps_told() -> LessonState:
    state = pictured()
    for n in (1, 2):
        assert state.opening_tag(n) is None
        state.acknowledge(ack(n, scene_id="opening", step=n, revision=n))
    return state


def test_an_opening_ack_moves_the_cursor_to_scene_zero() -> None:
    state = pictured()
    assert len(state.opening.steps) == 3

    assert state.opening_tag(1) is None
    assert state.sent == [
        SentCue(1, SceneCue(n=1, scene_id="opening"), None, 0, Cursor(scene=0, step=1))
    ]
    assert state.acked == Cursor()
    state.acknowledge(ack(1, scene_id="opening", step=1, revision=1))
    assert state.sent == []
    assert state.acked == Cursor(scene=0, step=1)
    assert state.revision == 1

    assert state.opening_tag(2) is None
    assert state.sent == [SentCue(2, StepCue(n=2), "opening", 1, Cursor(scene=0, step=2))]
    state.acknowledge(ack(2, scene_id="opening", step=2, revision=2))
    assert state.sent == []
    assert state.acked == Cursor(scene=0, step=2)
    assert state.revision == 2

    assert state.opening_tag(2) == "not_rising"
    assert state.sent == [] and state.acked == Cursor(scene=0, step=2)


def test_scene_one_is_stamped_from_the_opening() -> None:
    state = two_steps_told()
    state.adopt(LessonPlan.model_validate(plan(3)))

    assert state.scene_tag(1) is None
    (cue,) = state.sent
    assert cue.tag == SceneCue(n=1, scene_id="scene-1")
    assert cue.scene_id == "opening"
    assert cue.revision == 2
    state.acknowledge(ack(3, scene_id="scene-1", step=1, revision=3))
    assert state.acked == Cursor(scene=1, step=1) and state.sent == []
    assert state.opening_tag(3) == "over"
    assert state.sent == []


def test_an_opening_tag_is_refused_outside_its_steps(caplog) -> None:
    state = pictured()
    with caplog.at_level(logging.INFO, logger="tutor.lesson"):
        assert LessonState().opening_tag(1) == "no_opening"
        assert state.opening_tag(4) == "past_end"
        assert state.opening_tag(0) == "not_rising"
        assert state.opening_tag(3) is None
        assert state.opening_tag(3) == "not_rising"
        assert state.opening_tag(1) == "not_rising"
    assert state.sent == [SentCue(1, StepCue(n=3), "opening", 0, Cursor(scene=0, step=3))]
    assert [message for message in caplog.messages if message.startswith("opening.")] == [
        "opening.dropped n=1 reason=no_opening",
        "opening.dropped n=4 reason=past_end",
        "opening.dropped n=0 reason=not_rising",
        "opening.dropped n=3 reason=not_rising",
        "opening.dropped n=1 reason=not_rising",
    ]


def test_scene_one_from_an_untold_opening_is_stamped_from_no_scene() -> None:
    state = pictured()
    state.adopt(LessonPlan.model_validate(plan(3)))

    assert state.scene_tag(1) is None
    assert state.sent[-1].scene_id is None and state.sent[-1].revision == 0


def test_a_sync_and_a_checkpoint_naming_the_opening_keep_scene_zero(caplog) -> None:
    state = two_steps_told()
    with caplog.at_level(logging.INFO, logger="tutor.lesson"):
        state.synced(
            LessonSynced(epoch=1, barrier=1, scene_id="opening", step=2, revision=2, last_cue=2)
        )
        assert state.acked == Cursor(scene=0, step=2) and state.revision == 2
        state.retain(LessonCheckpoint(epoch=1, scene_id="opening", version=1, step=2, revision=2))
        assert state.acked == Cursor(scene=0, step=2) and not state.resync
        state.adopt(LessonPlan.model_validate(plan(3)))
        state.retain(LessonCheckpoint(epoch=1, scene_id="opening", version=1, step=3, revision=3))
        assert state.acked == Cursor(scene=0, step=3) and state.revision == 3
        LessonState().synced(
            LessonSynced(epoch=1, barrier=1, scene_id="opening", step=1, revision=1, last_cue=1)
        )
    assert caplog.messages.count("lesson.unknown_scene scene_id=opening") == 1
    assert state.statuses()[1] is None
    assert [row.id for row in state.statuses()[0]] == ["scene-1", "scene-2", "scene-3"]


def test_dropping_the_plan_keeps_the_opening_and_its_cursor() -> None:
    state = two_steps_told()
    state.adopt(LessonPlan.model_validate(plan(3)))
    state.committed.update({"opening", "scene-1"})
    state.built["opening"] = built_scene("opening", SAY)

    state.drop_plan()

    assert state.opening == opening_scene(small())
    assert state.committed == {"opening"} and list(state.built) == ["opening"]
    assert state.acked == Cursor(scene=0, step=2) and state.revision == 2
    assert state.opening_tag(3) is None


def test_a_dropped_head_takes_every_later_cue_with_it(caplog) -> None:
    state = scene_one_open()
    assert state.step_tag(2) is None and state.step_tag(3) is None and state.scene_tag(2) is None
    with caplog.at_level(logging.INFO, logger="tutor.lesson"):
        state.acknowledge(ack(2, outcome="dropped", reason="range"))
        assert state.sent == [] and state.position() == Cursor(scene=1, step=1)
        state.acknowledge(ack(3, outcome="dropped", reason="stale_revision"))
        state.acknowledge(ack(4, outcome="dropped", reason="stale_revision"))
    assert not any(m.startswith("lesson.ack_unknown") for m in caplog.messages)
    assert state.acked == Cursor(scene=1, step=1) and state.revision == 1 and not state.resync
    assert state.step_tag(2) is None and state.sent[-1].revision == 1


def test_a_failed_cue_waits_for_the_checkpoint_the_page_sends_after_it() -> None:
    state = opened()
    assert not state.resync
    assert state.step_tag(2) is None
    state.acknowledge(ack(2, outcome="failed", reason="runtime"))
    assert state.sent == [] and state.acked == Cursor(scene=1, step=1) and state.resync
    restored = LessonCheckpoint(epoch=1, scene_id="scene-1", version=0, step=1, revision=2)
    state.retain(restored)
    assert state.checkpoint == restored and state.resync
    assert state.acked == Cursor(scene=1, step=1) and state.revision == 2
    older = LessonCheckpoint(epoch=1, scene_id="scene-2", version=0, step=1, revision=1)
    state.retain(older)
    assert state.checkpoint == restored and state.acked == Cursor(scene=1, step=1)
    state.forget()
    assert state.resync
    state.synced(
        LessonSynced(epoch=1, barrier=1, scene_id="scene-1", step=1, revision=2, last_cue=1)
    )
    assert not state.resync and state.acked == Cursor(scene=1, step=1)


def test_a_checkpoint_that_moves_acked_or_the_revision_is_a_restore_and_owes_a_sync() -> None:
    state = opened()
    state.retain(LessonCheckpoint(epoch=1, scene_id="scene-1", version=1, step=1, revision=1))
    assert not state.resync and state.acked == Cursor(scene=1, step=1)
    state.retain(LessonCheckpoint(epoch=1, scene_id="scene-1", version=1, step=1, revision=2))
    assert state.resync and state.revision == 2
    state.synced(
        LessonSynced(epoch=1, barrier=1, scene_id="scene-1", step=1, revision=2, last_cue=1)
    )
    assert not state.resync
    state.retain(LessonCheckpoint(epoch=1, scene_id="scene-2", version=0, step=1, revision=1))
    assert not state.resync and state.acked == Cursor(scene=1, step=1)
    state.retain(LessonCheckpoint(epoch=1, scene_id="scene-1", version=1, step=2, revision=2))
    assert state.resync and state.acked == Cursor(scene=1, step=2)


def test_the_barrier_clears_the_overlay_and_the_page_names_the_position() -> None:
    state = scene_one_open()
    assert state.step_tag(2) is None and state.step_tag(3) is None
    state.acknowledge(ack(2, step=2, revision=2))
    state.acknowledge(ack(3, outcome="dropped", reason="barrier", step=2, revision=2))
    state.synced(
        LessonSynced(epoch=1, barrier=1, scene_id="scene-1", step=2, revision=2, last_cue=2)
    )
    assert state.sent == [] and state.acked == Cursor(scene=1, step=2) and state.revision == 2
    assert state.step_tag(3) is None and state.sent[-1].revision == 2


def test_synced_also_clears_cues_whose_chunk_never_played() -> None:
    state = scene_one_open()
    assert state.step_tag(2) is None and state.step_tag(3) is None
    state.synced(
        LessonSynced(epoch=1, barrier=1, scene_id="scene-1", step=1, revision=1, last_cue=1)
    )
    assert state.sent == [] and state.position() == Cursor(scene=1, step=1)


def test_an_ack_that_matches_no_head_moves_nothing(caplog) -> None:
    state = opened()
    assert state.step_tag(2) is None
    with caplog.at_level(logging.INFO, logger="tutor.lesson"):
        state.acknowledge(ack(9, step=3, revision=5))
        state.acknowledge(ack(2, scene_id="scene-9", step=2, revision=2))
        state.synced(
            LessonSynced(epoch=1, barrier=1, scene_id="scene-9", step=1, revision=4, last_cue=2)
        )
    assert state.acked == Cursor(scene=1, step=1) and state.revision == 1
    assert [cue.cue_id for cue in state.sent] == [2]
    assert "lesson.ack_unknown cue_id=9 outcome=fired" in caplog.messages
    assert caplog.messages.count("lesson.unknown_scene scene_id=scene-9") == 2


def test_forgetting_the_overlay_keeps_the_acked_position() -> None:
    state = opened()
    assert state.step_tag(2) is None
    state.forget()
    assert state.sent == [] and state.acked == Cursor(scene=1, step=1)
    assert state.step_tag(2) is None and state.sent[-1].revision == 1


def test_the_queue_builds_one_scene_ahead_of_the_acked_scene() -> None:
    state = three_scenes()
    assert state.next_to_build().id == "scene-1"
    state.committed.add("scene-1")
    assert state.next_to_build().id == "scene-2"
    state.committed.add("scene-2")
    assert state.next_to_build() is None
    assert state.scene_tag(1) is None and state.scene_tag(2) is None
    assert state.next_to_build() is None
    state.acknowledge(ack(1))
    assert state.next_to_build() is None
    state.acknowledge(ack(2, scene_id="scene-2", step=1, revision=2))
    assert state.next_to_build().id == "scene-3"
    assert LessonState().next_to_build() is None


def test_next_to_script_follows_the_builders_window() -> None:
    script = [ScriptChunk(step=1, question=False, text="One step.")]
    state = three_scenes()
    state.scripting.add("scene-1")
    state.committed.add("scene-1")
    assert state.next_to_script().id == "scene-1"
    state.scripts["scene-1"] = script
    assert state.next_to_script().id == "scene-2"
    state.scripts["scene-2"] = script
    assert state.next_to_script() is None
    assert state.scene_tag(1) is None and state.scene_tag(2) is None
    assert state.next_to_script() is None
    state.acknowledge(ack(1))
    assert state.next_to_script() is None
    state.acknowledge(ack(2, scene_id="scene-2", step=1, revision=2))
    assert state.next_to_script().id == "scene-3"
    state.scripts["scene-3"] = script
    assert state.next_to_script() is None
    assert LessonState().next_to_script() is None


def test_a_scene_whose_script_call_started_is_still_built() -> None:
    state = three_scenes()
    state.committed.add("scene-1")
    state.scripting.update({"scene-1", "scene-2"})
    assert state.next_to_build().id == "scene-2"


def test_statuses_follow_the_acknowledged_position() -> None:
    state = three_scenes()
    rows, current = state.statuses()
    assert [(r.id, r.status) for r in rows] == [
        ("scene-1", "planned"),
        ("scene-2", "planned"),
        ("scene-3", "planned"),
    ]
    assert current is None
    state.committed.add("scene-1")
    assert state.statuses()[0][0].status == "building"
    state.built["scene-1"] = built_scene("scene-1", ["a", "b", "c"])
    assert state.statuses()[0][0].status == "built"
    state.committed.add("scene-2")
    assert state.statuses()[0][1].status == "building"
    assert state.scene_tag(1) is None and state.scene_tag(2) is None
    assert state.statuses()[1] is None
    state.acknowledge(ack(1))
    assert state.statuses()[1] == "scene-1"
    state.acknowledge(ack(2, scene_id="scene-2", step=1, revision=2))
    rows, current = state.statuses()
    assert [r.status for r in rows] == ["done", "building", "planned"] and current == "scene-2"


def test_the_lesson_block_is_no_plan_or_the_close() -> None:
    assert LESSON_DONE == (
        "This was the last scene and it is done: close the lesson, and keep talking about "
        "whatever the learner raises. Write no tags."
    )
    assert lesson_block(LessonState()) == NO_PLAN
    assert "no lesson plan yet" in NO_PLAN and "write no tags" in NO_PLAN and NO_PLAN.isascii()
    close = (
        "Profile: Knows policy gradients.\nLesson, in order:\n1. Scene 1\n2. Scene 2\n"
        f"3. Scene 3\n\n{LESSON_DONE}"
    )
    state = three_scenes()
    blocks = [lesson_block(state)]
    assert state.scene_tag(1) is None and state.step_tag(2) is None
    blocks.append(lesson_block(state))
    state.built["scene-1"] = built_scene("scene-1", ["The axes", "The curve", "The band"])
    assert state.step_tag(3) is None and state.scene_tag(2) is None
    blocks.append(lesson_block(state))
    assert state.scene_tag(3) is None and state.step_tag(2) is None and state.step_tag(3) is None
    assert state.done()
    blocks.append(lesson_block(state))
    assert blocks == [close] * 4 and close.isascii()


def test_done_is_the_last_scenes_last_step() -> None:
    assert not LessonState().done()
    state = LessonState()
    state.adopt(DIRECTED)
    ends = []
    for at in (Cursor(), Cursor(scene=1, step=4), Cursor(scene=3, step=2)):
        state.acked = at
        ends.append(state.done())
    assert ends == [False, False, False]
    assert state.step_tag(3) is None
    assert state.done()


def test_a_question_on_the_next_scenes_first_step_is_pending() -> None:
    state = LessonState()
    state.adopt(ASKS_FIRST)
    first, second = (each.id for each in ASKS_FIRST.scenes)
    assert state.pending() is None
    state.asked.add((first, 1))
    assert state.pending() == 1
    state.acked = Cursor(scene=1, step=3)
    assert state.pending() is None
    state.asked.add((second, 1))
    assert state.pending() == 1


ROUTE = [
    RouteEntry(idea="policy", depth="skip"),
    RouteEntry(idea="returns", depth="skip"),
    RouteEntry(idea="advantage", depth="brief"),
    RouteEntry(idea="ratio", depth="full"),
    RouteEntry(idea="baseline", depth="skip"),
    RouteEntry(idea="clip", depth="full"),
    RouteEntry(idea="trust", depth="brief"),
    RouteEntry(idea="ppo", depth="full"),
]


def idea_scene(idea: str) -> Scene:
    return Scene.model_validate({**scene(), "id": idea, "title": f"Scene on {idea}"})


def routed(*written: str) -> LessonState:
    state = LessonState()
    state.adopt(LessonPlan(profile="Knows policy gradients.", scenes=[idea_scene(written[0])]))
    for idea in written[1:]:
        state.append(idea_scene(idea))
    state.route = list(ROUTE)
    state.titles = {idea.id: idea.title for idea in small().ideas}
    return state


def test_a_new_state_has_no_route() -> None:
    state = LessonState()
    assert state.route is None and state.mode is None
    assert state.predicted == set() and state.titles == {}
    assert state.next_idea() is None


def test_a_later_scene_appends() -> None:
    state = routed("advantage")
    first = state.plan

    state.append(idea_scene("ratio"))

    assert [s.id for s in state.plan.scenes] == ["advantage", "ratio"]
    assert state.plan.profile == "Knows policy gradients."
    assert [s.id for s in first.scenes] == ["advantage"]
    with pytest.raises(ValueError):
        state.append(idea_scene("advantage"))
    assert [s.id for s in state.plan.scenes] == ["advantage", "ratio"]


def test_next_idea_is_the_first_unwritten_idea_the_route_teaches() -> None:
    assert routed("advantage").next_idea() == "ratio"
    assert routed("advantage", "ratio").next_idea() == "clip"
    assert routed("advantage", "ratio", "clip", "trust").next_idea() == "ppo"
    assert routed("advantage", "ratio", "clip", "trust", "ppo").next_idea() is None
    unrouted = routed("advantage")
    unrouted.route = None
    assert unrouted.next_idea() is None


def test_route_rows_fill_the_outline() -> None:
    state = routed("advantage", "ratio")
    state.committed.add("advantage")

    rows, current = state.statuses()

    assert [(r.id, r.title, r.status) for r in rows] == [
        ("advantage", "Scene on advantage", "building"),
        ("ratio", "Scene on ratio", "planned"),
        ("clip", "Clipping the ratio", "planned"),
        ("trust", "Staying in a trust region", "planned"),
        ("ppo", "Proximal policy optimization", "planned"),
    ]
    assert current is None
    state.built["advantage"] = built_scene("advantage", SAY)
    assert state.scene_tag(1) is None and state.scene_tag(2) is None
    state.acknowledge(ack(1, scene_id="advantage"))
    state.acknowledge(ack(2, scene_id="ratio", revision=2))
    rows, current = state.statuses()
    assert [r.status for r in rows] == ["done", "planned", "planned", "planned", "planned"]
    assert current == "ratio"
    state.route = [*ROUTE[:6], RouteEntry(idea="trust", depth="skip"), ROUTE[7]]
    assert [r.id for r in state.statuses()[0]] == ["advantage", "ratio", "clip", "ppo"]


def test_an_outline_title_never_changes_once_published() -> None:
    state = routed("advantage")
    first = [(r.id, r.title) for r in state.statuses()[0]]

    state.append(idea_scene("ratio"))
    state.append(idea_scene("clip"))
    state.route = [*ROUTE[:3], RouteEntry(idea="ppo", depth="full"), *ROUTE[3:7]]
    later = {r.id: r.title for r in state.statuses()[0]}

    assert first[:3] == [
        ("advantage", "Scene on advantage"),
        ("ratio", state.titles["ratio"]),
        ("clip", "Clipping the ratio"),
    ]
    assert all(later[idea] == title for idea, title in first)
    assert list(later) == ["advantage", "ppo", "ratio", "clip", "trust"]


def test_an_outline_title_keeps_its_apostrophe() -> None:
    state = routed("advantage")
    state.titles["ratio"] = "Reading Maya's Result Right"
    state.append(
        Scene.model_validate({**scene(), "id": "clip", "title": "Where Maya's Ratio Stops"})
    )

    titles = {r.id: r.title for r in state.statuses()[0]}
    pushed = LessonStatePush(scenes=state.statuses()[0], current=None).model_dump_json()

    assert titles["ratio"] == "Reading Maya's Result Right"
    assert titles["clip"] == "Where Maya's Ratio Stops"
    assert "Reading Maya's Result Right" in pushed and "Where Maya's Ratio Stops" in pushed
    assert "straight apostrophe" in CoreIdea.model_fields["title"].description
    assert "straight apostrophe" in SceneDraft.model_fields["title"].description


VIEW = map_view(small())


def test_queue_skips_known() -> None:
    state = LessonState()
    assert state.queued == [] and state.used == set()

    assert state.queue("ratio", catch_up_scene(VIEW, "ratio"))
    assert not state.queue("ratio", catch_up_scene(VIEW, "ratio"))
    state.used.add("trust")
    assert not state.queue("trust", catch_up_scene(VIEW, "trust"))
    state.adopt(
        LessonPlan(
            profile="Knows policy gradients.",
            scenes=[idea_scene("clip"), catch_up_scene(VIEW, "advantage")],
        )
    )
    assert not state.queue("advantage", catch_up_scene(VIEW, "advantage"))
    assert state.queue("clip", catch_up_scene(VIEW, "clip"))

    assert [s.id for s in state.queued] == ["ratio-catch-up", "clip-catch-up"]


def test_catch_ups_wait_behind_the_window() -> None:
    script = [ScriptChunk(step=1, question=False, text="One step.")]
    state = LessonState()
    state.queue("ratio", catch_up_scene(VIEW, "ratio"))
    state.queue("trust", catch_up_scene(VIEW, "trust"))

    assert state.next_to_script() is None
    assert state.next_to_build() is None
    state.adopt(LessonPlan.model_validate(plan(3)))
    assert state.next_to_script().id == "scene-1"
    state.scripts["scene-1"] = script
    assert state.next_to_script().id == "scene-2"
    state.scripts["scene-2"] = script
    assert state.next_to_script().id == "ratio-catch-up"
    state.scripts["ratio-catch-up"] = script
    assert state.next_to_script().id == "trust-catch-up"
    state.scripts["trust-catch-up"] = script
    assert state.next_to_script() is None

    assert state.next_to_build().id == "scene-1"
    state.committed.update({"scene-1", "scene-2"})
    assert state.next_to_build().id == "ratio-catch-up"
    state.committed.add("ratio-catch-up")
    assert state.next_to_build().id == "trust-catch-up"
    state.committed.add("trust-catch-up")
    assert state.next_to_build() is None


def test_insert_after_the_cursor() -> None:
    state = routed("clip", "ppo")
    state.queue("ratio", catch_up_scene(VIEW, "ratio"))
    state.acked = Cursor(scene=1, step=3)

    assert state.insert("ratio", catch_up_scene(VIEW, "ratio")) == 2

    assert [s.id for s in state.plan.scenes] == ["clip", "ratio-catch-up", "ppo"]
    assert state.used == {"ratio"} and state.queued == []
    with pytest.raises(ValueError):
        state.insert("ratio", catch_up_scene(VIEW, "ratio"))
    assert [s.id for s in state.plan.scenes] == ["clip", "ratio-catch-up", "ppo"]


def test_insert_before_scene_one_and_unused() -> None:
    state = routed("clip", "ppo")

    assert state.insert("ratio", idea_scene("ratio"), used=False) == 1

    assert [s.id for s in state.plan.scenes] == ["ratio", "clip", "ppo"]
    assert state.used == set()


def test_route_scenes_skip_catch_ups() -> None:
    state = routed("clip", "ppo")
    state.acked = Cursor(scene=1, step=3)
    state.insert("ratio", catch_up_scene(VIEW, "ratio"))
    state.route = [RouteEntry(idea="clip", depth="full"), RouteEntry(idea="ppo", depth="full")]

    assert [s.id for s in state.route_scenes()] == ["clip", "ppo"]
    state.route = None
    assert [s.id for s in state.route_scenes()] == ["clip", "ratio-catch-up", "ppo"]


def test_a_plan_holds_24_scenes() -> None:
    assert len(LessonPlan.model_validate(plan(24)).scenes) == 24
    with pytest.raises(ValidationError):
        LessonPlan.model_validate(plan(25))
    state = LessonState()
    state.adopt(LessonPlan.model_validate(plan(12)))
    state.acked = Cursor(scene=4, step=3)

    assert state.insert("ratio", catch_up_scene(VIEW, "ratio")) == 5

    stored = LessonPlan.model_validate_json(state.plan.model_dump_json())
    assert len(stored.scenes) == 13 and stored.scenes[4].id == "ratio-catch-up"
