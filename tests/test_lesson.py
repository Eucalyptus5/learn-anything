import hashlib
import json
import logging

import pytest
from pydantic import ValidationError

from tests.fakes import small
from tests.motion_fakes import DESCENT, descent_data
from tutor.lesson import (
    LESSON_DONE,
    NO_PLAN,
    OPENING_TEXT,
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
    rerun_conflict,
    splice_rerun,
)
from tutor.motion.language import SCRIPT_MAX_CHARS
from tutor.visuals import LessonAck, LessonCheckpoint, LessonSynced, SceneCue, StepCue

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
        {"profile": "p", "scenes": [scene(n) for n in range(1, 14)]},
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
        == "8499e536d721fe380a666f10263fa10654010e22c054ea7cc1b514733e553c7d"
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


def test_a_rerun_may_not_touch_the_protected_prefix() -> None:
    old = LessonPlan.model_validate(plan(3))
    same = LessonPlan.model_validate(plan(3))
    assert rerun_conflict(old, same, 2) is None
    appended = LessonPlan.model_validate(plan(4))
    assert rerun_conflict(old, appended, 2) is None
    reshaped = LessonPlan.model_validate({**plan(2), "scenes": [scene(1), scene(3)]})
    assert rerun_conflict(old, reshaped, 1) is None
    retitled = plan(3)
    retitled["scenes"][1]["title"] = "Another"
    assert rerun_conflict(old, LessonPlan.model_validate(retitled), 2) == "committed_changed"
    restepped = plan(3)
    restepped["scenes"][0]["steps"][0] = {"show": "Other", "ask": ""}
    assert rerun_conflict(old, LessonPlan.model_validate(restepped), 1) == "committed_changed"
    dropped = LessonPlan.model_validate({**plan(1), "scenes": [scene(1)]})
    assert rerun_conflict(old, dropped, 2) == "committed_removed"
    inserted = LessonPlan.model_validate({**plan(3), "scenes": [scene(9), scene(1), scene(2)]})
    assert rerun_conflict(old, inserted, 1) == "committed_changed"
    assert rerun_conflict(old, inserted, 0) is None


def test_a_splice_puts_the_drawn_scenes_back_from_the_current_plan() -> None:
    old = LessonPlan.model_validate(plan(3))
    reshown = plan(3)
    reshown["scenes"][0]["steps"][1] = {"show": "The ratio axis from 0.5 to 2", "ask": ""}
    reshown["scenes"][1]["show"] = "The surrogate against the ratio"
    reshown["scenes"][2]["title"] = "Retold"
    restored = LessonPlan.model_validate(
        {**plan(3), "scenes": [scene(1), scene(2), reshown["scenes"][2]]}
    )
    assert splice_rerun(old, LessonPlan.model_validate(reshown), 2) == restored
    dropped = LessonPlan.model_validate({**plan(2), "scenes": [scene(1), scene(3)]})
    assert splice_rerun(old, dropped, 2) == old
    inserted = {**plan(3), "scenes": [scene(9), {**scene(1), "title": "Other"}, scene(2)]}
    moved = LessonPlan.model_validate({**plan(3), "scenes": [scene(1), scene(9), scene(2)]})
    assert splice_rerun(old, LessonPlan.model_validate(inserted), 1) == moved


def test_a_splice_keeps_the_reply_tail_and_profile() -> None:
    old = LessonPlan.model_validate(plan(3))
    appended = plan(4)
    appended["scenes"][0]["title"] = "Other"
    longer = LessonPlan.model_validate(plan(4))
    assert splice_rerun(old, LessonPlan.model_validate(appended), 2) == longer
    profile = "Knows the clip, not why it is there."
    reprofiled = {**plan(3), "profile": profile}
    reprofiled["scenes"][0]["show"] = "The surrogate"
    kept = LessonPlan.model_validate({**plan(3), "profile": profile})
    assert splice_rerun(old, LessonPlan.model_validate(reprofiled), 1) == kept


def test_a_splice_past_twelve_scenes_is_invalid() -> None:
    old = LessonPlan.model_validate(plan(2))
    twelve = LessonPlan.model_validate({**plan(), "scenes": [scene(n) for n in range(3, 15)]})
    assert splice_rerun(old, twelve, 2) == "splice_invalid"
    assert splice_rerun(old, twelve, 1) == "splice_invalid"
    ten = LessonPlan.model_validate({**plan(), "scenes": [scene(n) for n in range(3, 13)]})
    assert splice_rerun(old, ten, 2) == LessonPlan.model_validate(plan(12))


def three_scenes() -> LessonState:
    state = LessonState()
    state.adopt(LessonPlan.model_validate(plan(3)))
    return state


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


def test_a_scene_whose_script_call_started_is_protected_but_still_built() -> None:
    state = three_scenes()
    state.committed.add("scene-1")
    state.scripting.update({"scene-1", "scene-2"})
    assert state.protected_count() == 2
    assert state.next_to_build().id == "scene-2"
    state.scripting.add("scene-3")
    assert state.protected_count() == 3
    assert LessonState().protected_count() == 0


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


def test_a_rerun_keeps_the_larger_of_the_prefix_it_was_shown_and_the_live_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fresh = LessonState()
    assert fresh.accept(LessonPlan.model_validate(plan(3)), 0) is None
    assert fresh.plan is not None
    state = three_scenes()
    state.committed.add("scene-1")
    reshaped = LessonPlan.model_validate({**plan(3), "scenes": [scene(1), scene(7), scene(8)]})
    assert state.accept(reshaped, 1) is None and state.plan == reshaped
    assert state.scene_tag(1) is None and state.scene_tag(2) is None
    assert state.protected_count() == 2
    touched = LessonPlan.model_validate({**plan(3), "scenes": [scene(1), scene(9), scene(8)]})
    third = LessonPlan.model_validate({**plan(3), "scenes": [scene(1), scene(7), scene(5)]})
    shorter = LessonPlan.model_validate({**plan(1), "scenes": [scene(1)]})
    crowded = LessonPlan.model_validate({**plan(12), "scenes": [scene(n) for n in range(20, 32)]})
    with caplog.at_level(logging.INFO, logger="tutor.lesson"):
        assert state.accept(touched, 2) is None
        assert [s.id for s in state.plan.scenes] == ["scene-1", "scene-7", "scene-9", "scene-8"]
        state.scripting.add("scene-9")
        assert state.accept(third, 2) is None
        assert [s.id for s in state.plan.scenes] == ["scene-1", "scene-7", "scene-9", "scene-5"]
        state.scripting.clear()
        assert state.accept(shorter, 2) is None
        assert [s.id for s in state.plan.scenes] == ["scene-1", "scene-7"]
        assert state.accept(crowded, 2) == "splice_invalid"
        assert [s.id for s in state.plan.scenes] == ["scene-1", "scene-7"]
    assert [m for m in caplog.messages if m.startswith("lesson.prefix_touched")] == [
        "lesson.prefix_touched reason=committed_changed",
        "lesson.prefix_touched reason=stale_prefix",
        "lesson.prefix_touched reason=committed_removed",
        "lesson.prefix_touched reason=committed_changed",
    ]
    assert state.acked == Cursor()


def test_the_lesson_block_is_no_plan_or_the_close() -> None:
    assert LESSON_DONE == (
        "This was the last scene and it is done: close the lesson in a few sentences, and keep "
        "talking about whatever the learner raises. Write no tags."
    )
    assert lesson_block(LessonState()) == NO_PLAN
    assert "no lesson plan yet" in NO_PLAN and "write no tags" in NO_PLAN and NO_PLAN.isascii()
    close = (
        "Profile: Knows policy gradients.\nLesson, in order:\n1. Scene 1\n2. Scene 2\n"
        f"3. Scene 3\n\n{LESSON_DONE}"
    )
    state = three_scenes()
    blocks = [lesson_block(state)]
    state.opened = True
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


def test_go_ons_are_counted_per_question() -> None:
    state = LessonState()
    first, second = ((each.id, 1) for each in ASKS_FIRST.scenes)
    counted = [state.reask(first), state.reask(first), state.reask(first), state.reask(second)]
    assert counted == [0, 1, 2, 0]
    assert state.reasked == (second, 1)


def test_an_answer_resets_the_count_for_the_same_question() -> None:
    state = LessonState()
    state.adopt(ASKS_FIRST)
    state.asked.add((ASKS_FIRST.scenes[0].id, 1))
    key = state.asking()
    state.reask(key)
    state.reask(key)
    state.answered()
    assert state.asking() == key
    assert state.reask(key) == 0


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
