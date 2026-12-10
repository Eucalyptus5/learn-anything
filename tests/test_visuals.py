import asyncio
import json
from pathlib import Path
from typing import get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from tests.fakes import FakeConnection, grounded_registry, local_peer, search_result
from tests.motion_fakes import descent_data
from tests.test_transport import FakeChannel
from tutor.direct.board import OUTLINE_GROUP_NAME_CHARS_MAX, TABLE_COLUMNS_MAX
from tutor.transport import Connection
from tutor.visuals import (
    CLIENT_MESSAGE,
    DIRECT_CLIENT_MESSAGE,
    AckReason,
    AppPush,
    Caption,
    ChannelPayload,
    ClientMessage,
    ComposingMessage,
    DiagramClear,
    DiagramPush,
    DirectDrawn,
    DirectNotice,
    DirectOutline,
    DirectPicture,
    DirectScene,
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
    SayMessage,
    SceneCue,
    SceneStatus,
    SourceHighlight,
    StepCue,
    ThemeMessage,
    TurnState,
    UngroundedVisual,
    VisualChannel,
    VisualPayload,
)

_adapter = TypeAdapter(VisualPayload)
_channel_adapter = TypeAdapter(ChannelPayload)
_client_adapter = TypeAdapter(ClientMessage)
DIRECT_STATES = json.loads(
    (Path(__file__).parent / "js" / "fixtures" / "direct_states.json").read_text()
)
SAY = ["The axes and the bowl.", "The start point and the rule.", "The walk down."]


_VALID_SHAPES = [
    {
        "type": "diagram.push",
        "id": "d1",
        "kind": "flowchart",
        "source": "graph TD; A-->B",
        "title": "reader",
    },
    {"type": "diagram.clear"},
    {"type": "source.highlight", "path": "src/pool.py", "start_line": 3, "end_line": 9},
    {"type": "app.push", "id": "a1", "html": "<p>hi</p>", "title": "reader"},
    {"type": "state", "state": "thinking"},
    {"type": "caption", "turn_id": "turn-1", "text": "PPO clips.", "lead_ms": 0},
    {"type": "transcript", "turn_id": "turn-1", "text": "teach me ppo"},
    {
        "type": "lesson.scene",
        "scene_id": "descent",
        "version": 1,
        "data": descent_data().model_dump(mode="json"),
        "say": SAY,
    },
]


def test_diagram_push_round_trips_through_json() -> None:
    push = DiagramPush(id="d1", kind="flowchart", source="graph TD; A-->B", title="reader")

    dumped = push.model_dump(mode="json")

    assert dumped == {
        "type": "diagram.push",
        "id": "d1",
        "kind": "flowchart",
        "source": "graph TD; A-->B",
        "title": "reader",
    }
    restored = _adapter.validate_python(dumped)
    assert isinstance(restored, DiagramPush)
    assert restored == push


def test_unknown_type_is_rejected() -> None:
    with pytest.raises(ValidationError) as excinfo:
        _adapter.validate_python(
            {"type": "diagram.explode", "id": "d1", "kind": "flowchart", "source": "graph TD"}
        )

    assert excinfo.value.errors()[0]["type"] == "union_tag_invalid"


@pytest.mark.parametrize("shape", _VALID_SHAPES, ids=[s["type"] for s in _VALID_SHAPES])
def test_extra_fields_are_rejected(shape: dict[str, object]) -> None:
    assert _channel_adapter.validate_python(shape).type == shape["type"]

    with pytest.raises(ValidationError):
        _channel_adapter.validate_python({**shape, "extra": 1})


def test_a_push_without_a_title_is_rejected() -> None:
    with pytest.raises(ValidationError):
        DiagramPush(id="x", kind="flowchart", source="graph TD; a")
    with pytest.raises(ValidationError):
        AppPush(id="x", html="<p>hi</p>")


def test_a_title_over_eighty_characters_is_rejected() -> None:
    assert len(DiagramPush(id="x", kind="flowchart", source="g", title="t" * 80).title) == 80
    assert len(AppPush(id="x", html="<p>hi</p>", title="t" * 80).title) == 80

    with pytest.raises(ValidationError):
        DiagramPush(id="x", kind="flowchart", source="g", title="t" * 81)
    with pytest.raises(ValidationError):
        AppPush(id="x", html="<p>hi</p>", title="t" * 81)


@pytest.mark.parametrize(
    ("payload", "tag"),
    [
        (TurnState(state="thinking"), "state"),
        (Caption(turn_id="turn-1", text="PPO clips.", lead_ms=1200), "caption"),
        (LearnerText(turn_id="turn-1", text="teach me ppo"), "transcript"),
    ],
    ids=["state", "caption", "transcript"],
)
def test_state_caption_and_transcript_round_trip_through_json(
    payload: TurnState | Caption | LearnerText, tag: str
) -> None:
    dumped = payload.model_dump(mode="json")

    json.dumps(dumped)
    assert dumped["type"] == tag
    restored = _channel_adapter.validate_python(dumped)
    assert type(restored) is type(payload)
    assert restored == payload


def test_an_unknown_state_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TurnState(state="idle")
    with pytest.raises(ValidationError):
        _channel_adapter.validate_python({"type": "state", "state": "thinking", "x": 1})


def test_a_state_carrying_a_phase_is_rejected_as_an_extra_key() -> None:
    with pytest.raises(ValidationError):
        _channel_adapter.validate_python(
            {"type": "state", "state": "thinking", "phase": "teach", "interrupted": False}
        )


def test_caption_and_transcript_are_capped() -> None:
    assert len(Caption(turn_id="turn-1", text="x" * 2000, lead_ms=0).text) == 2000
    assert len(LearnerText(turn_id="turn-1", text="x" * 4000).text) == 4000
    assert len(Caption(turn_id="t" * 32, text="x", lead_ms=0).turn_id) == 32

    with pytest.raises(ValidationError):
        Caption(turn_id="turn-1", text="x" * 2001, lead_ms=0)
    with pytest.raises(ValidationError):
        LearnerText(turn_id="turn-1", text="x" * 4001)
    with pytest.raises(ValidationError):
        Caption(turn_id="t" * 33, text="x", lead_ms=0)
    with pytest.raises(ValidationError):
        LearnerText(turn_id="t" * 33, text="x")


async def test_state_pushes_carry_seq_in_order() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)

    await channel.push(TurnState(state="thinking"))
    await channel.push(Caption(turn_id="turn-1", text="PPO clips.", lead_ms=0))
    await channel.push(
        DiagramPush(id="d1", kind="flowchart", source="graph TD; A-->B", title="reader")
    )

    assert connection.sent == [
        {"type": "state", "state": "thinking", "interrupted": False, "lead_ms": 0, "seq": 1},
        {
            "type": "caption",
            "turn_id": "turn-1",
            "text": "PPO clips.",
            "lead_ms": 0,
            "scene_id": None,
            "seq": 2,
        },
        {
            "type": "diagram.push",
            "id": "d1",
            "kind": "flowchart",
            "source": "graph TD; A-->B",
            "title": "reader",
            "seq": 3,
        },
    ]


def test_a_caption_requires_a_non_negative_lead() -> None:
    assert Caption(turn_id="turn-1", text="x", lead_ms=0).lead_ms == 0
    assert Caption(turn_id="turn-1", text="x", lead_ms=4500).lead_ms == 4500

    with pytest.raises(ValidationError):
        Caption(turn_id="turn-1", text="x")
    with pytest.raises(ValidationError):
        Caption(turn_id="turn-1", text="x", lead_ms=-1)
    with pytest.raises(ValidationError):
        _channel_adapter.validate_python(
            {"type": "caption", "turn_id": "turn-1", "text": "x", "lead_ms": 1.5}
        )


def test_a_caption_names_the_scene_it_opens() -> None:
    plain = Caption(turn_id="turn-1", text="PPO clips.", lead_ms=1200)
    assert plain.model_dump(mode="json") == {
        "type": "caption",
        "turn_id": "turn-1",
        "text": "PPO clips.",
        "lead_ms": 1200,
        "scene_id": None,
    }
    opening = Caption(turn_id="turn-1", text="PPO clips.", lead_ms=1200, scene_id="prior-rates")
    dumped = opening.model_dump(mode="json")
    assert list(dumped) == ["type", "turn_id", "text", "lead_ms", "scene_id"]
    assert dumped["scene_id"] == "prior-rates"
    assert _channel_adapter.validate_python(dumped) == opening
    with pytest.raises(ValidationError):
        Caption(turn_id="turn-1", text="PPO clips.", lead_ms=1200, scene_id="Bad Id")
    with pytest.raises(ValidationError):
        _channel_adapter.validate_python({**dumped, "scene_id": "Bad Id"})


def test_a_state_is_not_interrupted_unless_said_so() -> None:
    assert TurnState(state="listening").interrupted is False

    dumped = TurnState(state="listening", interrupted=True).model_dump(mode="json")

    assert dumped == {"type": "state", "state": "listening", "interrupted": True, "lead_ms": 0}
    assert _channel_adapter.validate_python(dumped).interrupted is True
    with pytest.raises(ValidationError):
        _channel_adapter.validate_python(
            {"type": "state", "state": "listening", "interrupted": "maybe"}
        )


def test_a_state_waits_no_lead_unless_given_one() -> None:
    assert TurnState(state="listening").lead_ms == 0
    assert TurnState(state="listening", lead_ms=4300).lead_ms == 4300

    with pytest.raises(ValidationError):
        TurnState(state="listening", lead_ms=-1)
    with pytest.raises(ValidationError):
        _channel_adapter.validate_python({"type": "state", "state": "listening", "lead_ms": 1.5})


def test_diagram_kind_outside_the_literal_is_rejected() -> None:
    with pytest.raises(ValidationError):
        DiagramPush(id="d1", kind="gantt", source="gantt", title="reader")


@pytest.mark.parametrize(("start_line", "end_line"), [(10, 3), (0, 3), (1, 0)])
def test_reversed_line_range_is_rejected(start_line: int, end_line: int) -> None:
    assert SourceHighlight(path="a.py", start_line=3, end_line=3).end_line == 3

    with pytest.raises(ValidationError):
        SourceHighlight(path="a.py", start_line=start_line, end_line=end_line)


def test_oversized_source_is_rejected() -> None:
    assert (
        len(DiagramPush(id="d1", kind="sequence", source="x" * 8000, title="reader").source) == 8000
    )
    assert len(AppPush(id="a1", html="x" * 64000, title="reader").html) == 64000
    assert len(DiagramPush(id="i" * 64, kind="sequence", source="x", title="reader").id) == 64
    assert len(SourceHighlight(path="p" * 4096, start_line=1, end_line=1).path) == 4096

    with pytest.raises(ValidationError):
        DiagramPush(id="d1", kind="sequence", source="x" * 8001, title="reader")
    with pytest.raises(ValidationError):
        AppPush(id="a1", html="x" * 64001, title="reader")
    with pytest.raises(ValidationError):
        DiagramPush(id="i" * 65, kind="sequence", source="x", title="reader")
    with pytest.raises(ValidationError):
        SourceHighlight(path="p" * 4097, start_line=1, end_line=1)


async def test_push_sends_the_serialized_payload() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)

    await channel.push(
        DiagramPush(id="d1", kind="flowchart", source="graph TD; A-->B", title="reader")
    )

    assert connection.sent == [
        {
            "type": "diagram.push",
            "id": "d1",
            "kind": "flowchart",
            "source": "graph TD; A-->B",
            "title": "reader",
            "seq": 1,
        }
    ]


async def test_seq_increases_by_one_per_push() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)

    for _ in range(3):
        await channel.push(DiagramClear())

    assert [body["seq"] for body in connection.sent] == [1, 2, 3]


async def test_push_order_is_preserved_on_the_wire() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)
    channel.set_grounding(grounded_registry("t1", "src/pool.py", [3, 4, 5, 6, 7, 8, 9]), "t1")
    payloads: list[VisualPayload] = [
        DiagramPush(id="d1", kind="flowchart", source="graph TD; A-->B", title="reader"),
        SourceHighlight(path="src/pool.py", start_line=3, end_line=9),
        DiagramClear(),
        AppPush(id="a1", html="<p>hi</p>", title="reader"),
    ]

    for payload in payloads:
        await channel.push(payload)

    assert connection.sent == [
        {**payload.model_dump(mode="json"), "seq": seq}
        for seq, payload in enumerate(payloads, start=1)
    ]


async def test_payload_json_is_plain_types() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)
    channel.set_grounding(grounded_registry("t1", "src/pool.py", [3, 4, 5, 6, 7, 8, 9]), "t1")

    await channel.push(
        DiagramPush(id="d1", kind="flowchart", source="graph TD; A-->B", title="reader")
    )
    await channel.push(SourceHighlight(path="src/pool.py", start_line=3, end_line=9))

    for body in connection.sent:
        json.dumps(body)
        assert isinstance(body["seq"], int)
        assert isinstance(body["type"], str)


async def test_cancelling_a_push_reraises() -> None:
    connection = FakeConnection()
    connection.raises = asyncio.CancelledError()
    channel = VisualChannel(connection)

    with pytest.raises(asyncio.CancelledError):
        await channel.push(DiagramClear())


async def test_ungrounded_highlight_raises() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)
    registry = grounded_registry("t1", "src/pool.py", [3, 4, 5, 6, 7, 8, 9])
    channel.set_grounding(registry, "t1")

    with pytest.raises(UngroundedVisual):
        await channel.push(SourceHighlight(path="src/other.py", start_line=3, end_line=3))
    assert connection.sent == []

    fresh_channel = VisualChannel(connection)
    with pytest.raises(UngroundedVisual):
        await fresh_channel.push(SourceHighlight(path="src/pool.py", start_line=3, end_line=9))
    assert connection.sent == []


async def test_grounded_highlight_is_sent() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)
    registry = grounded_registry("t1", "src/pool.py", [3, 4, 5, 6, 7, 8, 9])
    channel.set_grounding(registry, "t1")

    await channel.push(SourceHighlight(path="src/pool.py", start_line=3, end_line=9))

    assert connection.sent == [
        {
            "type": "source.highlight",
            "path": "src/pool.py",
            "start_line": 3,
            "end_line": 9,
            "seq": 1,
        }
    ]

    await channel.push(SourceHighlight(path="./src/pool.py", start_line=3, end_line=9))

    assert connection.sent[1] == {
        "type": "source.highlight",
        "path": "./src/pool.py",
        "start_line": 3,
        "end_line": 9,
        "seq": 2,
    }


async def test_grounding_is_cleared_between_turns() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)
    registry = grounded_registry("t1", "src/pool.py", [3, 4, 5, 6, 7, 8, 9])
    channel.set_grounding(registry, "t1")

    registry.open_turn("t2")
    channel.set_grounding(registry, "t2")

    with pytest.raises(UngroundedVisual):
        await channel.push(SourceHighlight(path="src/pool.py", start_line=3, end_line=9))
    assert connection.sent == []

    other_channel = VisualChannel(connection)
    other_channel.set_grounding(registry, "t1")
    registry.open_turn("t2")
    registry.record("t2", search_result("src/pool.py", [3, 4, 5, 6, 7, 8, 9]))

    with pytest.raises(UngroundedVisual):
        await other_channel.push(SourceHighlight(path="src/pool.py", start_line=3, end_line=9))
    assert connection.sent == []


async def test_every_highlighted_line_must_be_known_to_the_turn() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)
    registry = grounded_registry("t1", "src/pool.py", [3, 4, 6])
    channel.set_grounding(registry, "t1")

    await channel.push(SourceHighlight(path="src/pool.py", start_line=3, end_line=4))
    assert connection.sent == [
        {
            "type": "source.highlight",
            "path": "src/pool.py",
            "start_line": 3,
            "end_line": 4,
            "seq": 1,
        }
    ]

    with pytest.raises(UngroundedVisual) as excinfo:
        await channel.push(SourceHighlight(path="src/pool.py", start_line=3, end_line=6))
    assert connection.sent == [
        {
            "type": "source.highlight",
            "path": "src/pool.py",
            "start_line": 3,
            "end_line": 4,
            "seq": 1,
        }
    ]
    assert str(excinfo.value) == "ungrounded highlight 'src/pool.py':5"


async def test_basename_alias_grounds_a_highlight() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)
    registry = grounded_registry("t1", "src/pool.py", [3])
    channel.set_grounding(registry, "t1")

    await channel.push(SourceHighlight(path="pool.py", start_line=3, end_line=3))

    assert connection.sent == [
        {
            "type": "source.highlight",
            "path": "pool.py",
            "start_line": 3,
            "end_line": 3,
            "seq": 1,
        }
    ]


async def test_diagram_push_ignores_the_grounding_set() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)

    await channel.push(
        DiagramPush(id="d1", kind="flowchart", source="graph TD; A-->B", title="reader")
    )
    await channel.push(DiagramClear())
    await channel.push(AppPush(id="a1", html="<p>hi</p>", title="reader"))

    assert [body["seq"] for body in connection.sent] == [1, 2, 3]


@pytest.mark.parametrize(
    "path",
    [
        "",
        "..",
        "../src/pool.py",
        "/src/pool.py",
        "src/pool.py\n",
        "src/pool.py\x00",
        "././src/pool.py",
        "SRC/pool.py",
    ],
    ids=[
        "empty",
        "dotdot",
        "relative-escape",
        "absolute",
        "trailing-newline",
        "trailing-nul",
        "doubled-dot-slash",
        "uppercase-dir",
    ],
)
async def test_hostile_paths_never_reach_the_wire(path: str) -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)
    registry = grounded_registry("t1", "src/pool.py", [3, 4, 5, 6, 7, 8, 9])
    channel.set_grounding(registry, "t1")

    with pytest.raises(UngroundedVisual):
        await channel.push(SourceHighlight(path=path, start_line=3, end_line=3))
    assert connection.sent == []


async def test_laxly_coerced_lines_are_gated_as_ints() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)
    registry = grounded_registry("t1", "src/pool.py", [3])
    channel.set_grounding(registry, "t1")

    await channel.push(SourceHighlight(path="src/pool.py", start_line="3", end_line=3.0))

    assert connection.sent == [
        {
            "type": "source.highlight",
            "path": "src/pool.py",
            "start_line": 3,
            "end_line": 3,
            "seq": 1,
        }
    ]

    with pytest.raises(UngroundedVisual):
        await channel.push(SourceHighlight(path="src/pool.py", start_line=True, end_line="3"))
    assert connection.sent == [
        {
            "type": "source.highlight",
            "path": "src/pool.py",
            "start_line": 3,
            "end_line": 3,
            "seq": 1,
        }
    ]


def test_client_messages_validate_by_type() -> None:
    say = _client_adapter.validate_python({"type": "say", "text": "why clip"})
    theme = _client_adapter.validate_python({"type": "theme", "theme": "dark"})

    assert isinstance(say, SayMessage)
    assert say.text == "why clip"
    assert isinstance(theme, ThemeMessage)
    assert theme.theme == "dark"


def test_a_say_is_stripped_and_a_blank_one_is_rejected() -> None:
    say = _client_adapter.validate_python({"type": "say", "text": "  why clip  "})

    assert say.text == "why clip"
    with pytest.raises(ValidationError):
        _client_adapter.validate_python({"type": "say", "text": "   "})


def test_a_say_over_the_cap_is_rejected() -> None:
    assert len(_client_adapter.validate_python({"type": "say", "text": "x" * 4000}).text) == 4000
    with pytest.raises(ValidationError):
        _client_adapter.validate_python({"type": "say", "text": "x" * 4001})


def test_an_unknown_client_message_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _client_adapter.validate_python({"type": "shout", "text": "x"})
    with pytest.raises(ValidationError):
        _client_adapter.validate_python({"text": "x"})


def test_extra_keys_on_a_client_message_are_rejected() -> None:
    with pytest.raises(ValidationError):
        _client_adapter.validate_python({"type": "say", "text": "x", "turn_id": "turn-1"})
    with pytest.raises(ValidationError):
        _client_adapter.validate_python({"type": "theme", "theme": "dark", "text": "x"})


def test_a_lesson_scene_carries_data_and_say_lines_and_round_trips() -> None:
    data = descent_data()
    scene = LessonScene(scene_id="descent", version=2, data=data, say=SAY)

    dumped = scene.model_dump(mode="json")
    json.dumps(dumped)

    assert dumped["type"] == "lesson.scene"
    assert _channel_adapter.validate_python(dumped) == scene
    assert scene.data == data and scene.say == SAY
    for update in ({"scene_id": "Descent!"}, {"version": 0}):
        with pytest.raises(ValidationError):
            LessonScene.model_validate({**dumped, **update})
    with pytest.raises(ValidationError):
        LessonScene(scene_id="Descent!", version=2, data=data, say=SAY)
    with pytest.raises(ValidationError):
        LessonScene(scene_id="descent", version=0, data=data, say=SAY)
    with pytest.raises(ValidationError):
        _channel_adapter.validate_python({**dumped, "x": 1})


@pytest.mark.parametrize(
    "scene_id", ["", "Turn-4", "4turn", "a" * 33, "turn 4", "turn_4", "t<b>"], ids=repr
)
def test_a_scene_id_is_a_short_lowercase_token(scene_id: str) -> None:
    data = descent_data()
    with pytest.raises(ValidationError):
        LessonScene(scene_id=scene_id, version=1, data=data, say=SAY)
    assert LessonScene(scene_id="a" * 32, version=1, data=data, say=SAY).scene_id == "a" * 32
    assert LessonScene(scene_id="turn-4", version=1, data=data, say=SAY).scene_id == "turn-4"


def test_the_retired_scene_payloads_are_no_longer_channel_payloads() -> None:
    for body in (
        {"type": "scene.push", "scene_id": "s", "title": "t", "html": "x", "steps": ["a"]},
        {"type": "scene.show", "scene_id": "s", "at": 1},
        {"type": "scene.step", "scene_id": "s", "n": 1, "lead_ms": 0},
    ):
        with pytest.raises(ValidationError):
            _channel_adapter.validate_python(body)


def test_a_ready_report_is_no_longer_a_client_message() -> None:
    with pytest.raises(ValidationError):
        CLIENT_MESSAGE.validate_python(
            {"type": "scene.ready", "scene_id": "descent", "ok": True, "steps": 3, "error": ""}
        )


LESSON_STATE = {
    "type": "lesson.state",
    "scenes": [{"id": "scene-1", "title": "Clipped objective", "status": "building"}],
    "current": "scene-1",
    "wait": None,
}
LESSON_CUE = {
    "type": "lesson.cue",
    "epoch": 1,
    "barrier": 0,
    "cue_id": 3,
    "chunk_id": 7,
    "scene_id": "scene-1",
    "revision": 2,
    "lead_ms": 480,
    "audio_ms": 1650,
    "tag": {"kind": "step", "n": 2},
}
LESSON_ACK = {
    "type": "lesson.ack",
    "epoch": 1,
    "barrier": 0,
    "cue_id": 3,
    "outcome": "fired",
    "reason": None,
    "scene_id": "scene-1",
    "step": 2,
    "revision": 3,
}
LESSON_SYNCED = {
    "type": "lesson.synced",
    "epoch": 1,
    "barrier": 1,
    "scene_id": "scene-1",
    "step": 2,
    "revision": 3,
    "last_cue": 3,
}
LESSON_CHECKPOINT = {
    "type": "lesson.checkpoint",
    "epoch": 1,
    "scene_id": "scene-1",
    "version": 1,
    "step": 2,
    "revision": 3,
}


def without(body: dict[str, object], key: str) -> dict[str, object]:
    return {k: v for k, v in body.items() if k != key}


def test_a_scene_status_is_one_of_four_words() -> None:
    row = SceneStatus(id="scene-1", title="Clipped objective", status="building")
    assert row.model_dump() == {"id": "scene-1", "title": "Clipped objective", "status": "building"}
    for body in (
        {"id": "scene-1", "title": "t", "status": "drawing"},
        {"id": "scene-1", "title": "t", "status": "failed"},
        {"id": "Scene-1", "title": "t", "status": "planned"},
        {"id": "scene-1", "title": "t" * 81, "status": "planned"},
        {"id": "scene-1", "title": "t", "status": "planned", "at": 1},
    ):
        with pytest.raises(ValueError):
            SceneStatus.model_validate(body)


@pytest.mark.parametrize(
    "model, body",
    [
        (LessonStatePush, LESSON_STATE),
        (LessonStatePush, {**LESSON_STATE, "scenes": [], "current": None}),
        (LessonStatePush, {**LESSON_STATE, "wait": "picture"}),
        (LessonAttach, {"type": "lesson.attach", "epoch": 1}),
        (LessonCue, LESSON_CUE),
        (LessonCue, {**LESSON_CUE, "chunk_id": 0}),
        (
            LessonCue,
            {
                **LESSON_CUE,
                "scene_id": None,
                "tag": {"kind": "scene", "n": 1, "scene_id": "scene-1"},
            },
        ),
        (LessonSync, {"type": "lesson.sync", "epoch": 1, "barrier": 1}),
        (LessonAck, LESSON_ACK),
        (LessonAck, {**LESSON_ACK, "outcome": "dropped", "reason": "barrier"}),
        (
            LessonAck,
            {**LESSON_ACK, "outcome": "failed", "reason": "runtime", "scene_id": None, "step": 0},
        ),
        (LessonSynced, LESSON_SYNCED),
        (LessonCheckpoint, LESSON_CHECKPOINT),
        (LessonCheckpoint, {**LESSON_CHECKPOINT, "scene_id": None, "version": 0, "step": 0}),
    ],
)
def test_the_lesson_models_round_trip_through_json(model: type, body: dict[str, object]) -> None:
    assert json.loads(model.model_validate(body).model_dump_json()) == body


def test_lesson_state_wait_is_bounded() -> None:
    scenes = [SceneStatus(id="ratio", title="The ratio", status="building")]
    with pytest.raises(ValidationError):
        LessonStatePush.model_validate({**LESSON_STATE, "wait": "planning"})
    for wait in (None, "map", "start", "picture"):
        state = LessonStatePush(scenes=scenes, current=None, wait=wait)
        assert state.model_dump(mode="json")["wait"] == wait
    assert LessonStatePush(scenes=scenes, current=None).model_dump(mode="json")["wait"] is None


def test_every_ack_reason_is_accepted_on_a_dropped_ack() -> None:
    for reason in get_args(AckReason):
        assert LessonAck.model_validate({**LESSON_ACK, "outcome": "dropped", "reason": reason})


@pytest.mark.parametrize(
    "model, body",
    [
        (LessonStatePush, {**LESSON_STATE, "scenes": LESSON_STATE["scenes"] * 13}),
        (LessonStatePush, {**LESSON_STATE, "current": "Scene-1"}),
        (LessonStatePush, {**LESSON_STATE, "phase": "teach"}),
        (LessonStatePush, without(LESSON_STATE, "current")),
        (LessonAttach, {"type": "lesson.attach", "epoch": 0}),
        (LessonAttach, {"type": "lesson.attach", "epoch": 1, "checkpoint": None}),
        (LessonAttach, {"type": "lesson.attach"}),
        (LessonCue, {**LESSON_CUE, "type": "lesson.position"}),
        (LessonCue, {**LESSON_CUE, "epoch": 0}),
        (LessonCue, {**LESSON_CUE, "barrier": -1}),
        (LessonCue, {**LESSON_CUE, "cue_id": 0}),
        (LessonCue, {**LESSON_CUE, "chunk_id": -1}),
        (LessonCue, {**LESSON_CUE, "scene_id": "Scene-1"}),
        (LessonCue, {**LESSON_CUE, "revision": -1}),
        (LessonCue, {**LESSON_CUE, "lead_ms": -1}),
        (LessonCue, {**LESSON_CUE, "audio_ms": -1}),
        (LessonCue, {**LESSON_CUE, "tag": {"kind": "step", "n": 0}}),
        (LessonCue, {**LESSON_CUE, "tag": {"kind": "step", "n": 6}}),
        (LessonCue, {**LESSON_CUE, "tag": {"kind": "step", "n": 2, "at": 1}}),
        (LessonCue, {**LESSON_CUE, "tag": {"kind": "scene", "n": 0, "scene_id": "scene-1"}}),
        (LessonCue, {**LESSON_CUE, "tag": {"kind": "scene", "n": 25, "scene_id": "scene-1"}}),
        (LessonCue, {**LESSON_CUE, "tag": {"kind": "scene", "n": 1, "scene_id": "Bad"}}),
        (LessonCue, {**LESSON_CUE, "tag": {"kind": "scene", "n": 1}}),
        (LessonCue, {**LESSON_CUE, "tag": {"kind": "set", "n": 1}}),
        (LessonCue, {**LESSON_CUE, "html": "<p>x</p>"}),
        (LessonCue, without(LESSON_CUE, "chunk_id")),
        (LessonCue, without(LESSON_CUE, "scene_id")),
        (LessonSync, {"type": "lesson.sync", "epoch": 0, "barrier": 1}),
        (LessonSync, {"type": "lesson.sync", "epoch": 1, "barrier": 0}),
        (LessonSync, {"type": "lesson.sync", "epoch": 1, "barrier": 1, "cue_id": 1}),
        (LessonAck, {**LESSON_ACK, "type": "lesson.applied"}),
        (LessonAck, {**LESSON_ACK, "epoch": 0}),
        (LessonAck, {**LESSON_ACK, "barrier": -1}),
        (LessonAck, {**LESSON_ACK, "cue_id": 0}),
        (LessonAck, {**LESSON_ACK, "outcome": "applied"}),
        (LessonAck, {**LESSON_ACK, "reason": "barrier"}),
        (LessonAck, {**LESSON_ACK, "outcome": "dropped"}),
        (LessonAck, {**LESSON_ACK, "outcome": "failed", "reason": "late"}),
        (LessonAck, {**LESSON_ACK, "scene_id": "Scene-1"}),
        (LessonAck, {**LESSON_ACK, "step": -1}),
        (LessonAck, {**LESSON_ACK, "revision": -1}),
        (LessonAck, {**LESSON_ACK, "text": "x"}),
        (LessonAck, without(LESSON_ACK, "reason")),
        (LessonSynced, {**LESSON_SYNCED, "epoch": 0}),
        (LessonSynced, {**LESSON_SYNCED, "barrier": 0}),
        (LessonSynced, {**LESSON_SYNCED, "scene_id": "Scene-1"}),
        (LessonSynced, {**LESSON_SYNCED, "step": -1}),
        (LessonSynced, {**LESSON_SYNCED, "revision": -1}),
        (LessonSynced, {**LESSON_SYNCED, "last_cue": -1}),
        (LessonSynced, {**LESSON_SYNCED, "cue_id": 3}),
        (LessonSynced, without(LESSON_SYNCED, "last_cue")),
        (LessonCheckpoint, {**LESSON_CHECKPOINT, "epoch": 0}),
        (LessonCheckpoint, {**LESSON_CHECKPOINT, "scene_id": "Scene-1"}),
        (LessonCheckpoint, {**LESSON_CHECKPOINT, "version": -1}),
        (LessonCheckpoint, {**LESSON_CHECKPOINT, "step": -1}),
        (LessonCheckpoint, {**LESSON_CHECKPOINT, "revision": -1}),
        (LessonCheckpoint, {**LESSON_CHECKPOINT, "dials": {}}),
        (LessonCheckpoint, without(LESSON_CHECKPOINT, "version")),
    ],
)
def test_a_lesson_model_rejects_each_bad_field(model: type, body: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        model.model_validate(body)


def test_a_cue_may_name_scene_24() -> None:
    assert SceneCue(n=24, scene_id="ratio-catch-up").n == 24
    with pytest.raises(ValidationError):
        SceneCue(n=25, scene_id="ratio-catch-up")


OPENING_CUE = LessonCue(
    epoch=1,
    barrier=0,
    cue_id=1,
    chunk_id=1,
    scene_id=None,
    revision=0,
    lead_ms=0,
    audio_ms=900,
    tag=SceneCue(n=1, scene_id="ratio"),
)
STEP_CUE = LessonCue(
    epoch=1,
    barrier=0,
    cue_id=2,
    chunk_id=3,
    scene_id="ratio",
    revision=1,
    lead_ms=640,
    audio_ms=1800,
    tag=StepCue(n=2),
)
PAGE_ACK = {
    "type": "lesson.ack",
    "epoch": 1,
    "barrier": 0,
    "cue_id": 2,
    "outcome": "fired",
    "reason": None,
    "scene_id": "ratio",
    "step": 2,
    "revision": 2,
}
PAGE_SYNCED = {
    "type": "lesson.synced",
    "epoch": 1,
    "barrier": 1,
    "scene_id": "ratio",
    "step": 2,
    "revision": 2,
    "last_cue": 2,
}
PAGE_CHECKPOINT = {
    "type": "lesson.checkpoint",
    "epoch": 1,
    "scene_id": "ratio",
    "version": 0,
    "step": 2,
    "revision": 2,
}


def test_the_lesson_payloads_travel_on_the_channel() -> None:
    state = LessonStatePush(
        scenes=[SceneStatus(id="ratio", title="The ratio", status="building")], current=None
    )
    for payload in (
        LessonAttach(epoch=1),
        OPENING_CUE,
        STEP_CUE,
        LessonSync(epoch=1, barrier=1),
        state,
    ):
        assert _channel_adapter.validate_python(payload.model_dump(mode="json")) == payload
    assert OPENING_CUE.model_dump(mode="json")["tag"] == {
        "kind": "scene",
        "n": 1,
        "scene_id": "ratio",
    }
    assert STEP_CUE.model_dump(mode="json")["tag"] == {"kind": "step", "n": 2}
    assert OPENING_CUE.model_dump(mode="json")["scene_id"] is None


def test_the_page_messages_are_client_messages_and_never_a_say() -> None:
    assert isinstance(CLIENT_MESSAGE.validate_python(PAGE_ACK), LessonAck)
    assert isinstance(CLIENT_MESSAGE.validate_python(PAGE_SYNCED), LessonSynced)
    assert isinstance(CLIENT_MESSAGE.validate_python(PAGE_CHECKPOINT), LessonCheckpoint)
    for body in (PAGE_ACK, PAGE_SYNCED, PAGE_CHECKPOINT):
        with pytest.raises(ValidationError):
            CLIENT_MESSAGE.validate_python({**body, "text": "go on"})


async def test_a_cue_reaches_the_connection_with_its_tag_nested_and_a_seq() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)
    await channel.push(LessonAttach(epoch=1))
    await channel.push(STEP_CUE)
    assert connection.sent == [
        {"type": "lesson.attach", "epoch": 1, "seq": 1},
        {**STEP_CUE.model_dump(mode="json"), "seq": 2},
    ]


def test_push_nowait_sends_a_sync_with_the_next_seq_only_when_it_goes_out() -> None:
    connection = FakeConnection()
    channel = VisualChannel(connection)
    assert channel.push_nowait(LessonSync(epoch=1, barrier=1)) is True
    connection.open = False
    assert channel.push_nowait(LessonSync(epoch=1, barrier=2)) is False
    connection.open = True
    assert channel.push_nowait(LessonSync(epoch=1, barrier=3)) is True
    assert [body["seq"] for body in connection.sent] == [1, 2]
    assert [body["barrier"] for body in connection.sent] == [1, 3]


def wire_order(wire: FakeChannel) -> list[tuple[str, int]]:
    return [(body["type"], body["seq"]) for body in map(json.loads, wire.sent)]


async def reach_the_channel_wait() -> None:
    waited = asyncio.Event()
    asyncio.get_running_loop().call_soon(waited.set)
    await waited.wait()


async def test_a_sync_never_overtakes_a_push_still_waiting_on_the_data_channel() -> None:
    pc = local_peer()
    connection = Connection(pc)
    channel = VisualChannel(connection)
    wire = FakeChannel()
    attaching = asyncio.create_task(channel.push(LessonAttach(epoch=1)))
    await reach_the_channel_wait()

    sync = LessonSync(epoch=1, barrier=1)
    pc.emit("datachannel", wire)
    delivered = channel.push_nowait(sync)
    fallback = asyncio.create_task(channel.push(sync))
    await attaching
    await fallback

    assert wire_order(wire) == [("lesson.attach", 1), ("lesson.sync", 2)]
    assert delivered is False
    await connection.close()


async def test_a_push_cancelled_on_the_channel_wait_releases_its_hold_on_the_sync() -> None:
    pc = local_peer()
    connection = Connection(pc)
    channel = VisualChannel(connection)
    wire = FakeChannel()
    waiting = asyncio.create_task(channel.push(LessonAttach(epoch=1)))
    await reach_the_channel_wait()

    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    pc.emit("datachannel", wire)

    assert channel.push_nowait(LessonSync(epoch=1, barrier=1)) is True
    assert wire_order(wire) == [("lesson.sync", 2)]
    await connection.close()


def test_the_card_carries_its_setup_and_turn() -> None:
    card = QuestionCard(
        label="Question 2",
        setup="Suppose it is one in two.",
        text="Why?",
        hint=True,
        turn_id="turn-4",
        lead_ms=1800,
    )
    dumped = card.model_dump(mode="json")
    assert dumped == {
        "type": "question.card",
        "label": "Question 2",
        "setup": "Suppose it is one in two.",
        "text": "Why?",
        "hint": True,
        "turn_id": "turn-4",
        "lead_ms": 1800,
    }
    assert list(dumped) == ["type", "label", "setup", "text", "hint", "turn_id", "lead_ms"]
    assert QuestionCard().model_dump(mode="json") == {
        "type": "question.card",
        "label": "",
        "setup": "",
        "text": None,
        "hint": False,
        "turn_id": "",
        "lead_ms": 0,
    }
    for refused in (
        {"setup": "x" * 301},
        {"turn_id": "t" * 33},
        {"text": "x" * 301},
        {"text": ""},
        {"label": "x" * 41},
        {"lead_ms": -1},
    ):
        with pytest.raises(ValidationError):
            QuestionCard.model_validate(refused)
    assert len(QuestionCard(text="x" * 300, label="x" * 40).text) == 300
    assert len(QuestionCard(setup="x" * 300, turn_id="t" * 32).setup) == 300
    for payload in (card, QuestionCard()):
        assert _channel_adapter.validate_python(payload.model_dump(mode="json")) == payload
    with pytest.raises(ValidationError):
        _channel_adapter.validate_python({**dumped, "extra": 1})


def test_the_opening_stage_payload() -> None:
    stage = OpeningStage(stage="check", filled=2)
    assert stage.model_dump(mode="json") == {"type": "opening.stage", "stage": "check", "filled": 2}
    assert OpeningStage(stage=None, filled=0).model_dump(mode="json")["stage"] is None
    for refused in ({"stage": "check", "filled": 6}, {"stage": "probing", "filled": 0}):
        with pytest.raises(ValidationError):
            OpeningStage.model_validate(refused)
    assert _channel_adapter.validate_python(stage.model_dump(mode="json")) == stage


def test_the_story_stage_crosses_the_channel() -> None:
    stage = OpeningStage(stage="story", filled=0)
    dumped = stage.model_dump(mode="json")
    assert dumped == {"type": "opening.stage", "stage": "story", "filled": 0}
    assert _channel_adapter.validate_python(dumped) == stage


def test_example_facts_round_trip_and_are_capped() -> None:
    facts = ExampleFacts(facts=["Riverside Clinic", "past year"], lead_ms=2400)
    dumped = facts.model_dump(mode="json")
    assert dumped == {
        "type": "example.facts",
        "facts": ["Riverside Clinic", "past year"],
        "lead_ms": 2400,
    }
    assert list(dumped) == ["type", "facts", "lead_ms"]
    assert _channel_adapter.validate_python(dumped) == facts
    assert ExampleFacts(facts=[]).model_dump(mode="json") == {
        "type": "example.facts",
        "facts": [],
        "lead_ms": 0,
    }
    assert len(ExampleFacts(facts=["x" * 60] * 30).facts) == 30
    for refused in (
        {"facts": ["x"] * 31},
        {"facts": ["x" * 61]},
        {"facts": [""]},
        {"facts": ["x"], "lead_ms": -1},
        {"facts": ["x"], "extra": 1},
        {"lead_ms": 0},
    ):
        with pytest.raises(ValidationError):
            ExampleFacts.model_validate(refused)
        with pytest.raises(ValidationError):
            _channel_adapter.validate_python({"type": "example.facts", **refused})


def test_direct_payloads_round_trip() -> None:
    assert len(DIRECT_STATES) == 8
    for state in DIRECT_STATES:
        outline = DirectOutline.model_validate({"parts": state["parts"]})
        dumped = outline.model_dump(mode="json")
        assert dumped == {
            "type": "direct.outline",
            "parts": state["parts"],
            "lead_ms": 0,
            "settle": False,
        }, state["name"]
        assert _channel_adapter.validate_python(dumped) == outline
        picture = DirectPicture.model_validate({"picture": state["picture"]})
        dumped = picture.model_dump(mode="json")
        assert dumped == {
            "type": "direct.picture",
            "picture": state["picture"],
            "lead_ms": 0,
            "settle": False,
        }, state["name"]
        assert _channel_adapter.validate_python(dumped) == picture
    held = DirectPicture.model_validate({"picture": None, "lead_ms": 640, "settle": True})
    assert held.model_dump(mode="json") == {
        "type": "direct.picture",
        "picture": None,
        "lead_ms": 640,
        "settle": True,
    }
    for kind in ("waiting", "over", "listening", "stopped", None):
        notice = DirectNotice(kind=kind)
        assert notice.model_dump(mode="json") == {"type": "direct.notice", "kind": kind}
        assert _channel_adapter.validate_python(notice.model_dump(mode="json")) == notice
    for refused in ({"kind": "late"}, {}, {"kind": "waiting", "lead_ms": 0}):
        with pytest.raises(ValidationError):
            DirectNotice.model_validate(refused)


def test_direct_payloads_refuse_past_a_limit() -> None:
    by_name = {state["name"]: state for state in DIRECT_STATES}
    twelve = by_name["limits-outline"]["parts"]
    array = by_name["limits-array"]["picture"]
    table = by_name["limits-table"]["picture"]
    chain = by_name["limits-chain"]["picture"]
    assert len(twelve) == 12 and len(twelve[0]["name"]) == 48
    assert len(array["cells"]) == 16 and len(table["header"]) == 6
    assert len(table["rows"]) == 8 and len(chain["steps"]) == 6
    outlines = [
        {"parts": [*twelve, {**twelve[-1], "n": 13}]},
        {"parts": [{**twelve[0], "name": "x" * 49}, *twelve[1:]]},
        {"parts": [{**twelve[0], "name": ""}, *twelve[1:]]},
        {"parts": [{**twelve[0], "group": "g" * (OUTLINE_GROUP_NAME_CHARS_MAX + 1)}]},
        {"parts": [{**part, "group": f"group {part['n'] // 3}"} for part in twelve]},
        {"parts": twelve[1:]},
        {"parts": twelve, "extra": 1},
        {"parts": twelve, "lead_ms": -1},
    ]
    pictures = [
        {"picture": {**array, "cells": [*array["cells"], "7"]}},
        {"picture": {**array, "cells": ["1000003", *array["cells"][1:]]}},
        {"picture": {**array, "cells": [], "arrows": [], "mark": None}},
        {"picture": {**array, "arrows": [{"label": "a", "cell": cell} for cell in (1, 2, 3, 4)]}},
        {"picture": {**array, "arrows": [{"label": "x" * 11, "cell": 1}]}},
        {"picture": {**array, "arrows": [{"label": "left", "cell": 17}]}},
        {"picture": {**array, "mark": 0}},
        {"picture": {**table, "rows": [[*table["rows"][0], "one more"], *table["rows"][1:]]}},
        {"picture": {**table, "rows": [*table["rows"], table["rows"][0]]}},
        {"picture": {**table, "rows": [["x" * 29, *table["rows"][0][1:]]], "mark": None}},
        {"picture": {**table, "header": ["step"], "rows": [], "mark": None}},
        {
            "picture": {
                **table,
                "header": ["step"] * (TABLE_COLUMNS_MAX + 1),
                "rows": [],
                "mark": None,
            }
        },
        {"picture": {**table, "header": ["x" * 15, *table["header"][1:]]}},
        {"picture": {**table, "mark": 0}},
        {"picture": {**chain, "steps": [*chain["steps"], "one more"]}},
        {"picture": {**chain, "steps": ["x" * 91], "mark": None}},
        {"picture": {**chain, "mark": 7}},
        {"picture": array, "extra": 1},
        {"picture": array, "lead_ms": -1},
    ]
    for model, kind, bodies in (
        (DirectOutline, "direct.outline", outlines),
        (DirectPicture, "direct.picture", pictures),
    ):
        for body in bodies:
            with pytest.raises(ValidationError):
                model.model_validate(body)
            with pytest.raises(ValidationError):
                _channel_adapter.validate_python({"type": kind, **body})


def test_direct_scene_payload() -> None:
    data = descent_data()
    for play in (None, 1, 2, 3, 4, 5):
        scene = DirectScene(scene_id="direct-1", version=1, data=data, play=play)
        dumped = scene.model_dump(mode="json")
        json.dumps(dumped)
        assert dumped == {
            "type": "direct.scene",
            "scene_id": "direct-1",
            "version": 1,
            "data": data.model_dump(mode="json"),
            "play": play,
            "lead_ms": 0,
            "settle": False,
        }
        assert _channel_adapter.validate_python(dumped) == scene
    held = {**dumped, "version": 7, "play": None, "lead_ms": 640, "settle": True}
    assert DirectScene.model_validate(held).model_dump(mode="json") == held
    unplayed = {key: value for key, value in dumped.items() if key != "play"}
    refused = [
        unplayed,
        *(
            {**dumped, **update}
            for update in (
                {"play": 0},
                {"play": 6},
                {"version": 0},
                {"scene_id": ""},
                {"lead_ms": -1},
                {"extra": 1},
            )
        ),
    ]
    for body in refused:
        with pytest.raises(ValidationError):
            DirectScene.model_validate(body)
        with pytest.raises(ValidationError):
            _channel_adapter.validate_python(body)


def test_drawn_is_a_client_message() -> None:
    drawn = CLIENT_MESSAGE.validate_python({"type": "direct.drawn", "seq": 8, "ok": True})
    assert drawn == DirectDrawn(seq=8, ok=True)
    assert drawn.model_dump(mode="json") == {"type": "direct.drawn", "seq": 8, "ok": True}
    for refused in (
        {"type": "direct.drawn", "seq": 0, "ok": True},
        {"type": "direct.drawn", "seq": 8},
        {"type": "direct.drawn", "seq": 8, "ok": True, "extra": 1},
    ):
        with pytest.raises(ValidationError):
            CLIENT_MESSAGE.validate_python(refused)


def test_composing_message() -> None:
    body = {"type": "composing", "on": True}
    composing = DIRECT_CLIENT_MESSAGE.validate_python(body)
    assert composing == ComposingMessage(on=True)
    assert composing.model_dump(mode="json") == body
    assert DIRECT_CLIENT_MESSAGE.validate_python({"type": "composing", "on": False}).on is False
    with pytest.raises(ValidationError):
        CLIENT_MESSAGE.validate_python(body)
    for refused in (
        {"type": "composing"},
        {"type": "composing", "on": "true"},
        {"type": "composing", "on": 1},
        {"type": "composing", "on": True, "text": "the left one"},
    ):
        with pytest.raises(ValidationError):
            DIRECT_CLIENT_MESSAGE.validate_python(refused)
    for body in (
        {"type": "say", "text": "the left one"},
        {"type": "theme", "theme": "dark"},
        {"type": "direct.drawn", "seq": 8, "ok": True},
        PAGE_ACK,
        PAGE_SYNCED,
        PAGE_CHECKPOINT,
    ):
        assert DIRECT_CLIENT_MESSAGE.validate_python(body) == CLIENT_MESSAGE.validate_python(body)
