import pytest
from pydantic import TypeAdapter, ValidationError

from tutor.motion.schema import (
    Declaration,
    Motion,
    Number,
    Ref,
    Script,
    Seq,
    SetTag,
    StepLine,
    Tag,
    Text,
)

TAG = TypeAdapter(Tag)


def stage(size: int) -> list[Motion]:
    return [Motion(verb="draw", targets=[Ref(name="f")]) for _ in range(size)]


def test_a_number_is_finite() -> None:
    for bad in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValidationError):
            Number(value=bad)


def test_a_name_is_a_short_identifier() -> None:
    assert Ref(name="x_k2", index="k").index == "k"

    for bad in ("2x", "a-b", "x" * 33, ""):
        with pytest.raises(ValidationError):
            Ref(name=bad)


def test_every_syntax_model_forbids_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Declaration(name="p", kind="point", colour="red")
    with pytest.raises(ValidationError):
        TAG.validate_python(
            {"kind": "set", "dial": "lr", "value": {"kind": "number", "value": 0.9}, "extra": 1}
        )


def test_a_tag_round_trips_through_json_by_its_kind() -> None:
    tag = SetTag(
        dial="v", value=Seq(kind="tuple", items=[Number(value=1), Number(value=2)]), clause=True
    )

    assert TAG.validate_json(TAG.dump_json(tag)) == tag


def test_a_step_is_numbered_one_to_five_with_bounded_stages() -> None:
    assert StepLine(n=5, stages=[stage(1)]).n == 5

    for bad in (
        {"n": 6, "stages": [stage(1)]},
        {"n": 1, "stages": []},
        {"n": 1, "stages": [stage(9)]},
        {"n": 1, "stages": [stage(1)] * 5},
    ):
        with pytest.raises(ValidationError):
            StepLine(**bad)


def test_a_script_holds_one_to_five_steps_and_quoted_text_is_capped() -> None:
    with pytest.raises(ValidationError):
        Script(board=None, keep=None, uses=[], declarations=[], steps=[])
    with pytest.raises(ValidationError):
        Text(text="a" * 401)
