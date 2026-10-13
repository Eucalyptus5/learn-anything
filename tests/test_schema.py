import pytest
from pydantic import TypeAdapter, ValidationError

from tutor.motion.expr import parse_expr
from tutor.motion.schema import (
    LIST_MAX,
    BoundRef,
    CustomBlock,
    Declaration,
    Dial,
    DialMove,
    ExprValue,
    Motion,
    MotionPlan,
    Number,
    Problem,
    Ref,
    SceneData,
    SceneObject,
    SceneStep,
    Script,
    Seq,
    SetTag,
    Setting,
    SourceRefSlot,
    StepLine,
    Tag,
    Text,
    TexValue,
    Use,
)
from tutor.motion.tex import parse_tex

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


LR = Dial(name="lr", value=0.3, low=0.05, high=0.9, live=True)
DRAWN = Dial(name="f.drawn", value=0.0, low=0.0, high=1.0, owner="f")
PLOT = SceneObject(
    name="f", kind="plot", region="stage", settings={}, props=["f.drawn"], major=True
)


def draw(target: str, dial: str) -> MotionPlan:
    return MotionPlan(
        verb="draw",
        family="enter",
        targets=[target],
        moves=[DialMove(dial=dial, to=1.0)],
        flourish=False,
        fit="theme",
        duration_s=0.9,
        ease="enter",
    )


def scene(**changes: object) -> SceneData:
    fields = {
        "format": "motion/1",
        "board": "full",
        "regions": ["stage"],
        "keep": [],
        "dials": [LR, DRAWN],
        "objects": [PLOT],
        "steps": [SceneStep(n=1, stages=[[draw("f", "f.drawn")]])],
        "snapshots": [{"lr": 0.3, "f.drawn": 0.0}, {"lr": 0.3, "f.drawn": 1.0}],
    }
    return SceneData(**(fields | changes))


def test_scene_data_round_trips_through_json() -> None:
    data = scene()

    assert SceneData.model_validate_json(data.model_dump_json()) == data


def test_an_expression_setting_round_trips_in_scene_data() -> None:
    value = ExprValue(tree=parse_expr("x^2 + 1"), params=["x"])
    plot = SceneObject(
        name="f",
        kind="plot",
        region="stage",
        settings={"value": value},
        props=["f.drawn"],
        major=True,
    )
    data = scene(objects=[plot])

    assert SceneData.model_validate_json(data.model_dump_json()) == data
    assert data.objects[0].settings["value"] == value


def test_a_tex_setting_round_trips_in_scene_data() -> None:
    value = TexValue(tree=parse_tex(r"\frac{\sigma^2}{n} \leq \mathbb{E}\left[ x_k \right]"))
    plot = SceneObject(
        name="f",
        kind="plot",
        region="stage",
        settings={"label": value},
        props=["f.drawn"],
        major=True,
    )
    data = scene(objects=[plot])

    assert SceneData.model_validate_json(data.model_dump_json()) == data
    assert data.objects[0].settings["label"] == value


@pytest.mark.parametrize(
    "changes",
    [
        {"steps": [SceneStep(n=1, stages=[[draw("f", "f.opacity")]])]},
        {"snapshots": [{"lr": 0.3, "f.drawn": 0.0}]},
        {"snapshots": [{"lr": 0.3, "f.drawn": 0.0}, {"lr": 0.3}]},
        {"snapshots": [{"lr": 0.3, "f.drawn": 0.0}, {"lr": 0.3, "f.drawn": 1.0, "k": 0.0}]},
        {"dials": [LR, LR, DRAWN]},
        {"objects": [PLOT.model_copy(update={"region": "side"})]},
        {"objects": [PLOT.model_copy(update={"props": ["f.drawn", "f.shown"]})]},
        {"objects": [PLOT, PLOT]},
        {"dials": [LR, DRAWN.model_copy(update={"owner": "g"})]},
        {"keep": ["g"]},
        {"steps": [SceneStep(n=2, stages=[[draw("f", "f.drawn")]])]},
        {"format": "motion/2"},
    ],
)
def test_scene_data_refuses_what_does_not_add_up(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        scene(**changes)


WAVE = SceneObject(name="w", kind="custom", region="stage", settings={}, props=[], major=True)
PIECE = CustomBlock(name="w", reads=["lr"], size=(4, 2), code="(d) => []")


@pytest.mark.parametrize(
    "bad",
    [
        {"size": (4, 0)},
        {"size": (4, float("inf"))},
        {"code": ""},
        {"code": "x" * 401},
        {"reads": []},
        {"reads": ["lr", "a", "b"]},
        {"name": "2w"},
        {"run": True},
    ],
)
def test_a_custom_piece_is_bounded_text(bad: dict[str, object]) -> None:
    assert (PIECE.kind, PIECE.table) == ("custom", None)
    with pytest.raises(ValidationError):
        CustomBlock.model_validate(PIECE.model_dump() | bad)


@pytest.mark.parametrize(
    "changes",
    [
        {"objects": [PLOT, WAVE], "custom": [PIECE]},
        {"objects": [PLOT, WAVE], "experimental": True},
        {"objects": [PLOT], "custom": [PIECE], "experimental": True},
        {
            "objects": [PLOT, WAVE, WAVE.model_copy(update={"name": "v"})],
            "custom": [PIECE, PIECE.model_copy(update={"name": "v"})],
            "experimental": True,
        },
        {
            "objects": [PLOT, WAVE],
            "custom": [PIECE.model_copy(update={"reads": ["zeta"]})],
            "experimental": True,
        },
    ],
)
def test_scene_data_holds_one_custom_piece_only_when_experimental(
    changes: dict[str, object],
) -> None:
    data = scene(objects=[PLOT, WAVE], custom=[PIECE], experimental=True)
    assert SceneData.model_validate_json(data.model_dump_json()) == data
    assert (scene().experimental, scene().custom) == (False, [])
    with pytest.raises(ValidationError):
        scene(**changes)


@pytest.mark.parametrize("props", [["g.drawn"], ["f.drawn", "f.drawn"]])
def test_an_object_refuses_a_prop_it_does_not_own_or_lists_twice(props: list[str]) -> None:
    with pytest.raises(ValidationError):
        SceneObject(name="f", kind="plot", region="stage", settings={}, props=props, major=True)


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "lr", "value": 0.3, "live": True},
        {"name": "lr", "value": 1.2, "low": 0.0, "high": 1.0},
        {"name": "lr", "value": 0.5, "low": 1.0, "high": 0.0},
        {"name": "v", "value": [1.0], "low": -3.0, "high": 3.0},
        {"name": "v", "value": [1.0, 2.0, 3.0, 4.0], "low": -3.0, "high": 3.0},
        {"name": "v", "value": [1.0, 5.0], "low": -3.0, "high": 3.0},
        {"name": "q", "value": ["a", "b"], "live": True},
        {"name": "q", "value": ["n"] * (LIST_MAX + 1)},
        {"name": "f.drawn", "value": 0.0, "low": 0.0, "high": 1.0, "owner": "f", "live": True},
        {"name": "lr", "value": 0.3, "low": 0.0, "high": 1.0, "by": 0.0},
        {"name": "f..drawn", "value": 0.0, "low": 0.0, "high": 1.0},
        {"name": "x", "value": 0.5},
        {"name": "v", "value": [1.0, 2.0]},
        {"name": "q", "value": [], "low": 0.0, "high": 1.0},
    ],
)
def test_a_dial_refuses_what_its_range_or_its_kind_rules_out(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Dial(**fields)


def test_a_live_vector_and_a_list_dial_are_valid() -> None:
    assert Dial(name="v", value=[1.0, -2.0], low=-3.0, high=3.0, live=True).live
    assert Dial(name="q", value=["a", "b"]).value == ["a", "b"]
    assert Dial(name="g.visited", value=[], owner="g").value == []


def test_scene_data_refuses_a_bound_source_reference() -> None:
    code = PLOT.model_copy(update={"settings": {"of": BoundRef(id="r1", source="lines")}})
    held = SceneObject.model_validate(code.model_dump())

    assert held.settings["of"] == BoundRef(id="r1", source="lines")
    with pytest.raises(ValidationError):
        scene(objects=[held])
    with pytest.raises(ValidationError):
        BoundRef(id="r1", source="file")


def script_with(
    declarations: tuple[Declaration, ...] = (),
    uses: tuple[Use, ...] = (),
    motion: Motion | None = None,
) -> Script:
    motion = motion or Motion(verb="draw", targets=[Ref(name="f")])
    return Script(
        board=None,
        keep=None,
        uses=list(uses),
        declarations=list(declarations),
        steps=[StepLine(n=1, stages=[[motion]])],
    )


def test_a_script_refuses_a_source_reference_anywhere() -> None:
    slot = SourceRefSlot(id="r1")
    nested = Seq(kind="list", items=[Seq(kind="tuple", items=[Number(value=1), slot])])
    places = [
        {"declarations": (Declaration(name="c", kind="code", value=slot),)},
        {
            "declarations": (
                Declaration(name="p", kind="point", settings=[Setting(key="at", value=slot)]),
            )
        },
        {
            "declarations": (
                Declaration(name="g", kind="graph", settings=[Setting(key="items", value=nested)]),
            )
        },
        {
            "uses": (
                Use(pattern="curve_descent", name="d", slots=[Setting(key="curve", value=slot)]),
            )
        },
        {
            "motion": Motion(
                verb="turn", targets=[Ref(name="lr")], settings=[Setting(key="to", value=slot)]
            )
        },
    ]

    assert script_with().steps[0].n == 1
    for place in places:
        with pytest.raises(ValidationError):
            script_with(**place)


def test_a_problem_renders_like_a_line_error() -> None:
    error = Problem(
        severity="error",
        code="unknown_kind",
        line=3,
        column=5,
        message="no block named plt",
        example='f = plot "x^2" on ax',
    )
    warning = Problem(
        severity="warning", code="label_long", line=2, column=1, message="the label is long"
    )

    assert (
        error.render()
        == 'error, line 3, column 5: no block named plt. Example: f = plot "x^2" on ax'
    )
    assert warning.render() == "warning, line 2, column 1: the label is long"
    with pytest.raises(ValidationError):
        Problem(severity="error", code="Bad-Code", line=1, column=1, message="m")
