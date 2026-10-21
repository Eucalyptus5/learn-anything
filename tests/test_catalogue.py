import json
from typing import get_args

import pytest
from pydantic import ValidationError

from tests.motion_fakes import BFS, CARDS, CUSTOM, DESCENT, DOT, block, prop, spec
from tutor.motion import catalogue
from tutor.motion.catalogue import (
    CATALOGUE,
    CATALOGUE_PATH,
    BlockFamily,
    Catalogue,
    Expanded,
    PatternCard,
    PropSpec,
)
from tutor.motion.check import compile_scene
from tutor.motion.language import SETTING_KEYS, LineError, parse_line, parse_script, parse_tag
from tutor.motion.schema import (
    Declaration,
    DrawTag,
    LiveText,
    Number,
    Problem,
    Readout,
    Ref,
    Script,
    Span,
    StepLine,
    Text,
    Use,
)
from tutor.motion.theme import THEME

FIRST_SLICE = [
    "axes",
    "plot",
    "dial",
    "iterate",
    "point",
    "tangent",
    "label",
    "math",
    "graph",
    "queue",
    "containers",
    "flow",
]
FIRST_MOTIONS = [
    "draw",
    "write",
    "pop",
    "highlight",
    "pulse",
    "walk",
    "turn",
    "visit",
    "enqueue",
    "dequeue",
    "zoom",
    "ghost",
]
FIRST_PATTERNS = ["curve_descent", "graph_search", "stocks_and_flows"]
DROPPED: frozenset[str] = frozenset()

EXCERPT = block(
    "excerpt",
    "text",
    "c = excerpt of @r1",
    props=DOT,
    live_drawable=True,
    settings=[spec("of", "source", kinds=["lines"], required=True)],
)
WITH_EXCERPT = CARDS.model_copy(update={"blocks": {**CARDS.blocks, "excerpt": EXCERPT}})
CATALOGUES = [CATALOGUE, CARDS, WITH_EXCERPT]


def script(text: str) -> Script:
    parsed = parse_script(text)
    assert isinstance(parsed, Script), parsed
    return parsed


def test_the_shipped_catalogue_holds_the_first_slice() -> None:
    library = [kind for kind, card in CATALOGUE.blocks.items() if not card.experimental]
    assert [kind for kind in FIRST_SLICE if kind not in library] == []
    assert [kind for kind, card in CATALOGUE.blocks.items() if card.experimental] == ["custom"]
    assert [verb for verb in FIRST_MOTIONS if verb not in CATALOGUE.motions] == []
    assert [name for name in FIRST_PATTERNS if name not in CATALOGUE.patterns] == []
    assert not CATALOGUE.blocks["custom"].approved
    assert CATALOGUE.drafts is False
    assert CATALOGUE_PATH.read_bytes().isascii()


def test_every_first_slice_card_is_approved() -> None:
    cards = {**CATALOGUE.blocks, **CATALOGUE.motions, **CATALOGUE.patterns}
    names = [*FIRST_SLICE, *FIRST_MOTIONS, *FIRST_PATTERNS]
    assert [name for name in names if not cards[name].approved and name not in DROPPED] == []
    assert not any(cards[name].approved for name in DROPPED)


@pytest.mark.parametrize("cards", CATALOGUES, ids=["shipped", "test", "live-only"])
def test_every_card_example_and_template_parses(cards: Catalogue) -> None:
    for kind, card in cards.blocks.items():
        if card.live_only:
            tag = parse_tag("draw " + card.example)
            assert isinstance(tag, DrawTag), (kind, tag)
            assert tag.declaration.kind == kind
        else:
            line = parse_line(card.example)
            assert isinstance(line, Declaration), (kind, line)
            assert line.kind == kind
    for verb, card in cards.motions.items():
        step = parse_line(card.example)
        assert isinstance(step, StepLine), (verb, step)
        assert verb in [m.verb for stage in step.stages for m in stage]
    for name, card in cards.patterns.items():
        use = parse_line(card.example)
        assert isinstance(use, Use), (name, use)
        assert use.pattern == name
        for text in card.lines:
            assert isinstance(parse_line(text), Declaration), (name, text)
        for beat, text in card.beats.items():
            step = parse_line(f"step 1: {text}")
            assert isinstance(step, StepLine), (name, beat, step)
            assert len(step.stages) == 1


@pytest.mark.parametrize("cards", CATALOGUES[:2], ids=["shipped", "test"])
def test_every_card_key_is_a_grammar_key_and_every_motion_fits_its_kinds(cards: Catalogue) -> None:
    for card in cards.blocks.values():
        assert {s.key for s in card.settings} <= SETTING_KEYS, card.kind
        if card.value is not None:
            assert card.value.key == "value"
    for card in cards.motions.values():
        assert set(card.applies) <= set(cards.blocks), card.verb
        for move in card.moves:
            if move.target != "prop":
                continue
            for kind in card.applies:
                props = [p.name for p in cards.blocks[kind].props]
                assert move.prop in props, (card.verb, kind, move.prop)


def test_an_unapproved_entry_is_absent_until_drafts_are_allowed() -> None:
    plot = CARDS.blocks["plot"].model_copy(update={"approved": False})
    cards = CARDS.model_copy(update={"blocks": {**CARDS.blocks, "plot": plot}})
    assert cards.block("plot") is None
    assert cards.with_drafts().block("plot") == plot
    assert cards.drafts is False
    assert not any(line.startswith("block plot") for line in cards.index_lines())
    assert any(line.startswith("block plot") for line in cards.with_drafts().index_lines())
    assert CARDS.block("plot") is not None


def test_the_index_is_one_line_per_approved_entry() -> None:
    lines = CARDS.index_lines()
    blocks = sum(not card.experimental for card in CARDS.blocks.values())
    assert len(lines) == blocks + len(CARDS.motions) + len(CARDS.patterns)
    for line in lines:
        assert "\n" not in line
        assert len(line) <= 200
        assert line.split(" ", 1)[0] in ("block", "motion", "pattern")
    point = next(line for line in lines if line.startswith("block point "))
    assert "on (required)" in point
    assert "at (required)" in point
    assert "attaches: on" in point
    plot = next(line for line in lines if line.startswith("block plot "))
    assert "attaches" not in plot
    kinds = [line.split(" ")[1] for line in lines if line.startswith("block ")]
    order = list(CARDS.families)
    assert kinds == sorted(kinds, key=lambda kind: (order.index(CARDS.blocks[kind].family), kind))
    assert kinds != sorted(kinds)
    assert lines[0].startswith("block ")
    assert lines[-1].startswith("pattern ")


def test_an_experimental_card_is_hidden_until_custom_pieces_are_offered() -> None:
    for approved in (True, False):
        custom = CUSTOM.model_copy(update={"approved": approved})
        cards = CARDS.model_copy(update={"blocks": {**CARDS.blocks, "custom": custom}})
        for hidden in (cards, cards.with_drafts()):
            assert hidden.block("custom") is None
            assert hidden.docs("custom").startswith("no card named custom")
            assert not any("custom" in line for line in hidden.index_lines())
        offered = cards.with_drafts().with_custom()
        assert offered.custom and not cards.custom
        assert offered.block("custom") == custom
        assert offered.docs("custom") == f"{custom.card}\n\nExample: {custom.example}"
        assert any(line.startswith("block custom ") for line in offered.index_lines())
        assert (cards.with_custom().block("custom") is None) is not approved
    assert CATALOGUE.with_drafts().block("custom") is None
    assert CATALOGUE.with_drafts().with_custom().block("custom") == CATALOGUE.blocks["custom"]


def test_an_index_line_over_the_cap_is_cut_with_an_ellipsis() -> None:
    long = CARDS.blocks["axes"].model_copy(update={"summary": "a" * 100})
    many = [spec(key, "text") for key in ("label", "below", "beside", "left", "right", "align")]
    long = long.model_copy(update={"settings": [*long.settings, *many]})
    cards = CARDS.model_copy(update={"blocks": {**CARDS.blocks, "axes": long}})
    line = next(line for line in cards.index_lines() if line.startswith("block axes "))
    assert len(line) == 200
    assert line.endswith("...")


def test_a_live_only_card_is_absent_from_the_index_and_docs() -> None:
    assert isinstance(parse_line(EXCERPT.example), LineError)
    assert EXCERPT.live_only
    assert not CARDS.blocks["point"].live_only
    assert WITH_EXCERPT.block("excerpt") == EXCERPT
    assert not any("excerpt" in line for line in WITH_EXCERPT.index_lines())
    assert "no card" in WITH_EXCERPT.docs("excerpt")
    assert "excerpt" not in WITH_EXCERPT.docs("excerp")
    with pytest.raises(ValidationError):
        spec("body", "source", kinds=["file"])
    assert spec("body", "source", kinds=["path", "lines"]).kinds == ["path", "lines"]


def test_a_number_prop_needs_a_range() -> None:
    built = prop("drawn", 0.0)
    assert (built.low, built.high) == (0.0, 1.0)
    assert prop("visited", []).low is None
    with pytest.raises(ValidationError):
        PropSpec(name="drawn", value=0.0)
    with pytest.raises(ValidationError):
        PropSpec(name="visited", value=[], low=0.0, high=1.0)


def test_docs_returns_the_card_or_names_the_nearest() -> None:
    plot = CARDS.docs("plot")
    assert plot.startswith("plot: the test card.")
    assert 'f = plot "x^2" on ax' in plot
    assert CARDS.docs("walk").startswith("walk: the test card.")
    assert CARDS.docs("curve_descent").startswith("curve_descent: the test card.")
    nearest = CARDS.docs("plt")
    assert nearest.startswith("no card named plt; the nearest is ")
    assert "plot" in nearest
    assert CARDS.docs("zzqqxx").startswith("no card named zzqqxx; the families are ")
    assert catalogue.docs("axes") == CATALOGUE.docs("axes")
    assert catalogue.index_lines() == CATALOGUE.index_lines()


def test_cards_text_is_every_offered_card_in_index_order() -> None:
    drafts = CATALOGUE.with_drafts()
    kinds = [line.split(" ")[1].rstrip(":") for line in drafts.index_lines()]
    offered = [line.split(" ")[1].rstrip(":") for line in CATALOGUE.index_lines()]
    first = {*FIRST_SLICE, *FIRST_MOTIONS, *FIRST_PATTERNS}

    assert len([kind for kind in kinds if kind in first]) == 27
    assert drafts.cards_text() == "\n\n".join(drafts.docs(kind) for kind in kinds)
    assert CATALOGUE.cards_text() == "\n\n".join(CATALOGUE.docs(kind) for kind in offered)
    plot = CATALOGUE.blocks["plot"].model_copy(update={"approved": False})
    unapproved = CATALOGUE.model_copy(update={"blocks": {**CATALOGUE.blocks, "plot": plot}})
    assert CATALOGUE.docs("plot") not in unapproved.cards_text()


def test_every_family_has_one_gloss() -> None:
    assert list(CATALOGUE.families) == list(get_args(BlockFamily))
    shipped = json.loads(CATALOGUE_PATH.read_text())
    assert next(iter(shipped)) == "families"
    missing = {k: v for k, v in shipped["families"].items() if k != "control"}
    extra = {**shipped["families"], "misc": "anything else"}
    long = {**shipped["families"], "text": "w" * 101}
    for families in (missing, extra, long):
        with pytest.raises(ValidationError):
            Catalogue.model_validate({**shipped, "families": families})
    whole = {**shipped["families"], "text": "w" * 100}
    assert Catalogue.model_validate({**shipped, "families": whole}).families["text"] == "w" * 100


def test_the_index_text_groups_blocks_under_their_family() -> None:
    lines = CATALOGUE.index_text().split("\n")
    assert lines[0] == "family spaces: frames that numbers and positions live in"
    headings = []
    family = None
    for line in lines:
        if line.startswith("family "):
            family = line.split(" ")[1].rstrip(":")
            assert line == f"family {family}: {CATALOGUE.families[family]}"
            headings.append(family)
        elif line.startswith("motion "):
            break
        else:
            assert line.startswith("block ")
            assert line.split(" ")[2].startswith(f"({family})"), line
    assert headings == [f for f in CATALOGUE.families if f in headings]
    assert len(headings) == len(set(headings)) == len(CATALOGUE.families)


def test_index_lines_are_the_index_text_without_headings() -> None:
    for cards in (CATALOGUE, CATALOGUE.with_drafts()):
        lines = cards.index_text().split("\n")
        assert [line for line in lines if not line.startswith("family ")] == cards.index_lines()


def test_a_family_with_no_offered_block_has_no_heading() -> None:
    blocks = {
        kind: card.model_copy(update={"approved": False}) if kind in ("dial", "iterate") else card
        for kind, card in CATALOGUE.blocks.items()
    }
    cards = CATALOGUE.model_copy(update={"blocks": blocks})
    text = cards.index_text()
    assert "family control:" not in text
    assert "family text: " in text
    assert "family control: " in CATALOGUE.index_text()


def test_a_motion_line_that_fits_is_unchanged() -> None:
    line = next(line for line in CATALOGUE.index_lines() if line.startswith("motion dequeue "))
    assert line == "motion dequeue (change): removes the front item of a queue. applies to: queue"


def test_a_long_applies_list_names_what_it_skips() -> None:
    def motion(cards: Catalogue, verb: str) -> str:
        return next(line for line in cards.index_lines() if line.startswith(f"motion {verb} "))

    assert motion(CATALOGUE, "draw") == (
        "motion draw (enter): strokes a block in from nothing. applies to: every block except "
        "body, label, point, math, prose, dial, iterate"
    )
    assert motion(CATALOGUE, "highlight").endswith("applies to: every block except dial, iterate")
    kinds = [line.split(" ")[1] for line in CATALOGUE.index_lines() if line.startswith("block ")]
    draw = CATALOGUE.motions["draw"].model_copy(update={"applies": kinds})
    every = CATALOGUE.model_copy(update={"motions": {**CATALOGUE.motions, "draw": draw}})
    assert motion(every, "draw").endswith("applies to: every block")
    approved = CATALOGUE.blocks["custom"].model_copy(update={"approved": True})
    blocks = {**CATALOGUE.blocks, "custom": approved}
    offered = CATALOGUE.model_copy(update={"blocks": blocks}).with_custom()
    assert offered.block("custom") is not None
    for cards in (CATALOGUE.with_custom(), offered):
        assert "custom" not in motion(cards, "draw").split("applies to: ")[1].split(", ")
    assert "custom" in CATALOGUE.motions["draw"].applies
    highlight = motion(offered, "highlight")
    assert highlight.endswith("applies to: every block except custom, dial, iterate")
    assert "custom" not in CATALOGUE.motions["highlight"].applies


def test_no_index_line_is_cut() -> None:
    for cards in (CATALOGUE, CATALOGUE.with_drafts()):
        assert [line for line in cards.index_lines() if line.endswith("...")] == []


def test_a_pattern_expands_into_ordinary_declarations_and_motions() -> None:
    expanded = CARDS.expand(script(DESCENT))
    assert isinstance(expanded, Expanded)
    names = [declaration.name for declaration, _ in expanded.declarations]
    assert names == ["ax", "f", "lr", "d_xs", "d_k", "d_p", "d_t", "m"]
    found = {declaration.name: (declaration, scope) for declaration, scope in expanded.declarations}
    point, _ = found["d_p"]
    assert {s.key: s.value for s in point.settings} == {
        "on": Ref(name="f"),
        "at": Ref(name="d_xs", index="d_k"),
    }
    assert point.line == 5
    xs, scope = found["d_xs"]
    assert {s.key: s.value for s in xs.settings}["from"] == Number(value=2.6)
    assert scope is not None
    assert scope.instance == "d"
    assert scope.renames["xs"] == "d_xs"
    assert scope.slots["rate"] == Ref(name="lr")
    grad = scope.slots["grad"]
    assert isinstance(grad, Text)
    assert grad.text == "2*x"
    assert found["f"][1] is None
    step = expanded.steps[1]
    assert [[(m.verb, [t.name for t in m.targets]) for m in stage] for stage in step.stages] == [
        [("pop", ["d_p"]), ("sweep", ["d_t"])],
        [("write", ["m"])],
    ]
    walk = expanded.steps[2].stages[0][0]
    assert walk.verb == "walk"
    assert walk.targets == [Ref(name="d_k")]
    assert walk.clause is True


@pytest.mark.parametrize("name", FIRST_PATTERNS)
def test_every_shipped_pattern_expands_into_shipped_blocks_and_motions(name: str) -> None:
    cards = CATALOGUE.with_drafts()
    pattern = cards.patterns[name]
    use = parse_line(pattern.example)
    assert isinstance(use, Use)
    beats = "\n".join(f"step {n}: {beat} {use.name}" for n, beat in enumerate(pattern.beats, 1))
    expanded = cards.expand(script(f"{pattern.example}\n{beats}"))
    assert isinstance(expanded, Expanded), expanded
    kinds = {d.name: d.kind for d, _ in expanded.declarations}
    assert set(kinds.values()) <= set(cards.blocks)
    for step in expanded.steps:
        for motion in step.stages[0]:
            kind = kinds.get(motion.targets[0].name)
            assert kind is None or kind in cards.motions[motion.verb].applies, (name, motion.verb)


CAPTIONED_DESCENT = """ax = axes x -3..3 y -2..2
f = plot "sin(x)" on ax
h = dial 0.3 range 0.05..0.9 live
use pattern curve_descent as d with curve f, grad "cos(x)", start 0.75, rate h
step 1: draw ax
step 2: draw f
step 3: arrive d"""
CAPTIONED_SEARCH = """g = graph nodes [home, shop, park] edges [(home, shop), (home, park)]
use pattern graph_search as s with graph g, start home
step 1: draw g
step 2: arrive s"""
CAPTIONED_JAR = """use pattern stocks_and_flows as w with capacity 60, start 24, inflow 8, outflow 6
step 1: arrive w"""


def checked_labels(text: str) -> dict[str, object]:
    scene, problems = compile_scene(script(text), CATALOGUE, THEME)
    assert scene is not None, problems
    return {o.name: o.settings.get("label") for o in scene.objects}


def test_pattern_blocks_are_captioned() -> None:
    expanded = CATALOGUE.expand(script(CAPTIONED_SEARCH))
    assert isinstance(expanded, Expanded), expanded
    [queue] = [s.value for d, _ in expanded.declarations for s in d.settings if s.key == "label"]
    assert isinstance(queue, Text)
    assert queue.text == "queue"
    assert checked_labels(CAPTIONED_SEARCH)["s_q"] == queue
    descent = checked_labels(CAPTIONED_DESCENT)
    point, tangent = descent["d_p"], descent["d_t"]
    jar = checked_labels(CAPTIONED_JAR)["w_jar"]
    assert isinstance(point, LiveText) and isinstance(tangent, LiveText)
    assert isinstance(jar, LiveText)
    assert point.parts == ["x = ", Readout(name="x", owner="d_p")]
    assert tangent.parts == ["slope ", Readout(name="slope", owner="d_t")]
    assert jar.parts == [
        Readout(name="level", owner="w_jar"),
        " of ",
        Readout(name="capacity", owner="w_jar"),
    ]


def test_each_pattern_card_names_its_captions() -> None:
    cards = {name: card.card for name, card in CATALOGUE.patterns.items()}
    assert "d_p (the point at d_xs[d_k], captioned with its x)" in cards["curve_descent"]
    assert "d_t (the tangent at d_p, captioned with its slope)" in cards["curve_descent"]
    assert "s_q, the queue, captioned queue" in cards["graph_search"]
    assert "w_jar (captioned with its level and capacity)" in cards["stocks_and_flows"]


def test_the_axes_card_says_its_units_are_equal() -> None:
    first = CATALOGUE.blocks["axes"].card.split("\n\n")[0]
    assert first.endswith(
        "x and y units are drawn the same length, so the x and y ranges set the frame's shape,"
        " up to 2:1 wide or tall; past 2:1 the longer range's units are drawn shorter to hold the"
        " frame at 2:1."
    )


def test_a_script_without_uses_expands_to_itself() -> None:
    parsed = script(BFS)
    expanded = CARDS.expand(parsed)
    assert isinstance(expanded, Expanded)
    assert expanded.declarations == [(d, None) for d in parsed.declarations]
    assert expanded.steps == parsed.steps


BAD_USE = """ax = axes x 0..1 y 0..1
f = plot "x" on ax
lr = dial 0.3 range 0.1..0.5 live
{use}
step 1: draw ax"""


@pytest.mark.parametrize(
    ("use", "word"),
    [
        ("use pattern curve_decent as d with curve f", "curve_descent"),
        ('use pattern curve_descent as d with curve f, grad "2*x", start 2.6', "rate"),
        (
            'use pattern curve_descent as d with curve f, grad "2*x", start 2.6, rate lr, speed 3',
            "speed",
        ),
        ("use pattern curve_descent as d with curve f, grad 2, start 2.6, rate lr", "grad"),
    ],
    ids=["unknown_pattern", "missing_slot", "unknown_slot", "slot_type"],
)
def test_a_bad_use_is_a_problem_on_its_line(use: str, word: str) -> None:
    problems = CARDS.expand(script(BAD_USE.format(use=use)))
    assert isinstance(problems, list)
    assert all(isinstance(problem, Problem) for problem in problems)
    first = problems[0]
    assert first.line == 4
    assert first.column == 1
    assert word in first.message
    assert first.example == CARDS.patterns["curve_descent"].example


def test_a_created_name_that_collides_is_a_problem() -> None:
    text = DESCENT.replace("step 1:", "d_p = point on f at 1\nstep 1:", 1)
    problems = CARDS.expand(script(text))
    assert isinstance(problems, list)
    assert "d_p" in problems[0].message
    assert problems[0].code == "name_collision"
    assert problems[0].line == 5


def test_a_stage_that_overflows_once_its_beats_expand_is_a_problem() -> None:
    text = DESCENT.replace("arrive d then write m", "; ".join(["arrive d"] * 5))
    problems = CARDS.expand(script(text))
    assert isinstance(problems, list)
    assert problems[0].code == "stage_full"
    assert problems[0].line == 8


def test_a_created_name_over_the_name_cap_is_a_problem() -> None:
    problems = CARDS.expand(script(DESCENT.replace(" as d with ", f" as {'a' * 30} with ", 1)))
    assert isinstance(problems, list)
    assert problems[0].code == "name_too_long"
    assert problems[0].line == 5


def test_each_expansion_owns_its_declarations_values_and_motions() -> None:
    parsed = script(DESCENT)
    first = CARDS.expand(parsed)
    assert isinstance(first, Expanded)
    pristine = first.model_copy(deep=True)
    for declaration, scope in first.declarations:
        declaration.name = "spoiled"
        if scope is None:
            continue
        for setting in declaration.settings:
            value = setting.value
            if isinstance(value, Number):
                value.value = 99.0
            elif isinstance(value, Span):
                value.high = 99.0
        scope.slots["start"].value = 99.0
    first.steps[1].stages[0][0].targets[0].name = "spoiled"
    first.steps[1].stages[1][0].targets[0].name = "spoiled"
    second = CARDS.expand(parsed)
    assert second == pristine
    assert CARDS.expand(script(DESCENT)) == pristine


def visible_patterns(names: list[str]) -> Catalogue:
    pattern = CARDS.patterns["curve_descent"]
    patterns = {name: pattern.model_copy(update={"name": name}) for name in names}
    return CARDS.model_copy(update={"patterns": patterns})


def test_an_unknown_pattern_message_stays_within_the_problem_cap() -> None:
    names = [f"pattern_{n:02d}_with_a_rather_long_name" for n in range(30)]
    problems = visible_patterns(names).expand(script(BAD_USE.format(use="use pattern qq as d")))
    assert isinstance(problems, list)
    message = problems[0].message
    assert problems[0].code == "unknown_pattern"
    assert len(message) <= 300
    assert message.startswith("there is no pattern qq; the patterns are pattern_00")
    assert message.endswith("...")


def test_an_unknown_pattern_with_none_visible_says_so() -> None:
    problems = visible_patterns([]).expand(script(BAD_USE.format(use="use pattern qq as d")))
    assert isinstance(problems, list)
    assert problems[0].message == "there is no pattern qq; no pattern is available"
    assert problems[0].example == ""


def test_two_uses_under_one_instance_name_collide() -> None:
    use = CARDS.patterns["curve_descent"].example
    problems = CARDS.expand(script(DESCENT.replace("m = math", f"{use}\nm = math", 1)))
    assert isinstance(problems, list)
    assert problems[0].code == "name_collision"


@pytest.mark.parametrize(
    "update",
    [
        {"lines": ["step 1: draw f"]},
        {"beats": {"arrive": "pop p then sweep t"}},
        {"lines": ["curve = dial 0 range 0..1"]},
        {"slots": [*CARDS.patterns["curve_descent"].model_dump()["slots"], spec("body", "source")]},
    ],
    ids=["line", "beat", "slot-name", "source-slot"],
)
def test_a_pattern_card_whose_template_cannot_expand_is_refused(update: dict[str, object]) -> None:
    fields = CARDS.patterns["curve_descent"].model_dump() | update
    with pytest.raises(ValidationError):
        PatternCard.model_validate(fields)
