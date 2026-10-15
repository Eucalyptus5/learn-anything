from tests.motion_fakes import AX_BOX, CARDS, FACTS, TINY, box, report
from tutor.motion.catalogue import CATALOGUE
from tutor.motion.check import compile_draft, compile_scene
from tutor.motion.composition import composition_facts, layout_composition_problems
from tutor.motion.language import parse_script
from tutor.motion.report import LabelReport
from tutor.motion.schema import SceneData, Script
from tutor.motion.theme import THEME

BASE = 'ax = axes x -3..3 y 0..9\nf = plot "x^2" on ax\n'
FIRST = "step 1: draw ax; draw f"
LIMITS = THEME.composition
AX = ("axes", "stage", AX_BOX)


def codes(*lines: str, base: str = BASE) -> dict[str, list[str]]:
    script = parse_script(base + "\n".join(lines))
    assert isinstance(script, Script), script
    _, problems = compile_scene(script, CARDS, THEME)
    found: dict[str, list[str]] = {"error": [], "warning": []}
    for problem in problems:
        found[problem.severity].append(problem.code)
    return found


def tiny() -> SceneData:
    script = parse_script(TINY)
    assert isinstance(script, Script), script
    scene, problems = compile_scene(script, CARDS, THEME)
    assert scene is not None, problems
    return scene


def test_two_new_major_objects_in_one_step_is_an_error() -> None:
    assert "one_idea" in codes('m = math "a"', "step 1: draw ax; draw f; write m")["error"]
    assert "one_idea" not in codes('m = math "a"', FIRST, "step 2: write m")["error"]


def test_more_accent_focus_than_the_limit_at_a_step_end_is_an_error() -> None:
    assert "accent_focus" in codes(FIRST, "step 2: highlight ax; highlight f")["error"]
    assert "accent_focus" not in codes(FIRST, "step 2: highlight f")["error"]


def test_a_step_that_changes_nothing_is_an_error_and_a_flourish_alone_a_warning() -> None:
    assert "no_change" in codes(FIRST, "step 2: draw ax")["error"]
    flourish = codes(FIRST, "step 2: pulse f")
    assert "flourish_only" in flourish["warning"]
    assert "no_change" not in flourish["error"]


def test_turning_a_dial_a_shown_object_reads_is_a_visible_change() -> None:
    found = codes(
        "k = dial 0 range 0..7 by 1 live",
        'xs = iterate from 2.6 next "x - 0.2 * x" count 8',
        "p = point on f at xs[k]",
        "step 1: draw ax; draw f; pop p",
        "step 2: walk k",
    )
    assert "no_change" not in found["error"]


def test_a_long_label_warns_and_a_very_long_one_is_an_error() -> None:
    def labelled(n: int) -> dict[str, list[str]]:
        base = BASE.replace("on ax\n", f'on ax label "{"a" * n}"\n')
        return codes(FIRST, base=base)

    long = labelled(LIMITS.label_chars + 1)
    assert "label_long" in long["warning"]
    assert long["error"] == []
    assert "label_long" in labelled(2 * LIMITS.label_chars + 1)["error"]


def test_a_long_label_set_on_a_subject_warns_and_a_very_long_one_is_an_error() -> None:
    def labelled(n: int) -> dict[str, list[str]]:
        return codes(f's = label "{"a" * n}" on f', FIRST)

    long = labelled(LIMITS.label_chars + 1)
    assert "label_long" in long["warning"]
    assert long["error"] == []
    assert "label_long" in labelled(2 * LIMITS.label_chars + 1)["error"]
    assert "label_long" not in labelled(LIMITS.label_chars)["warning"]


def test_more_objects_in_a_region_than_the_limit_is_an_error() -> None:
    plots = [f'g{i} = plot "x + {i}" on ax' for i in range(LIMITS.objects_per_region)]
    assert "crowded_region" in codes(*plots, "step 1: draw ax")["error"]


def test_a_callout_shown_while_its_subject_is_hidden_warns() -> None:
    head = ["p = point on f at 1", 'c = callout "the minimum" of p', FIRST + "; pop p"]
    shown = codes(*head, "step 2: pop c", "step 3: fade_out p")
    assert "subject_hidden" in shown["warning"]
    never = codes(*head, "step 2: highlight f", "step 3: fade_out p")
    assert "subject_hidden" not in never["warning"]


def test_a_label_set_on_a_hidden_subject_warns_and_a_point_on_one_does_not() -> None:
    head = ['s = label "slope" on f', FIRST]
    shown = codes(*head, "step 2: write s", "step 3: fade_out f")
    assert "subject_hidden" in shown["warning"]
    never = codes(*head, "step 2: highlight f", "step 3: fade_out f")
    assert "subject_hidden" not in never["warning"]
    point = codes("p = point on f at 1", FIRST + "; pop p", "step 2: fade_out f")
    assert "subject_hidden" not in point["warning"]


def test_a_live_dial_nothing_reads_is_an_error() -> None:
    found = codes("lr = dial 0.3 range 0.1..0.9 live", FIRST)
    assert "unused_live" in found["error"]
    assert "unused_live" not in found["warning"]


def test_composition_facts_name_what_each_rule_counts() -> None:
    script = parse_script(FACTS)
    assert isinstance(script, Script), script
    scene, problems = compile_draft(script, CATALOGUE, THEME)
    assert scene is not None, problems
    facts = composition_facts(scene, CATALOGUE, THEME)
    assert facts.entering == [["f", "g"], ["m"]]
    assert facts.focus == [["f"], ["f", "g"]]
    assert facts.counted == {"stage": ["ax", "f", "g"], "side": ["m"]}
    assert facts.unread == ["lr"]


def test_a_busy_step_warns() -> None:
    motions = ["highlight f"] * (LIMITS.moves_per_step + 1)
    stages = " then ".join("; ".join(motions[i : i + 8]) for i in range(0, len(motions), 8))
    assert "busy_step" in codes(FIRST, "step 2: " + stages)["warning"]


def test_crowding_over_one_and_text_under_the_minimum_are_errors() -> None:
    crowded = layout_composition_problems(tiny(), [report(1, {"ax": AX}, crowding=1.1)], THEME)
    assert "crowded" in [p.code for p in crowded if p.severity == "error"]
    small = report(1, {"ax": AX}, smallest=THEME.stage.min_text - 2)
    first = layout_composition_problems(tiny(), [small], THEME)[0]
    assert (first.severity, first.code) == ("error", "text_too_small")
    assert "stage" in first.message
    assert "1 object" in first.message


def test_an_end_with_no_text_is_not_too_small() -> None:
    def found(smallest: float | None) -> list[str]:
        end = report(1, {"ax": AX}, smallest=smallest)
        return [p.code for p in layout_composition_problems(tiny(), [end], THEME)]

    assert "text_too_small" not in found(None)
    assert "text_too_small" in found(THEME.stage.min_text - 2)


def test_a_label_moved_past_the_leader_distance_warns() -> None:
    label = LabelReport(
        owner="p",
        text="start",
        size=30,
        box=box(1300, 200, 80, 34),
        side="right",
        moved=THEME.geometry.leader_distance + 1,
        leader=True,
    )
    shown = {"ax": AX, "f": ("plot", "stage", box(500, 160, 600, 540))}
    shown["p"] = ("point", "stage", box(940, 555, 20, 20))
    found = layout_composition_problems(tiny(), [report(2, shown, labels=[label])], THEME)
    assert [(p.severity, p.code) for p in found] == [("warning", "label_far")]
