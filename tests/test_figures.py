import pytest

from tutor.lesson import Figure, Scene
from tutor.motion.admit import PROBLEM_MAX_CHARS
from tutor.motion.catalogue import CATALOGUE, cut
from tutor.motion.check import compile_scene
from tutor.motion.figures import (
    UNSET_FIGURE,
    allowed_numbers,
    figure_numbers,
    figure_problems,
    show_numbers,
)
from tutor.motion.language import parse_script
from tutor.motion.schema import SceneData, Script
from tutor.motion.theme import THEME
from tutor.said import SCALES


def drawn(*lines: str) -> SceneData:
    names = [line.split(" = ", 1)[0] for line in lines if " dial " not in line]
    verbs = {line.split(" = ", 1)[0]: "write" if " prose " in line else "draw" for line in lines}
    steps = [f"step {n}: {verbs[name]} {name}" for n, name in enumerate(names, start=1)]
    script = parse_script("\n".join([*lines, *steps, ""]))
    assert isinstance(script, Script), script
    scene, problems = compile_scene(script, CATALOGUE, THEME)
    assert scene is not None, [problem.render() for problem in problems]
    return scene


def planned(show: str, *steps: str) -> Scene:
    return Scene.model_validate(
        {
            "id": "ratio",
            "heading": "A scene",
            "show": show,
            "steps": [{"teach": "A line.", "show": step} for step in steps],
        }
    )


def test_invented_counts_are_refused() -> None:
    scene = planned(
        "a whole of adults split in two", "sick 2 and healthy 198", "a label", "a highlight"
    )
    allowed = allowed_numbers([], scene)
    problems = figure_problems(drawn("t = part_bar items [(s, 20), (h, 180)]"), allowed)
    assert len(problems) == 1
    assert "t shows 20, 180" in problems[0]


def test_a_list_past_the_problem_cut_still_says_a_figure_was_refused() -> None:
    cells = [str(100000 + n) for n in range(42)]
    assert len(", ".join(cells)) > PROBLEM_MAX_CHARS
    rows = [cells[n : n + 6] for n in range(0, 42, 6)]
    body = ", ".join(f"({', '.join(row)})" for row in rows)
    head = ", ".join(f'"c{n}"' for n in range(6))
    [problem] = figure_problems(drawn(f"t = table items [({head}), {body}]"), frozenset())
    assert UNSET_FIGURE in cut(problem, PROBLEM_MAX_CHARS)


def test_true_counts_on_a_table_pass() -> None:
    allowed = frozenset({2.0, 198.0})
    scene = drawn('t = table items [("group", "count"), (sick, 2), (healthy, 198)]')
    assert figure_problems(scene, allowed) == []


def test_scales_and_each_are_not_figures() -> None:
    allowed = frozenset({80.0, 40.0, 10.0})
    assert figure_problems(drawn("t = bars items [(a, 80), (b, 40)] range 0..120"), allowed) == []
    crowd = "t = pictogram items [(a, 80), (b, 40)] by 2"
    assert figure_problems(drawn(crowd), allowed) == []


def test_number_words_count() -> None:
    allowed = frozenset({4.0, 80.0})
    table = drawn('t = table items [("price", "cups"), (four, eighty)]')
    assert figure_problems(table, allowed) == []
    shown = figure_problems(drawn('t = bars items [(a, 80)] label "sixty cups"'), allowed)
    assert ["60" in problem for problem in shown] == [True]
    assert figure_problems(drawn('t = bars items [(a, 80)] label "one cup"'), allowed) == []


def test_an_arrays_items_leave_the_check_and_its_label_does_not() -> None:
    assert figure_problems(drawn("t = array items [3, 9, 27]"), frozenset({1.0})) == []
    events = 't = timeline items [(1947, "first 3 cells"), (1971, "a 4 bit chip")]'
    assert figure_problems(drawn(events), frozenset({1.0})) == []
    [problem] = figure_problems(drawn('t = array items [3, 9, 27] label "12 slots"'), frozenset())
    assert "t shows 12;" in problem


def test_the_digit_one_and_a_table_word_are_stated_but_zero_is_not() -> None:
    allowed = frozenset({5.0})
    table = drawn('t = table items [("a", "b"), (1, five), (0, 5)]')
    assert ["t shows 1;" in problem for problem in figure_problems(table, allowed)] == [True]
    other = drawn('t = table items [("a", "b"), (five, six)]')
    assert ["t shows 6;" in problem for problem in figure_problems(other, allowed)] == [True]


@pytest.mark.parametrize(
    ("line", "shows"),
    [
        ('t = venn nodes [a, b] items [(a, 12), ((a, b), 5), (b, "9 pets")]', "5, 9, 12"),
        ('t = pie items [(a, 3), (b, 4)] label "seven slices"', "3, 4, 7"),
        ("t = funnel items [(a, 30), (b, 4)]", "4, 30"),
        ("t = gauge reads 7 range 0..10", "7"),
        ('t = part_bar items [(a, 12), (b, 30, "?")] of "48 pets"', "12, 30, 48"),
        ('t = bars items [(a, 2.5)] label "1,000 cups"', "2.5, 1000"),
    ],
)
def test_the_amounts_a_data_block_states(line: str, shows: str) -> None:
    [problem] = figure_problems(drawn(line), frozenset({99.0}))
    assert f"t shows {shows};" in problem


@pytest.mark.parametrize(
    "line",
    [
        "t = histogram x 4.5..8 items [12, 74, 236]",
        "t = atom Na protons 11 neutrons 12 shells [2, 8, 1]",
        't = particle_box items [(a, 0), (b, 0)] at 3 rate 2 wall 5 label "a box"',
    ],
)
def test_settings_that_set_a_picture_up_are_not_amounts(line: str) -> None:
    assert figure_problems(drawn(line), frozenset({99.0})) == []


def test_a_balance_states_the_number_it_writes_on_a_box() -> None:
    [problem] = figure_problems(
        drawn("t = balance left [(12, 2), (1, 5)] right [(x, 1, 29), (5, 1)]"), frozenset({99.0})
    )
    assert "t shows 5, 12;" in problem


def test_a_balances_unit_boxes_piles_and_hidden_weights_are_no_amounts() -> None:
    scene = drawn("t = balance left [(x, 1, 4), (1, 3)] right [(1, 7)]")
    assert figure_problems(scene, frozenset({99.0})) == []


def test_a_scatter_dot_is_no_amount_but_its_label_is() -> None:
    scene = drawn(
        "ax = axes x 0..5 y 0..5",
        's = scatter on ax items [(1, 2), (2, 3)] label "2 dots"',
    )
    [problem] = figure_problems(scene, frozenset({99.0}))
    assert "s shows 2;" in problem


def test_a_live_dial_is_no_amount() -> None:
    scene = drawn(
        "k = dial 2 range 0..5",
        't = pictogram items [(saved, k), (spent, "10 - k")] label "{k} left"',
    )
    assert figure_problems(scene, frozenset({99.0})) == []
    needle = drawn("k = dial 2 range 0..5", 't = gauge reads k range 0..10 label "{k} ms"')
    assert figure_problems(needle, frozenset({99.0})) == []


def test_text_on_any_block_counts() -> None:
    scene = drawn("ax = axes x 0..5 y 0..5", 'n = prose "sixty cups"')
    [problem] = figure_problems(scene, frozenset({99.0}))
    assert "n shows 60;" in problem


def test_a_systems_label_counts_and_its_settings_do_not() -> None:
    assert figure_problems(drawn('t = containers capacity 60 level "24"'), frozenset()) == []
    scene = drawn('t = containers capacity 60 level "24" label "12 cups"')
    [problem] = figure_problems(scene, frozenset())
    assert "t shows 12;" in problem


def test_a_layers_number_is_its_bands_height_and_counts() -> None:
    scene = drawn("g = layers items [(soil, 30), (rock, 70)]")
    [problem] = figure_problems(scene, frozenset({2.0, 198.0}))
    assert "g shows 30, 70;" in problem


def test_a_layers_note_is_written_and_counts() -> None:
    scene = drawn('g = layers items [(soil, "30 cm"), rock]')
    [problem] = figure_problems(scene, frozenset({2.0}))
    assert "g shows 30;" in problem


def test_a_layers_true_figures_pass() -> None:
    scene = drawn("g = layers items [(sick, 2), (healthy, 198)]")
    assert figure_problems(scene, frozenset({2.0, 198.0})) == []


def test_a_layers_of_names_states_nothing() -> None:
    earth = 'earth = layers rings items [crust, mantle, (outer_core, "liquid iron"), inner_core]'
    assert figure_problems(drawn(earth), frozenset()) == []
    assert figure_problems(drawn("g = layers items [two, five]"), frozenset()) == []


def test_an_unlabelled_flow_writes_its_rate() -> None:
    scene = drawn('jar = containers capacity 60 level "24"', "f = flow into jar rate 6")
    [problem] = figure_problems(scene, frozenset())
    assert "f shows 6;" in problem


def test_a_labelled_flow_leaves_its_rate_out() -> None:
    jar = 'jar = containers capacity 60 level "24"'
    scene = drawn(jar, 'f = flow into jar rate 6 label "per hour"')
    assert figure_problems(scene, frozenset()) == []
    counted = drawn(jar, 'f = flow into jar rate 6 label "12 per hour"')
    [problem] = figure_problems(counted, frozenset())
    assert "f shows 12;" in problem


def test_a_flow_on_a_dial_states_nothing() -> None:
    scene = drawn(
        'jar = containers capacity 60 level "24"',
        "k = dial 2 range 0..5",
        "f = flow into jar rate k",
    )
    assert figure_problems(scene, frozenset()) == []


def test_a_live_label_on_a_structure_is_no_amount() -> None:
    scene = drawn("k = dial 2 range 0..5", 't = array items [3, 9] label "{k} left"')
    assert figure_problems(scene, frozenset()) == []


def test_allowed_numbers_hold_the_figures_and_every_show_line() -> None:
    figures = [Figure(quantity="demand", at="at four dollars", value=80, unit="cups")]
    scene = planned("bars from 0 to 120", "sick 2", "six healthy", "a label")
    assert allowed_numbers(figures, scene) == {80.0, 120.0, 2.0, 6.0}


def test_figure_numbers_read_digits_and_words() -> None:
    assert figure_numbers("$1,000 at 7.5% and 12x") == {1000.0, 7.5}
    assert figure_numbers("twenty-five of a hundred") == {25.0, 100.0}
    assert figure_numbers("half a cup, one cup, zero cups, 0 cups") == {0.5}
    assert figure_numbers("one hundred") == {100.0}
    assert figure_numbers("x2 and 1st and two-sided") == frozenset()


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("four hundred twenty parts per million of carbon dioxide", {420.0}),
        ("parts per million", set()),
        ("two per hundred", {2.0}),
        ("420 parts per million", {420.0}),
        ("TWO PER HUNDRED", {2.0}),
        ("Parts Per\nMillion", set()),
        ("ten per million a hundred years ago", {10.0, 100.0}),
        ("four hundred twenty parts per million and thirty degrees", {420.0, 30.0}),
        ("parts per million and two hundred years ago it was less", {200.0}),
        ("per hundred and twenty", {20.0}),
    ],
)
def test_a_bare_scale_word_after_per_is_a_unit(text: str, numbers: set[float]) -> None:
    assert figure_numbers(text) == numbers


@pytest.mark.parametrize("scale", SCALES)
def test_every_scale_word_after_per_is_a_unit(scale: str) -> None:
    assert figure_numbers(f"per {scale}") == frozenset()


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("per 100,000", {100000.0}),
        ("per one million", {1000000.0}),
        ("two million people", {2000000.0}),
        ("a million", {1000000.0}),
        ("ten out of a thousand", {10.0, 1000.0}),
        ("twenty-five of a hundred", {25.0, 100.0}),
        ("per hundred thousand", {100000.0}),
        ("per hundred-thousand", {100000.0}),
        ("per hundred twenty", {120.0}),
        ("super million", {1000000.0}),
    ],
)
def test_a_scale_word_that_says_how_many_stays_a_number(text: str, numbers: set[float]) -> None:
    assert figure_numbers(text) == numbers


def test_show_numbers_drop_an_n_to_m_span() -> None:
    assert show_numbers("gauge with needle at 9 of 0 to 10") == {9.0}
    assert show_numbers("a number_line from $0 to $8, tick at $4") == {4.0}
    assert show_numbers("zero to ten") == frozenset()
    assert show_numbers("point 3") == {3.0}


def test_show_numbers_read_a_per_million_line_as_its_quantity() -> None:
    assert show_numbers("gauge with needle at four hundred twenty parts per million") == {420.0}
