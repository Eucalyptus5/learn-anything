import pytest
from pydantic import TypeAdapter

from tutor.motion.language import LineError
from tutor.motion.tex import (
    MACRO_EXAMPLES,
    MATRIX_MAX,
    SYMBOLS,
    TEX_MAX_CHARS,
    TexAccent,
    TexAtom,
    TexFence,
    TexFont,
    TexFrac,
    TexMatrix,
    TexNode,
    TexRow,
    TexScripts,
    TexSqrt,
    TexSymbol,
    TexText,
    parse_tex,
    plain,
)

NODE = TypeAdapter(TexNode)


def atom(text: str, role: str = "ident") -> TexAtom:
    return TexAtom(text=text, role=role)


def parsed(text: str) -> TexRow:
    result = parse_tex(text)
    assert isinstance(result, TexRow), result
    return result


def test_the_update_rule_parses_into_scripts_greek_and_a_prime() -> None:
    row = parsed(r"x_{k+1} = x_k - \eta f'(x_k)")

    assert row.items[0] == TexScripts(
        base=atom("x"),
        sub=TexRow(items=[atom("k"), atom("+", "op"), atom("1", "number")]),
    )
    assert TexSymbol(name="eta") in row.items
    assert atom("'", "op") in row.items
    assert plain(row) == "x_{k + 1} = x_k - eta f ' ( x_k )"


@pytest.mark.parametrize(
    ("text", "node"),
    [
        (r"\frac{a}{b}", TexFrac),
        (r"\sqrt{2}", TexSqrt),
        (r"\hat{\theta}", TexAccent),
        (r"\vec v", TexAccent),
        (r"\text{mean rate}", TexText),
        (r"\mathbb{E}", TexFont),
        (r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}", TexMatrix),
        (r"\left( \frac{1}{2} \right)", TexFence),
        (r"\sum_{i=1}^{n}", TexScripts),
    ],
)
def test_each_construct_parses_into_its_node(text: str, node: type) -> None:
    assert isinstance(parsed(text).items[0], node)


def test_a_matrix_keeps_its_rows_and_cells() -> None:
    matrix = parsed(r"\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}").items[0]

    assert isinstance(matrix, TexMatrix)
    assert matrix.env == "bmatrix"
    assert [[plain(cell) for cell in row] for row in matrix.rows] == [["1", "0"], ["0", "1"]]


@pytest.mark.parametrize(
    ("text", "words", "example"),
    [
        (r"\farc{a}{b}", r"\farc", r"\frac{a}{b}"),
        (r"\cancel{x}", r"\cancel", None),
        (r"\textbf{x}", r"\textbf", None),
        (r"\text{a {b}}", r"\text", None),
        (r"\text{\alpha}", r"\text", None),
        (r"\begin{array} a \end{array}", "array", None),
        (r"\begin{pmatrix} a \end{bmatrix}", "end", None),
        (r"\mathbb{EE}", r"\mathbb", None),
        (r"\frac{a}{b", "ends", None),
        ("{" * 12 + "x" + "}" * 12, "nest", None),
        ("x" * (TEX_MAX_CHARS + 1), str(TEX_MAX_CHARS), None),
        ("1" * 13, "digits", None),
        ("a" * 121, "120", None),
    ],
)
def test_anything_outside_the_subset_is_a_line_error(
    text: str, words: str, example: str | None
) -> None:
    error = parse_tex(text)

    assert isinstance(error, LineError)
    assert words in error.problem
    if example is not None:
        assert error.example == example
    assert not isinstance(parse_tex(error.example), LineError)


def test_math_of_exactly_the_character_cap_parses() -> None:
    text = (r"\frac{a}{b}" * (TEX_MAX_CHARS // 11)).ljust(TEX_MAX_CHARS, "x")

    assert len(text) == TEX_MAX_CHARS
    assert isinstance(parse_tex(text), TexRow)
    assert isinstance(parse_tex(text + "x"), LineError)


def test_a_matrix_over_the_cap_is_refused() -> None:
    cells = " & ".join(["a"] * (MATRIX_MAX + 1))
    error = parse_tex(rf"\begin{{pmatrix}} {cells} \end{{pmatrix}}")

    assert isinstance(error, LineError)
    assert not isinstance(parse_tex(error.example), LineError)


def test_a_matrix_of_exactly_the_cap_parses() -> None:
    row = " & ".join(["a"] * MATRIX_MAX)
    rows = r" \\ ".join([row] * MATRIX_MAX)
    matrix = parsed(rf"\begin{{pmatrix}} {rows} \end{{pmatrix}}").items[0]

    assert isinstance(matrix, TexMatrix)
    assert [len(cells) for cells in matrix.rows] == [MATRIX_MAX] * MATRIX_MAX


def test_a_trailing_row_separator_adds_no_row() -> None:
    matrix = parsed(r"\begin{pmatrix} a & b \\ c & d \\ \end{pmatrix}").items[0]

    assert plain(matrix) == "[a, b; c, d]"


def test_a_full_matrix_with_a_trailing_row_separator_parses() -> None:
    rows = "".join(r"a \\ " for _ in range(MATRIX_MAX))
    matrix = parsed(rf"\begin{{bmatrix}} {rows}\end{{bmatrix}}").items[0]

    assert isinstance(matrix, TexMatrix)
    assert len(matrix.rows) == MATRIX_MAX


def test_fences_nested_past_the_tree_depth_are_refused() -> None:
    text = r"\left(" * 26 + "x" + r"\right)" * 26
    error = parse_tex(text)

    assert len(text) <= TEX_MAX_CHARS
    assert isinstance(error, LineError)
    assert error.problem == "the math nests too deeply"


def test_text_over_its_cap_is_refused_with_a_text_example() -> None:
    error = parse_tex(r"\text{" + "a" * 81 + "}")

    assert isinstance(error, LineError)
    assert "80" in error.problem
    assert error.example == r"\text{rate}"


@pytest.mark.parametrize("name", sorted(SYMBOLS))
def test_every_listed_symbol_parses_alone(name: str) -> None:
    assert parse_tex("\\" + name) == TexRow(items=[TexSymbol(name=name)])


@pytest.mark.parametrize("example", sorted(set(MACRO_EXAMPLES.values())))
def test_every_macro_example_parses(example: str) -> None:
    assert not isinstance(parse_tex(example), LineError)


def test_positions_count_from_the_quote_in_the_script() -> None:
    error = parse_tex(r"a + \foo", line=7, column=10)

    assert isinstance(error, LineError)
    assert (error.line, error.column) == (7, 15)


def test_a_structural_macro_without_its_braces_is_refused_by_name() -> None:
    error = parse_tex(r"x^\frac{1}{2}")

    assert isinstance(error, LineError)
    assert r"\frac" in error.problem
    assert "not in the math subset" not in error.problem
    assert error.example == r"\frac{a}{b}"


def test_plain_reads_fractions_and_text() -> None:
    assert plain(parsed(r"\frac{a}{b} + \text{mean rate}")) == "(a) / (b) + mean rate"


def test_the_tree_round_trips_through_json() -> None:
    tree = parsed(r"\mathbb{E}\left[ \hat{\theta}^2 \right] \leq \frac{\sigma^2}{n}")

    assert NODE.validate_json(NODE.dump_json(tree)) == tree
