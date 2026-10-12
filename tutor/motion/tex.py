import difflib
import re

from lark import Lark, Token, Transformer, Tree
from lark.exceptions import UnexpectedInput, VisitError
from pydantic import ValidationError

from tutor.motion.language import DEPTH_MAX, LineError, nesting, tree_depth, unexpected
from tutor.motion.schema import (
    MATRIX_MAX,
    TEX_ATOM_MAX,
    TEX_ROW_MAX,
    TEX_TEXT_MAX,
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
)

TEX_MAX_CHARS = 400
TEX_NEST_MAX = 8

SYMBOLS = frozenset(
    {
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "varepsilon",
        "zeta",
        "eta",
        "theta",
        "vartheta",
        "iota",
        "kappa",
        "lambda",
        "mu",
        "nu",
        "xi",
        "pi",
        "varpi",
        "rho",
        "varrho",
        "sigma",
        "tau",
        "upsilon",
        "phi",
        "varphi",
        "chi",
        "psi",
        "omega",
        "Gamma",
        "Delta",
        "Theta",
        "Lambda",
        "Xi",
        "Pi",
        "Sigma",
        "Upsilon",
        "Phi",
        "Psi",
        "Omega",
        "cdot",
        "times",
        "div",
        "pm",
        "mp",
        "leq",
        "geq",
        "neq",
        "approx",
        "equiv",
        "sim",
        "propto",
        "to",
        "rightarrow",
        "leftarrow",
        "Rightarrow",
        "infty",
        "partial",
        "nabla",
        "in",
        "notin",
        "subset",
        "subseteq",
        "cup",
        "cap",
        "forall",
        "exists",
        "ldots",
        "cdots",
        "mid",
        "sum",
        "prod",
        "int",
        "oint",
        "lim",
        "max",
        "min",
        "log",
        "ln",
        "exp",
        "sin",
        "cos",
        "tan",
        "quad",
        ",",
        ";",
        "{",
        "}",
        "|",
    }
)
DELIMITERS = frozenset({"(", ")", "[", "]", "|", ".", "\\{", "\\}"})

_ENVIRONMENTS = ("pmatrix", "bmatrix")
_ACCENTS = ("hat", "bar", "dot", "ddot", "tilde", "vec")
_EXAMPLE = r"\frac{a}{b}"
_MATRIX_EXAMPLE = r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}"
_TEXT_EXAMPLE = r"\text{rate}"
_FONT_EXAMPLE = r"\mathbb{E}"
_SHOWN = 40
_STRUCTURAL = {
    "frac": _EXAMPLE,
    "sqrt": r"\sqrt{x}",
    **{accent: rf"\{accent}{{x}}" for accent in _ACCENTS},
    "text": _TEXT_EXAMPLE,
    "mathrm": r"\mathrm{rate}",
    "mathbb": _FONT_EXAMPLE,
    "mathcal": r"\mathcal{L}",
    "begin": _MATRIX_EXAMPLE,
    "end": _MATRIX_EXAMPLE,
    "left": r"\left( x \right)",
    "right": r"\left( x \right)",
}
MACRO_EXAMPLES = _STRUCTURAL | {name: "\\" + name for name in SYMBOLS}

_PLAIN_TEXT = re.compile(r"\\(?:text|mathrm)(?![A-Za-z])\s*\{([^}]*)")
_ONE_LETTER = re.compile(r"\\(?:mathbb|mathcal)(?![A-Za-z])(?!\s*\{\s*[A-Za-z]\s*\})")

TEX_PARSER = Lark.open(
    "tex.lark",
    rel_to=__file__,
    parser="lalr",
    lexer="contextual",
    propagate_positions=True,
)


class _Build(Transformer):
    def start(self, children: list) -> TexRow:
        return children[0]

    def row(self, children: list) -> TexRow:
        return TexRow(items=children)

    def group(self, children: list) -> TexRow:
        return children[0]

    def letter(self, children: list) -> TexAtom:
        return TexAtom(text=str(children[0]), role="ident")

    def digit(self, children: list) -> TexAtom:
        return TexAtom(text=str(children[0]), role="number")

    def op(self, children: list) -> TexAtom:
        return TexAtom(text=str(children[0]), role="op")

    def prime(self, children: list) -> TexAtom:
        return TexAtom(text="'", role="op")

    def symbol(self, children: list) -> TexSymbol:
        return TexSymbol(name=children[0][1:])

    escaped = symbol

    def sub(self, children: list) -> tuple[str, TexNode]:
        return "sub", children[0]

    def sup(self, children: list) -> tuple[str, TexNode]:
        return "sup", children[0]

    def scripted(self, children: list) -> TexScripts:
        return TexScripts(base=children[0], **dict(children[1:]))

    def frac(self, children: list) -> TexFrac:
        return TexFrac(num=children[1], den=children[2])

    def sqrt(self, children: list) -> TexSqrt:
        return TexSqrt(body=children[1])

    def accent(self, children: list) -> TexAccent:
        return TexAccent(accent=children[0][1:], body=children[1])

    def text(self, children: list) -> TexText:
        raw = str(children[1]) if len(children) > 1 else ""
        return TexText(text=raw, style=children[0][1:])

    def font(self, children: list) -> TexFont:
        return TexFont(font=children[0][1:], letter=str(children[1]))

    def mrow(self, children: list) -> list[TexRow]:
        return children

    def matrix(self, children: list) -> TexMatrix:
        return TexMatrix(
            env=_environment(children[0]), rows=[c for c in children if isinstance(c, list)]
        )

    def fence(self, children: list) -> TexFence:
        return TexFence(open=str(children[1]), close=str(children[4]), body=children[2])


def _environment(token: Token) -> str:
    return token[token.index("{") + 1 : -1]


def _refusal(node: Tree) -> tuple[Token, str, str] | None:
    first = node.children[0] if node.children else None
    if node.data == "symbol":
        name = first[1:]
        macro = first[: _SHOWN + 1]
        if name in SYMBOLS:
            return None
        if name in _STRUCTURAL:
            problem = f"{macro} is not written the way the math subset reads it"
            return first, problem, _STRUCTURAL[name]
        nearest = difflib.get_close_matches(name, MACRO_EXAMPLES, n=1)
        example = MACRO_EXAMPLES[nearest[0]] if nearest else r"\alpha"
        return first, f"{macro} is not in the math subset", example
    if node.data == "matrix":
        begin, end = first, node.children[-1]
        env = _environment(begin)
        if env not in _ENVIRONMENTS:
            problem = f"the {env[:_SHOWN]} environment is not in the math subset"
            return begin, problem, _MATRIX_EXAMPLE
        if _environment(end) != env:
            return end, r"\end does not match \begin", _MATRIX_EXAMPLE
        rows = [c for c in node.children if isinstance(c, Tree)]
        if len(rows) > MATRIX_MAX or any(len(r.children) > MATRIX_MAX for r in rows):
            problem = f"a matrix has at most {MATRIX_MAX} rows of {MATRIX_MAX} cells"
            return begin, problem, _MATRIX_EXAMPLE
    if node.data == "text" and len(node.children) > 1:
        raw = node.children[1]
        if len(raw) > TEX_TEXT_MAX:
            return raw, f"text in math has at most {TEX_TEXT_MAX} characters", _TEXT_EXAMPLE
    return None


def _invalid(error: ValidationError) -> str:
    first = error.errors()[0]
    if first["type"] == "string_too_long" and error.title == "TexAtom":
        return f"a number in math has at most {TEX_ATOM_MAX} digits"
    if first["type"] == "too_long":
        return f"a math row holds at most {TEX_ROW_MAX} items"
    location = ".".join(str(part) for part in first["loc"])
    return f"{location}: {first['msg']}"[:300]


def parse_tex(text: str, *, line: int = 0, column: int = 0) -> TexNode | LineError:
    if len(text) > TEX_MAX_CHARS:
        return LineError(
            line=line,
            column=column + TEX_MAX_CHARS + 1,
            problem=f"math has at most {TEX_MAX_CHARS} characters",
            example=_EXAMPLE,
        )
    if nesting(text, TEX_NEST_MAX, opens="{", closes="}"):
        return LineError(
            line=line,
            column=column + 1,
            problem=f"braces nest at most {TEX_NEST_MAX} deep",
            example=_EXAMPLE,
        )
    for match in _PLAIN_TEXT.finditer(text):
        if "{" in match[1] or "\\" in match[1]:
            return LineError(
                line=line,
                column=column + match.start() + 1,
                problem=r"\text holds plain words, with no braces or backslashes",
                example=_TEXT_EXAMPLE,
            )
    font = _ONE_LETTER.search(text)
    if font:
        return LineError(
            line=line,
            column=column + font.start() + 1,
            problem=r"\mathbb and \mathcal take one letter",
            example=_FONT_EXAMPLE,
        )
    try:
        tree = TEX_PARSER.parse(text)
    except UnexpectedInput as error:
        at = error.column if isinstance(error.column, int) and error.column > 0 else len(text) + 1
        return LineError(line=line, column=column + at, problem=unexpected(error), example=_EXAMPLE)
    for matrix in tree.find_data("matrix"):
        last = matrix.children[-2]
        if len(matrix.children) > 3 and len(last.children) == 1 and not last.children[0].children:
            del matrix.children[-3:-1]
    if tree_depth(tree) > DEPTH_MAX:
        return LineError(
            line=line, column=column + 1, problem="the math nests too deeply", example=_EXAMPLE
        )
    refusals = [found for node in tree.iter_subtrees() if (found := _refusal(node))]
    if refusals:
        token, problem, example = min(refusals, key=lambda found: found[0].start_pos)
        return LineError(line=line, column=column + token.column, problem=problem, example=example)
    try:
        return _Build().transform(tree)
    except VisitError as error:
        if isinstance(error.orig_exc, ValidationError):
            return LineError(
                line=line, column=column + 1, problem=_invalid(error.orig_exc), example=_EXAMPLE
            )
        raise


def _scripted(node: TexNode) -> str:
    shown = plain(node)
    return f"{{{shown}}}" if " " in shown else shown


def _delimiter(delimiter: str) -> str:
    return "" if delimiter == "." else delimiter.lstrip("\\")


def plain(node: TexNode) -> str:
    if isinstance(node, TexRow):
        return " ".join(shown for item in node.items if (shown := plain(item)))
    if isinstance(node, TexAtom):
        return node.text
    if isinstance(node, TexSymbol):
        return node.name
    if isinstance(node, TexText):
        return " ".join(node.text.split())
    if isinstance(node, TexFont):
        return node.letter
    if isinstance(node, TexScripts):
        sub = f"_{_scripted(node.sub)}" if node.sub is not None else ""
        sup = f"^{_scripted(node.sup)}" if node.sup is not None else ""
        return f"{plain(node.base)}{sub}{sup}"
    if isinstance(node, TexFrac):
        return f"({plain(node.num)}) / ({plain(node.den)})"
    if isinstance(node, TexSqrt):
        return f"sqrt({plain(node.body)})"
    if isinstance(node, TexAccent):
        return f"{node.accent}({plain(node.body)})"
    if isinstance(node, TexMatrix):
        rows = "; ".join(", ".join(plain(cell) for cell in row) for row in node.rows)
        return f"[{rows}]"
    parts = (_delimiter(node.open), plain(node.body), _delimiter(node.close))
    return " ".join(part for part in parts if part)
