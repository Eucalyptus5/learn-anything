from collections.abc import Callable
from itertools import count, takewhile
from typing import Literal

from lark import Token
from lark.exceptions import UnexpectedInput
from pydantic import BaseModel, ConfigDict, Field

from tutor.motion.catalogue import NAME_MAX, Catalogue, SettingSpec
from tutor.motion.check import _reserved, compile_draft
from tutor.motion.expr import _children, expr_text, parse_expr
from tutor.motion.language import FLAGS, GRAMMAR_WORDS, PARSER, SETTING_KEYS, LineError
from tutor.motion.schema import Name, Problem, Ref, Script, Seq, Setting, Text, Value
from tutor.motion.theme import THEME, Theme

RepairKind = Literal["rename", "defer", "fold", "move", "unfocus", "widen"]
REPAIRS_MAX = 6
REPAIR_LOOKS_MAX = 2
WIDENINGS_MAX = 2

_KEYWORDS = SETTING_KEYS | FLAGS | GRAMMAR_WORDS
_NOT_NAMES = frozenset({"region", "role", "side"})
_KEYWORD_WHY = "is a word the grammar reads as a keyword"
_RESERVED_WHY = "names a region, a colour role, a function or a constant"


class Repair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: RepairKind
    line: int = Field(ge=0)
    text: str


class Repaired(BaseModel):
    model_config = ConfigDict(extra="forbid")

    script: Script
    repairs: list[Repair] = Field(default_factory=list)
    looked: bool = False


Subject = tuple[str, int]
Repairer = Callable[[Script, Problem, Catalogue, Theme], tuple[Script, Repair] | None]


def _fresh(base: str, taken: set[str], reserved: frozenset[str]) -> str:
    names = (f"{base[: NAME_MAX - len(str(n)) - 1]}_{n}" for n in count(1))
    return next(name for name in names if name not in taken and name not in reserved)


def _renamed_expr(text: str, renames: dict[str, str], params: list[str]) -> str:
    tree = parse_expr(text)
    if isinstance(tree, LineError):
        return text
    hit = False
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, Name) and node.id in renames and node.id not in params:
            node.id = renames[node.id]
            hit = True
        pending.extend(_children(node))
    return expr_text(tree) if hit else text


def _lexed(line: str) -> list[Token]:
    body = line.strip()
    if not body or body.startswith("#"):
        return []
    try:
        return list(PARSER.lex(body))
    except UnexpectedInput:
        return []


def _token_edits(
    tokens: list[Token], renames: dict[str, str], catalogue: Catalogue
) -> list[tuple[Token, str]]:
    if not tokens:
        return []
    head = tokens[0].value
    declaring = len(tokens) > 2 and tokens[1] == "="
    card = catalogue.block(tokens[2].value) if declaring else None
    pattern = catalogue.pattern(tokens[2].value) if head == "use" and len(tokens) > 2 else None
    keyed = card.settings if card else pattern.slots if pattern else []
    specs = {spec.key: spec for spec in keyed}
    edits = []
    role, spec, depth = "other", None, 0
    for i, token in enumerate(tokens):
        text = token.value
        if declaring and i == 0:
            role = "value"
        elif declaring and i == 3 and text in _KEYWORDS:
            role = "other"
        if role == "value" and (spec is None or spec.type not in _NOT_NAMES):
            if token.type == "STRING" and spec is not None and spec.type == "expr":
                renamed = _renamed_expr(text[1:-1], renames, spec.params)
                if renamed != text[1:-1]:
                    edits.append((token, f'"{renamed}"'))
            elif text in renames:
                edits.append((token, renames[text]))
        if declaring and i == 2:
            role, spec = "value", card.value if card else None
        elif text in ("(", "["):
            depth += 1
            role, spec = "value", None
        elif text in (")", "]"):
            depth -= 1
            role, spec = "other", None
        elif text == "," and depth:
            role, spec = "value", None
        elif text in (",", "with") and head == "use":
            role, spec = "slot", None
        elif text == "," and head == "step":
            role, spec = "value", None
        elif role == "slot":
            role, spec = "value", specs.get(text)
        elif head == "step" and text in (":", ";", "then"):
            role, spec = "verb", None
        elif role == "verb":
            motion = catalogue.motion(text)
            specs = {s.key: s for s in motion.settings} if motion else {}
            role, spec = "value", None
        elif role != "value" and text in SETTING_KEYS:
            role, spec = "value", specs.get(text)
        else:
            role, spec = "other", None
    return edits


def rename_keywords(text: str, catalogue: Catalogue) -> tuple[str, list[Repair]]:
    lines = text.split("\n")
    lexed = [_lexed(line) for line in lines]
    kept = {
        token.value
        for tokens in lexed
        if tokens and tokens[0] == "keep"
        for token in takewhile(lambda token: token != "from", tokens[1:])
        if token != ","
    }
    taken = kept | {tokens[0].value for tokens in lexed if len(tokens) > 1 and tokens[1] == "="}
    taken |= {
        tokens[tokens.index("as") + 1].value
        for tokens in lexed
        if tokens and tokens[0] == "use" and "as" in tokens[:-1]
    }
    reserved = _reserved(THEME)
    renames: dict[str, str] = {}
    repairs = []
    for number, tokens in enumerate(lexed, start=1):
        if len(tokens) < 2 or tokens[1] != "=":
            continue
        old = tokens[0].value
        if old in _KEYWORDS and old not in kept and old not in renames:
            renames[old] = _fresh(old, taken, reserved)
            taken.add(renames[old])
            why = f"line {number}: renamed {old} to {renames[old]}, since {old} {_KEYWORD_WHY}"
            repairs.append(Repair(kind="rename", line=number, text=why))
    if not renames:
        return text, []
    edited = []
    for line, tokens in zip(lines, lexed, strict=True):
        shift = len(line) - len(line.lstrip())
        for token, new in reversed(_token_edits(tokens, renames, catalogue)):
            start, end = token.start_pos + shift, token.end_pos + shift
            line = line[:start] + new + line[end:]
        edited.append(line)
    return "\n".join(edited), repairs


def _value(value: Value | None, renames: dict[str, str], spec: SettingSpec | None) -> Value | None:
    if value is None or (spec is not None and spec.type in _NOT_NAMES):
        return value
    if isinstance(value, Ref):
        index = (
            renames.get(value.index, value.index) if isinstance(value.index, str) else value.index
        )
        return Ref(name=renames.get(value.name, value.name), index=index)
    if isinstance(value, Seq):
        return Seq(kind=value.kind, items=[_value(item, renames, None) for item in value.items])
    if isinstance(value, Text) and spec is not None and spec.type == "expr":
        return value.model_copy(update={"text": _renamed_expr(value.text, renames, spec.params)})
    return value


def _settings(settings: list[Setting], renames: dict[str, str], specs: list[SettingSpec]) -> None:
    keyed = {spec.key: spec for spec in specs}
    for setting in settings:
        setting.value = _value(setting.value, renames, keyed.get(setting.key))


def _renamed(script: Script, renames: dict[str, str], catalogue: Catalogue) -> Script:
    renamed = script.model_copy(deep=True)
    for declaration in renamed.declarations:
        declaration.name = renames.get(declaration.name, declaration.name)
        card = catalogue.block(declaration.kind)
        declaration.value = _value(declaration.value, renames, card.value if card else None)
        _settings(declaration.settings, renames, card.settings if card else [])
    for use in renamed.uses:
        pattern = catalogue.pattern(use.pattern)
        _settings(use.slots, renames, pattern.slots if pattern else [])
    for step in renamed.steps:
        for stage in step.stages:
            for motion in stage:
                motion.targets = [_value(target, renames, None) for target in motion.targets]
                card = catalogue.motion(motion.verb)
                _settings(motion.settings, renames, card.settings if card else [])
    return renamed


def _rename_reserved(
    script: Script, problem: Problem, catalogue: Catalogue, theme: Theme
) -> tuple[Script, Repair] | None:
    kept = script.keep.names if script.keep else []
    found = [d for d in script.declarations if d.line == problem.line]
    if not found or found[0].name in kept:
        return None
    old = found[0].name
    taken = {d.name for d in script.declarations} | {u.name for u in script.uses} | set(kept)
    new = _fresh(old, taken, _reserved(theme))
    text = f"line {problem.line}: renamed {old} to {new}, since {old} {_RESERVED_WHY}"
    repair = Repair(kind="rename", line=problem.line, text=text)
    return _renamed(script, {old: new}, catalogue), repair


_REPAIRERS: dict[str, Repairer] = {"reserved_name": _rename_reserved}


def _next(
    script: Script,
    problems: list[Problem],
    catalogue: Catalogue,
    theme: Theme,
    refused: set[Subject],
) -> tuple[Subject, Script, Repair] | None:
    for code, repairer in _REPAIRERS.items():
        found = [p for p in problems if p.code == code and p.severity == "error"]
        for problem in sorted(found, key=lambda problem: problem.line):
            subject = (code, problem.line)
            if subject in refused:
                continue
            made = repairer(script, problem, catalogue, theme)
            if made is None:
                refused.add(subject)
                continue
            return subject, *made
    return None


def repair_compiled(
    script: Script, catalogue: Catalogue, theme: Theme, done: list[Repair] | None = None
) -> Repaired:
    repairs = list(done or [])
    current = script.model_copy(deep=True)
    seen = [current]
    refused: set[Subject] = set()
    problems = compile_draft(current, catalogue, theme)[1]
    while len(repairs) < REPAIRS_MAX:
        found = _next(current, problems, catalogue, theme, refused)
        if found is None:
            break
        subject, candidate, repair = found
        if candidate in seen:
            break
        seen.append(candidate)
        after = compile_draft(candidate, catalogue, theme)[1]
        if any((problem.code, problem.line) == subject for problem in after):
            refused.add(subject)
            continue
        current, problems = candidate, after
        repairs.append(repair)
    return Repaired(script=current, repairs=repairs)
