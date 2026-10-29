from collections import Counter
from difflib import get_close_matches
from functools import cache
from pathlib import Path
from typing import Annotated, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tutor.motion.language import LineError, Statement, parse_line
from tutor.motion.schema import (
    NAME,
    Declaration,
    Family,
    Motion,
    Problem,
    Ref,
    Script,
    Seq,
    Setting,
    StepLine,
    Text,
    Use,
    Value,
)

CATALOGUE_PATH = Path(__file__).with_name("catalogue.json")
INDEX_LINE_MAX = 200
MESSAGE_MAX = 300
STAGE_MAX = 8
NAME_MAX = 32
FAMILY_GLOSS_MAX = 100

BlockFamily = Literal[
    "spaces", "functions", "attached", "structures", "data", "systems", "text", "control"
]
Gloss = Annotated[str, Field(min_length=1, max_length=FAMILY_GLOSS_MAX, pattern=r"^[ -~]+$")]
Summary = Annotated[str, Field(min_length=1, max_length=100, pattern=r"^[^\n]+$")]
CardText = Annotated[str, Field(min_length=1, max_length=2400)]
SOURCE_KINDS = frozenset({"path", "symbol", "lines"})
SLOT_VALUES = {
    "ref": ("ref", "a name"),
    "number": ("number", "a number"),
    "expr": ("text", 'an expression in double quotes, such as "2*x"'),
    "text": ("text", "text in double quotes"),
    "tex": ("text", "TeX in double quotes"),
    "span": ("span", "a range such as 0..1"),
    "list": ("list", "a list such as [a, b]"),
    "tuple": ("tuple", "a tuple such as (a, b)"),
    "region": ("ref", "a region name"),
    "role": ("ref", "a colour role"),
    "side": ("ref", "a side"),
}


@cache
def _parsed(text: str) -> Statement | LineError:
    return parse_line(text)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SettingSpec(_Model):
    key: str = Field(pattern=NAME)
    type: Literal[
        "number",
        "ref",
        "text",
        "span",
        "list",
        "tuple",
        "expr",
        "tex",
        "region",
        "role",
        "side",
        "source",
    ]
    kinds: list[str] = Field(default_factory=list)
    required: bool = False
    dial: bool = False
    params: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _source_kinds(self) -> Self:
        if self.type == "source" and not set(self.kinds) <= SOURCE_KINDS:
            raise ValueError("a source setting accepts only path, symbol and lines")
        return self


class PropSpec(_Model):
    name: str
    value: float | list[str]
    low: float | None = None
    high: float | None = None
    from_setting: str | None = None

    @model_validator(mode="after")
    def _ranged_when_numeric(self) -> Self:
        if isinstance(self.value, list):
            if self.low is not None or self.high is not None:
                raise ValueError("a list prop has no range")
            return self
        if self.low is None or self.high is None:
            raise ValueError("a number prop needs low and high")
        if not self.low <= self.value <= self.high or self.low >= self.high:
            raise ValueError("a number prop sits inside a range whose low is below its high")
        return self


class MoveSpec(_Model):
    target: Literal["prop", "dial", "others"]
    prop: str = ""
    to: float | Literal["setting", "high", "low", "append", "drop_first", "drop_last"]
    setting: str = "to"


class BlockCard(_Model):
    kind: str = Field(pattern=NAME)
    family: BlockFamily
    summary: Summary
    value: SettingSpec | None
    settings: list[SettingSpec]
    props: list[PropSpec]
    attach: Literal["on", "of", "between"] | None
    major: bool
    live_drawable: bool
    card: CardText
    example: str
    approved: bool
    experimental: bool = False

    @property
    def live_only(self) -> bool:
        specs = [self.value, *self.settings] if self.value else self.settings
        return any(spec.type == "source" for spec in specs)


class MotionCard(_Model):
    verb: str = Field(pattern=NAME)
    family: Family
    summary: Summary
    applies: list[str]
    settings: list[SettingSpec]
    moves: list[MoveSpec]
    flourish: bool
    extra: Literal["none", "node", "item"] = "none"
    card: CardText
    example: str
    approved: bool


class PatternCard(_Model):
    name: str = Field(pattern=NAME)
    summary: Summary
    slots: list[SettingSpec]
    lines: list[str] = Field(min_length=1, max_length=16)
    beats: dict[str, str] = Field(min_length=1, max_length=6)
    card: CardText
    example: str
    approved: bool

    @model_validator(mode="after")
    def _parses(self) -> Self:
        declarations = [_parsed(text) for text in self.lines]
        steps = [_parsed(f"step 1: {text}") for text in self.beats.values()]
        if not all(isinstance(d, Declaration) for d in declarations):
            raise ValueError("every pattern line is a declaration")
        if not all(isinstance(s, StepLine) and len(s.stages) == 1 for s in steps):
            raise ValueError("every beat is one stage of motions")
        if any(slot.type == "source" for slot in self.slots):
            raise ValueError("a pattern slot never takes a source; sources belong in live drawings")
        inner = {d.name for d in declarations}
        if len(inner) != len(declarations) or inner & {s.key for s in self.slots}:
            raise ValueError("pattern declarations and slots need distinct names")
        return self


Card = BlockCard | MotionCard | PatternCard


class Scope(_Model):
    instance: str
    renames: dict[str, str]
    slots: dict[str, Value]


class Expanded(_Model):
    declarations: list[tuple[Declaration, Scope | None]]
    steps: list[StepLine]


def _swap(value: Value | None, scope: Scope, line: int, column: int) -> Value | None:
    if isinstance(value, Ref):
        if value.name in scope.slots:
            return scope.slots[value.name].model_copy(deep=True)
        index = (
            scope.renames.get(value.index, value.index)
            if isinstance(value.index, str)
            else value.index
        )
        return Ref(name=scope.renames.get(value.name, value.name), index=index)
    if isinstance(value, Seq):
        return Seq(
            kind=value.kind, items=[_swap(item, scope, line, column) for item in value.items]
        )
    if isinstance(value, Text):
        return value.model_copy(update={"line": line, "column": column})
    return value


def _settings(settings: list[Setting], scope: Scope, line: int, column: int) -> list[Setting]:
    return [Setting(key=s.key, value=_swap(s.value, scope, line, column)) for s in settings]


def _settings_line(specs: list[SettingSpec]) -> str:
    return ", ".join(f"{s.key} (required)" if s.required else s.key for s in specs)


def cut(text: str, cap: int) -> str:
    return text if len(text) <= cap else text[: cap - 3] + "..."


class Catalogue(_Model):
    families: dict[BlockFamily, Gloss]
    blocks: dict[str, BlockCard]
    motions: dict[str, MotionCard]
    patterns: dict[str, PatternCard]
    drafts: bool = False
    custom: bool = False

    @model_validator(mode="after")
    def _keyed_by_name(self) -> Self:
        keys = [*self.blocks, *self.motions, *self.patterns]
        names = [c.kind for c in self.blocks.values()] + [c.verb for c in self.motions.values()]
        names += [c.name for c in self.patterns.values()]
        if keys != names:
            raise ValueError("every card sits under its own name")
        if list(self.families) != list(get_args(BlockFamily)):
            raise ValueError(f"families are exactly {', '.join(get_args(BlockFamily))}, in order")
        return self

    def block(self, kind: str) -> BlockCard | None:
        card = self.blocks.get(kind)
        if card is None or (card.experimental and not self.custom):
            return None
        return card if card.approved or self.drafts else None

    def motion(self, verb: str) -> MotionCard | None:
        card = self.motions.get(verb)
        return card if card is not None and (card.approved or self.drafts) else None

    def pattern(self, name: str) -> PatternCard | None:
        card = self.patterns.get(name)
        return card if card is not None and (card.approved or self.drafts) else None

    def with_drafts(self) -> Self:
        return self.model_copy(update={"drafts": True})

    def with_custom(self) -> Self:
        return self.model_copy(update={"custom": True})

    def _offered_blocks(self) -> list[BlockCard]:
        order = list(self.families)
        offered = [
            card
            for kind, card in self.blocks.items()
            if self.block(kind) is not None and not card.live_only
        ]
        return sorted(offered, key=lambda card: (order.index(card.family), card.kind))

    def _offered_motions(self) -> list[MotionCard]:
        return [
            card for verb, card in sorted(self.motions.items()) if self.motion(verb) is not None
        ]

    def _offered_patterns(self) -> list[PatternCard]:
        return [
            card for name, card in sorted(self.patterns.items()) if self.pattern(name) is not None
        ]

    def _offered_names(self) -> list[str]:
        names = [c.kind for c in self._offered_blocks()]
        names += [c.verb for c in self._offered_motions()]
        return names + [c.name for c in self._offered_patterns()]

    def docs(self, kind: str) -> str:
        block = self.block(kind)
        card = block if block is not None and not block.live_only else None
        card = card or self.motion(kind) or self.pattern(kind)
        if card is not None:
            return f"{card.card}\n\nExample: {card.example}"
        nearest = get_close_matches(kind, self._offered_names(), n=1)
        if nearest:
            return f"no card named {kind}; the nearest is {nearest[0]}"
        offered = [*self._offered_blocks(), *self._offered_motions()]
        families = sorted({c.family for c in offered})
        return f"no card named {kind}; the families are {', '.join(families)}"

    def cards_text(self) -> str:
        return "\n\n".join(self.docs(kind) for kind in self._offered_names())

    def index_lines(self) -> list[str]:
        lines = []
        for card in self._offered_blocks():
            parts = [f"block {card.kind} ({card.family}): {card.summary.rstrip('.')}"]
            if card.attach:
                parts.append(f"attaches: {card.attach}")
            if card.value:
                parts.append(f"value: {card.value.type}")
            if card.settings:
                parts.append(f"settings: {_settings_line(card.settings)}")
            lines.append(". ".join(parts))
        hidden = set() if self.custom else {k for k, c in self.blocks.items() if c.experimental}
        library = [c.kind for c in self._offered_blocks()]
        for card in self._offered_motions():
            applies = ", ".join(kind for kind in card.applies if kind not in hidden)
            head = f"motion {card.verb} ({card.family}): {card.summary.rstrip('.')}. applies to: "
            if len(head + applies) > INDEX_LINE_MAX:
                skipped = [kind for kind in library if kind not in card.applies]
                applies = "every block except " + ", ".join(skipped) if skipped else "every block"
            lines.append(head + applies)
        for card in self._offered_patterns():
            lines.append(
                f"pattern {card.name}: {card.summary.rstrip('.')}. "
                f"slots: {_settings_line(card.slots)}. beats: {', '.join(card.beats)}"
            )
        return [cut(line, INDEX_LINE_MAX) for line in lines]

    def index_text(self) -> str:
        headings = {}
        for card in self._offered_blocks():
            if card.family not in headings.values():
                headings[f"block {card.kind} ({card.family})"] = card.family
        lines = []
        for line in self.index_lines():
            family = headings.get(line.partition(":")[0])
            if family is not None:
                lines.append(f"family {family}: {self.families[family]}")
            lines.append(line)
        return "\n".join(lines)

    def _unknown(self, use: Use) -> Problem:
        names = [card.name for card in self._offered_patterns()]
        nearest = get_close_matches(use.pattern, names, n=1)
        if nearest:
            message = f"there is no pattern {use.pattern}; the nearest is {nearest[0]}"
            return _problem("unknown_pattern", use, message, self.patterns[nearest[0]])
        if not names:
            message = f"there is no pattern {use.pattern}; no pattern is available"
            return _problem("unknown_pattern", use, message, None)
        message = f"there is no pattern {use.pattern}; the patterns are {', '.join(names)}"
        return _problem("unknown_pattern", use, cut(message, MESSAGE_MAX), None)

    def expand(self, script: Script) -> Expanded | list[Problem]:
        problems: list[Problem] = []
        cards: dict[str, PatternCard] = {}
        for use in script.uses:
            card = self.pattern(use.pattern)
            if card is None:
                problems.append(self._unknown(use))
                continue
            filled = _fills(use, card)
            problems += filled
            if not filled:
                cards[use.name] = card
        if problems:
            return problems
        scopes = {
            use.name: Scope(
                instance=use.name,
                renames={d.name: f"{use.name}_{d.name}" for d in _templates(cards[use.name])},
                slots={
                    s.key: s.value.model_copy(deep=True) for s in use.slots if s.value is not None
                },
            )
            for use in script.uses
        }
        taken = Counter([d.name for d in script.declarations] + [u.name for u in script.uses])
        for use in script.uses:
            taken.update(scopes[use.name].renames.values())
        for use in script.uses:
            for name in scopes[use.name].renames.values():
                made = f"{name}, which use pattern {use.pattern} as {use.name} creates,"
                if len(name) > NAME_MAX:
                    message = (
                        f"{made} is over {NAME_MAX} characters; choose a shorter instance name"
                    )
                    problems.append(_problem("name_too_long", use, message, cards[use.name]))
                elif taken[name] > 1:
                    message = f"{made} is already a name; choose another instance name"
                    problems.append(_problem("name_collision", use, message, cards[use.name]))
        if problems:
            return problems
        placed = [(d.line, [(d.model_copy(deep=True), None)]) for d in script.declarations]
        for use in script.uses:
            scope = scopes[use.name]
            created = [
                Declaration(
                    line=use.line,
                    column=use.column,
                    name=scope.renames[d.name],
                    kind=d.kind,
                    value=_swap(d.value, scope, use.line, use.column),
                    settings=_settings(d.settings, scope, use.line, use.column),
                )
                for d in _templates(cards[use.name])
            ]
            placed.append((use.line, [(d, scope) for d in created]))
        placed.sort(key=lambda entry: entry[0])
        steps = []
        for step in script.steps:
            stages = [_play(stage, scopes, cards) for stage in step.stages]
            if any(len(stage) > STAGE_MAX for stage in stages):
                message = f"a stage holds at most {STAGE_MAX} motions once its beats expand"
                return [
                    Problem(
                        severity="error",
                        code="stage_full",
                        line=step.line,
                        column=1,
                        message=message,
                        example="step 2: draw ax; draw f then pop p",
                    )
                ]
            steps.append(StepLine(line=step.line, n=step.n, stages=stages))
        declarations = [pair for _, pairs in placed for pair in pairs]
        return Expanded(declarations=declarations, steps=steps)


def _templates(card: PatternCard) -> list[Declaration]:
    return [_parsed(text).model_copy(deep=True) for text in card.lines]


def _beat(card: PatternCard, verb: str) -> list[Motion]:
    return [m.model_copy(deep=True) for m in _parsed(f"step 1: {card.beats[verb]}").stages[0]]


def _problem(code: str, use: Use, message: str, card: PatternCard | None) -> Problem:
    return Problem(
        severity="error",
        code=code,
        line=use.line,
        column=use.column,
        message=message,
        example=card.example[:200] if card else "",
    )


def _fills(use: Use, card: PatternCard) -> list[Problem]:
    problems = []
    filled = {s.key: s.value for s in use.slots}
    specs = {s.key: s for s in card.slots}
    for spec in card.slots:
        if spec.required and spec.key not in filled:
            message = f"pattern {card.name} needs the slot {spec.key}"
            problems.append(_problem("missing_slot", use, message, card))
    for key, value in filled.items():
        spec = specs.get(key)
        if spec is None:
            message = f"{key} is not a slot of {card.name}; its slots are {', '.join(specs)}"
            problems.append(_problem("unknown_slot", use, message, card))
            continue
        kind, takes = SLOT_VALUES[spec.type]
        if value is None or value.kind != kind:
            problems.append(_problem("slot_type", use, f"the slot {key} takes {takes}", card))
    return problems


def _play(
    stage: list[Motion], scopes: dict[str, Scope], cards: dict[str, PatternCard]
) -> list[Motion]:
    motions = []
    for motion in stage:
        instance = motion.targets[0].name if motion.targets else ""
        card = cards.get(instance)
        if card is None or motion.verb not in card.beats:
            motions.append(motion.model_copy(deep=True))
            continue
        scope = scopes[instance]
        for inner in _beat(card, motion.verb):
            targets = [_swap(target, scope, motion.line, motion.column) for target in inner.targets]
            motions.append(
                Motion(
                    line=motion.line,
                    column=motion.column,
                    verb=inner.verb,
                    targets=targets,
                    settings=_settings(inner.settings, scope, motion.line, motion.column),
                    clause=motion.clause,
                )
            )
    return motions


def load_catalogue(path: Path = CATALOGUE_PATH) -> Catalogue:
    return Catalogue.model_validate_json(path.read_text(encoding="ascii"))


CATALOGUE = load_catalogue()


def docs(kind: str) -> str:
    return CATALOGUE.docs(kind)


def index_lines() -> list[str]:
    return CATALOGUE.index_lines()
