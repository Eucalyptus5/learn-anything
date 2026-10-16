import math
from collections.abc import Callable
from itertools import count, pairwise, takewhile
from typing import Literal

from lark import Token
from lark.exceptions import UnexpectedInput
from pydantic import BaseModel, ConfigDict, Field

from tutor.motion.admit import Cause
from tutor.motion.catalogue import NAME_MAX, Catalogue, SettingSpec
from tutor.motion.check import _reserved, compile_draft
from tutor.motion.composition import CompositionFacts, _named, _shown, composition_facts
from tutor.motion.expr import _children, expr_text, parse_expr
from tutor.motion.language import (
    _GROUP_MOTIONS_MAX,
    FLAGS,
    GRAMMAR_WORDS,
    PARSER,
    SETTING_KEYS,
    LineError,
    _motion,
    _number,
)
from tutor.motion.schema import (
    Declaration,
    Motion,
    Name,
    Problem,
    Ref,
    SceneData,
    SceneObject,
    Script,
    Seq,
    Setting,
    Span,
    StepLine,
    Text,
    Value,
)
from tutor.motion.theme import THEME, Theme

RepairKind = Literal["rename", "defer", "fold", "move", "unfocus", "widen", "group"]
REPAIRS_MAX = 6
REPAIR_LOOKS_MAX = 2
WIDENINGS_MAX = 2

_KEYWORDS = SETTING_KEYS | FLAGS | GRAMMAR_WORDS
_NOT_NAMES = frozenset({"region", "role", "side"})
_KEYWORD_WHY = "is a word the grammar reads as a keyword"
_RESERVED_WHY = "names a region, a colour role, a function or a constant"
_CHAIN_KEYS = ("on", "of", "at", "between", "from", "into")
_STAGES_MAX = next(
    m.max_length for m in StepLine.model_fields["stages"].metadata if hasattr(m, "max_length")
)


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


Subject = tuple[str, int | str]
Repairer = Callable[..., tuple[Script, list[Repair]] | None]
Compiled = tuple[SceneData | None, list[tuple[Subject, Problem]]]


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


def _motions(tokens: list[Token]) -> tuple[list[tuple[int, int]], list[str]] | None:
    if len(tokens) < 4 or tokens[0] != "step" or tokens[2] != ":":
        return None
    motions, joins, start, depth = [], [], 3, 0
    for i, token in enumerate(tokens[3:], start=3):
        if token in ("(", "["):
            depth += 1
        elif token in (")", "]"):
            depth -= 1
        elif token in (";", "then") and not depth:
            if i == start:
                return None
            motions.append((start, i - 1))
            joins.append(token.value)
            start = i + 1
    if start == len(tokens):
        return None
    motions.append((start, len(tokens) - 1))
    return motions, joins


def _regrouped(sizes: list[int]) -> list[int] | None:
    groups = [
        min(_GROUP_MOTIONS_MAX, size - k)
        for size in sizes
        for k in range(0, size, _GROUP_MOTIONS_MAX)
    ]
    while len(groups) > _STAGES_MAX:
        pairs = [
            (a + b, k) for k, (a, b) in enumerate(pairwise(groups)) if a + b <= _GROUP_MOTIONS_MAX
        ]
        if not pairs:
            return None
        _, k = min(pairs)
        groups[k : k + 2] = [groups[k] + groups[k + 1]]
    return groups


def group_stages(text: str) -> tuple[str, list[Repair]]:
    lines = text.split("\n")
    lexed = [_lexed(line) for line in lines]
    made = tuple(
        tokens[tokens.index("as") + 1].value
        for tokens in lexed
        if tokens and tokens[0] == "use" and "as" in tokens[:-1]
    )
    prefixes = tuple(f"{name}_" for name in made)
    edited, repairs = [], []
    for number, (line, tokens) in enumerate(zip(lines, lexed, strict=True), start=1):
        found = _motions(tokens)
        if found is None:
            edited.append(line)
            continue
        motions, joins = found
        sizes = [1]
        for join in joins:
            if join == "then":
                sizes.append(1)
            else:
                sizes[-1] += 1
        within = len(sizes) <= _STAGES_MAX and max(sizes) <= _GROUP_MOTIONS_MAX
        named = any(token in made or token.startswith(prefixes) for token in tokens[3:])
        groups = None if within or named else _regrouped(sizes)
        if groups is None:
            edited.append(line)
            continue
        wanted = [join for size in groups for join in [";"] * (size - 1) + ["then"]][:-1]
        shift = len(line) - len(line.lstrip())
        for k in reversed(range(len(joins))):
            if joins[k] != wanted[k]:
                start = tokens[motions[k][1]].end_pos + shift
                end = tokens[motions[k + 1][0]].start_pos + shift
                line = line[:start] + ("; " if wanted[k] == ";" else " then ") + line[end:]
        edited.append(line)
        n = tokens[1].value
        why = (
            f"line {number}: regrouped step {n} from {len(sizes)} groups to {len(groups)}, since "
            f"a step holds at most {_STAGES_MAX} groups of at most {_GROUP_MOTIONS_MAX} motions; "
            "motions joined by ; play together"
        )
        repairs.append(Repair(kind="group", line=number, text=why))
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
    script: Script, scene: None, line: int, catalogue: Catalogue, theme: Theme
) -> tuple[Script, list[Repair]] | None:
    kept = script.keep.names if script.keep else []
    found = [d for d in script.declarations if d.line == line]
    if not found or found[0].name in kept:
        return None
    old = found[0].name
    taken = {d.name for d in script.declarations} | {u.name for u in script.uses} | set(kept)
    new = _fresh(old, taken, _reserved(theme))
    text = f"line {line}: renamed {old} to {new}, since {old} {_RESERVED_WHY}"
    return _renamed(script, {old: new}, catalogue), [Repair(kind="rename", line=line, text=text)]


def _untouchable(script: Script, scene: SceneData) -> set[str]:
    kept = set(script.keep.names) if script.keep else set()
    return kept | {o.name for o in scene.objects if o.pattern is not None}


def _attached(scene_object: SceneObject) -> set[str]:
    settings = scene_object.settings
    return set().union(*(_named(settings[key]) for key in _CHAIN_KEYS if key in settings))


def _parted(motion: Motion, names: set[str], catalogue: Catalogue) -> tuple[list[Ref], list[Ref]]:
    card = catalogue.motion(motion.verb)
    if card is not None and card.extra != "none":
        return (motion.targets, []) if motion.targets[0].name in names else ([], motion.targets)
    inside = [target for target in motion.targets if target.name in names]
    return inside, [target for target in motion.targets if target.name not in names]


def _defer(
    script: Script, scene: SceneData, n: int, catalogue: Catalogue, theme: Theme
) -> tuple[Script, list[Repair]] | None:
    if n >= len(script.steps):
        return None
    facts = composition_facts(scene, catalogue, theme)
    shown = _shown(scene)
    extras = set(facts.entering[n - 1][theme.composition.new_major_per_step :])
    attached = {o.name: _attached(o) for o in scene.objects}
    reach = set(extras)
    while more := {name for name, refs in attached.items() if refs & reach} - reach:
        reach |= more
    deferred = extras | (reach & (shown[n] - shown[n - 1]))
    if deferred & _untouchable(script, scene):
        return None
    repaired = script.model_copy(deep=True)
    step, later = repaired.steps[n - 1], repaired.steps[n]
    staying: list[list[Motion]] = []
    moving: list[list[Motion]] = []
    for stage in step.stages:
        stay, move = [], []
        for motion in stage:
            hit, rest = _parted(motion, deferred, catalogue)
            if hit:
                move.append(motion.model_copy(update={"targets": hit}))
            if rest or not hit:
                stay.append(motion.model_copy(update={"targets": rest}))
        staying += [stay] if stay else []
        moving += [move] if move else []
    if not moving or not staying or len(later.stages) + len(moving) > _STAGES_MAX:
        return None
    step.stages = staying
    later.stages = later.stages + moving
    motions = "; ".join(_motion(motion) for stage in moving for motion in stage)
    text = (
        f"line {step.line}: moved {motions} from step {n} to the end of step {n + 1}, "
        f"so step {n} brings in one major object"
    )
    return repaired, [Repair(kind="defer", line=step.line, text=text)]


def _without(steps: list[StepLine], name: str, catalogue: Catalogue) -> list[StepLine] | None:
    kept = []
    for step in steps:
        stages = []
        for stage in step.stages:
            motions = []
            for motion in stage:
                _, targets = _parted(motion, {name}, catalogue)
                if targets or not motion.targets:
                    motions.append(motion.model_copy(update={"targets": targets}))
            stages += [motions] if motions else []
        if not stages:
            return None
        kept.append(step.model_copy(update={"stages": stages}))
    return kept


def _referenced(script: Script, name: str) -> bool:
    values = [d.value for d in script.declarations if d.name != name]
    values += [s.value for d in script.declarations if d.name != name for s in d.settings]
    values += [s.value for use in script.uses for s in use.slots]
    values += [
        s.value for step in script.steps for stage in step.stages for m in stage for s in m.settings
    ]
    return any(name in _named(value) for value in values if value is not None)


def _folded(
    script: Script, scene: SceneData, name: str, catalogue: Catalogue
) -> tuple[Script, Declaration, str] | None:
    untouchable = _untouchable(script, scene)
    declared = {d.name: d for d in script.declarations}
    label = declared.get(name)
    if label is None or label.kind != "label" or name in untouchable:
        return None
    keys = {setting.key for setting in label.settings}
    on = next((s.value for s in label.settings if s.key == "on"), None)
    if not isinstance(label.value, Text) or not isinstance(on, Ref) or keys - {"on", "color"}:
        return None
    owner = declared.get(on.name)
    card = catalogue.block(owner.kind) if owner else None
    if owner is None or card is None or owner.name in untouchable:
        return None
    if "label" not in {spec.key for spec in card.settings}:
        return None
    if any(setting.key == "label" for setting in owner.settings):
        return None
    steps = _without(script.steps, name, catalogue)
    if steps is None or _referenced(script, name):
        return None
    repaired = script.model_copy(deep=True)
    repaired.declarations = [d for d in repaired.declarations if d.name != name]
    moved = Setting(key="label", value=label.value.model_copy())
    next(d for d in repaired.declarations if d.name == owner.name).settings.append(moved)
    repaired.steps = [step.model_copy(deep=True) for step in steps]
    return repaired, label, owner.name


def _fold(
    script: Script, scene: SceneData, region: str, catalogue: Catalogue, theme: Theme
) -> tuple[Script, list[Repair]] | None:
    for name in composition_facts(scene, catalogue, theme).counted[region]:
        folded = _folded(script, scene, name, catalogue)
        if folded is None:
            continue
        repaired, label, owner = folded
        limit = theme.composition.objects_per_region
        text = (
            f"line {label.line}: folded label {name} into {owner}'s label, "
            f"so region {region} holds at most {limit} objects"
        )
        return repaired, [Repair(kind="fold", line=label.line, text=text)]
    return None


def _moved(
    script: Script,
    scene: SceneData,
    region: str,
    target: str,
    counted: dict[str, list[str]],
    theme: Theme,
    why: str,
) -> tuple[Script, list[Repair]] | None:
    limit = theme.composition.objects_per_region
    untouchable = _untouchable(script, scene)
    declared = {d.name: d for d in script.declarations}
    attached = set().union(*(_attached(o) for o in scene.objects))
    placed = [
        o.name
        for o in scene.objects
        if o.region == region
        and o.name in declared
        and o.name not in attached | untouchable
        and any(setting.key == "in" for setting in declared[o.name].settings)
    ]
    if not placed:
        return None
    name = placed[-1]
    moving = {name}
    followers = [o for o in scene.objects if o.region == region and "in" not in o.settings]
    while (
        more := {
            o.name for o in followers if set().union(*map(_named, o.settings.values())) & moving
        }
        - moving
    ):
        moving |= more
    if len(counted.get(target, [])) + len(moving & set(counted.get(region, []))) > limit:
        return None
    repaired = script.model_copy(deep=True)
    declaration = next(d for d in repaired.declarations if d.name == name)
    for setting in declaration.settings:
        if setting.key == "in":
            setting.value = Ref(name=target)
    text = f"line {declaration.line}: moved {name} from region {region} to region {target}, {why}"
    return repaired, [Repair(kind="move", line=declaration.line, text=text)]


def _move(
    script: Script, scene: SceneData, region: str, catalogue: Catalogue, theme: Theme
) -> tuple[Script, list[Repair]] | None:
    others = [each for each in scene.regions if each != region]
    if not others:
        return None
    counted = composition_facts(scene, catalogue, theme).counted
    target = min(others, key=lambda each: len(counted.get(each, [])))
    why = f"so region {region} holds at most {theme.composition.objects_per_region} objects"
    return _moved(script, scene, region, target, counted, theme, why)


def _fold_or_move(
    script: Script, scene: SceneData, region: str, catalogue: Catalogue, theme: Theme
) -> tuple[Script, list[Repair]] | None:
    folded = _fold(script, scene, region, catalogue, theme)
    return folded or _move(script, scene, region, catalogue, theme)


def _drop_highlight(script: Script, name: str, n: int) -> tuple[int, int] | None:
    for step in reversed(script.steps[:n]):
        for stage in reversed(step.stages):
            for motion in reversed(stage):
                if motion.verb != "highlight" or name not in {t.name for t in motion.targets}:
                    continue
                motion.targets = [target for target in motion.targets if target.name != name]
                if not motion.targets:
                    stage.remove(motion)
                if not stage:
                    step.stages.remove(stage)
                return (motion.line, step.n) if step.stages else None
    return None


def _unfocus(
    script: Script, scene: SceneData, n: int, catalogue: Catalogue, theme: Theme
) -> tuple[Script, list[Repair]] | None:
    focus = composition_facts(scene, catalogue, theme).focus[n - 1]
    untouchable = _untouchable(script, scene)
    repaired = script.model_copy(deep=True)
    declared = {d.name: d for d in repaired.declarations}
    why = f"so step {n} ends with one object in focus"
    repairs = []
    for name in focus[theme.composition.accent_focus :]:
        if name in untouchable or name not in declared:
            return None
        declaration = declared[name]
        kept = [
            s
            for s in declaration.settings
            if not (s.key == "color" and isinstance(s.value, Ref) and s.value.name == "accent")
        ]
        if len(kept) < len(declaration.settings):
            declaration.settings = kept
            text = f"line {declaration.line}: dropped the accent colour from {name}, {why}"
            repairs.append(Repair(kind="unfocus", line=declaration.line, text=text))
        if scene.snapshots[n].get(f"{name}.highlight", 0) > 0:
            dropped = _drop_highlight(repaired, name, n)
            if dropped is None:
                return None
            line, k = dropped
            text = f"line {line}: dropped {name} from highlight in step {k}, {why}"
            repairs.append(Repair(kind="unfocus", line=line, text=text))
    return (repaired, repairs) if repairs else None


_REPAIRERS: dict[str, Repairer] = {
    "reserved_name": _rename_reserved,
    "one_idea": _defer,
    "crowded_region": _fold_or_move,
    "accent_focus": _unfocus,
}


def _subject(problem: Problem, scene: SceneData, facts: CompositionFacts, theme: Theme) -> Subject:
    if problem.code not in ("one_idea", "accent_focus", "crowded_region"):
        return problem.code, problem.line
    limits = theme.composition
    if problem.code == "crowded_region":
        lines = {o.name: o.line for o in scene.objects}
        limit = limits.objects_per_region
        return problem.code, next(
            region
            for region, names in facts.counted.items()
            if len(names) > limit and lines[names[limit]] == problem.line
        )
    over, limit = (
        (facts.entering, limits.new_major_per_step)
        if problem.code == "one_idea"
        else (facts.focus, limits.accent_focus)
    )
    return problem.code, next(
        n
        for n, step in enumerate(scene.steps, start=1)
        if len(over[n - 1]) > limit and step.stages[0][0].line == problem.line
    )


def _compiled(script: Script, catalogue: Catalogue, theme: Theme) -> Compiled:
    scene, problems = compile_draft(script, catalogue, theme)
    if scene is None:
        return None, [((problem.code, problem.line), problem) for problem in problems]
    facts = composition_facts(scene, catalogue, theme)
    return scene, [(_subject(problem, scene, facts, theme), problem) for problem in problems]


def _lowered(
    subject: Subject,
    before: SceneData,
    after: SceneData,
    catalogue: Catalogue,
    theme: Theme,
) -> bool:
    code, region = subject
    if code != "crowded_region":
        return False
    counted = [composition_facts(scene, catalogue, theme).counted for scene in (before, after)]
    return len(counted[1].get(region, [])) < len(counted[0].get(region, []))


def _next(
    script: Script,
    compiled: Compiled,
    catalogue: Catalogue,
    theme: Theme,
    refused: set[Subject],
) -> tuple[Subject, Script, list[Repair]] | None:
    scene, problems = compiled
    for code, repairer in _REPAIRERS.items():
        found = [(s, p) for s, p in problems if p.code == code and p.severity == "error"]
        for subject, _ in sorted(found, key=lambda each: each[1].line):
            if subject in refused:
                continue
            made = repairer(script, scene, subject[1], catalogue, theme)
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
    compiled = _compiled(current, catalogue, theme)
    while len(repairs) < REPAIRS_MAX:
        found = _next(current, compiled, catalogue, theme, refused)
        if found is None:
            break
        subject, candidate, made = found
        if candidate in seen or len(repairs) + len(made) > REPAIRS_MAX:
            break
        seen.append(candidate)
        after = _compiled(candidate, catalogue, theme)
        kept = subject not in {each for each, _ in after[1]}
        before, scene = compiled[0], after[0]
        if before is not None:
            kept = scene is not None and (
                kept or _lowered(subject, before, scene, catalogue, theme)
            )
        if not kept:
            refused.add(subject)
            continue
        current, compiled = candidate, after
        repairs += made
    return Repaired(script=current, repairs=repairs)


def _relieve(
    script: Script, scene: SceneData, cause: Cause, catalogue: Catalogue, theme: Theme
) -> tuple[Script, list[Repair]] | None:
    region = cause.region
    folded = None if cause.label is None else _folded(script, scene, cause.label, catalogue)
    if folded is not None:
        repaired, label, owner = folded
        text = (
            f"line {label.line}: folded label {label.name} into {owner}'s label, "
            "so it no longer sits on another block"
        )
        return repaired, [Repair(kind="fold", line=label.line, text=text)]
    others = [each for each in scene.regions if each != region]
    if region is None or not others or not {region, *others} <= cause.crowding.keys():
        return None
    target = min(others, key=lambda each: cause.crowding[each])
    crowding = cause.crowding[region]
    if cause.code == "crowded":
        why = f"since {region} was crowded to {crowding:.2f} at step {cause.step}"
    elif cause.code == "restore":
        why = (
            f"since step {cause.step} did not restore while {region} was crowded to {crowding:.2f}"
        )
    else:
        why = f"since a label sat on another block in {region} at step {cause.step}"
    counted = composition_facts(scene, catalogue, theme).counted
    return _moved(script, scene, region, target, counted, theme, why)


def _widened(span: Span, low: float, high: float) -> Span:
    union_low, union_high = min(span.low, low), max(span.high, high)
    width = union_high - union_low
    exponent = math.floor(math.log10(width))
    q = 10**exponent / 2
    digits = max(0, 1 - exponent)
    wide_low = round(math.floor((union_low - width / 8) / q) * q, digits)
    wide_high = round(math.ceil((union_high + width / 8) / q) * q, digits)
    return Span(
        low=wide_low if low < span.low else span.low,
        high=wide_high if high > span.high else span.high,
    )


def _widen_spans(
    declaration: Declaration, cause: Cause, keys: tuple[str, ...], why: str
) -> list[Repair]:
    repairs = []
    for setting in declaration.settings:
        span = setting.value
        if setting.key not in keys or not isinstance(span, Span) or setting.key not in cause.reach:
            continue
        widened = _widened(span, *cause.reach[setting.key])
        if widened == span:
            continue
        setting.value = widened
        text = (
            f"line {declaration.line}: widened {declaration.name} {setting.key} from "
            f"{_number(span.low)}..{_number(span.high)} to "
            f"{_number(widened.low)}..{_number(widened.high)} {why}"
        )
        repairs.append(Repair(kind="widen", line=declaration.line, text=text))
    return repairs


def _widen(
    script: Script, scene: SceneData, cause: Cause, done: list[Repair]
) -> tuple[Script, list[Repair]] | None:
    repaired = script.model_copy(deep=True)
    declared = {d.name: d for d in repaired.declarations}
    axes = declared.get(cause.axes or "")
    untouchable = _untouchable(script, scene)
    if axes is None or axes.name in untouchable:
        return None
    widenings = sum(1 for each in done if each.kind == "widen" and each.line == axes.line)
    why = f"to hold every value of {cause.dial}" if cause.dial else "to hold every point on it"
    repairs = _widen_spans(axes, cause, ("x", "y"), why)
    if widenings >= WIDENINGS_MAX or widenings + len(repairs) > WIDENINGS_MAX:
        return None
    on = Ref(name=axes.name)
    plots = {o.name for o in scene.objects if o.kind == "plot" and o.settings.get("on") == on}
    for plot in repaired.declarations:
        if plot.name in plots - untouchable:
            repairs += _widen_spans(plot, cause, ("x",), why)
    return (repaired, repairs) if repairs else None


def repair_layout(
    script: Script, causes: list[Cause], catalogue: Catalogue, theme: Theme, done: list[Repair]
) -> Repaired | None:
    scene, _ = compile_draft(script, catalogue, theme)
    if scene is None:
        return None
    for cause in causes:
        made = (
            _widen(script, scene, cause, done)
            if cause.code == "off_axes"
            else _relieve(script, scene, cause, catalogue, theme)
        )
        if made is not None and len(done) + len(made[1]) <= REPAIRS_MAX:
            return Repaired(script=made[0], repairs=[*done, *made[1]], looked=True)
    return None
