import asyncio
import json
import re
from collections import Counter
from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from tutor.lesson import Figure, LessonPlan, Point, Scene, Step
from tutor.motion.figures import figure_numbers
from tutor.planner import PIECES, named_paths, show_fault, unknown_names
from tutor.prompt import TurnPrompt
from tutor.reasoning import (
    ReasoningClient,
    ToolFailure,
    absent_empties,
    call_strict,
    call_tool,
    response_format,
    untitled_schema,
)
from tutor.said import grouped, number_text, stand_ins

IDEA_ID = r"^[a-z][a-z0-9-]{0,22}$"
CATCH_UP_SUFFIX = "-catch-up"
MAP_ERROR = "map: error: "
FIGURES_MAX = 80

QuestionKind = Literal["predict", "explain"]
Term = Annotated[str, StringConstraints(min_length=1, max_length=60)]
Example = Annotated[
    str,
    Field(
        min_length=1,
        max_length=600,
        description=(
            "The running example: one setting with named people or things and real numbers, "
            "that every question, expectation and correction is set in."
        ),
    ),
]
Protagonist = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=60),
    Field(
        description=(
            "The person or thing the running example follows, named outright, as the example "
            "writes the name."
        )
    ),
]
Detail = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
Details = Annotated[
    list[Detail],
    Field(
        min_length=1,
        max_length=30,
        description=(
            "A JSON array of every name, place, setting detail and number the running example "
            "tells, each a short phrase written as the example writes it, never a string."
        ),
    ),
]
Figures = Annotated[
    list[Figure],
    Field(
        default_factory=list,
        max_length=FIGURES_MAX,
        description=(
            "A JSON array of every amount the lesson will say or show, each with its quantity, "
            "its setting, its value as a number and its unit, never a string."
        ),
    ),
]


class MapQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=300, description="The question, as spoken.")
    expects: list[Point] = Field(
        min_length=1,
        max_length=3,
        description="One to three short points a complete answer contains.",
    )


class Misconception(BaseModel):
    model_config = ConfigDict(extra="forbid")

    belief: str = Field(min_length=1, max_length=300, description="The mistaken belief.")
    correction: str = Field(
        min_length=1,
        max_length=300,
        description="Says only what is true and why, never opening with a verdict on the belief.",
    )


class CatchUp(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_by_name=True, validate_by_alias=True)

    title: str = Field(
        alias="heading",
        min_length=1,
        max_length=80,
        description=(
            "Under eight words. Write a possessive with its straight apostrophe, never dropping it."
        ),
    )
    show: str = Field(
        min_length=1, max_length=600, description="What the picture shows as a whole."
    )
    steps: list[Step] = Field(
        min_length=3, max_length=3, description="Exactly three steps, none of which asks."
    )


class CoreIdea(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(
        pattern=IDEA_ID,
        description="One to three short words joined by hyphens, at most 23 characters in all.",
    )
    title: str = Field(
        min_length=1,
        max_length=80,
        description=(
            "Under eight words. A title names the topic and never states the result. "
            "Write a possessive with its straight apostrophe, never dropping it."
        ),
    )
    needs: list[str] = Field(description="The ids of the direct prerequisites; [] for none.")
    threshold: bool = Field(description="True on one or two ideas of the map.")
    expectations: list[Point] = Field(
        min_length=2,
        max_length=4,
        description="Required. Two to four points a complete explanation of the idea contains.",
    )
    misconceptions: list[Misconception] = Field(
        max_length=4, description="Zero to four common wrong beliefs; [] for none."
    )
    predict: MapQuestion = Field(description="What will happen in a small concrete situation.")
    explain: MapQuestion = Field(description="Explain the idea or why it holds.")


class Idea(CoreIdea):
    recall: list[MapQuestion] = Field(
        min_length=2, max_length=2, description="Exactly two cued recall questions."
    )
    catch_up: CatchUp = Field(description="A three-step scene of 60 to 90 seconds, no asks.")


class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ideas: list[str] = Field(
        min_length=2, max_length=2, description="The two idea ids learners confuse."
    )
    question: MapQuestion = Field(description="Which one of the two applies, and why.")


class Transfer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idea: str = Field(description="The id of the idea.")
    questions: list[MapQuestion] = Field(
        min_length=2, max_length=2, description="Exactly two transfer questions."
    )


class MapCore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    example: Example
    protagonist: Protagonist
    details: Details
    figures: Figures
    ideas: list[CoreIdea] = Field(
        min_length=6,
        max_length=12,
        description="A JSON array of 6 to 12 idea objects, never a string.",
    )
    terms: list[Term] = Field(
        min_length=1,
        max_length=30,
        description="A JSON array of 1 to 30 technical words, never a string.",
    )

    def idea(self, idea_id: str) -> CoreIdea:
        for idea in self.ideas:
            if idea.id == idea_id:
                return idea
        raise KeyError(idea_id)


class MapView(MapCore):
    ideas: list[Idea] = Field(
        min_length=6,
        max_length=12,
        description="A JSON array of 6 to 12 idea objects, never a string.",
    )
    pairs: list[Pair] = Field(
        min_length=1,
        max_length=3,
        description="A JSON array of 1 to 3 pair objects, never a string.",
    )

    def idea(self, idea_id: str) -> Idea:
        for idea in self.ideas:
            if idea.id == idea_id:
                return idea
        raise KeyError(idea_id)


class SubjectMap(BaseModel):
    model_config = ConfigDict(extra="forbid")

    example: Example
    protagonist: Protagonist
    details: Details
    figures: Figures
    ideas: list[Idea] = Field(
        min_length=6,
        max_length=12,
        description="A JSON array of 6 to 12 idea objects, never a string.",
    )
    terms: list[Term] = Field(
        min_length=1,
        max_length=30,
        description="A JSON array of 1 to 30 technical words, never a string.",
    )
    pairs: list[Pair] = Field(
        min_length=1,
        max_length=3,
        description="A JSON array of 1 to 3 pair objects, never a string.",
    )
    transfer: list[Transfer] = Field(
        description="A JSON array with one transfer object per idea, never a string."
    )


class RestIdea(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=IDEA_ID, description="The id of an idea of the first part.")
    recall: list[MapQuestion] = Field(
        min_length=2, max_length=2, description="Exactly two cued recall questions."
    )
    catch_up: CatchUp = Field(description="A three-step scene of 60 to 90 seconds, no asks.")


class MapRest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ideas: list[RestIdea] = Field(
        min_length=6,
        max_length=12,
        description="A JSON array of 6 to 12 idea objects, never a string.",
    )
    pairs: list[Pair] = Field(
        min_length=1,
        max_length=3,
        description="A JSON array of 1 to 3 pair objects, never a string.",
    )
    transfer: list[Transfer] = Field(
        description="A JSON array with one transfer object per idea, never a string."
    )


def _scene(idea: Idea) -> Scene:
    return Scene.model_validate({"id": idea.id + CATCH_UP_SUFFIX, **idea.catch_up.model_dump()})


def _reaches(needs: dict[str, list[str]], start: str) -> set[str]:
    seen: set[str] = set()
    todo = list(needs[start])
    while todo:
        idea_id = todo.pop()
        if idea_id not in seen:
            seen.add(idea_id)
            todo += needs[idea_id]
    return seen


def _spoken(questions: list[MapQuestion]) -> list[str]:
    return [text for question in questions for text in (question.text, *question.expects)]


def _core_texts(ideas: Sequence[CoreIdea], terms: list[str]) -> list[str]:
    texts = list(terms)
    for idea in ideas:
        texts += [idea.title, *idea.expectations]
        texts += [
            text for wrong in idea.misconceptions for text in (wrong.belief, wrong.correction)
        ]
        texts += _spoken([idea.predict, idea.explain])
    return texts


def _texts(m: SubjectMap) -> list[str]:
    texts = _core_texts(m.ideas, [*m.terms, *(figure.text() for figure in m.figures)])
    questions = [pair.question for pair in m.pairs]
    questions += [question for entry in m.transfer for question in entry.questions]
    for idea in m.ideas:
        texts += [idea.catch_up.title, idea.catch_up.show]
        texts += [text for step in idea.catch_up.steps for text in (step.teach, step.show)]
        questions += idea.recall
    return texts + _spoken(questions)


def _graph_fault(ideas: Sequence[CoreIdea]) -> str | None:
    ids = [idea.id for idea in ideas]
    repeated = [idea_id for idea_id, count in Counter(ids).items() if count > 1]
    if repeated:
        return f"{MAP_ERROR}these idea ids repeat: {', '.join(repeated)}."
    for idea in ideas:
        for need in idea.needs:
            if need == idea.id:
                return f"{MAP_ERROR}the idea {idea.id} needs itself."
            if need not in ids:
                return f"{MAP_ERROR}the idea {idea.id} needs {need}, which the map lacks."
    needs = {idea.id: idea.needs for idea in ideas}
    for idea_id in ids:
        below = _reaches(needs, idea_id)
        if idea_id in below:
            cycle = [other for other in ids if other in below and idea_id in _reaches(needs, other)]
            return f"{MAP_ERROR}the needs form a cycle through {', '.join(cycle)}."
    needed = {need for idea in ideas for need in idea.needs}
    tops = [idea_id for idea_id in ids if idea_id not in needed]
    if len(tops) != 1:
        return f"{MAP_ERROR}one idea must be needed by no other, but these are: {', '.join(tops)}."
    thresholds = [idea.id for idea in ideas if idea.threshold]
    if not 1 <= len(thresholds) <= 2:
        return f"{MAP_ERROR}{len(thresholds)} ideas are marked threshold, where one or two must be."
    return None


def _appears(phrase: str, text: str) -> bool:
    words = r"\s+".join(re.escape(word) for word in phrase.split())
    return re.search(rf"(?<!\w){words}(?!\w)", text, re.IGNORECASE) is not None


def _example_fault(example: str, protagonist: str, details: list[str]) -> str | None:
    if not _appears(protagonist, example):
        return f"{MAP_ERROR}the protagonist {protagonist} is not in the example."
    missing = [detail for detail in details if not _appears(detail, example)]
    if missing:
        return (
            f"{MAP_ERROR}these details are not in the example, written as there: "
            f"{'; '.join(missing)}."
        )
    return None


def _figure_fault(figures: list[Figure], details: list[str]) -> str | None:
    held: dict[tuple[str, str], float] = {}
    for figure in figures:
        key = (" ".join(figure.quantity.lower().split()), " ".join(figure.at.lower().split()))
        value = held.setdefault(key, figure.value)
        if value != figure.value:
            return (
                f"{MAP_ERROR}{figure.quantity} {figure.at} has two figures, "
                f"{number_text(value)} and {number_text(figure.value)}; one quantity has one "
                "figure at one setting."
            )
    values = {figure.value for figure in figures}
    missing = [detail for detail in details if figure_numbers(detail) - values]
    if missing:
        return f"{MAP_ERROR}these details hold a number no figure has: {'; '.join(missing)}."
    return None


def _grouped_fault(protagonist: str, texts: Sequence[str]) -> str | None:
    found = [phrase for text in texts for phrase in grouped(text, protagonist)]
    if not found:
        return None
    return (
        f"{MAP_ERROR}these place the protagonist in a group: {'; '.join(found)}. A line about "
        "other people leaves the name out."
    )


def _core_fault(core: MapCore) -> str | None:
    fault = (
        _example_fault(core.example, core.protagonist, core.details)
        or _figure_fault(core.figures, core.details)
        or _graph_fault(core.ideas)
    )
    figures = [figure.text() for figure in core.figures]
    texts = _core_texts(core.ideas, [*core.terms, *figures])
    if fault is None and named_paths(texts):
        return f"{MAP_ERROR}the map names a source position."
    return fault or _grouped_fault(core.protagonist, [core.example, *texts])


def map_fault(m: SubjectMap) -> str | None:
    fault = _example_fault(m.example, m.protagonist, m.details) or _graph_fault(m.ideas)
    if fault is not None:
        return fault
    ids = [idea.id for idea in m.ideas]
    covered = Counter(entry.idea for entry in m.transfer)
    if covered != Counter(ids):
        wrong = [idea_id for idea_id in ids if covered[idea_id] != 1]
        wrong += [idea_id for idea_id in covered if idea_id not in ids]
        return f"{MAP_ERROR}the transfer entries must cover each idea once: {', '.join(wrong)}."
    for pair in m.pairs:
        first, second = pair.ideas
        if first == second or first not in ids or second not in ids:
            return (
                f"{MAP_ERROR}the pair {first}, {second} must name two different ideas of the map."
            )
    for idea in m.ideas:
        for number, step in enumerate(idea.catch_up.steps, start=1):
            if step.ask.strip() or step.kind or step.idea.strip() or step.expects:
                return f"{MAP_ERROR}step {number} of the catch-up for {idea.id} asks a question."
            if not step.teach.strip():
                return f"{MAP_ERROR}step {number} of the catch-up for {idea.id} has no teach line."
    texts = _texts(m)
    if named_paths(texts):
        return f"{MAP_ERROR}the map names a source position."
    fault = _grouped_fault(m.protagonist, [m.example, *texts])
    if fault is not None:
        return fault
    plan = LessonPlan(profile="", scenes=[_scene(idea) for idea in m.ideas])
    unknown = unknown_names(plan, PIECES)
    if unknown:
        return f"{MAP_ERROR}a catch-up show line names pieces the list lacks: {', '.join(unknown)}."
    for idea in m.ideas:
        shows = [idea.catch_up.show, *(step.show for step in idea.catch_up.steps)]
        found = show_fault(shows, m.figures)
        if found is not None:
            return f"{MAP_ERROR}the catch-up for {idea.id}: {found}."
    return None


def map_view(m: SubjectMap) -> MapView:
    return MapView.model_validate(m.model_dump(exclude={"transfer"}))


def main_chain(view: MapCore) -> list[str]:
    needed = {need for idea in view.ideas for need in idea.needs}
    (top,) = [idea.id for idea in view.ideas if idea.id not in needed]
    depths: dict[str, int] = {}

    def depth(idea_id: str) -> int:
        if idea_id not in depths:
            needs = view.idea(idea_id).needs
            depths[idea_id] = 1 + max(map(depth, needs)) if needs else 0
        return depths[idea_id]

    chain = [top]
    while needs := view.idea(chain[-1]).needs:
        deepest = max(map(depth, needs))
        chain.append(next(need for need in needs if depth(need) == deepest))
    return chain[::-1]


def branches(view: MapCore) -> list[tuple[str, str]]:
    chain = main_chain(view)
    found: list[tuple[str, str]] = []
    for join in chain:
        for need in view.idea(join).needs:
            if need not in chain and need not in (branch for branch, _ in found):
                found.append((need, join))
    return found


def prerequisites(view: MapCore, idea_id: str) -> set[str]:
    return _reaches({idea.id: idea.needs for idea in view.ideas}, idea_id)


def catch_up_scene(view: MapView, idea_id: str) -> Scene:
    return _scene(view.idea(idea_id))


class ReviewFault(BaseModel):
    category: Literal[
        "wrong_point", "gives_away", "off_example", "restates", "unclear", "register", "other"
    ] = Field(
        description=(
            "wrong_point: a wrong expected point or a wrong correction; gives_away: a question "
            "that gives away its own answer, or an idea's title that states the result the idea "
            "teaches; off_example: a line other than a transfer question "
            "that is not set in the running example; restates: a question whose best answer only "
            "restates a fact the running example already states; unclear: a question with no one "
            "best answer a person who knows the idea would give, or a line a listener cannot "
            "follow; register: a line not written for an adult; other: any other teaching fault"
        )
    )
    idea: str = Field(
        min_length=1,
        max_length=100,
        description="the idea id the fault sits under; for a pair, its two idea ids joined by and",
    )
    field: Literal["core", "recall", "catch_up", "pair", "transfer"] = Field(
        description="the part of the map the fault sits in; core for the first part"
    )
    item: str = Field(
        min_length=1,
        max_length=100,
        description=(
            "the entry and line as the version labels them, such as Recall 2, Step 3 Teach, "
            "Question 1 Expects, or Catch-up for the catch-up as a whole; in the core, the field "
            "as the JSON names it, such as explain or misconceptions 2 correction"
        ),
    )
    what: str = Field(
        min_length=1, max_length=500, description="what is wrong, in one or two sentences"
    )


class MapVerdict(BaseModel):
    faults: list[ReviewFault] = Field(
        max_length=120, description="every fault found, one entry per item"
    )

    def passed(self) -> bool:
        failing = ("wrong_point", "unclear", "register", "off_example", "restates")
        return all(fault.category not in failing for fault in self.faults)


def _asked(label: str, expects: str, question: MapQuestion) -> list[tuple[str, str]]:
    return [(label, question.text), *((expects, point) for point in question.expects)]


def stand_in_faults(m: SubjectMap) -> list[ReviewFault]:
    needed = {need for idea in m.ideas for need in idea.needs}
    top = next(idea.id for idea in m.ideas if idea.id not in needed)
    lines = [(top, "core", "example", m.example)]
    for idea in m.ideas:
        core = [("title", idea.title)]
        core += [(f"expectations {k}", point) for k, point in enumerate(idea.expectations, 1)]
        for k, wrong in enumerate(idea.misconceptions, 1):
            core += [
                (f"misconceptions {k} belief", wrong.belief),
                (f"misconceptions {k} correction", wrong.correction),
            ]
        core += _asked("predict", "predict expects", idea.predict)
        core += _asked("explain", "explain expects", idea.explain)
        lines += [(idea.id, "core", item, text) for item, text in core]
        for k, question in enumerate(idea.recall, 1):
            asked = _asked(f"Recall {k}", f"Recall {k} Expects", question)
            lines += [(idea.id, "recall", item, text) for item, text in asked]
        drawn = [("Catch-up", idea.catch_up.title), ("Show", idea.catch_up.show)]
        for k, step in enumerate(idea.catch_up.steps, 1):
            drawn += [(f"Step {k} Teach", step.teach), (f"Step {k} Show", step.show)]
        lines += [(idea.id, "catch_up", item, text) for item, text in drawn]
    for pair in m.pairs:
        asked = _asked("Question", "Question Expects", pair.question)
        lines += [(" and ".join(pair.ideas), "pair", item, text) for item, text in asked]
    for entry in m.transfer:
        for k, question in enumerate(entry.questions, 1):
            asked = _asked(f"Question {k}", f"Question {k} Expects", question)
            lines += [(entry.idea, "transfer", item, text) for item, text in asked]
    return [
        ReviewFault(
            category="unclear",
            idea=idea_id,
            field=field,
            item=item,
            what=f'The line says "{phrase}", a stand-in or an answer format, '
            "where the running example belongs.",
        )
        for idea_id, field, item, text in lines
        for phrase in stand_ins(text)
    ]


MAP_CHECK_PROMPT = """
You review the second part of a subject map for a spoken lesson. A voice tutor uses the map to
find out what a learner already knows, to teach the subject idea by idea, and to check what they
have learned. You are given the subject, the map's first part (the core) as JSON, and one version
of the second part as text.

The core holds the running example, one setting with named people or things and real numbers,
and the ideas: for each, its id, title, needs, expectations, misconceptions with their
corrections, and two diagnostic questions, predict and explain. The map is written for an adult.
Every question has one best answer that a person who knows the idea would give.

The second part holds, for every idea, two recall questions and a catch-up; then pairs; then
transfer questions, two per idea. A recall question is a cued question for later retrieval. A
catch-up is a three-step scene of about a minute for a learner who missed the idea, teaching the
running example from another angle: under its title, Show is what its picture shows as a whole,
and in each step Teach is what the voice says while the step is drawn and Show is the one change
drawn on the picture. A pair names two ideas learners confuse, with a question that tells them
apart. A transfer question tests whether the learner can use the idea beyond what a lesson
shows, so it alone leaves the running example. Expects lists the points a complete answer to a
question contains; the tutor marks the learner's answer against them.

Read every line as the learner meets it: questions and teach lines are heard, never seen, and
show lines are what is drawn while the voice speaks. Check every item of the version and list
every teaching fault you find. Each fault takes one of these categories:
- wrong_point: an expected point or a correction that is wrong, so a learner who answers or
  learns correctly would be marked or taught wrongly;
- gives_away: a question that gives away its own answer, so the learner can answer it from the
  wording alone without knowing the idea, or an idea's title that states the result the idea
  teaches, since the learner reads the title while the idea's questions are open;
- off_example: a line other than a transfer question that is not set in the running example,
  one that moves to another setting or speaks in general where the example's own people, things
  and numbers belong;
- restates: a question whose best answer only restates a fact the running example already
  states, so it can be answered by repeating the setting instead of using the idea;
- unclear: a question that has no one best answer a person who knows the idea would give, or a
  line a listener cannot follow;
- register: a line not written for an adult: an example set among toys, in a children's setting
  or in a farmyard puzzle, or a correction that opens with a verdict such as "That is wrong"
  instead of saying only what is true and why;
- other: any other fault that would mislead, confuse or fail a learner; say what it is.

Check the core too, but only for off_example, restates, unclear and register faults: read its
questions with their expects, its expectations, and its beliefs with their corrections. Read its
titles for gives_away as well. Whether the core is correct is not yours to judge; list
wrong_point and every other category only in the second part.

Give each fault where it sits: the idea id (for a pair, its two idea ids), the field (core,
recall, catch_up, pair or transfer) and the item. In the second part the item is as the version
labels it, such as Recall 2, Step 3 Teach, Question 1 Expects, or Catch-up for a fault in a
catch-up as a whole. In the core the item names the field as the JSON does, counting entries
from 1, such as title, explain, predict expects, expectations 2 or misconceptions 2 correction.
A fault that recurs in several items is listed once at each item. Two different faults in one
item are two entries.
Say in what, in one or two plain sentences, what is wrong. List only real faults, not matters of
taste; if a version has none, the list is empty.
""".strip()

MAP_CHECK_FORMAT = response_format("write_review", MapVerdict)


def _fit(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'body'}: {item['msg']}"
        for item in exc.errors()
    )


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _question(lines: list[str], indent: str, label: str, question: MapQuestion) -> None:
    lines.append(f"{indent}- **{label}:** {_clean(question.text)}")
    points = [_clean(point) for point in question.expects if _clean(point)]
    if points:
        lines.append(f"{indent}  - **Expects**")
        lines.extend(f"{indent}    - {point}" for point in points)


def rest_text(m: SubjectMap) -> str:
    lines = ["#### Ideas", ""]
    for idea in m.ideas:
        lines += [f"##### {idea.id}", ""]
        for k, question in enumerate(idea.recall, 1):
            _question(lines, "", f"Recall {k}", question)
        lines.append(f"- **Catch-up:** {_clean(idea.catch_up.title)}")
        if _clean(idea.catch_up.show):
            lines.append(f"  - **Show:** {_clean(idea.catch_up.show)}")
        for k, step in enumerate(idea.catch_up.steps, 1):
            lines.append(f"  - **Step {k}**")
            for label, value in (
                ("Teach", step.teach),
                ("Show", step.show),
                ("Ask", step.ask),
                ("Kind", step.kind or ""),
                ("Targets idea", step.idea),
            ):
                if _clean(value):
                    lines.append(f"    - **{label}:** {_clean(value)}")
            points = [_clean(point) for point in step.expects if _clean(point)]
            if points:
                lines.append("    - **Expects**")
                lines.extend(f"      - {point}" for point in points)
        lines.append("")
    lines += ["#### Pairs", ""]
    for k, pair in enumerate(m.pairs, 1):
        lines.append(f"- **Pair {k}:** {' and '.join(pair.ideas)}")
        _question(lines, "  ", "Question", pair.question)
    lines += ["", "#### Transfer", ""]
    rank = {idea.id: k for k, idea in enumerate(m.ideas)}
    for entry in sorted(m.transfer, key=lambda entry: rank[entry.idea]):
        lines.append(f"- **Transfer for:** {entry.idea}")
        for k, question in enumerate(entry.questions, 1):
            _question(lines, "  ", f"Question {k}", question)
    return "\n".join(lines).strip()


async def check_map(
    reasoning: ReasoningClient,
    subject: str,
    m: SubjectMap,
    *,
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> MapVerdict | str:
    core = MapCore(
        example=m.example,
        protagonist=m.protagonist,
        details=m.details,
        figures=m.figures,
        ideas=[
            CoreIdea.model_validate(idea.model_dump(include=set(CoreIdea.model_fields)))
            for idea in m.ideas
        ],
        terms=m.terms,
    )
    user = (
        f"Subject: {subject}\nCore: {core.model_dump_json(by_alias=True)}\n\n"
        f"Second part, one version:\n\n{rest_text(m)}"
    )
    body = await call_strict(
        reasoning,
        TurnPrompt(system=MAP_CHECK_PROMPT, user_text=user),
        MAP_CHECK_FORMAT,
        model=model,
        effort=effort,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
    if isinstance(body, ToolFailure):
        return f"{body.code}: {body.detail}"
    try:
        return MapVerdict.model_validate(body)
    except ValidationError as exc:
        return f"refused: the review does not fit write_review: {_fit(exc)}"


MAP_CORE_TOOL = "write_map_core"
# only the tool requires figures: a recorded map from before them still loads
_CORE_SCHEMA = untitled_schema(MapCore)
_CORE_SCHEMA["required"].append("figures")
MAP_CORE_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": MAP_CORE_TOOL,
            "description": (
                "Hand over the map's first part: the running example with its protagonist, "
                "details and figures, then 6 to 12 ideas with "
                "their needs, threshold flags, expectations, misconceptions and two diagnostic "
                "questions, and the terms."
            ),
            "parameters": _CORE_SCHEMA,
        },
    }
]

ANSWER_LINE = (
    "A question's best answer is never a fact the running example already states; it asks for "
    "what follows from those facts, or why."
)

MAP_CORE_PROMPT = f"""
You write the first part of the subject map for a spoken lesson. A voice tutor uses the map to
find out what a learner already knows, to teach the subject idea by idea, and to check what they
have learned. This part holds the running example, then the ideas, with their needs, threshold
flags, expectations, misconceptions and two diagnostic questions each, and the subject's terms;
a second call writes the rest of the map from it. The map describes the subject, not any
learner: never assume who will learn it. You produce exactly one call to write_map_core and no
prose.

Register. The map is written for an adult. Its examples come from the subject's real uses, or
else from adult everyday life; never toys, children's settings or farmyard puzzles.

Running example. Write example first, before the ideas: one concrete setting from the subject,
with named people or things and real numbers, at most 600 characters. The whole lesson is
taught on it. Every question, expectation and correction of this part is set in it and names
its people, things and numbers, never cases or conditions in general. Then name its
protagonist: the person or thing the example follows, named outright, written as the example
writes the name. The protagonist keeps the state and the moment the example gives and is never
placed in a group: a line about other people leaves the name out, so one thousand sick adults and
never one thousand sick adults like the protagonist. Then list its details: every name, place,
setting detail and number the example tells, each a short phrase written as the example writes it,
so the tutor can tell which of them the learner has already heard.

Figures. List every amount the lesson will say or show, for every setting its ideas name, in this
one call; nothing later adds a figure. One quantity has one figure at one setting for the whole
lesson, and every line, plan and picture uses it. Each figure names its quantity, its setting in
at, its value as a number and its unit. at names a concrete setting, with a number where the
setting is a number, such as at five dollars or of 200 adults, never above, low or more. The same
rate over 200 people and over 1000 people is two settings, so two figures. Every number in details
has a figure of that value. A figure the example does not tell stays out of details, so it is not
tracked as told.

Ideas. Break the subject into 6 to 12 ideas. Each idea is one thing a learner can understand or
fail to understand on its own. Give each idea a short unique id (lowercase letters, digits and
hyphens, starting with a letter, at most 23 characters) and a title under eight words. A title
names the topic and never states the result, since the outline shows it while the idea's
questions are still open: price and supply, never higher prices raise supply.

Needs. List in needs the ids of the ideas a learner must understand first, most important
first. Only direct prerequisites: if b needs a and c needs b, c does not list a. The ideas form
a graph with no cycles, and exactly one idea, the top, is needed by no other: the subject
itself as a whole. Every other idea leads up to it. Most subjects have one long line of ideas
up to the top with a few side ideas joining it.

Threshold. Set threshold true on one or two ideas: the ideas that, once grasped, reorganize the
subject, and that learners most often get stuck on. Every other idea is false.

Expectations. For each idea, two to four short points that a complete explanation of the idea
contains, told in the running example. Each is one plain sentence a tutor can check an answer
against.

Misconceptions. For each idea, zero to four beliefs learners commonly hold about it that are
wrong. Give only real, common mistakes, never a made-up one to fill the list. The belief says
what the learner thinks, in their words. The correction says only what is true and why, in one
or two sentences set in the running example. The tutor speaks it right after stating the
belief, so it never opens with a verdict such as "That is wrong".

Questions. Every question is spoken aloud by the tutor and answered aloud by the learner, so it
is short, under 250 characters, has no symbols to read out, no lists, no diagrams, and
can be answered aloud. A question asks for what the running example makes definite, and has
one best answer: the answer a person who knows the idea would give. It names the example's
things and numbers and leaves the reasoning out, so the learner supplies it. {ANSWER_LINE}
Each question carries one to three expects: the short points that answer contains. For each idea
write:
- predict: describes a moment in the running example and asks what will happen there, before
  any teaching;
- explain: asks the learner why something in the running example comes out as it does. The
  question rests on facts the example states, and any other outcome is put inside the question as
  a supposition, never as already so or as something someone said. Its expects never restate the
  moment, setting or setup the question itself states; each one is a reason or result the answer
  must give.

Terms. At map level, 1 to 30 terms: the subject's technical words and names a speech
recognizer might mishear, each as the learner would say it.

All text is plain English in ASCII. Questions, expects, beliefs, corrections and teach lines
are said aloud, so they hold no formula the listener would have to see. Never write a file
path, a line number or a name from source code.

Format. The call's arguments are one JSON object. Fill every field of every idea, expectations
included, for every idea. details, figures, ideas and terms are JSON arrays, never strings \
holding JSON. An
id is one to three short words joined by hyphens, at most 23 characters in all, such as
light-capture or base-rates.
""".strip()

MAP_REST_FORMAT = response_format("write_map_rest", MapRest)

MAP_REST_PROMPT = (
    f"""
You write the second part of the subject map for a spoken lesson. A voice tutor uses the map to
find out what a learner already knows, to teach the subject idea by idea, and to check what they
have learned. You are given the subject and the map's first part as JSON: its running example,
its ideas, each with its id, title, needs, threshold flag, expectations, misconceptions and
two diagnostic questions, and its terms. Write, for every idea of the first part, in the same
order and under the same id, its two recall questions and its catch-up; then the map's pairs
and one transfer entry per idea. Keep to what the first part says each idea is. Every recall
question, catch-up line and pair is set in the running example and names its people, things
and numbers, never cases or conditions in general. The protagonist keeps the state and the moment
the example gives and is never placed in a group: a line about other people leaves the name out,
so one thousand sick adults and never one thousand sick adults like the protagonist. You produce
exactly one call to write_map_rest and no prose.

Register. The map is written for an adult. Its examples come from the subject's real uses, or
else from adult everyday life; never toys, children's settings or farmyard puzzles.

Questions. Every question is spoken aloud by the tutor and answered aloud by the learner,
so it is short, under 250 characters, has no symbols to read out, no lists, no diagrams, and
can be answered aloud. A question asks for what the running example makes definite, and has
one best answer: the answer a person who knows the idea would give. It names the example's
things and numbers and leaves the reasoning out, so the learner supplies it. {ANSWER_LINE}
Each question carries one to three expects: the short points that answer contains. For each idea
write:
- recall: exactly two cued questions for later retrieval, each naming a cue (a person, thing or
  number from the running example) that points the learner at the idea without giving the
  answer.

Catch-up. For each idea, a catch_up: a short three-step scene the tutor can teach in 60 to 90
seconds when a learner is weak on the idea. It teaches the running example from another angle
than a full lesson would. It has a heading under eight words, a
show line saying what its picture shows as a whole, and exactly three steps, each with a teach
line and a show line and no ask: no question, kind, idea or expects. The teach line is what the
voice teaches while the step is drawn, written about the subject, never about the picture. The
show line is the one visible change to the picture. A show line's numbers are the map's figures,
listed in the first part; a span written N to M is a scale and may hold others. A show line never
counts the picture's own parts, so groups, never two groups. A chart's title names what every part
of the chart shows. The parts of one picture share one unit, and a picture names no idea that no
line teaches. A table's price or quantity column holds that figure in every row, never a word.
Text on the canvas is short labels, numbers and equations. The builder draws only the pieces
listed under Pieces at the end. A show line that adds a piece names it by its name in that
list, written as listed, such as number_line or bars, and gives its numbers. A show line holds
no code, no place on the board and no region. When nothing in the list suits a step, its show
line begins needs:, names the missing piece, then says the picture in plain words.

Pairs. At map level, one to three pairs of ideas learners easily confuse. Each pair names its
two idea ids and one question about a moment in the running example that asks which one of the
two applies there, and why, with its expects.

Transfer. For every idea, exactly one transfer entry naming the idea, with exactly two
questions that test whether the learner can use the idea beyond what a lesson shows. They alone
leave the running example. Each follows a different one of these four templates:
- apply the idea in a new situation, a surface a lesson on it would not use;
- change one number or setting and ask what changes;
- a flawed claim built from the idea's misconceptions, which the learner diagnoses;
- a comparison with a neighbouring idea, asking how the two differ.
Transfer questions are spoken too, with their expects.

All text is plain English in ASCII. Questions, expects, beliefs, corrections and teach lines
are said aloud, so they hold no formula the listener would have to see. Never write a file
path, a line number or a name from source code.

Format. The call's arguments are one JSON object. Fill every field of every entry. ideas, pairs
and transfer are JSON arrays, never strings holding JSON. Each entry's id is the id of an idea
in the first part, written exactly as there.
""".strip()
    + "\n\nPieces:\n"
    + PIECES
)


def map_prompt_text() -> str:
    return "\n".join(
        [
            MAP_CORE_PROMPT,
            json.dumps(MAP_CORE_TOOLS, sort_keys=True),
            MAP_REST_PROMPT,
            json.dumps(MAP_REST_FORMAT, sort_keys=True),
        ]
    )


def join_map(core: MapCore, rest: MapRest) -> SubjectMap | str:
    ids = [idea.id for idea in core.ideas]
    held = Counter(idea.id for idea in rest.ideas)
    if held != Counter(ids):
        wrong = [idea_id for idea_id in ids if held[idea_id] != 1]
        wrong += [idea_id for idea_id in held if idea_id not in ids]
        return f"{MAP_ERROR}the rest must hold each idea of the core once: {', '.join(wrong)}."
    extra = {idea.id: idea.model_dump(by_alias=True, exclude={"id"}) for idea in rest.ideas}
    joined = SubjectMap.model_validate(
        {
            "example": core.example,
            "protagonist": core.protagonist,
            "details": core.details,
            "figures": core.figures,
            "ideas": [{**idea.model_dump(by_alias=True), **extra[idea.id]} for idea in core.ideas],
            "terms": core.terms,
            **rest.model_dump(by_alias=True, include={"pairs", "transfer"}),
        }
    )
    return map_fault(joined) or joined


def _lines(subject: str, folder: bool) -> list[str]:
    lines = [f"Subject: {subject}"]
    if folder:
        lines.append("A folder of source code is attached; the tutor can search it while teaching.")
    return lines


async def write_map_core(
    reasoning: ReasoningClient,
    subject: str,
    folder: bool,
    fault: str | None,
    *,
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> MapCore | ToolFailure:
    lines = _lines(subject, folder)
    if fault is not None:
        lines.append(
            f"Your previous call was rejected: {fault}. "
            f"Call {MAP_CORE_TOOL} again with the whole core."
        )
    body = await call_tool(
        reasoning,
        TurnPrompt(system=MAP_CORE_PROMPT, user_text="\n".join(lines)),
        MAP_CORE_TOOLS,
        model=model,
        effort=effort,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
    if isinstance(body, ToolFailure):
        return body
    try:
        core = MapCore.model_validate(body)
    except ValidationError as exc:
        return ToolFailure(
            "refused", f"{MAP_ERROR}the core does not fit {MAP_CORE_TOOL}: {_fit(exc)}"
        )
    found = await asyncio.to_thread(_core_fault, core)
    if found is not None:
        return ToolFailure("refused", found.removesuffix("."))
    return core


async def write_map_rest(
    reasoning: ReasoningClient,
    subject: str,
    folder: bool,
    core: MapCore,
    fault: str | None,
    *,
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> SubjectMap | ToolFailure:
    lines = [*_lines(subject, folder), f"First part: {core.model_dump_json(by_alias=True)}"]
    if fault is not None:
        lines.append(f"Your previous reply was rejected: {fault}. Write the whole rest again.")
    body = await call_strict(
        reasoning,
        TurnPrompt(system=MAP_REST_PROMPT, user_text="\n".join(lines)),
        MAP_REST_FORMAT,
        model=model,
        effort=effort,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
    if isinstance(body, ToolFailure):
        return body
    try:
        rest = MapRest.model_validate(absent_empties(body, MapRest))
    except ValidationError as exc:
        return ToolFailure(
            "refused", f"{MAP_ERROR}the rest does not fit write_map_rest: {_fit(exc)}"
        )
    joined = await asyncio.to_thread(join_map, core, rest)
    if isinstance(joined, str):
        return ToolFailure("refused", joined.removesuffix("."))
    return joined
