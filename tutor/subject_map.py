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
OPENING_ID = "opening"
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
Lines = Annotated[
    list[Annotated[str, StringConstraints(min_length=1, max_length=60)]],
    Field(
        description=(
            "A JSON array with one line per entry of details, in the same order: a short "
            "readable line for the example card that holds the detail as details writes it, "
            "never a string."
        )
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


class PickQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        min_length=1,
        max_length=300,
        description="The pick-one question, as spoken, with every choice said in it.",
    )
    choices: list[Annotated[str, StringConstraints(min_length=1, max_length=60)]] = Field(
        min_length=2,
        max_length=3,
        description=(
            "A JSON array of the question's two or three choices, each written as the text "
            "says it, never a string."
        ),
    )
    right: int = Field(description="The index of the right choice in choices, counting from 0.")
    why: list[Point] = Field(
        min_length=1,
        max_length=3,
        description="One to three short points an answer to why that choice is right contains.",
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
    pick: PickQuestion = Field(
        description="A pick-one question on the idea, set in the running example."
    )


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


class Pick(BaseModel):
    model_config = ConfigDict(extra="forbid")

    says: str = Field(
        min_length=1,
        max_length=80,
        description="One of the question's two answers, in a few words a learner might say.",
    )
    follows: str = Field(
        min_length=1,
        max_length=240,
        description=(
            "What the tutor says next when the learner picks this: it plays the pick out inside "
            "the story, with one small new event at most and no new name, place or number, "
            "gives no verdict and never says why."
        ),
    )


class Piece(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tells: str = Field(
        min_length=1, max_length=240, description="A sentence or two of the story, said aloud."
    )
    asks: str = Field(
        min_length=1,
        max_length=200,
        description=(
            "One either-or question about everyday judgment, put to the learner as what they "
            "would do in the protagonist's place."
        ),
    )
    picks: list[Pick] = Field(
        min_length=2,
        max_length=2,
        description="A JSON array of exactly the question's two picks, never a string.",
    )


class Picture(BaseModel):
    model_config = ConfigDict(extra="forbid")

    heading: str = Field(
        min_length=1,
        max_length=80,
        description="The picture's title, under eight words, with no subject term.",
    )
    show: str = Field(
        min_length=1, max_length=600, description="What the picture shows as a whole."
    )
    steps: list[Annotated[str, StringConstraints(min_length=1, max_length=300)]] = Field(
        min_length=3,
        max_length=5,
        description=(
            "A JSON array of three to five show lines in the order the story reaches them, each "
            "one visible change to the picture, never a string."
        ),
    )


class Teaching(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plain: str = Field(
        min_length=1,
        max_length=400,
        description="The first idea taught in plain words out of the story, with no subject term.",
    )
    term: Term = Field(
        description="The subject's word for the first idea, written as one of terms."
    )
    names: str = Field(
        min_length=1,
        max_length=200,
        description="The one sentence saying this is what the subject calls it, term included.",
    )


class Opening(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pieces: list[Piece] = Field(
        min_length=2,
        max_length=3,
        description=(
            "A JSON array of the story's two or three pieces in the order they are said, never "
            "a string."
        ),
    )
    spare: list[Piece] = Field(
        min_length=2,
        max_length=3,
        description=(
            "A JSON array of two or three more pieces of the same kind, for the tutor to say in "
            "a wait, never a string."
        ),
    )
    picture: Picture = Field(
        description="One simple picture of the story, with the example's own names and units."
    )
    teaching: Teaching = Field(
        description="The first idea, taught out of the story and then named."
    )
    right: Literal[0, 1] = Field(
        description=(
            "The index, 0 or 1, of the pick of the last piece that the first idea bears out."
        )
    )
    why: list[Point] = Field(
        min_length=1,
        max_length=3,
        description=(
            "One to three short points an answer to why that pick is the right one contains."
        ),
    )


class Breaks(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idea: str = Field(
        description=(
            "The id of the idea at which the situation stops matching the subject, never the "
            "first idea."
        )
    )
    what: str = Field(
        min_length=1,
        max_length=300,
        description="What differs there between the situation and the subject.",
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
    opening: Opening = Field(description="The story that opens the lesson, with its picture.")
    breaks: Breaks = Field(description="Where the running example stops matching the subject.")
    lines: Lines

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
    opening: Opening = Field(description="The story that opens the lesson, with its picture.")
    breaks: Breaks = Field(description="Where the running example stops matching the subject.")
    lines: Lines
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


def opening_scene(core: MapCore) -> Scene:
    picture = core.opening.picture
    return Scene(
        id=OPENING_ID,
        heading=picture.heading,
        show=picture.show,
        steps=[Step(show=line) for line in picture.steps],
    )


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


def _opening_fault(core: MapCore) -> str | None:
    if len(core.lines) != len(core.details):
        return (
            f"{MAP_ERROR}lines holds {len(core.lines)} lines for {len(core.details)} details; it "
            "holds one line per detail, in the details' order."
        )
    for number, (line, detail) in enumerate(zip(core.lines, core.details), start=1):
        if not _appears(detail, line):
            return (
                f"{MAP_ERROR}line {number} does not hold its detail exactly as details writes it: "
                f"{detail}."
            )
    opening = core.opening
    values = {figure.value for figure in core.figures}
    told = [(f"opening piece {n}", piece) for n, piece in enumerate(opening.pieces, start=1)]
    told += [(f"spare piece {n}", piece) for n, piece in enumerate(opening.spare, start=1)]
    for label, piece in told:
        outside = sorted(figure_numbers(piece.tells) - values)
        if outside:
            return (
                f"{MAP_ERROR}the tells of {label} holds {', '.join(map(number_text, outside))}, "
                "which no figure has; a tells line's numbers are the map's figures."
            )
    scene = opening_scene(core)
    unknown = unknown_names(LessonPlan(profile="", scenes=[scene]), PIECES)
    if unknown:
        return (
            f"{MAP_ERROR}an opening picture line names pieces the list lacks: {', '.join(unknown)}."
        )
    found = show_fault([scene.show, *(step.show for step in scene.steps)], core.figures)
    if found is not None:
        return f"{MAP_ERROR}the opening picture: {found}."
    if core.breaks.idea not in (idea.id for idea in core.ideas):
        return f"{MAP_ERROR}breaks.idea is {core.breaks.idea}, which is no idea of the map."
    if core.breaks.idea == main_chain(core)[0]:
        return (
            f"{MAP_ERROR}breaks.idea is {core.breaks.idea}, the first idea, which the opening "
            "teaches; the break sits at a later idea."
        )
    for idea in core.ideas:
        pick = idea.pick
        if not 0 <= pick.right < len(pick.choices):
            return (
                f"{MAP_ERROR}the pick of {idea.id} has right {pick.right}, which is no index of "
                f"its {len(pick.choices)} choices."
            )
        unsaid = [choice for choice in pick.choices if not _appears(choice, pick.text)]
        if unsaid:
            return (
                f"{MAP_ERROR}the pick of {idea.id} does not say these choices in its text: "
                f"{'; '.join(unsaid)}."
            )
    teaching = opening.teaching
    if teaching.term.lower() not in (term.lower() for term in core.terms):
        return f"{MAP_ERROR}opening.teaching.term is {teaching.term}, which is not one of terms."
    if not _appears(teaching.term, teaching.names):
        return f"{MAP_ERROR}opening.teaching.names does not hold the term {teaching.term}."
    return None


def _core_fault(core: MapCore) -> str | None:
    fault = (
        _example_fault(core.example, core.protagonist, core.details)
        or _figure_fault(core.figures, core.details)
        or _graph_fault(core.ideas)
    )
    if fault is None and OPENING_ID in (idea.id for idea in core.ideas):
        return (
            f"{MAP_ERROR}an idea has the id {OPENING_ID}, which is the opening picture's; the "
            "idea takes another id."
        )
    figures = [figure.text() for figure in core.figures]
    texts = _core_texts(core.ideas, [*core.terms, *figures])
    if fault is None and named_paths(texts):
        return f"{MAP_ERROR}the map names a source position."
    return fault or _grouped_fault(core.protagonist, [core.example, *texts]) or _opening_fault(core)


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
        "wrong_point",
        "gives_away",
        "off_example",
        "restates",
        "unclear",
        "register",
        "cannot_carry",
        "term_early",
        "untold",
        "bad_break",
        "other",
    ] = Field(
        description=(
            "wrong_point: a wrong expected point or a wrong correction, or an opening teaching "
            "that is not true of the subject; gives_away: a question "
            "that gives away its own answer, or an idea's title that states the result the idea "
            "teaches; off_example: a line other than a transfer question "
            "that is not set in the running example; restates: a question whose best answer only "
            "restates a fact the running example already states; unclear: a question with no one "
            "best answer a person who knows the idea would give, or a line a listener cannot "
            "follow; register: a line not written for an adult; cannot_carry: an idea the "
            "running example has nothing to show or pose a question about; term_early: a term "
            "of the subject in the opening or in a pick, other than the taught term in the "
            "naming sentence; untold: an opening question, pick or why point resting on what "
            "the pieces before it have not told, a follows line that gives a why point away, or "
            "a part of the opening telling the outcome the first or second idea's predict asks "
            "for; bad_break: breaks names no real place where the situation stops matching the "
            "subject; other: any other teaching fault"
        )
    )
    idea: str = Field(
        min_length=1,
        max_length=100,
        description="the idea id the fault sits under; for a pair, its two idea ids joined by and",
    )
    field: Literal["core", "recall", "catch_up", "pair", "transfer", "opening"] = Field(
        description=(
            "the part of the map the fault sits in; core for the first part, but opening for "
            "its opening, breaks and lines"
        )
    )
    item: str = Field(
        min_length=1,
        max_length=100,
        description=(
            "the entry and line as the version labels them, such as Recall 2, Step 3 Teach, "
            "Question 1 Expects, or Catch-up for the catch-up as a whole; in the core, the field "
            "as the JSON names it, such as explain or misconceptions 2 correction; in the "
            "opening, one of Piece 2 Tells, Piece 2 Asks, Piece 2 Pick 1, Piece 2 Follows 1, the "
            "same under Spare, Why 1, Teaching Plain, Teaching Names, Picture, Picture Step 2, "
            "Breaks or Line 3"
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
        failing = (
            "wrong_point",
            "unclear",
            "register",
            "off_example",
            "restates",
            "cannot_carry",
            "term_early",
            "untold",
            "bad_break",
        )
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
You review the second part of a subject map for a spoken lesson, and the opening its first part
holds. A voice tutor uses the map to find out what a learner already knows, to teach the subject
idea by idea, and to check what they have learned. You are given the subject, the map's first
part (the core) as JSON, and one version of the second part as text.

The core holds the running example, one setting with named people or things and real numbers,
and the ideas: for each, its id, title, needs, expectations, misconceptions with their
corrections, and two diagnostic questions, predict and explain. The map is written for an adult.
Every question has one best answer that a person who knows the idea would give.

The core also holds what opens the lesson. The lesson starts from one idea, the first idea: walk
down from the top idea, the one no other needs, taking at each idea the need with the longest
line of needs under it, the earlier listed when two tie, to an idea that needs nothing. The idea
left to reach it is the second idea. The running example is an everyday situation, and the tutor
tells it as a story before any teaching. opening.pieces holds the story's pieces in order: in
each, tells is a sentence or two of the story, asks is an either-or question on what the learner
would do in the protagonist's place, and each of its two picks has says, the answer in a few
words, and follows, what the tutor says next when the learner picks it. opening.right is the
index, counting from 0, of the pick of the last piece that the first idea bears out, and
opening.why lists the points an answer to why that one contains. opening.teaching then teaches
the first idea: plain in plain words out of the story, term the subject's word for it, and names
the one sentence saying that this is what the subject calls it. opening.spare holds more pieces
of the same kind, said in a wait. opening.picture is drawn beside the story: its heading, its
show line and its step lines. breaks names the idea at which the situation stops matching the
subject and says what differs there. lines holds one line per entry of details, in the same
order, shown on a card as the detail is told. Each idea also holds pick, a pick-one question
with its choices, the index of the right one and the points an answer to why that one contains.
terms lists the subject's terms.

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
show lines are what is drawn while the voice speaks. The opening's pieces and its teaching are
heard, and its picture and the card lines are seen. Check every item of the version and list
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
- cannot_carry: an idea the running example has nothing to show or pose a question about, so the
  lesson could not teach it on that example;
- term_early: a term of the subject where the learner has been taught none: in a piece or a
  spare piece, in the picture, in a card line, in the teaching's plain words or in a pick, or in
  the naming sentence a term other than the taught term and those inside it;
- untold: an opening question, a pick or a why point that rests on something the pieces before
  it have not told, a follows line that gives a why point away, or a part of the opening that
  tells the outcome the predict of the first or the second idea asks for;
- bad_break: breaks names no real place where the situation stops matching the subject: the
  situation fits that idea after all, or what it says differs does not;
- other: any other fault that would mislead, confuse or fail a learner; say what it is.

Check the core too, but only for off_example, restates, unclear, register and cannot_carry
faults: read its questions with their expects, its picks with their why points, its
expectations, and its beliefs with their corrections. Read its picks for term_early and untold
as well, and its titles for gives_away. Whether the core's ideas are correct is not yours to
judge; list wrong_point and every other category only in the second part and, as the next
paragraph says, in the opening.

Check the opening, breaks and lines for off_example, unclear, register, term_early, untold and
bad_break faults. Read the story as a learner who knows nothing of the subject hears it, piece
by piece, with only the pieces so far told. One more thing there is yours to judge: a teaching
that is not true of the subject is a wrong_point fault.

Give each fault where it sits: the idea id (for a pair, its two idea ids), the field (core,
recall, catch_up, pair, transfer or opening) and the item. In the second part the item is as the
version labels it, such as Recall 2, Step 3 Teach, Question 1 Expects, or Catch-up for a fault
in a catch-up as a whole. In the core the item names the field as the JSON does, counting
entries from 1, such as title, explain, predict expects, pick, pick why 1, expectations 2 or
misconceptions 2 correction; a cannot_carry fault sits at the idea's title. A fault in the
opening, in breaks or in lines takes the field opening and the id of the first idea, and its
item, counting from 1, is one of these: Piece 2 Tells, Piece 2 Asks, Piece 2 Pick 1 for what a
pick says, Piece 2 Follows 1, the same under Spare, as in Spare 1 Asks, Why 1 for a point of
opening.why, Teaching Plain, Teaching Names, Picture for its heading or its show line,
Picture Step 2, Breaks, or Line 3. A fault that recurs in several items is listed once at each
item. Two different faults in one item are two entries.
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
        opening=m.opening,
        breaks=m.breaks,
        lines=m.lines,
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
                "their needs, threshold flags, expectations, misconceptions, two diagnostic "
                "questions and a pick-one question, the terms, and the opening with its "
                "picture, the break and the card lines."
            ),
            "parameters": _CORE_SCHEMA,
        },
    }
]

ANSWER_LINE = (
    "A question's best answer is never a fact the running example already states; it asks for "
    "what follows from those facts, or why."
)

MAP_CORE_PROMPT = (
    f"""
You write the first part of the subject map for a spoken lesson. A voice tutor uses the map to
find out what a learner already knows, to teach the subject idea by idea, and to check what they
have learned. This part holds the running example, then the ideas, with their needs, threshold
flags, expectations, misconceptions, two diagnostic questions and a pick-one question each, the
subject's terms, and the lesson's opening: the story the tutor tells first, its picture, where
the example stops matching the subject, and a card line for each detail. A second call writes
the rest of the map from it. You produce exactly one call to write_map_core and no prose.

Input. The input gives the subject. It may also give a line with what the learner said when
asked what brings them to the subject and whether they have built or used anything like it. What
the learner said is a speech recognizer's transcript: read it for its sense, and expect a
misheard word.

Order of work. Decide the ideas first, before you write a word of the example: the 6 to 12 ideas
the lesson will teach, in the subject's own words, under the rules of Ideas below. Ids and
titles use the subject's terms, and neither is ever spoken. Then, with the ideas decided, choose
one everyday situation that can carry every one of them. The lesson never changes its example,
so each idea, the last as much as the first, has to be something this one situation can show and
a question can be asked about inside it. Go down the ideas one by one before you settle: a
situation that suits the first ideas and has no room for a later one is the wrong situation. The
call still writes example first, since every later field is set in it.

One pass. Think only as far as these decisions need: the ideas, the situation that carries them,
and how the first idea shows in the story. Then make the call. Do not write the fields out before
the call, and do not go back over them rule by rule: the call is checked when it arrives, and one
that is refused comes back with the reason.

Room for the call. Your thinking and the call come out of one length limit, and the call is long.
A reply that is still thinking when the limit is near has no room left to write the call: the call
is cut off part way and lost, and the whole of it is asked for again. So begin the call while most
of the limit is still unspent, and settle the wording of each field as you write it there. Do not
count characters in the opening's fields or the card lines: those limits are roomy, and text
written at its natural length fits them.

Register. The map is written for an adult. Its examples come from the subject's real uses, or
else from adult everyday life; never toys, children's settings or farmyard puzzles.

Running example. Write the situation in example, in at most 600 characters. Of the two sources
the register names, the running example always takes the second: an everyday situation in plain
words that anyone could follow, whatever the subject, and never the subject's own setting. It
has named people or things and real numbers. It holds no term of the subject, and it never
carries a quantity of the subject into the story under another name: a setting or a rate that
belongs to the subject stays out. It gives counts of people or things, never a percentage. When
the learner's line offers a natural setting for the situation, use it. When it does not, or the
input has no such line, leave it alone: the learner's world is never required, and a story bent
to fit a job or a hobby is worse than a plain one. The whole lesson is taught on the example.
Every question, expectation and correction of this part is set in it and names its people,
things and numbers, never cases or conditions in general. Then name its protagonist: the person
or thing the example follows, named outright, written as the example writes the name. The
protagonist keeps the state and the moment the example gives and is never placed in a group: a
line about other people leaves the name out, so one thousand sick adults and never one thousand
sick adults like the protagonist. Then list its details: every name, place, setting detail and
number the example tells, each a short phrase written as the example writes it, so the tutor can
tell which of them the learner has already heard.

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

First idea. The lesson starts from one idea, called the first idea in what follows. Find it by
walking down from the top: at each idea take the need with the longest line of needs under it,
the earlier listed when two tie, until you reach an idea that needs nothing. That idea is the
first idea, and the idea you left to reach it is the second idea. Someone who knows no other
idea of the subject can understand the first idea.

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
  question rests only on what the example states, and an outcome that did not happen there is
  never stated as so or as something someone said. Its expects never restate the moment, setting
  or setup the question itself states; each one is a reason or result the answer must give.
- pick: a pick-one question on the idea, asked when the learner may know it already. It is set
  in the running example and says its two or three choices outright, as in is it this or is it
  that, with one of them right. choices lists them, each written as the text says it, in at most
  60 characters, and right is the index of the right one, counting from 0. A pick carries no
  expects: its why holds the one to three short points that an answer to why that choice is
  right contains. It rests only on what the opening tells, so a learner who has heard the pieces
  and the teaching and nothing more can follow it, and it holds no term of the subject.

Terms. At map level, 1 to 30 terms: the subject's technical words and names a speech
recognizer might mishear, each as the learner would say it.

Opening. The lesson opens with a short story. The tutor tells the running example in small
pieces, asks the learner at each piece what they would do, teaches the first idea out of that
story, and only then says what the subject calls it. Write it in opening. Nothing the learner
hears or sees in it holds a term of the subject, but for the one sentence that names the first
idea.

Pieces. Write in opening.pieces the two or three pieces the tutor tells, in the order it says
them, each a part of the story and then its question. Settle first how the first idea shows in
the story: one plain thing the protagonist sees or does there, in everyday words, as tasting a
spoonful to judge the pot is for sampling. Every question has that one thing as its answer, the
first as much as the last; the pieces differ only in the part of the example they tell. They
need not tell all of it: what it holds for later ideas waits for the lesson, so no piece asks
about it and no follows line gives it away.

Each piece. tells is a sentence or two of the story, at most 240 characters, retold from the
example with nothing added: nothing happens, is seen or is so in it that the example does not
tell, and every number in it is one of figures. asks is one either-or question about everyday
judgment, at most 200 characters, put to the learner as what they would do in the protagonist's
place. It names both answers, as in would you do this or do that, and is never left open. It
needs no knowledge of the subject, rests only on what this piece and the pieces before it have
told, and outside its two answers sets no new scene. Its answer, the pick the story bears out,
is the first idea in its everyday form. picks holds the question's two answers. For each pick,
says is the answer in a few words a learner might say, at most 80 characters, and follows is
what the tutor says next when the learner picks it, a sentence or two, at most 240 characters.
It plays the pick out inside the story and may tell one small new event, what the protagonist
does on that pick and then sees, with no new name, place or number. It gives no verdict, never
calling a pick right, wrong, good or close, never corrects a pick the story does not bear out,
and never says why a pick holds. asks and says may name a guessed value, and follows may repeat
it, always worded as a guess and never as told. What asks, says or follows adds never joins
details.

Last piece. The last piece's question is the one the first idea answers outright. opening.right
is the index, 0 or 1, of the pick of that piece the first idea bears out. opening.why holds the
one to three short points that an answer to why that one contains, each resting only on what the
pieces have told. No follows line of any piece gives one of those points away before the why is
asked.

Teaching. Teach the first idea in opening.teaching. plain teaches the idea in plain words out of
the story, in at most 400 characters: it says what the protagonist's situation has shown, so
that someone who has heard only the pieces understands the idea. It is true of the subject,
teaches that one idea and nothing of a later one, holds no term of the subject, and tells no
fact or figure the example lacks. term is the subject's word for the idea, written as one of
terms. names is the one sentence, at most 200 characters, that says this is what the subject
calls it, with the term in it and no other entry of terms, save one that sits inside the term.
The term appears nowhere before that sentence in what the learner hears or sees: the example, a
piece, a pick, plain or the picture.

Spare. Write in opening.spare two or three more pieces, each under every rule of Each piece, for
the tutor to say when it has to fill a wait. A spare piece's tells retells a part of the
example, and its question asks for the first idea once more at that part: the pick the story
bears out is the one thing the teaching teaches. It leans on no other spare piece. A question
that a later idea answers, or that is about some other matter in the story, is not a spare
piece.

Untold outcomes. The lesson's first scene opens on the predict of the first idea or of the
second idea. No part of the opening, its teaching included, tells the outcome either of those
two questions asks for.

Picture. Describe in opening.picture one simple picture of the story, drawn beside the tutor's
voice as the story is told. It shows the example itself, each thing where the example sets it,
with the example's own names and units, and holds no term of the subject. heading is its title,
under eight words, in the example's words. show says what the picture shows as a whole, in at
most 600 characters. steps holds three to five show lines in the order the story reaches them,
each one visible change to the picture in at most 300 characters, so the picture grows with the
story. A line of steps begins with the name of the piece that draws it, one of those listed
under Pieces at the end, and a colon, then says in the story's own words what that piece shows,
as in shape: the outline of the yard with its gate side marked, or pictogram: the loaves on each
tray. A show line's numbers are the map's figures; a span written N to M is a scale and may hold
others. A show line never counts the picture's own parts, so groups, never two groups. A chart's
title names what every part of the chart shows. The parts of one picture share one unit, and a
picture names no idea that no line teaches. A table's price or quantity column holds that figure
in every row, never a word. Text on the canvas is short labels, numbers and equations. The
builder draws only the pieces listed under Pieces at the end. A show line that adds a piece
names it by its name in that list, written as listed, such as number_line or bars, and gives its
numbers. A show line holds no code, no place on the board and no region. When nothing in the
list suits a step, its show line begins needs:, names the missing piece, then says the picture
in plain words. That is rare: a listed piece suits a step whenever it can draw the thing's
outline, its row or its count, whatever the story calls the thing.

Breaks. Every everyday situation stops matching its subject somewhere, and breaks says where
this one does. Go through the ideas in the order the lesson would teach them: breaks.idea is the
id of the earliest one that the situation no longer fits, copied from ideas letter for letter.
It is never the first idea, which the story itself teaches. breaks.what says in a sentence or
two, at most 300 characters, what differs there between the situation and the subject, so the
tutor can say so when the lesson reaches that idea.

Lines. The learner sees the example's details on a card as the tutor tells them. Write in lines
one line for each entry of details, in the same order: a short readable line of at most 60
characters that holds the detail as details writes it, and no term of the subject.

All text is plain English in ASCII. Questions, expects, beliefs, corrections and teach lines are
said aloud, so they hold no formula the listener would have to see. The opening's tells, asks,
says and follows lines and its teaching are said aloud too, so they hold no symbol, formula or
list. An outcome that did not happen in the story is never stated as so, except the one small
event a follows line tells on its pick. Never write a file path, a line number or a name from
source code.

Format. The call's arguments are one JSON object. Fill every field of every idea, expectations
included, for every idea, and every field of the opening. details, figures, ideas, terms and
lines are JSON arrays, never strings holding JSON. An id is one to three short words joined by
hyphens, at most 23 characters in all, such as light-capture or base-rates.
""".strip()
    + "\n\nPieces:\n"
    + PIECES
)

MAP_REST_FORMAT = response_format("write_map_rest", MapRest)

MAP_REST_PROMPT = (
    f"""
You write the second part of the subject map for a spoken lesson. A voice tutor uses the map to
find out what a learner already knows, to teach the subject idea by idea, and to check what they
have learned. You are given the subject and the map's first part as JSON: its running example,
its ideas, each with its id, title, needs, threshold flag, expectations, misconceptions and
two diagnostic questions, and its terms. The first part also holds the lesson's opening, a
pick-one question for each idea, the place where the example stops matching the subject, and the
card lines. All of that is written already: write nothing for it, and keep to its facts, so that
nothing you write contradicts what the opening tells. Write, for every idea of the first part,
in the same order and under the same id, its two recall questions and its catch-up; then the
map's pairs and one transfer entry per idea. Keep to what the first part says each idea is.
Every recall question, catch-up line and pair is set in the running example and names its
people, things and numbers, never cases or conditions in general. The protagonist keeps the
state and the moment the example gives and is never placed in a group: a line about other people
leaves the name out, so one thousand sick adults and never one thousand sick adults like the
protagonist. You produce exactly one call to write_map_rest and no prose.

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
            "opening": core.opening,
            "breaks": core.breaks,
            "lines": core.lines,
            **rest.model_dump(by_alias=True, include={"pairs", "transfer"}),
        }
    )
    return map_fault(joined) or joined


def _lines(subject: str, folder: bool) -> list[str]:
    lines = [f"Subject: {subject}"]
    if folder:
        lines.append("A folder of source code is attached; the tutor can search it while teaching.")
    return lines


def greeting_line(subject: str, answer: str) -> str:
    return (
        f"Asked what brings them to {subject} and whether they have built or used anything like "
        f"it, the learner said: {answer or 'nothing'}"
    )


async def write_map_core(
    reasoning: ReasoningClient,
    subject: str,
    folder: bool,
    fault: str | None,
    *,
    answer: str,
    model: str,
    effort: str,
    max_tokens: int,
    timeout_s: float,
) -> MapCore | ToolFailure:
    named, *attached = _lines(subject, folder)
    lines = [named, greeting_line(subject, answer), *attached]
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
