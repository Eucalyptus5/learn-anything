import re
from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from tutor.lesson import LessonPlan, Point, Scene, Step
from tutor.planner import PIECES, named_paths, unknown_names
from tutor.prompt import TurnPrompt
from tutor.reasoning import ReasoningClient, ToolFailure, call_strict, response_format

IDEA_ID = r"^[a-z][a-z0-9-]{0,22}$"
CATCH_UP_SUFFIX = "-catch-up"
MAP_ERROR = "map: error: "

QuestionKind = Literal["first_step", "predict", "explain"]
Term = Annotated[str, StringConstraints(min_length=1, max_length=60)]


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
        description="What is true instead, with the reason the belief is wrong.",
    )


class CatchUp(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_by_name=True, validate_by_alias=True)

    title: str = Field(
        alias="heading", min_length=1, max_length=80, description="Under eight words."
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
    title: str = Field(min_length=1, max_length=80, description="Under eight words.")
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
    first_step: MapQuestion = Field(description="What the first step would be on a small case.")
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


def _texts(m: SubjectMap) -> list[str]:
    texts = list(m.terms)
    questions = [pair.question for pair in m.pairs]
    questions += [question for entry in m.transfer for question in entry.questions]
    for idea in m.ideas:
        texts += [idea.title, *idea.expectations, idea.catch_up.title, idea.catch_up.show]
        texts += [
            text for wrong in idea.misconceptions for text in (wrong.belief, wrong.correction)
        ]
        texts += [text for step in idea.catch_up.steps for text in (step.teach, step.show)]
        questions += [idea.first_step, idea.predict, idea.explain, *idea.recall]
    texts += [text for question in questions for text in (question.text, *question.expects)]
    return texts


def map_fault(m: SubjectMap) -> str | None:
    ids = [idea.id for idea in m.ideas]
    repeated = [idea_id for idea_id, count in Counter(ids).items() if count > 1]
    if repeated:
        return f"{MAP_ERROR}these idea ids repeat: {', '.join(repeated)}."
    for idea in m.ideas:
        for need in idea.needs:
            if need == idea.id:
                return f"{MAP_ERROR}the idea {idea.id} needs itself."
            if need not in ids:
                return f"{MAP_ERROR}the idea {idea.id} needs {need}, which the map lacks."
    needs = {idea.id: idea.needs for idea in m.ideas}
    for idea_id in ids:
        below = _reaches(needs, idea_id)
        if idea_id in below:
            cycle = [other for other in ids if other in below and idea_id in _reaches(needs, other)]
            return f"{MAP_ERROR}the needs form a cycle through {', '.join(cycle)}."
    needed = {need for idea in m.ideas for need in idea.needs}
    tops = [idea_id for idea_id in ids if idea_id not in needed]
    if len(tops) != 1:
        return f"{MAP_ERROR}one idea must be needed by no other, but these are: {', '.join(tops)}."
    thresholds = [idea.id for idea in m.ideas if idea.threshold]
    if not 1 <= len(thresholds) <= 2:
        return f"{MAP_ERROR}{len(thresholds)} ideas are marked threshold, where one or two must be."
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
    if named_paths(_texts(m)):
        return f"{MAP_ERROR}the map names a source position."
    plan = LessonPlan(profile="", scenes=[_scene(idea) for idea in m.ideas])
    unknown = unknown_names(plan, PIECES)
    if unknown:
        return f"{MAP_ERROR}a catch-up show line names pieces the list lacks: {', '.join(unknown)}."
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


def hotwords(view: MapCore) -> str:
    return ", ".join(view.terms)


class ReviewFault(BaseModel):
    category: Literal["wrong_point", "gives_away", "repeats_core", "other"] = Field(
        description=(
            "wrong_point: a wrong expected point or a wrong correction; gives_away: a question "
            "that gives away its own answer; repeats_core: a catch-up that repeats the core's own "
            "example instead of teaching from a fresh angle; other: any other teaching fault"
        )
    )
    idea: str = Field(
        min_length=1,
        max_length=100,
        description="the idea id the fault sits under; for a pair, its two idea ids joined by and",
    )
    field: Literal["recall", "catch_up", "pair", "transfer"] = Field(
        description="the part of the version the fault sits in"
    )
    item: str = Field(
        min_length=1,
        max_length=100,
        description=(
            "the entry and line as the version labels them, such as Recall 2, Step 3 Teach, "
            "Question 1 Expects, or Catch-up for the catch-up as a whole"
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
        return all(fault.category != "wrong_point" for fault in self.faults)


MAP_CHECK_PROMPT = """
You review the second part of a subject map for a spoken lesson. A voice tutor uses the map to
find out what a learner already knows, to teach the subject idea by idea, and to check what they
have learned. You are given the subject, the map's first part (the core) as JSON, and one version
of the second part as text.

The core holds the ideas: for each, its id, title, needs, expectations, misconceptions with their
corrections, and three diagnostic questions, which carry the core's own examples.

The second part holds, for every idea, two recall questions and a catch-up; then pairs; then
transfer questions, two per idea. A recall question is a cued question for later retrieval. A
catch-up is a three-step scene of about a minute for a learner who missed the idea: under its
title, Show is what its picture shows as a whole, and in each step Teach is what the voice says
while the step is drawn and Show is the one change drawn on the picture. A pair names two ideas
learners confuse, with a question that tells them apart. A transfer question tests whether the
learner can use the idea beyond what a lesson shows. Expects lists the points a complete answer
to a question contains; the tutor marks the learner's answer against them.

Read every line as the learner meets it: questions and teach lines are heard, never seen, and
show lines are what is drawn while the voice speaks. Check every item of the version and list
every teaching fault you find. Each fault takes one of these categories:
- wrong_point: an expected point or a correction that is wrong, so a learner who answers or
  learns correctly would be marked or taught wrongly;
- gives_away: a question that gives away its own answer, so the learner can answer it from the
  wording alone without knowing the idea;
- repeats_core: a catch-up that repeats the core's own example or explanation for its idea
  instead of teaching the idea from a fresh angle;
- other: any other fault that would mislead, confuse or fail a learner; say what it is.

Give each fault where it sits: the idea id (for a pair, its two idea ids), the field (recall,
catch_up, pair or transfer) and the item as the version labels it, such as Recall 2, Step 3
Teach, Question 1 Expects, or Catch-up for a fault in a catch-up as a whole. A fault that recurs
in several items is listed once at each item. Two different faults in one item are two entries.
Say in what, in one or two plain sentences, what is wrong. List only real faults, not matters of
taste; if a version has none, the list is empty.
""".strip()

MAP_CHECK_FORMAT = response_format("write_review", MapVerdict)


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
        fit = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or 'body'}: {item['msg']}"
            for item in exc.errors()
        )
        return f"refused: the review does not fit write_review: {fit}"
