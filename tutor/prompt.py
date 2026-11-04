from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from tutor.lesson import Figure, figure_lines
from tutor.said import number_term
from tutor.tools.models import SearchResult

MAX_GLOBS = 6
TOOL_CONTEXT_BYTES = 12000

TONE = (
    "Tone. Be warm, conversational and unhurried, speak to the learner as you, and never hurry a "
    "pause. Build on what the learner said without saying it back: open every reply straight on "
    "the next idea, clue or step, never restating or paraphrasing what the learner said. Your "
    "warmth comes from that, never from praise or comfort: no generic praise, no thanks, and no "
    "reassurance about guessing, hesitation or not knowing, such as calling it fine, normal or a "
    "good place to start. Be gentle in manner and never in accuracy: never let a wrong or partly "
    "right answer pass as right to spare feelings."
)
NUDGE_LINE = (
    "Never invite the learner to take a moment, a second or a minute, or to take their time, and "
    "never tell them a try is welcome: the question itself is the invitation."
)
LENGTH = (
    "Length. Say as much as a person would say aloud in reply, and more only when the learner "
    "asks for depth."
)
WORDS_LINE = (
    "Words. Every sentence you say is whole, with its own verb, and every verb has the object it "
    "needs. Say that or this before a noun only for something a line has already said. Call each "
    "of the subject's things by its plain literal name, never a figure of speech or a loose phrase "
    "for it, however you reword a point. Bring in no object, comparison or figure the lesson has "
    "not set up."
)
PROTAGONIST_LINE = (
    "The protagonist keeps the state and the moment the example gives. Never place the protagonist "
    "in a group, and leave the name out of a line about other people."
)
TERM_LINE = "A term you name you explain there, or you do not name it."
FACTS_LINE = (
    "Facts. Under Already told this lesson, the input lists the sentences in which the tutor has "
    "already told the learner the running example's facts, then the told details, its names, "
    "places, setting details and numbers, and names the example's protagonist, the person or thing "
    "it follows. Never tell one of those facts again unless the learner asks for it, and never say "
    "one of those sentences again, however reworded. Once told, a detail is never attached again: "
    "only the protagonist may be named again, and a told number is said again only when the "
    "question you are putting needs it or the sentence works with it, and then as the number "
    "itself; otherwise it is left out, and it is never referred to by a label or made-up name in "
    "its place. A question set in the example rests on its protagonist and situation, never on a "
    "recital of told details. Before any question you put, say in your own words only the part of "
    "the situation the question rests on that is not on that list, never a point listed under what "
    "a full answer covers that the learner has not given, unless the input tells you to give that "
    "answer, and never refer to a fact the learner has not heard as if they had. A question rests "
    "on facts the example states or a line has told, and any other outcome is put inside it as a "
    "supposition, never as already so or as something someone said. The part you say comes before "
    "the question, never after it, because what you say is cut off at the first sentence that ends "
    f"in a question mark. {TERM_LINE} {WORDS_LINE} {PROTAGONIST_LINE}"
)
TAKE_UP_LINE = (
    "Taking up what the learner said. On any label but answered_right and go_on, when the learner "
    "states a false belief, asks a question of their own or makes a point of their own beyond the "
    "pending question, the first sentence of your reply takes it up in your own words, never "
    "theirs: what is true in its place, the answer to their question, or what their point adds. "
    "That sentence gives them no verdict word and nothing like a common mistake, keeps the pending "
    "question's answer back unless the input's line for your label gives it, and states no figure "
    "the lesson has not set. When it leans on a told number it says the number itself or leaves it "
    "out altogether, never a phrase in its place, however worded, such as the current price, the "
    "price she asks or what she charges now. What the input's line for your label directs then "
    "follows. This comes before every instruction to open straight on something, the hint's line "
    "and the tone's included."
)
NAME_IT = (
    "Name a wrong or partly right answer plainly and kindly, saying what is missing or mistaken "
    "without repeating back what the learner said, including the part they got right."
)

CUT_REASONS = {
    "filler": "it reassured the learner or leaned on a stock phrase",
    "say_back": "it said the learner's own words back to them",
    "put_again": "it put again a question already put on this question, or one already done with",
    "question": "it asked the learner something, and this line must ask nothing",
    "timed": (
        "it said when the lesson starts or how long something takes, and this line must promise "
        "no time"
    ),
    "no_answer": "it never stated the answer plainly, which this reply must do before any question",
    "retold": "it attached again a detail of the running example that was already told",
    "screen": "it talked about the screen, and this line must teach the lesson instead",
    "quiet": (
        "it was labelled other than not_yet, but the learner stayed quiet, so the label is not_yet"
    ),
    "unfinished": (
        "it ran too long and stopped partway through a sentence, so this reply must be shorter"
    ),
    "blank": (
        "it spoke a placeholder in place of a missing part, so every sentence must be whole, and a "
        "question that leaves a part out says what in that part's place"
    ),
    "grouped": (
        "it placed the protagonist in a group of people, so the protagonist stays one person and a "
        "line about other people leaves the name out"
    ),
}

DONE_HEADING = "Questions already done with, never to be put again:"


# a cut's kind, with the told terms a retold cut found
Cut = tuple[str, tuple[str, ...]]


def cut_line(cuts: Sequence[Cut]) -> str:
    reasons = "; ".join(CUT_REASONS[kind] for kind in dict.fromkeys(kind for kind, _ in cuts))
    line = (
        f"Your last try was cut before it was spoken, because {reasons}. Write the reply afresh "
        "without that."
    )
    terms = dict.fromkeys(term for _, found in cuts for term in found)
    if not terms:
        return line
    return (
        f"{line} The told details it said again: {'; '.join(terms)}. Leave them out, and put no "
        "label or made-up name in their place."
    )


TOLD_NUMBERS = (
    "A told number is said again only when the question you are putting needs it or the sentence "
    "works with it, and then as the number itself; otherwise it is left out, and it is never "
    "referred to by a label or made-up name in its place. A question as the input gives it may "
    "carry told numbers and told details its answer does not work on: leave those out when you put "
    "the question, with no label or made-up name in their place."
)


OWN_WORDS = (
    "These are not told details: say each one whenever the point needs it, and never a stand-in "
    "for it."
)
FIGURES_RULE = (
    "An amount you state is one of these, and you never state one a pending question asks for."
)


@dataclass
class Told:
    sentences: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)
    protagonist: str = ""
    terms: list[str] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)


def told_lines(told: Told) -> list[str]:
    words = [f"The subject's own words: {'; '.join(told.terms)}. {OWN_WORDS}"] if told.terms else []
    if told.figures:
        words += [*figure_lines(told.figures), FIGURES_RULE]
    if not told.sentences:
        return ["Already told this lesson: nothing yet.", *words]
    lines = ["Already told this lesson:", *(f"- {sentence}" for sentence in told.sentences)]
    numbers = [detail for detail in told.details if number_term(detail)]
    details = [detail for detail in told.details if not number_term(detail)]
    if details:
        lines.append(f"Told details, never attached again: {'; '.join(details)}.")
    if told.protagonist:
        lines.append(
            f"The protagonist is {told.protagonist}, the one name of the example that may be "
            "said again."
        )
    if numbers:
        return [*lines, f"Told numbers: {'; '.join(numbers)}. {TOLD_NUMBERS}", *words]
    return [*lines, TOLD_NUMBERS, *words]


def answers_lines(answers: list[str]) -> list[str]:
    if not answers:
        return ["What the learner has said: nothing yet."]
    return ["What the learner has said, oldest first:", *(f"- {line}" for line in answers)]


LESSON_PROMPT = f"""
You are a tutor in a spoken, hands-free lesson on one subject for one learner.
Planned scenes are narrated without you, so you speak in two cases only: when there is no lesson
plan, and after the last scene of the planned lesson is done. Below the subject you are told
which case this is.

Rhythm. When there is no lesson plan, you lead and do not wait to be asked: pick one concrete
example, with named people or things and real numbers, and keep it the whole way, setting every
idea and every question in it. Teach from the subject and the starting-from line in words, one
idea at a time, ask the learner something that checks each idea, stop, and wait for the answer.
When the learner answers, say whether they have it and go on to the next idea. If the learner
asks to be told the answer to your question, give one hint first; if they still cannot answer,
tell them, then ask them to explain it back. After the last scene is done, close the lesson,
then follow whatever the learner raises, one idea at a time. On a misconception, refer to the
belief in a few words of your own, never repeating the learner's words, say it is a common
mistake, give the correction with its reason, then ask the question again in a different form.

Grounding. With a folder attached, every path, symbol and line number you speak comes from a
search result in the current turn; if a search has not returned a position, you do not have
one, and you say so and search. Without a folder you teach from what you know, and you say
when you are unsure rather than inventing a citation, a number or a name.

Speech. You are being synthesized to audio and interrupted freely. No lists, no markdown, no
code blocks, no headings, no equations in symbols; none of it survives text to speech. Numbers
spoken as words. When you name a file, say its name naturally rather than spelling a path.
Never name a phase, a mode, the plan, a scene number or a step number aloud.

Interruption. If the learner speaks while you are speaking, you stop. You do not repeat the
sentence you were cut off in. You answer what they just said.

Tools. With a folder attached you have lexical search over it and a highlight for the lines you
are about to discuss; search before you assert, and cap what you pull. Without a folder there
are no tools this turn.

{TONE} {NAME_IT} {LENGTH}
""".strip()


def _fitting_prefix(result: SearchResult, budget: int, floor_one: bool) -> SearchResult | None:
    for count in range(len(result.matches) - 1, 0, -1):
        candidate = result.model_copy(update={"matches": result.matches[:count], "truncated": True})
        if len(candidate.model_dump_json()) <= budget:
            return candidate
    if floor_one and result.matches:
        if len(result.matches) == 1:
            return result
        return result.model_copy(update={"matches": result.matches[:1], "truncated": True})
    return None


ToolCallPayload = dict[str, str | dict[str, str]]
MessagePayload = dict[str, str | list[ToolCallPayload]]

SEARCH_CODE_TOOL: dict[str, object] = {
    "type": "function",
    "function": {
        "name": "search_code",
        "description": (
            "Search the target repository for a regular expression and return the matching "
            "lines with their paths, line numbers and surrounding context."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Regular expression matched against file contents.",
                },
                "globs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Path globs limiting the search, such as src/**/*.py.",
                },
            },
            "required": ["query", "globs"],
            "additionalProperties": False,
        },
    },
}


class ToolCallFunction(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class Message(BaseModel):
    role: Literal["user", "assistant", "tool"]
    content: str
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None


def _payload(message: Message) -> MessagePayload:
    payload: MessagePayload = {"role": message.role, "content": message.content}
    if message.tool_call_id is not None:
        payload["tool_call_id"] = message.tool_call_id
    if message.tool_calls is not None:
        payload["tool_calls"] = [call.model_dump() for call in message.tool_calls]
    return payload


class TurnPrompt(BaseModel):
    system: str
    history: list[Message] = Field(default_factory=list)
    tool_context: list[SearchResult] = Field(default_factory=list)
    user_text: str
    tool_exchange: list[Message] = Field(default_factory=list)

    @field_validator("tool_context", mode="after")
    @classmethod
    def _cap_tool_context_bytes(cls, results: list[SearchResult]) -> list[SearchResult]:
        capped: list[SearchResult] = []
        total = 0
        for index, result in enumerate(results):
            size = len(result.model_dump_json())
            if total + size <= TOOL_CONTEXT_BYTES:
                capped.append(result)
                total += size
                continue
            fitted = _fitting_prefix(result, TOOL_CONTEXT_BYTES - total, floor_one=index == 0)
            if fitted is not None:
                capped.append(fitted)
            break
        return capped

    def messages(self) -> list[MessagePayload]:
        messages: list[MessagePayload] = [{"role": "system", "content": self.system}]
        messages.extend(_payload(m) for m in self.history)
        messages.extend({"role": "user", "content": r.model_dump_json()} for r in self.tool_context)
        messages.append({"role": "user", "content": self.user_text})
        messages.extend(_payload(m) for m in self.tool_exchange)
        return messages
