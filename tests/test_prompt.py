import inspect
import json
import re

import pytest

from tutor.lesson import LESSON_DONE, Figure, LessonPlan, Scene, Step
from tutor.opening import (
    ASK_KINDS,
    LEAD_PROMPT,
    PROBE_PROMPT,
    STORY_PROMPT,
    UNEXAMPLED,
    AskKind,
    ask_text,
    hold_text,
)
from tutor.prompt import (
    CUT_REASONS,
    FACTS_LINE,
    LENGTH,
    LESSON_PROMPT,
    NAME_IT,
    PROTAGONIST_LINE,
    SEARCH_CODE_TOOL,
    TAKE_UP_LINE,
    TERM_LINE,
    TOLD_NUMBERS,
    TONE,
    TOOL_CONTEXT_BYTES,
    WORDS_LINE,
    Message,
    Told,
    ToolCall,
    ToolCallFunction,
    TurnPrompt,
    cut_line,
    told_lines,
)
from tutor.reply import (
    AFTER_REVEAL_LINE,
    LABELS,
    LIVE_PROMPT,
    PREDICT_LINE,
    REVEAL_WORKED,
    RUNG_TEXT,
    SURE_PENDING_LINE,
    live_text,
)
from tutor.retrieval import CATCH_UP_PROMPT, TEACHING_RULES, step_text
from tutor.script import SCRIPT_PROMPT, script_prompt
from tutor.subject_map import MapQuestion
from tutor.tags import TAG_NAMES
from tutor.tools.models import SearchMatch, SearchResult
from tutor.tools.search import search


def _match(path: str, line: int, text: str) -> SearchMatch:
    return SearchMatch(path=path, line=line, text=text, before=[], after=[])


def _result(
    query: str,
    match_count: int,
    text_len: int,
    byte_count: int = 0,
    truncated: bool = False,
) -> SearchResult:
    return SearchResult(
        tool="search_code",
        query=query,
        globs=["src/**/*.py"],
        matches=[_match("src/pool.py", i + 1, "x" * text_len) for i in range(match_count)],
        truncated=truncated,
        oversized=False,
        byte_count=byte_count,
    )


def test_system_message_is_byte_identical_across_turns() -> None:
    history = [Message(role="user", content="what does acquire do")]
    tool_context = [_result("acquire", 2, 20)]

    first = TurnPrompt(
        system="you are the tutor", history=history, tool_context=tool_context, user_text="one"
    )
    second = TurnPrompt(
        system="you are the tutor", history=history, tool_context=tool_context, user_text="two"
    )

    first_zero = json.dumps(first.messages()[0], sort_keys=True).encode()
    second_zero = json.dumps(second.messages()[0], sort_keys=True).encode()

    assert first_zero == second_zero
    assert first.messages()[-1] != second.messages()[-1]


def test_tool_context_precedes_user_turn() -> None:
    history = [
        Message(role="user", content="how does the pool work"),
        Message(role="assistant", content="it hands out connections"),
    ]
    ctx0 = _result("acquire", 1, 10)
    ctx1 = _result("release", 1, 10)

    prompt = TurnPrompt(
        system="you are the tutor",
        history=history,
        tool_context=[ctx0, ctx1],
        user_text="walk me through it",
    )

    messages = prompt.messages()

    assert messages == [
        {"role": "system", "content": "you are the tutor"},
        {"role": "user", "content": "how does the pool work"},
        {"role": "assistant", "content": "it hands out connections"},
        {"role": "user", "content": ctx0.model_dump_json()},
        {"role": "user", "content": ctx1.model_dump_json()},
        {"role": "user", "content": "walk me through it"},
    ]


def test_history_order_preserved() -> None:
    history = [
        Message(role="user", content="first question"),
        Message(role="assistant", content="first answer"),
        Message(role="user", content="second question"),
        Message(role="assistant", content="second answer"),
    ]

    prompt = TurnPrompt(
        system="you are the tutor", history=history, tool_context=[], user_text="third question"
    )

    messages = prompt.messages()
    middle = messages[1:5]

    assert middle == [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "second answer"},
    ]


def test_no_volatile_content_in_prefix() -> None:
    system = "you are the tutor"
    prompt = TurnPrompt(system=system, history=[], tool_context=[], user_text="anything")

    assert prompt.messages()[0] == {"role": "system", "content": system}
    assert prompt.messages()[0] == prompt.messages()[0]

    other = TurnPrompt(
        system=system,
        history=[Message(role="user", content="different history")],
        tool_context=[_result("acquire", 1, 10)],
        user_text="something else entirely",
    )

    assert other.messages()[0] == {"role": "system", "content": system}


def test_tool_context_capped_on_serialized_bytes() -> None:
    fitting = [_result(f"query{i}", match_count=3, text_len=200, byte_count=0) for i in range(5)]
    overflowing = _result("overflow", match_count=40, text_len=500, byte_count=0)
    dropped = _result("dropped", match_count=3, text_len=200, byte_count=0)

    prompt = TurnPrompt(
        system="you are the tutor",
        history=[],
        tool_context=[*fitting, overflowing, dropped],
        user_text="anything",
    )

    total = sum(len(r.model_dump_json()) for r in prompt.tool_context)
    assert total <= TOOL_CONTEXT_BYTES

    for original, kept in zip(fitting, prompt.tool_context[: len(fitting)]):
        assert kept == original

    assert len(prompt.tool_context) == len(fitting) + 1
    survivor = prompt.tool_context[-1]
    assert survivor.query == "overflow"
    assert len(survivor.matches) < len(overflowing.matches)
    assert survivor.matches == overflowing.matches[: len(survivor.matches)]
    assert survivor.truncated is True

    messages = prompt.messages()
    ctx_messages = messages[1 : 1 + len(prompt.tool_context)]
    assert [m["content"] for m in ctx_messages] == [
        r.model_dump_json() for r in prompt.tool_context
    ]


def test_tool_context_ignores_byte_count_when_result_is_small() -> None:
    tiny = _result("tiny", match_count=1, text_len=5, byte_count=10**7)

    prompt = TurnPrompt(
        system="you are the tutor", history=[], tool_context=[tiny], user_text="anything"
    )

    assert prompt.tool_context == [tiny]


def test_result_zero_keeps_one_oversized_match() -> None:
    huge = _result("huge", match_count=1, text_len=TOOL_CONTEXT_BYTES * 2, byte_count=0)

    prompt = TurnPrompt(
        system="you are the tutor", history=[], tool_context=[huge], user_text="anything"
    )

    assert len(prompt.tool_context) == 1
    assert prompt.tool_context[0] is huge
    assert prompt.tool_context[0].truncated is False


def test_result_zero_with_several_oversized_matches_keeps_exactly_one() -> None:
    huge = _result("huge", match_count=5, text_len=TOOL_CONTEXT_BYTES // 2, byte_count=0)

    prompt = TurnPrompt(
        system="you are the tutor", history=[], tool_context=[huge], user_text="anything"
    )

    assert len(prompt.tool_context) == 1
    assert len(prompt.tool_context[0].matches) == 1
    assert prompt.tool_context[0].truncated is True


def test_one_byte_overflow_drops_a_match_rather_than_relabeling_all() -> None:
    matches = [_match("src/pool.py", i + 1, "x" * 10) for i in range(3)]
    result = SearchResult(
        tool="search_code",
        query="acquire",
        globs=["src/**/*.py"],
        matches=matches,
        truncated=False,
        oversized=False,
        byte_count=0,
    )
    target = TOOL_CONTEXT_BYTES + 1
    pad = target - len(result.model_dump_json())
    matches[-1] = _match("src/pool.py", 3, "x" * (10 + pad))
    result = result.model_copy(update={"matches": matches})
    assert len(result.model_dump_json()) == target

    prompt = TurnPrompt(
        system="you are the tutor", history=[], tool_context=[result], user_text="anything"
    )

    kept = prompt.tool_context[0]
    assert len(kept.matches) < len(result.matches)
    assert kept.truncated is True


def test_second_result_dropped_when_its_fitting_prefix_would_be_empty() -> None:
    zero = _result("zero", match_count=1, text_len=11800, byte_count=0)
    one = _result("one", match_count=1, text_len=1000, byte_count=0)
    remaining = TOOL_CONTEXT_BYTES - len(zero.model_dump_json())
    assert 0 < remaining < len(_match("src/pool.py", 1, "x" * 1000).model_dump_json())

    prompt = TurnPrompt(
        system="you are the tutor", history=[], tool_context=[zero, one], user_text="anything"
    )

    assert prompt.tool_context == [zero]
    assert prompt.tool_context[0] is zero
    assert prompt.tool_context[0].truncated == zero.truncated

    messages = prompt.messages()
    tool_messages = [
        m for m in messages if m["role"] == "user" and m["content"] == zero.model_dump_json()
    ]
    assert len(tool_messages) == 1


def _tool_call(call_id: str, arguments: str) -> ToolCall:
    return ToolCall(id=call_id, function=ToolCallFunction(name="search_code", arguments=arguments))


def test_tool_exchange_follows_the_user_turn() -> None:
    ctx = _result("acquire", 1, 10)
    call = _tool_call("call_a", '{"query": "acquire", "globs": ["src/**/*.py"]}')

    prompt = TurnPrompt(
        system="you are the tutor",
        history=[Message(role="user", content="how does the pool work")],
        tool_context=[ctx],
        user_text="walk me through it",
        tool_exchange=[
            Message(role="assistant", content="", tool_calls=[call]),
            Message(role="tool", content=ctx.model_dump_json(), tool_call_id="call_a"),
        ],
    )

    messages = prompt.messages()

    assert [m["role"] for m in messages] == [
        "system",
        "user",
        "user",
        "user",
        "assistant",
        "tool",
    ]
    assert messages[3] == {"role": "user", "content": "walk me through it"}
    assert messages[-2]["tool_calls"][0]["id"] == messages[-1]["tool_call_id"]


def test_emitted_tool_call_is_api_shaped() -> None:
    arguments = '{"query": "acquire", "globs": ["src/**/*.py"]}'

    prompt = TurnPrompt(
        system="you are the tutor",
        user_text="walk me through it",
        tool_exchange=[
            Message(role="assistant", content="", tool_calls=[_tool_call("call_a", arguments)])
        ],
    )

    entry = json.loads(json.dumps(prompt.messages()[-1]))["tool_calls"][0]

    assert entry == {
        "id": "call_a",
        "type": "function",
        "function": {"name": "search_code", "arguments": arguments},
    }
    assert json.loads(entry["function"]["arguments"]) == {
        "query": "acquire",
        "globs": ["src/**/*.py"],
    }


def test_optional_keys_appear_only_where_set() -> None:
    prompt = TurnPrompt(
        system="you are the tutor",
        history=[Message(role="assistant", content="it hands out connections")],
        user_text="walk me through it",
        tool_exchange=[
            Message(role="assistant", content="", tool_calls=[_tool_call("call_a", "{}")]),
            Message(role="tool", content="{}", tool_call_id="call_a"),
        ],
    )

    messages = prompt.messages()

    for plain in messages[:3]:
        assert set(plain) == {"role", "content"}
    assert set(messages[-2]) == {"role", "content", "tool_calls"}
    assert set(messages[-1]) == {"role", "content", "tool_call_id"}


def test_two_calls_keep_their_pairing_and_order() -> None:
    calls = [
        _tool_call("call_a", '{"query": "acquire"}'),
        _tool_call("call_b", '{"query": "release"}'),
    ]

    prompt = TurnPrompt(
        system="you are the tutor",
        user_text="walk me through it",
        tool_exchange=[
            Message(role="assistant", content="", tool_calls=calls),
            Message(role="tool", content="acquire result", tool_call_id="call_a"),
            Message(role="tool", content="release result", tool_call_id="call_b"),
        ],
    )

    messages = prompt.messages()

    assert [entry["id"] for entry in messages[-3]["tool_calls"]] == ["call_a", "call_b"]
    assert [(m["tool_call_id"], m["content"]) for m in messages[-2:]] == [
        ("call_a", "acquire result"),
        ("call_b", "release result"),
    ]


def test_search_code_schema_is_json_data() -> None:
    assert json.loads(json.dumps(SEARCH_CODE_TOOL)) == SEARCH_CODE_TOOL
    assert SEARCH_CODE_TOOL["function"]["name"] == "search_code"


def test_search_code_schema_describes_only_model_chosen_arguments() -> None:
    properties = SEARCH_CODE_TOOL["function"]["parameters"]["properties"]

    assert set(properties) == {"query", "globs"}
    assert set(properties) <= set(inspect.signature(search).parameters)


def test_prompt_without_a_tool_exchange_is_unchanged() -> None:
    ctx = _result("acquire", 1, 10)

    prompt = TurnPrompt(
        system="you are the tutor",
        history=[Message(role="user", content="how does the pool work")],
        tool_context=[ctx],
        user_text="walk me through it",
    )

    assert prompt.tool_exchange == []
    assert prompt.messages() == [
        {"role": "system", "content": "you are the tutor"},
        {"role": "user", "content": "how does the pool work"},
        {"role": "user", "content": ctx.model_dump_json()},
        {"role": "user", "content": "walk me through it"},
    ]


def test_the_voice_prompt_names_no_tag() -> None:
    assert LESSON_PROMPT.isascii()
    assert "<step" not in LESSON_PROMPT and "<scene" not in LESSON_PROMPT
    for name in TAG_NAMES:
        assert f"<{name}" not in LESSON_PROMPT, name
    assert not re.search(r"\btag", LESSON_PROMPT, re.IGNORECASE)
    for gone in ("<visual>", "Teach:", "Concrete:", "Interrogate:", "three phases", "brief"):
        assert gone not in LESSON_PROMPT, gone
    paragraphs = LESSON_PROMPT.split("\n\n")
    assert not any(p.startswith(("Visual.", "Example.")) for p in paragraphs)
    (speech,) = [p for p in paragraphs if p.startswith("Speech.")]
    assert " ".join(speech.split()).endswith(
        "When you name a file, say its name naturally rather than spelling a path. "
        "Never name a phase, a mode, the plan, a scene number or a step number aloud."
    )


def test_the_lesson_prompt_has_the_grounding_speech_interruption_and_tools_paragraphs() -> None:
    paragraphs = LESSON_PROMPT.split("\n\n")
    for lead in ("Grounding.", "Speech.", "Interruption.", "Tools."):
        assert sum(p.startswith(lead) for p in paragraphs) == 1, lead


def test_the_voice_prompt_says_it_speaks_only_without_a_plan_or_after_the_last_scene() -> None:
    opening, rhythm = (" ".join(p.split()) for p in LESSON_PROMPT.split("\n\n")[:2])
    assert rhythm.startswith("Rhythm.")
    for paragraph in (opening, rhythm):
        assert "no lesson plan" in paragraph
        assert "last scene" in paragraph
    flat = " ".join(LESSON_PROMPT.split())
    for gone in ("direct the lesson from the plan", "the current scene's steps", "same breath"):
        assert gone not in flat, gone


def test_the_tone_rule_ends_every_voice_prompt() -> None:
    for prompt in (LIVE_PROMPT, LESSON_PROMPT, STORY_PROMPT, LEAD_PROMPT, PROBE_PROMPT):
        assert TONE in prompt
    assert TONE.isascii()
    assert "never from praise" in TONE and "never in accuracy" in TONE


def test_only_the_no_plan_voice_names_wrong_answers() -> None:
    assert NAME_IT in LESSON_PROMPT
    for prompt in (LIVE_PROMPT, STORY_PROMPT, LEAD_PROMPT, PROBE_PROMPT):
        assert NAME_IT not in prompt


def test_naming_an_answer_never_repeats_it() -> None:
    assert "without repeating" in NAME_IT
    assert NAME_IT.isascii()
    assert NAME_IT in LESSON_PROMPT


def test_the_no_plan_voice_hints_before_telling() -> None:
    flat = " ".join(LESSON_PROMPT.split())
    assert "give one hint first" in flat and "explain it back" in flat
    for gone in ("tell them and move on", "demanding", "No praise for a wrong answer"):
        assert gone not in flat, gone


def test_the_no_plan_voice_refutes() -> None:
    flat = " ".join(LESSON_PROMPT.split())
    assert "say it is a common mistake" in flat and "in a different form" in flat
    assert "never repeating the learner's words" in flat
    assert "name the belief" not in flat


def test_no_reply_rule_counts_sentences() -> None:
    counted = re.compile(
        r"\b(one|two|three|four|a few|\d+)( to \w+)?( short)? sentences?\b", re.IGNORECASE
    )
    rules = [
        LEAD_PROMPT,
        PROBE_PROMPT,
        LIVE_PROMPT,
        LESSON_PROMPT,
        *RUNG_TEXT.values(),
        REVEAL_WORKED,
        PREDICT_LINE,
        SURE_PENDING_LINE,
        AFTER_REVEAL_LINE,
        LESSON_DONE,
    ]
    for rule in rules:
        flat = " ".join(rule.split())
        assert counted.search(flat) is None, counted.search(flat)
        assert "talk less" not in flat.lower()


def test_the_length_guide_and_kept_lines() -> None:
    for prompt in (LEAD_PROMPT, PROBE_PROMPT, LIVE_PROMPT, LESSON_PROMPT):
        assert prompt.endswith(LENGTH)
    assert LENGTH not in STORY_PROMPT
    assert "ask nothing" in " ".join(LEAD_PROMPT.split())
    assert "say it is a common mistake" in " ".join(LESSON_PROMPT.split())
    assert "sure or guessing" in PREDICT_LINE
    for label in LABELS:
        assert f"{label}:" in PROBE_PROMPT, label
    assert "Never say incorrect" in " ".join(PROBE_PROMPT.split())


def test_the_take_up_line_keeps_the_pending_answer_back() -> None:
    assert TAKE_UP_LINE.isascii() and "\n\n" not in TAKE_UP_LINE
    assert "in your own words, never theirs" in TAKE_UP_LINE
    assert "keeps the pending question's answer back unless" in TAKE_UP_LINE
    assert "no figure the lesson has not set" in TAKE_UP_LINE
    assert "nothing like a common mistake" in TAKE_UP_LINE
    for label in ("answered_right", "go_on"):
        assert label in TAKE_UP_LINE
    for kind in ("what is true in its place", "the answer to their question", "their point adds"):
        assert kind in TAKE_UP_LINE
    assert "before every instruction to open straight on" in TAKE_UP_LINE


def test_the_take_up_line_says_a_told_number_or_leaves_it_out() -> None:
    assert TAKE_UP_LINE.isascii() and "\n\n" not in TAKE_UP_LINE
    assert "leans on a told number" in TAKE_UP_LINE
    assert "says the number itself or leaves it out altogether" in TAKE_UP_LINE
    assert "never a phrase in its place, however worded" in TAKE_UP_LINE
    assert not re.search(r"price|charge|\bshe\b", TAKE_UP_LINE, re.IGNORECASE)


def test_the_facts_line_is_one_ascii_paragraph() -> None:
    assert FACTS_LINE and FACTS_LINE.isascii()
    assert "\n\n" not in FACTS_LINE
    assert "running example" in FACTS_LINE and "before" in FACTS_LINE


def test_the_facts_line_reads_the_told_list() -> None:
    assert FACTS_LINE.isascii() and "\n\n" not in FACTS_LINE
    assert "Already told" in FACTS_LINE and "numbers" in FACTS_LINE
    assert "the lines you are shown" not in FACTS_LINE


def test_the_probe_prompt_sets_its_questions_through_the_facts_line() -> None:
    facts = " ".join(FACTS_LINE.split())
    probe = " ".join(PROBE_PROMPT.split())

    assert facts in probe
    rest = probe.replace(facts, "")
    assert "set in the running example" not in rest and "set in the example" not in rest
    assert "main character" not in rest
    assert rest.count("naming a told detail only where the question leans on it") == 3


def test_a_told_number_gets_no_invented_label() -> None:
    lines = told_lines(Told(sentences=["Maya sells oat milk lattes at four dollars."]))
    rule = " ".join(lines[-1].split())
    live = " ".join(LIVE_PROMPT.split())
    script = " ".join(SCRIPT_PROMPT.split())

    assert lines[:2] == [
        "Already told this lesson:",
        "- Maya sells oat milk lattes at four dollars.",
    ]
    assert told_lines(Told()) == ["Already told this lesson: nothing yet."]
    for text in (rule, live, script):
        assert "by what it is" not in text and "never say the number again" not in text
        assert "never referred to by a label or made-up name in its place" in text
    assert "only when the question" in live and "only when the question" in script
    assert "only when the question you are putting needs it or the sentence works with it" in rule
    assert "as the number itself" in rule and "it is left out" in rule and rule.isascii()
    assert "that starting chance" not in rule
    assert "without its numbers" not in " ".join(FACTS_LINE.split())


def test_told_lines_list_the_told_details_and_name_the_protagonist() -> None:
    told = Told(
        sentences=["Maya runs the clinic, where 2 in 100 walk-ins carry River flu."],
        details=["Maya", "the clinic", "2 in 100"],
        protagonist="Sam",
    )

    lines = told_lines(told)

    assert lines == [
        "Already told this lesson:",
        "- Maya runs the clinic, where 2 in 100 walk-ins carry River flu.",
        "Told details: Maya; the clinic.",
        "The protagonist is Sam, the person or thing the example follows.",
        f"Told numbers: 2 in 100. {TOLD_NUMBERS}",
    ]
    assert told_lines(Told(protagonist="Sam")) == ["Already told this lesson: nothing yet."]
    assert not any("said again" in line for line in lines[:4])


def test_told_numbers_stand_apart_with_their_own_rule() -> None:
    told = Told(
        sentences=["Only one in one hundred adults her age in Austin have this condition."],
        details=["One in one hundred", "Austin", "ninety percent"],
        protagonist="Maya",
    )

    lines = told_lines(told)
    numbers = lines[-1]

    assert "Told details: Austin." in lines
    assert numbers.startswith("Told numbers: One in one hundred; ninety percent. ")
    flat = " ".join(numbers.split())
    assert "only when the question you are putting needs it or the sentence works with it" in flat
    assert "as the number itself; otherwise it is left out" in flat and flat.isascii()
    assert "it is never referred to by a label or made-up name in its place" in flat
    only = told_lines(
        Told(sentences=["Ruby holds ten red tomatoes."], details=["ten red tomatoes"])
    )
    assert [line for line in only if line.startswith("Told details")] == []


def test_told_lines_name_the_subjects_own_words() -> None:
    told = Told(sentences=["Rover turns."], protagonist="Rover", terms=["oxygen", "chlorophyll"])
    line = "The subject's own words: oxygen; chlorophyll."
    steps = [Step(teach="A leaf catches light.", show="The leaf.") for _ in range(4)]
    scene = Scene(id="light", title="Light", show="A leaf.", steps=steps)
    plan = LessonPlan(profile="A beginner.", scenes=[scene])
    live = live_text("Plants", "Rover", "Light", "open", None, [], "yes", told=told)
    step = step_text(
        "Plants", "Rover", "A leaf catches light.", told=told, answers=[], earlier=[], points=[]
    )
    script = script_prompt("Plants", "", "Rover", plan, 1, None, told=told, answers=[]).user_text

    for text in (live, step, script):
        assert any(found.startswith(line) for found in text.splitlines())
    assert any("never a stand-in" in found for found in told_lines(told))
    assert any(found.startswith(line) for found in told_lines(Told(terms=told.terms)))
    assert told_lines(Told()) == ["Already told this lesson: nothing yet."]


def test_told_lines_list_the_lessons_figures_with_their_rule() -> None:
    figures = [Figure(quantity="demand", at="at four dollars", value=80, unit="cups")]
    told = Told(sentences=["Maya sells lemonade."], protagonist="Maya", figures=figures)
    heading = "The lesson's figures, one per quantity:"
    rule = (
        "An amount you state is one of these, and you never state one a pending question asks for."
    )
    steps = [Step(teach="A price is set.", show="The price.") for _ in range(4)]
    plan = LessonPlan(
        profile="A beginner.", scenes=[Scene(id="price", title="Price", show="A.", steps=steps)]
    )
    question = MapQuestion(text="What sets it?", expects=["the price"])
    inputs = [
        live_text("Markets", "Maya", "Price", "open", None, [], "yes", told=told),
        step_text("Markets", "Maya", "Price.", told=told, answers=[], earlier=[], points=[]),
        script_prompt("Markets", "", "Maya", plan, 1, None, told=told, answers=[]).user_text,
        ask_text("Markets", "Maya", "hint", question, [], told=told),
    ]

    for text in inputs:
        lines = text.splitlines()
        assert lines.count(heading) == 1
        assert lines[lines.index(heading) + 1 :][:2] == ["- demand at four dollars: 80 cups", rule]
    for fresh in (told, Told(figures=figures)):
        assert heading in told_lines(fresh) and rule in told_lines(fresh)
    assert not any("figures" in line for line in told_lines(Told(sentences=["A line."])))


@pytest.mark.parametrize("kind", UNEXAMPLED)
def test_a_line_with_no_told_lines_holds_no_figures(kind: AskKind) -> None:
    figures = [Figure(quantity="demand", at="at four dollars", value=80, unit="cups")]
    told = Told(figures=figures)

    asked = ask_text("Markets", "Maya", kind, None, [], told=told)

    assert "figures" not in asked and "80 cups" not in asked
    held = hold_text("Markets", "", [], [], waited=[])
    assert "figures" not in held and "80 cups" not in held


def test_the_words_and_protagonist_rules_bind_every_voice_that_says_an_idea() -> None:
    words = " ".join(WORDS_LINE.split())
    who = " ".join(PROTAGONIST_LINE.split())

    assert "whole, with its own verb" in words and "object it needs" in words
    assert "only for something a line has already said" in words
    assert "plain literal name" in words
    assert "no object, comparison or figure the lesson has not set up" in words
    assert "state and the moment the example gives" in who and "in a group" in who
    assert "leave the name out of a line about other people" in who
    assert WORDS_LINE.isascii() and PROTAGONIST_LINE.isascii()
    for rules in (FACTS_LINE, TEACHING_RULES):
        assert WORDS_LINE in rules and PROTAGONIST_LINE in rules
    assert "never refer to a fact the learner has not heard" in " ".join(TEACHING_RULES.split())
    assert TEACHING_RULES in CATCH_UP_PROMPT


def test_a_scripted_question_never_asks_what_its_chunk_just_said() -> None:
    flat = " ".join(SCRIPT_PROMPT.split())

    assert "never asks what its own chunk has just stated" in flat
    assert "keeps any reason the step's ask line holds" in flat


def test_replies_open_on_the_next_idea() -> None:
    tone = " ".join(TONE.split())
    assert "open every reply straight on the next idea, clue or step" in tone
    assert "never restating or paraphrasing what the learner said" in tone
    assert "no reassurance about guessing, hesitation or not knowing" in tone
    assert "normal and useful" not in tone
    for prompt in (LIVE_PROMPT, PROBE_PROMPT):
        flat = " ".join(prompt.split())
        assert "never restate or paraphrase what the learner said" in flat
        assert "never reassure them about guessing, hesitation or not knowing" in flat
    for rule in (RUNG_TEXT["hint"], ASK_KINDS["hint"]):
        assert "with no comment on their guessing or not knowing" in " ".join(rule.split())


def test_a_cut_line_says_what_was_cut_and_why() -> None:
    line = cut_line([("put_again", ()), ("filler", ()), ("put_again", ())])

    assert line.startswith("Your last try was cut before it was spoken, because ")
    assert line.count(CUT_REASONS["put_again"]) == 1
    assert CUT_REASONS["filler"] in line and CUT_REASONS["say_back"] not in line
    assert all(reason.isascii() for reason in CUT_REASONS.values())
    assert set(CUT_REASONS) == {
        "filler",
        "say_back",
        "put_again",
        "question",
        "timed",
        "no_answer",
        "screen",
        "quiet",
        "unfinished",
        "blank",
        "grouped",
        "untold",
    }
    assert "blank" not in cut_line([("blank", ())])
    assert "the learner stayed quiet, so the label is not_yet" in cut_line([("quiet", ())])


def test_a_screen_cut_says_the_line_talked_about_the_screen() -> None:
    line = cut_line([("screen", ())])

    assert CUT_REASONS["screen"] in line
    assert "talked about the screen" in line
    assert "teach the lesson instead" in line


def test_an_unfinished_cut_asks_for_a_shorter_line() -> None:
    line = cut_line([("unfinished", ())])

    assert CUT_REASONS["unfinished"] in line
    assert "stopped partway through a sentence" in line
    assert "shorter" in line


def test_facts_line_says_a_told_number_is_said_or_left_out() -> None:
    facts = " ".join(FACTS_LINE.split())

    assert "referred to briefly" not in facts
    assert "a told number is said again only when the question you are putting needs it" in facts
    assert "otherwise it is left out" in facts and "either left out or" not in facts
    assert "it is never referred to by a label or made-up name in its place" in facts


def test_the_told_number_lines_carry_the_ruling() -> None:
    for line in (FACTS_LINE, TOLD_NUMBERS):
        plain = " ".join(line.split())
        assert "only when the question you are putting needs it or the sentence works with it" in (
            plain
        )
        assert "and then as the number itself; otherwise it is left out" in plain
        assert "it is never referred to by a label or made-up name in its place" in plain


def test_told_numbers_quote_no_label() -> None:
    for line in (FACTS_LINE, TOLD_NUMBERS):
        plain = " ".join(line.split())
        assert "such as that starting chance" not in plain
        assert "that starting chance" not in plain


def test_told_numbers_say_a_question_may_carry_told_numbers_left_out() -> None:
    rule = " ".join(TOLD_NUMBERS.split())

    assert "may carry told numbers its answer does not work on" in rule
    assert "told details" not in rule
    assert "leave those out when you put the question" in rule
    assert "with no label or made-up name in their place" in rule
    assert told_lines(Told(sentences=["Maya sells lattes."]))[-1] == TOLD_NUMBERS


def test_cut_reasons_hold_untold_not_retold() -> None:
    told = ("Austin", "one in a hundred")
    line = cut_line([("untold", told), ("filler", ())])

    assert "untold" in CUT_REASONS and "retold" not in CUT_REASONS
    assert CUT_REASONS["untold"] == (
        "it asked about part of the situation the learner has not heard: say that part first"
    )
    assert CUT_REASONS["untold"] in line and CUT_REASONS["filler"] in line
    assert "Austin" not in line and "one in a hundred" not in line
    assert "told details" not in line and "Leave them out" not in line
    assert line == cut_line([("untold", ()), ("filler", ())])


def test_facts_line_lets_a_detail_be_said_again() -> None:
    facts = " ".join(FACTS_LINE.split())

    assert "never attached again" not in facts
    assert "supposition" not in facts.lower()
    assert "may be said again whenever a question or a hint leans on it" in facts
    assert "the whole story is never told again" in facts
    assert "A wait is never a reason to say a fact again" in facts
    assert "that has not been told" in facts and "say first" in facts
    for kept in (TERM_LINE, WORDS_LINE, PROTAGONIST_LINE):
        assert kept in FACTS_LINE
    assert "comes before the question, never after it" in facts
    assert "never a point listed under what a full answer covers" in facts
    for line in told_lines(Told(sentences=["Maya is in Austin."], details=["Austin"])):
        assert "never" not in line or line == TOLD_NUMBERS
