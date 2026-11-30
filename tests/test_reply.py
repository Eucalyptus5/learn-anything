import hashlib
import re

import pytest

from tests.fakes import small
from tests.test_lesson import ASKS_FIRST, DIRECTED, shaped
from tests.test_session import LESSON, SCRIPTS
from tutor import probe, reply
from tutor.ladder import Rung
from tutor.lesson import (
    GO_ON_TEXT,
    GREETING_TEXT,
    LEADS,
    OPENING_TEXT,
    Cursor,
    LessonPlan,
    ScriptChunk,
)
from tutor.opening import ASK_KINDS
from tutor.prompt import (
    FACTS_LINE,
    LESSON_PROMPT,
    NAME_IT,
    NUDGE_LINE,
    TAKE_UP_LINE,
    TONE,
    Message,
    Told,
)
from tutor.reply import (
    AFTER_REVEAL_LINE,
    BRIDGED,
    FILL_IN_LINE,
    LABELS,
    LIVE_PROMPT,
    PICK_LABELS,
    PREDICT_LINE,
    QUIET_LINE,
    QUIET_TEXT,
    REVEAL_LOST,
    REVEAL_WORKED,
    RUNG_TEXT,
    SAY_BACK_LINE,
    SOLID_LINE,
    STORY_LABELS,
    STRIP,
    SURE_PENDING_LINE,
    End,
    Missing,
    Move,
    Pending,
    Piece,
    Question,
    direct,
    live_text,
    read_label,
    reveals_lost,
)
from tutor.subject_map import Misconception
from tutor.tags import Marker

SUBJECT = "The clipped objective in PPO"
EXAMPLE = small().example
EXAMPLE_LINE = f"The running example: {EXAMPLE}"
HISTORY = [
    Message(role="user", content=OPENING_TEXT),
    Message(role="assistant", content="Here are the old and the new policy over three actions."),
    Message(role="user", content="okay"),
    Message(role="assistant", content="Each bar is the chance one of them gives an action."),
    Message(role="user", content="got it"),
    Message(role="assistant", content="Divide the new chance by the old one."),
    Message(role="user", content="sure"),
    Message(role="assistant", content="What is the ratio where they agree?"),
]
RECENT_LINES = [
    "Recent conversation, oldest first:",
    "Learner: okay",
    "Tutor: Each bar is the chance one of them gives an action.",
    "Learner: got it",
    "Tutor: Divide the new chance by the old one.",
    "Learner: sure",
    "Tutor: What is the ratio where they agree?",
    "",
    "The learner now says: one",
]


def chunk(
    scene_id: str, step: int, question: bool, scripts: dict[str, list[ScriptChunk]] = SCRIPTS
) -> str:
    return next(
        each.text for each in scripts[scene_id] if each.step == step and each.question == question
    )


ASKED_AGAIN = Piece(None, chunk("ratio", 2, True), Question("ratio", 2))


@pytest.mark.parametrize(
    ("text", "ended", "expected"),
    [
        ("go_", False, ("wait", None, 0)),
        ("go_on", False, ("label", "go_on", 5)),
        ("label: answered_right", False, ("label", "answered_right", 21)),
        ("\n\nGo_On:\nx", False, ("label", "go_on", 8)),
        ("other", False, ("wait", None, 0)),
        ("other", True, ("label", "other", 5)),
        ("other.", False, ("label", "other", 5)),
        ("otherwise", False, ("none", None, 0)),
        ("ans", False, ("wait", None, 0)),
        ("Hello", False, ("none", None, 0)),
    ],
)
def test_the_label_is_read_as_soon_as_its_word_ends(
    text: str, ended: bool, expected: tuple[str, str | None, int]
) -> None:
    assert read_label(text, ended) == expected


def test_unlabelled_text_loses_its_label_words_but_keeps_the_word_other() -> None:
    spoken = STRIP.sub("", "label: go_on Sure. other: fine, other things")

    assert spoken == " Sure.  fine, other things"


VERDICTS = ("never", "partly", "missing", "half", "incomplete", "wrong")


def verdict_sentences(prompt: str) -> list[str]:
    flat = " ".join(prompt.split())
    return [s for s in re.split(r"(?<=[.?])\s+", flat) if all(w in s.lower() for w in VERDICTS)]


def test_the_live_voice_names_no_verdict() -> None:
    (sentence,) = verdict_sentences(LIVE_PROMPT)
    rest = sentence.replace("partly right", "")

    assert re.search(r"\b(right|correct)\b", rest) is None
    assert NAME_IT not in LIVE_PROMPT


def test_the_solid_line_names_the_label() -> None:
    assert SOLID_LINE.isascii()
    assert "answered_right" in SOLID_LINE and "scorer" in SOLID_LINE


def test_the_after_reveal_line_names_nothing_missing() -> None:
    assert AFTER_REVEAL_LINE.isascii()
    assert "missed" not in AFTER_REVEAL_LINE and "missing" not in AFTER_REVEAL_LINE
    assert "got right" in AFTER_REVEAL_LINE and "left out" in AFTER_REVEAL_LINE
    assert AFTER_REVEAL_LINE.endswith("and ask nothing.")


def test_a_refuted_misconception_is_not_a_verdict() -> None:
    (sentence,) = verdict_sentences(LIVE_PROMPT)

    assert "refuting a listed misconception" in sentence and "is not a verdict" in sentence


def test_the_live_prompt_takes_up_the_learner_first() -> None:
    assert LIVE_PROMPT.count(TAKE_UP_LINE) == 1
    assert TAKE_UP_LINE.isascii()
    assert "say it is a common mistake" not in " ".join(LIVE_PROMPT.split())


def test_the_live_prompt_is_the_prototypes() -> None:
    digest = hashlib.sha256(LIVE_PROMPT.encode()).hexdigest()

    assert digest == "725007aa99f307980c5d0d08c0d0c3904e21d186ad72b8edaac3184fa4f4a4bd"


DIRECTIONS = (
    "If the answer is partly right: ",
    "If the answer is wrong: ",
    "If the learner says not yet: ",
    "If the learner asks to be told: ",
)
WEAK_RUNGS = ("answered_partly", "answered_wrong", "not_yet", "tell_me")


def test_live_text_for_a_check() -> None:
    pending = Pending(
        "check",
        "Why clip?",
        ["a", "b"],
        [Misconception(belief="x", correction="y")],
        "shows",
        {"answered_partly": "pump", "answered_wrong": "hint", "not_yet": "hint", "tell_me": "hint"},
    )

    text = live_text(SUBJECT, EXAMPLE, "The ratio", "open", pending, HISTORY, "one", told=Told())

    clue = (
        "open straight on one new clue from the running example, with no comment on their "
        "guessing or not knowing: a clue that points toward the part that is missing, one that "
        "neither what was already told nor the recent lines hold, without stating that "
        "part and without retelling the setting; then end on one short question that follows "
        "from that clue; never give again a clue listed under clues already given on this idea, "
        "nor put again a question one of them asked; never put the pending question again, nor "
        "any question listed as already put on this question, in any words, even after correcting "
        "a listed misconception."
    )
    assert text == "\n".join(
        [
            "Subject: The clipped objective in PPO",
            EXAMPLE_LINE,
            "Already told this lesson: nothing yet.",
            "Current scene: The ratio",
            "Mode: open",
            "Pending question (check): Why clip?",
            "A complete answer covers: a; b",
            "Misconception 1: x Correction: y",
            (
                "If the answer is partly right: ask them to say more about it, with no hint; never "
                "put the pending question again, nor any question listed as already put on this "
                "question, in any words."
            ),
            f"If the answer is wrong: {clue}",
            f"If the learner says not yet: {clue}",
            f"If the learner asks to be told: {clue}",
            "What the picture will show once it is answered, for judging only: shows",
            "",
            *RECENT_LINES,
        ]
    )


def test_a_partly_right_check_carries_the_pointing_hint() -> None:
    pending = Pending(
        "check",
        "Why clip?",
        ["a", "b"],
        [],
        None,
        {"answered_partly": "hint", "answered_wrong": "hint", "not_yet": "hint"},
    )

    lines = live_text(
        SUBJECT, EXAMPLE, "The ratio", "open", pending, HISTORY, "one", told=Told()
    ).splitlines()

    assert f"If the answer is partly right: {RUNG_TEXT['hint']}" in lines


def test_every_rung_lists_the_clues_and_questions_already_given() -> None:
    rungs: dict[str, Rung] = {"answered_partly": "pump", "not_yet": "hint"}
    hinted = Pending("check", "Why clip?", ["a"], [], None, rungs)
    prompted = hinted._replace(rungs={"answered_partly": "pump", "not_yet": "prompt"})
    revealed = hinted._replace(rungs=dict.fromkeys(WEAK_RUNGS, "reveal"))
    after = Pending("after_reveal", "Why clip?", ["a"], [], None, {})
    predicted = Pending("predict", "What next?", ["a"], [], None, {})

    def live(pending: Pending, clues: tuple[str, ...] = ("C.",)) -> list[str]:
        return live_text(
            SUBJECT,
            EXAMPLE,
            "The ratio",
            "open",
            pending,
            HISTORY,
            "x",
            told=Told(),
            clues=clues,
            puts=("Why clip?",),
        ).splitlines()

    lines = live(hinted)
    at = lines.index("Clues already given on this idea:")
    assert lines[at - 1] == f"If the learner says not yet: {RUNG_TEXT['hint']}"
    assert lines[at + 1 : at + 4] == [
        "- C.",
        "Questions already put on this question:",
        "- Why clip?",
    ]
    for pending in (prompted, revealed, after):
        shown = live(pending)
        at = shown.index("Clues already given on this idea:")
        assert shown[at + 1 : at + 4] == [
            "- C.",
            "Questions already put on this question:",
            "- Why clip?",
        ]
    assert "Clues already given on this idea:" not in live(prompted, ())
    assert "Questions already put on this question:" in live(prompted, ())
    assert "Questions already put on this question:" not in live(predicted)
    assert "Clues already given on this idea:" not in live_text(
        SUBJECT, EXAMPLE, "The ratio", "open", hinted, HISTORY, "x", told=Told()
    )


def test_no_rung_puts_the_pending_question_again() -> None:
    rule = "never put the pending question again, nor any question listed as already put"
    for text in (*RUNG_TEXT.values(), REVEAL_WORKED, AFTER_REVEAL_LINE):
        assert rule in " ".join(text.split()), text
    assert AFTER_REVEAL_LINE.endswith("and ask nothing.")
    assert "every point a complete answer covers" in RUNG_TEXT["reveal"]
    assert "state the answer plainly" in RUNG_TEXT["reveal"]


def test_no_prompt_invites_a_moment() -> None:
    invites = re.compile(r"\btake\s+(?:a\s+(?:moment|second|minute)|your\s+time)\b|\bwelcome\b")
    lines = (
        LIVE_PROMPT,
        *RUNG_TEXT.values(),
        REVEAL_WORKED,
        REVEAL_LOST,
        PREDICT_LINE,
        SURE_PENDING_LINE,
        AFTER_REVEAL_LINE,
        SAY_BACK_LINE,
        FILL_IN_LINE,
        QUIET_LINE,
        SOLID_LINE,
    )

    assert NUDGE_LINE in RUNG_TEXT["reveal"]
    for text in lines:
        rest = " ".join(text.split()).replace(NUDGE_LINE, "").lower()
        assert not invites.search(rest), text


def test_the_quiet_line_comes_only_for_a_silence() -> None:
    pending = Pending("check", "Why clip?", ["a"], [], None, {"not_yet": "prompt"})
    after = Pending("after_reveal", "Why clip?", ["a"], [], None, {})

    def live(pending: Pending | None, learner: str) -> list[str]:
        return live_text(
            SUBJECT, EXAMPLE, "The ratio", "open", pending, HISTORY, learner, told=Told()
        ).splitlines()

    quiet = live(pending, QUIET_TEXT)
    assert (
        quiet[quiet.index(f"If the learner says not yet: {RUNG_TEXT['prompt']}") + 1] == QUIET_LINE
    )
    assert QUIET_LINE in live(after, QUIET_TEXT)
    assert QUIET_LINE not in live(pending, "no idea")
    assert QUIET_LINE not in live(None, QUIET_TEXT)
    assert "The label is not_yet" in QUIET_LINE and "no comment on their quiet" in QUIET_LINE


def test_the_hint_rung_gives_a_new_clue() -> None:
    hint = RUNG_TEXT["hint"].lower()

    assert "new clue" in hint and "never put the pending question again" in hint
    assert "again whole" not in hint
    assert hint.isascii()


def test_a_hint_rung_never_asks_for_the_pending_question() -> None:
    pending = Pending(
        "check",
        "Why clip?",
        ["a"],
        [Misconception(belief="x", correction="y")],
        None,
        dict.fromkeys(WEAK_RUNGS, "hint"),
    )

    text = live_text(SUBJECT, EXAMPLE, "The ratio", "open", pending, HISTORY, "x", told=Told())
    whole = " ".join(f"{LIVE_PROMPT}\n{text}".split())
    parts = re.split(r"(?<=[.;?])\s+", whole)
    puts = [p for p in parts if re.search(r"\b(ask|put|end on) the pending question\b", p)]

    assert puts and [p for p in puts if not re.search(r"\b(never|unless)\b", p)] == []
    assert "end on one short question that follows from that clue" in RUNG_TEXT["hint"]
    assert "misconception" in RUNG_TEXT["hint"]


def test_a_misconception_reask_says_a_told_number_only_when_needed() -> None:
    flat = " ".join(LIVE_PROMPT.split())

    assert "saying a number already told only when the question needs it" in flat
    assert "never a made-up name for it" in flat and "by what it is" not in flat


def test_the_misconception_path_never_repeats_the_learner() -> None:
    flat = " ".join(LIVE_PROMPT.split())
    start = flat.index("When the answer states one of the listed misconceptions")
    sentence = flat[start : flat.index(".", start)]

    assert "name the belief, say" not in flat
    assert "own words" in sentence


def test_the_prompt_rung_asks_a_whole_question() -> None:
    flat = " ".join(RUNG_TEXT["prompt"].split())

    assert "one whole spoken question with its own verb" in flat
    assert "the word what takes the missing part's place" in flat
    assert "never say the missing part aloud, before the question or after it" in flat
    assert not [word for word in ("blank", "fill", "gap") if word in flat.lower()]


def test_a_reveal_never_repeats_a_fill_in() -> None:
    flat = " ".join(REVEAL_WORKED.split())
    rungs: dict[str, Rung] = dict.fromkeys(WEAK_RUNGS, "reveal")
    filled = Pending("check", "Why clip?", ["a"], [], None, rungs, blank="It keeps the what?")

    opened = live_text(SUBJECT, EXAMPLE, "The ratio", "open", filled, HISTORY, "no", told=Told())

    assert "state the whole answer plainly" in flat and "no part left out" in flat
    assert "say why it holds" in flat
    assert "never ask them to complete a sentence that states it" in flat
    assert "never put again a question with what in a missing part's place" in flat
    assert "asks for something neither it nor the answer you just gave has said" in flat
    assert "on what the lesson has already set up" in flat and "next small step" not in flat
    assert [line for line in opened.splitlines() if line.startswith("If the")] == [
        direction + REVEAL_WORKED for direction in DIRECTIONS
    ]


def test_an_unsure_reply_after_a_reveal_gets_the_reason_not_the_question() -> None:
    flat = " ".join(AFTER_REVEAL_LINE.split())

    assert "not sure" in flat and "give the reason the answer holds in other words" in flat
    assert "keeping the subject's own words for its things" in flat
    assert "never put again the question that followed the answer" in flat


def test_a_worked_reveal() -> None:
    pending = Pending(
        "explain_back", "Say why.", ["a"], [], None, dict.fromkeys(WEAK_RUNGS, "reveal")
    )

    worked = live_text(
        SUBJECT, EXAMPLE, "The ratio", "worked", pending, HISTORY, "one", told=Told()
    ).splitlines()
    opened = live_text(
        SUBJECT, EXAMPLE, "The ratio", "open", pending, HISTORY, "one", told=Told()
    ).splitlines()

    assert [line for line in worked if line.startswith("If the")] == [
        direction + REVEAL_WORKED for direction in DIRECTIONS
    ]
    assert [line for line in opened if line.startswith("If the")] == [
        direction + RUNG_TEXT["reveal"] for direction in DIRECTIONS
    ]


def test_a_go_on_that_would_reveal_gets_its_own_direction() -> None:
    rungs: dict[str, Rung] = {**dict.fromkeys(WEAK_RUNGS, "hint"), "go_on": "reveal"}
    pending = Pending("check", "Why clip?", ["a"], [], None, rungs)

    opened = live_text(
        SUBJECT, EXAMPLE, "The ratio", "open", pending, HISTORY, "one", told=Told()
    ).splitlines()
    worked = live_text(
        SUBJECT, EXAMPLE, "The ratio", "worked", pending, HISTORY, "one", told=Told()
    ).splitlines()

    told = opened.index(f"If the learner asks to be told: {RUNG_TEXT['hint']}")
    assert opened[told + 1] == "If the learner asks to go on: " + RUNG_TEXT["reveal"]
    told = worked.index(f"If the learner asks to be told: {RUNG_TEXT['hint']}")
    assert worked[told + 1] == "If the learner asks to go on: " + REVEAL_WORKED


def test_a_lost_reveal_teaches_and_asks_nothing() -> None:
    flat = " ".join(REVEAL_LOST.split())
    rungs: dict[str, Rung] = {**dict.fromkeys(WEAK_RUNGS, "reveal"), "go_on": "reveal"}

    def directions(mode: str, pending: Pending) -> list[str]:
        text = live_text(SUBJECT, EXAMPLE, "The ratio", mode, pending, HISTORY, "x", told=Told())
        return [line for line in text.splitlines() if line.startswith("If the")]

    lost = Pending("check", "Why clip?", ["a"], [], None, rungs, lost=True)
    calm = lost._replace(lost=False)

    assert "ask nothing" in flat and "explain it back" in flat
    assert "not even one you answer yourself or end with a full stop" in flat
    assert "every point a complete answer covers" in flat and "no part left out" in flat
    assert "never put the pending question again" in flat
    assert REVEAL_LOST.isascii()
    for mode, reveal in (("open", RUNG_TEXT["reveal"]), ("worked", REVEAL_WORKED)):
        assert directions(mode, lost) == [
            f"If the answer is partly right: {reveal}",
            *(f"{direction}{REVEAL_LOST}" for direction in DIRECTIONS[1:]),
            f"If the learner asks to go on: {REVEAL_LOST}",
        ]
        assert not [line for line in directions(mode, calm) if REVEAL_LOST in line]
    hinted = lost._replace(rungs=dict.fromkeys(WEAK_RUNGS, "hint"))
    assert not [line for line in directions("open", hinted) if REVEAL_LOST in line]


def test_the_lost_reveal_is_the_reply_that_asks_nothing() -> None:
    rungs: dict[str, Rung] = {**dict.fromkeys(WEAK_RUNGS, "reveal"), "go_on": "reveal"}
    lost = Pending("check", "Why clip?", ["a"], [], None, rungs, lost=True)

    assert [reveals_lost(lost, label) for label in ("go_on", "not_yet", "answered_wrong")] == [
        True
    ] * 3
    assert not reveals_lost(lost, "answered_partly")
    assert not reveals_lost(lost, "side_question")
    assert not reveals_lost(lost._replace(lost=False), "go_on")
    assert not reveals_lost(lost._replace(rungs={"not_yet": "hint"}), "not_yet")


def test_a_lost_reply_is_labelled_and_the_word_lost_stays_in_speech() -> None:
    assert read_label("lost\nThink of the robot.", False)[:2] == ("label", "lost")
    assert read_label("Lost: think of the robot.", False)[:2] == ("label", "lost")
    assert STRIP.sub("", "Think of it. lost: the robot") == "Think of it.  the robot"
    kept = "You lost me there, and the robot lost its footing."
    assert STRIP.sub("", kept) == kept


def test_the_live_prompt_lets_a_directed_go_on_speak() -> None:
    assert "unless there is a direction line for going on" in LIVE_PROMPT
    assert "every label but one" not in " ".join(LIVE_PROMPT.split())


def test_the_hint_kind_gives_a_new_clue() -> None:
    hint = ASK_KINDS["hint"].lower()
    again = ASK_KINDS["hint_again"].lower()

    assert "quiet since the pending question" in hint
    assert "new clue" in hint and "never put the pending question again" in hint
    assert "again whole" not in hint
    assert "clue" in again and "pending question again" not in again
    assert not hasattr(reply, "SILENCE_PUMP") and not hasattr(reply, "THINK_LINE")


def test_say_back_is_one_ascii_sentence() -> None:
    revealed = Pending("after_reveal", "What next?", ["a"], [], None, {})
    asked = live_text(
        SUBJECT, EXAMPLE, "The ratio", "open", revealed, HISTORY, "go on", told=Told()
    )
    said = revealed._replace(say_back=True)
    directed = live_text(SUBJECT, EXAMPLE, "The ratio", "open", said, HISTORY, "go on", told=Told())

    assert SAY_BACK_LINE.isascii() and SAY_BACK_LINE not in asked
    assert directed.splitlines()[7:9] == [AFTER_REVEAL_LINE, SAY_BACK_LINE]
    assert not hasattr(reply, "SAY_BACK")


def test_an_explain_back_after_a_reveal_gets_no_say_back_direction() -> None:
    revealed = Pending("after_reveal", "What next?", ["a"], [], None, {}, say_back=True)
    text = live_text(
        SUBJECT, EXAMPLE, "The ratio", "open", revealed, HISTORY, "it caps the ratio", told=Told()
    )

    backs = [line for line in text.splitlines() if "explain it back" in line]
    assert backs == [SAY_BACK_LINE]
    assert SAY_BACK_LINE.startswith("If the learner asks to go on: ")


BLANK = "Her phone keeps only the what?"


def test_a_blank_carries_its_own_direction() -> None:
    rungs: dict[str, Rung] = dict.fromkeys(WEAK_RUNGS, "reveal")
    filled = Pending("check", "Why clip?", ["a"], [], None, rungs, blank=BLANK)

    text = live_text(
        SUBJECT, EXAMPLE, "The ratio", "worked", filled, HISTORY, "the latest", told=Told()
    )
    bare = live_text(
        SUBJECT,
        EXAMPLE,
        "The ratio",
        "worked",
        filled._replace(blank=None),
        HISTORY,
        "the latest",
        told=Told(),
    )

    assert text.count(BLANK) == 1 and text.splitlines().count(FILL_IN_LINE) == 1
    assert BLANK not in bare and FILL_IN_LINE not in bare
    assert FILL_IN_LINE.isascii() and "answered_right" in FILL_IN_LINE
    assert "blank" not in FILL_IN_LINE and "blank" not in text
    assert "nothing" in FILL_IN_LINE and "missing" in FILL_IN_LINE


def test_after_a_reveal_a_blank_is_judged_alone() -> None:
    revealed = Pending("after_reveal", "What next?", ["a"], [], None, {}, blank=BLANK)

    text = live_text(
        SUBJECT, EXAMPLE, "The ratio", "worked", revealed, HISTORY, "the latest", told=Told()
    )
    bare = live_text(
        SUBJECT,
        EXAMPLE,
        "The ratio",
        "worked",
        revealed._replace(blank=None),
        HISTORY,
        "it",
        told=Told(),
    )

    assert FILL_IN_LINE in text.splitlines() and BLANK in text
    assert AFTER_REVEAL_LINE in bare.splitlines() and FILL_IN_LINE not in bare


@pytest.mark.parametrize(
    ("kind", "line"),
    [("predict", PREDICT_LINE), ("sure", SURE_PENDING_LINE), ("after_reveal", AFTER_REVEAL_LINE)],
)
def test_single_lines(kind: str, line: str) -> None:
    pending = Pending(kind, "What next?", ["a"], [], "shows", {})

    lines = live_text(
        SUBJECT, EXAMPLE, "The ratio", "open", pending, HISTORY, "one", told=Told()
    ).splitlines()

    assert lines[6:9] == [
        "A complete answer covers: a",
        line,
        "What the picture will show once it is answered, for judging only: shows",
    ]
    assert not [each for each in lines if each.startswith("If the")]


def test_the_predict_line_counts_every_try() -> None:
    flat = " ".join(PREDICT_LINE.split())

    assert flat.startswith(
        "It is a prediction: any try at the question is a prediction, even one that picks none of "
        "the options offered or is phrased as a question."
    )
    assert "without judging it" in flat
    assert flat.endswith("Only if they make no try at all, ask nothing.")


def test_a_reply_with_no_try_sets_its_point_in_the_pending_questions_case() -> None:
    flat = " ".join(PREDICT_LINE.split())
    (point,) = [s for s in flat.split(". ") if s.startswith("Set that point")]

    assert (
        "say one plain point from the running example that the answer builds on, without giving "
        "the answer." in flat
    )
    assert flat.index("without giving the answer") < flat.index(point)
    assert "in the pending question's own case" in point
    assert "a price, a day or an amount, name it with the pending question's own numbers" in point
    assert (
        "never use words such as that price, then or there to point back to a case an earlier "
        "line named" in point
    )


def test_the_sure_line_never_puts_the_prediction_again() -> None:
    flat = " ".join(PREDICT_LINE.split())
    pending = Pending("predict", "What next?", ["a"], [], "shows", {})
    text = live_text(SUBJECT, EXAMPLE, "The ratio", "open", pending, HISTORY, "one", told=Told())

    (sure,) = [s for s in flat.split(". ") if s.startswith("Whatever label")]
    assert "wrong or partly right included" in sure
    assert "the only question you ask" in sure
    assert "never put the prediction question again, in any words" in sure
    assert PREDICT_LINE in text.splitlines()


def test_lesson_lines_follow_the_rulings() -> None:
    for line in (PREDICT_LINE, SURE_PENDING_LINE, AFTER_REVEAL_LINE, SAY_BACK_LINE):
        assert line.isascii()
    assert "Sure, or a guess?" not in PREDICT_LINE
    assert "say that is fine" not in PREDICT_LINE
    assert "sure or guessing" in PREDICT_LINE
    assert "without acknowledging" in SURE_PENDING_LINE
    assert "got right" in AFTER_REVEAL_LINE
    assert "explain it back in their own words" in SAY_BACK_LINE
    assert "Take a few seconds" not in RUNG_TEXT["reveal"]
    assert "the reply to the confidence question" in " ".join(LIVE_PROMPT.split())
    assert "noticing what the learner actually said" not in TONE
    assert "without saying it back" in TONE
    assert "one concrete example" in " ".join(LESSON_PROMPT.split())


def test_nothing_pending() -> None:
    text = live_text(SUBJECT, EXAMPLE, "none", "worked", None, HISTORY, "one", told=Told())

    assert text == "\n".join(
        [
            "Subject: The clipped objective in PPO",
            EXAMPLE_LINE,
            "Already told this lesson: nothing yet.",
            "Current scene: none",
            "Mode: worked",
            "Pending question: none.",
            "",
            *RECENT_LINES,
        ]
    )


def test_only_go_on_is_bridged() -> None:
    assert BRIDGED == ("go_on",)
    for gone in ("RIGHT_BRIDGES", "TELL_ME_BRIDGE", "bridge_for"):
        assert not hasattr(reply, gone)


def test_the_live_prompt_holds_the_policy() -> None:
    held = [
        "the reply to the confidence question",
        (
            "ask the pending question again in your own words, naming at most the example's main "
            "character and saying a number already told only when the question needs it, as the "
            "number itself and never a made-up name for it, with the same best answer"
        ),
        "Where the correction states the pending question's answer, leave that part out",
        "come back to this idea",
        "one active question",
        "when the pending question is a check or an explain_back",
        "or a direction line tells you to give it",
        "End every question you ask with a question mark.",
        TONE,
    ]
    flat = " ".join(LIVE_PROMPT.split())

    assert all(label in LIVE_PROMPT for label in LABELS if label != "lost")
    assert [phrase for phrase in held if " ".join(phrase.split()) not in flat] == []
    for gone in (
        "saying it is not quite right",
        "prepared already",
        "plays straight after",
        "acknowledges, agrees, comments",
    ):
        assert gone not in flat


FITTED_LABEL_LINES = (
    (
        "answered_right: a question is pending and the learner answers it correctly. When the "
        "pending question asks for a prediction, any prediction the learner makes is "
        "answered_right; a prediction is never judged."
    ),
    (
        "answered_wrong: a question is pending and the learner's answer is wrong, including a "
        "statement about the topic that does not answer the question, even when it is phrased as "
        "a question."
    ),
    (
        "side_question: the learner asks a question of their own instead of answering or moving "
        "on. A question that puts forward a guess at the pending question's answer is a try at "
        "it, not a side question, and gets an answer label even when the guess is off the point."
    ),
    (
        "go_on: the learner asks to continue, or only acknowledges or agrees, and is not "
        "answering a pending question. With no question pending, a comment is go_on too."
    ),
    (
        "other: anything else. While a question is pending, a try at it or a statement about the "
        "topic is never other."
    ),
)


def test_the_label_lines_cover_predictions_and_attempts() -> None:
    flat = " ".join(LIVE_PROMPT.split())

    assert [line for line in FITTED_LABEL_LINES if " ".join(line.split()) not in flat] == []


def test_lead_texts_stay_out_of_the_live_history() -> None:
    ratio = LESSON.scenes[0]
    history = [
        *HISTORY[1:],
        Message(role="user", content=GREETING_TEXT),
        Message(role="user", content=GO_ON_TEXT),
        Message(role="assistant", content=GO_ON_TEXT),
        Message(role="user", content=OPENING_TEXT),
    ]

    text = live_text(SUBJECT, EXAMPLE, ratio.title, "open", None, history, "one", told=Told())

    assert text == live_text(
        SUBJECT, EXAMPLE, ratio.title, "open", None, HISTORY, "one", told=Told()
    )
    assert not any(lead in text for lead in LEADS)


def test_the_director_opens_scene_one_to_its_first_question() -> None:
    played = direct(LESSON, SCRIPTS, "open", Cursor(), None)

    assert played == (
        [
            Piece(Marker("scene", 1), chunk("ratio", 1, False), None),
            ASKED_AGAIN,
        ],
        None,
    )


@pytest.mark.parametrize(("move", "pending"), [("go_on", 2), ("go_on", None), ("answered", None)])
def test_go_on_before_an_asked_step_puts_its_question_again(
    move: Move, pending: int | None
) -> None:
    played = direct(LESSON, SCRIPTS, move, Cursor(scene=1, step=1), pending)

    assert played == ([ASKED_AGAIN], None)


def test_hold_plays_no_piece() -> None:
    assert direct(LESSON, SCRIPTS, "hold", Cursor(scene=1, step=1), 2) == ([], None)


def test_a_missing_script_is_named() -> None:
    assert direct(LESSON, {}, "open", Cursor(), None) == ([], Missing(1))


NEW_LABEL_LINES = [
    "not_yet: a question is pending and the learner says they do not know yet or have not met it.",
    (
        "unclear: the learner's answer has a technical word that looks misheard; react by asking "
        "whether they said the word you think they meant."
    ),
    (
        "disputes: the learner says the tutor or the lesson is wrong; react by answering honestly, "
        "and say plainly when they are right."
    ),
]


def test_new_labels_are_read() -> None:
    for text, label in (("not_yet", "not_yet"), ("unclear:", "unclear"), ("disputes", "disputes")):
        assert read_label(text, False)[:2] == ("label", label)
    assert STRIP.sub("", "not_yet: I have not met it") == " I have not met it"
    assert all(line in LIVE_PROMPT.splitlines() for line in NEW_LABEL_LINES)


def test_the_story_labels_are_read_and_kept_out_of_the_live_labels() -> None:
    for label in STORY_LABELS:
        assert read_label(f"{label}\nRover goes left.", False)[:2] == ("label", label)
        assert label not in LABELS and label not in LIVE_PROMPT
    assert read_label("picked", False)[0] == "wait"
    assert STRIP.sub("", "knows_it: let us check") == " let us check"


def test_the_pick_labels_are_read_and_kept_out_of_the_live_labels() -> None:
    for label in PICK_LABELS:
        assert read_label(f"{label}\nWhy that one?", False)[:2] == ("label", label)
        assert label not in LABELS and label not in LIVE_PROMPT
    assert set(PICK_LABELS) == {label for label in probe.LABELS["pick"] if "picked" in label}
    assert STRIP.sub("", "picked_right: why that one?") == " why that one?"


def scripted(plan: LessonPlan) -> dict[str, list[ScriptChunk]]:
    return {
        each.id: [
            ScriptChunk(
                step=n, question=question, text=f"{each.id} {'asks' if question else 'shows'} {n}."
            )
            for n, step in enumerate(each.steps, start=1)
            for question in ((True, False) if step.ask else (False,))
        ]
        for each in plan.scenes
    }


DIRECTED_SCRIPTS = scripted(DIRECTED)
ASKS_FIRST_SCRIPTS = scripted(ASKS_FIRST)
TAUGHT = shaped((3, 2), (3, 2), (3, 2, 3))
TAUGHT.scenes[2].steps[2].kind = "explain_back"
TAUGHT_SCRIPTS = scripted(TAUGHT)


def spelled(
    plan: LessonPlan, scripts: dict[str, list[ScriptChunk]], scene: int, pieces: str
) -> list[Piece]:
    played: list[Piece] = []
    for word in [] if pieces == "none" else pieces.split(", "):
        if word.startswith("q("):
            n, step = (int(part) for part in word[2:-1].split("."))
            scene_id = plan.scenes[n - 1].id
            text = chunk(scene_id, step, True, scripts)
            played.append(Piece(None, text, Question(scene_id, step)))
            continue
        kind, n = word.split()
        scene = int(n) if kind == "scene" else scene
        step = 1 if kind == "scene" else int(n)
        text = chunk(plan.scenes[scene - 1].id, step, False, scripts)
        played.append(Piece(Marker(kind, int(n)), text, None))
    return played


def taught(scene: int, pieces: str) -> list[Piece]:
    return spelled(TAUGHT, TAUGHT_SCRIPTS, scene, pieces)


EXPLAIN_BACK = Piece(None, chunk("scene-3", 3, True, TAUGHT_SCRIPTS), Question("scene-3", 3))


def test_answered_plays_to_the_next_question() -> None:
    played = direct(TAUGHT, TAUGHT_SCRIPTS, "answered", Cursor(scene=3, step=1), 2)

    assert played == ([*taught(3, "step 2"), EXPLAIN_BACK], None)


def test_a_scene_end_returns_end() -> None:
    played = direct(TAUGHT, TAUGHT_SCRIPTS, "answered", Cursor(scene=1, step=1), 2)

    assert played == (taught(1, "step 2, step 3"), End(1))


def test_any_move_at_an_end_returns_end() -> None:
    at = Cursor(scene=1, step=3)

    for move in ("answered", "go_on"):
        assert direct(TAUGHT, TAUGHT_SCRIPTS, move, at, None) == ([], End(1))
    assert direct(TAUGHT, TAUGHT_SCRIPTS, "hold", at, None) == ([], None)
    assert direct(TAUGHT, TAUGHT_SCRIPTS, "go_on", Cursor(), None) == ([], End(0))


def test_open_opens_the_next_scene() -> None:
    assert direct(TAUGHT, TAUGHT_SCRIPTS, "open", Cursor(scene=1, step=3), None) == (
        taught(1, "scene 2, q(2.2)"),
        None,
    )
    assert direct(TAUGHT, TAUGHT_SCRIPTS, "open", Cursor(), None) == (
        taught(0, "scene 1, q(1.2)"),
        None,
    )


def test_open_passes_over_an_asked_step_one() -> None:
    played = direct(ASKS_FIRST, ASKS_FIRST_SCRIPTS, "open", Cursor(scene=1, step=3), 1)

    assert played == (spelled(ASKS_FIRST, ASKS_FIRST_SCRIPTS, 1, "scene 2, step 2, q(2.3)"), None)


def test_open_past_the_last_scene() -> None:
    at = Cursor(scene=3, step=3)

    assert direct(TAUGHT, TAUGHT_SCRIPTS, "open", at, None) == ([], None)
    assert direct(TAUGHT, TAUGHT_SCRIPTS, "open", at, None, more=True) == ([], Missing(4))


def test_go_on_reasks() -> None:
    played = direct(TAUGHT, TAUGHT_SCRIPTS, "go_on", Cursor(scene=1, step=1), 2)

    assert played == (taught(1, "q(1.2)"), None)


def test_an_explain_back_question_is_the_scripts_own() -> None:
    answered = direct(TAUGHT, TAUGHT_SCRIPTS, "answered", Cursor(scene=3, step=1), 2)
    reasked = direct(TAUGHT, TAUGHT_SCRIPTS, "go_on", Cursor(scene=3, step=2), 3)

    assert answered[0][-1] == EXPLAIN_BACK
    assert EXPLAIN_BACK.text == chunk("scene-3", 3, True, TAUGHT_SCRIPTS)
    assert reasked == ([EXPLAIN_BACK], None)
    assert direct(TAUGHT, TAUGHT_SCRIPTS, "go_on", Cursor(scene=3, step=1), 2) == (
        taught(3, "q(3.2)"),
        None,
    )


@pytest.mark.parametrize(
    ("move", "at", "pending", "pieces", "ended"),
    [
        ("answered", (1, 2), 3, "step 3, step 4", End(1)),
        ("answered", (1, 1), None, "step 2, q(1.3)", None),
        ("go_on", (1, 2), 3, "q(1.3)", None),
        ("answered", (2, 1), 2, "step 2, q(2.3)", None),
        *[(move, (1, 4), None, "none", End(1)) for move in ("answered", "go_on")],
        ("open", (1, 4), None, "scene 2, q(2.2)", None),
        ("go_on", (2, 3), None, "none", End(2)),
        ("open", (2, 3), None, "scene 3, step 2, step 3", End(3)),
        ("hold", (1, 2), 3, "none", None),
        ("go_on", (0, 0), None, "none", End(0)),
        ("open", (0, 0), None, "scene 1, step 2, q(1.3)", None),
    ],
)
def test_the_director_follows_the_prototype(
    move: Move, at: tuple[int, int], pending: int | None, pieces: str, ended: End | None
) -> None:
    played = direct(DIRECTED, DIRECTED_SCRIPTS, move, Cursor(scene=at[0], step=at[1]), pending)

    assert played == (spelled(DIRECTED, DIRECTED_SCRIPTS, at[0], pieces), ended)


@pytest.mark.parametrize(
    ("move", "at", "pending", "pieces", "ended"),
    [
        ("open", (0, 0), None, "q(1.1)", None),
        ("go_on", (0, 0), 1, "q(1.1)", None),
        ("answered", (0, 0), 1, "scene 1, step 2, step 3", End(1)),
        ("hold", (0, 0), 1, "none", None),
        *[(move, (1, 3), None, "none", End(1)) for move in ("go_on", "answered")],
        ("open", (1, 3), None, "q(2.1)", None),
        ("go_on", (1, 3), 1, "q(2.1)", None),
        ("answered", (1, 3), 1, "scene 2, step 2, q(2.3)", None),
        ("hold", (1, 3), 1, "none", None),
    ],
)
def test_a_scene_that_asks_at_its_first_step_opens_on_the_answer(
    move: Move, at: tuple[int, int], pending: int | None, pieces: str, ended: End | None
) -> None:
    played = direct(ASKS_FIRST, ASKS_FIRST_SCRIPTS, move, Cursor(scene=at[0], step=at[1]), pending)

    assert played == (spelled(ASKS_FIRST, ASKS_FIRST_SCRIPTS, at[0], pieces), ended)


def test_a_script_needed_only_for_the_next_scene_is_named() -> None:
    second = DIRECTED.scenes[1].id
    scripts = {
        scene_id: chunks for scene_id, chunks in DIRECTED_SCRIPTS.items() if scene_id != second
    }

    assert direct(DIRECTED, scripts, "open", Cursor(scene=1, step=4), None) == ([], Missing(2))
    assert direct(DIRECTED, scripts, "answered", Cursor(scene=1, step=2), 3) == (
        spelled(DIRECTED, DIRECTED_SCRIPTS, 1, "step 3, step 4"),
        End(1),
    )


def test_direct_opens_past_an_asked_first_question() -> None:
    played = direct(ASKS_FIRST, ASKS_FIRST_SCRIPTS, "open", Cursor(), 1)

    assert played == (
        spelled(ASKS_FIRST, ASKS_FIRST_SCRIPTS, 0, "scene 1, step 2, step 3"),
        End(1),
    )
    assert direct(ASKS_FIRST, ASKS_FIRST_SCRIPTS, "open", Cursor(), None) == (
        spelled(ASKS_FIRST, ASKS_FIRST_SCRIPTS, 0, "q(1.1)"),
        None,
    )


@pytest.mark.parametrize(
    ("move", "at", "pending", "pieces", "ended"),
    [
        ("answered", (3, 3), None, "none", End(3)),
        ("go_on", (3, 1), None, "step 2, step 3", End(3)),
        ("go_on", (1, 2), 3, "q(1.3)", None),
    ],
)
def test_only_open_past_the_written_scenes_signals_more(
    move: Move, at: tuple[int, int], pending: int | None, pieces: str, ended: End | None
) -> None:
    cursor = Cursor(scene=at[0], step=at[1])
    played = spelled(DIRECTED, DIRECTED_SCRIPTS, at[0], pieces)

    assert direct(DIRECTED, DIRECTED_SCRIPTS, move, cursor, pending) == (played, ended)
    assert direct(DIRECTED, DIRECTED_SCRIPTS, move, cursor, pending, more=True) == (played, ended)


def test_the_live_prompt_carries_the_facts_line() -> None:
    assert LIVE_PROMPT.count(FACTS_LINE) == 1


def test_the_live_input_and_re_ask_read_the_told_list() -> None:
    told = live_text(
        SUBJECT, EXAMPLE, "The ratio", "open", None, HISTORY, "one", told=Told(sentences=["A."])
    )
    fresh = live_text(SUBJECT, EXAMPLE, "The ratio", "open", None, HISTORY, "one", told=Told())
    flat = " ".join(LIVE_PROMPT.split())
    (again,) = [
        s for s in re.split(r"(?<=[.;])\s+", flat) if "ask the pending question again in" in s
    ]

    assert "Already told this lesson:" in told.splitlines() and "- A." in told.splitlines()
    assert "Already told this lesson: nothing yet." in fresh.splitlines()
    assert "keeping its names and numbers" not in flat
    assert "already told" in again
