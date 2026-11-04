from itertools import product

from tutor.ladder import WEAK, AskState, Ladder, Turn, turn_policy
from tutor.subject_map import MapQuestion


def climb(ladder: Ladder, *labels: str) -> list[str]:
    return [ladder.take(label) for label in labels]


def test_partial_climbs_pump_hint_reveal():
    L = Ladder()
    assert climb(L, "answered_partly", "answered_partly", "answered_partly") == [
        "pump",
        "hint",
        "reveal",
    ]


def test_wrong_climbs_hint_prompt_reveal():
    L = Ladder()
    assert climb(L, "answered_wrong", "answered_wrong", "answered_wrong") == [
        "hint",
        "prompt",
        "reveal",
    ]


def test_not_yet_reveals_after_one_failure():
    L = Ladder()
    assert climb(L, "not_yet", "answered_wrong") == ["hint", "reveal"]


def test_tell_me_gets_one_hint_then_the_reveal():
    assert climb(Ladder(), "tell_me", "answered_partly") == ["hint", "reveal"]
    assert climb(Ladder(), "answered_wrong", "tell_me") == ["hint", "reveal"]
    assert climb(Ladder(), "answered_partly", "tell_me", "answered_partly") == [
        "pump",
        "hint",
        "reveal",
    ]


def test_the_first_label_sets_the_cap():
    L = Ladder()
    assert climb(L, "answered_partly", "not_yet", "not_yet") == ["pump", "hint", "reveal"]


def test_no_first_answer_is_revealed():
    for label in WEAK:
        assert Ladder().take(label) != "reveal"
    sequences = list(product(WEAK, repeat=3))
    assert len(sequences) == 64
    for labels in sequences:
        assert "reveal" in climb(Ladder(), *labels), labels


def test_next_changes_nothing():
    L = Ladder()
    assert L.next("answered_wrong") == "hint"
    assert L.next("answered_wrong") == "hint"
    assert L.rung is None
    assert L.failed == 0


def test_reveal_next():
    L = Ladder()
    assert L.take("answered_wrong") == "hint"
    L.reveal_next()
    assert [L.next(label) for label in WEAK] == ["reveal"] * len(WEAK)
    assert L.take("answered_partly") == "reveal"
    fresh = Ladder()
    fresh.reveal_next()
    assert fresh.take("tell_me") == "reveal"


def test_one_hint():
    assert climb(Ladder(one_hint=True), "answered_partly", "answered_partly") == [
        "hint",
        "reveal",
    ]
    assert climb(Ladder(one_hint=True), "not_yet", "not_yet") == ["hint", "reveal"]


def test_a_spent_hint_is_skipped():
    L = Ladder()
    L.hint_given()
    assert L.next("not_yet") == "prompt"
    assert L.hinted
    pumped = Ladder()
    pumped.hint_given()
    assert pumped.take("answered_partly") == "pump"
    assert pumped.next("answered_partly") == "prompt"
    fresh = Ladder()
    assert not fresh.hinted
    assert fresh.take("answered_wrong") == "hint"
    assert fresh.hinted


def test_turn_policy_rows():
    L = Ladder()
    assert turn_policy("predict", "answered_wrong", L) == Turn("ask_sure", None, "sure", False)
    assert turn_policy("predict", "not_yet", L) == Turn("resolve", None, None, True)
    assert turn_policy("predict", "go_on", L) == Turn("resolve", None, None, False)
    assert turn_policy("sure", "go_on", L) == Turn("resolve", None, None, True)
    assert turn_policy("sure", "side_question", L) == Turn("hold", None, "sure", False)
    assert turn_policy("check", "answered_right", L) == Turn("resolve", None, None, True)
    assert L.rung is None
    assert turn_policy("explain_back", "answered_partly", L) == Turn(
        "hold", "pump", "explain_back", True
    )
    assert turn_policy("explain_back", "answered_partly", L) == Turn(
        "hold", "hint", "explain_back", True
    )
    assert turn_policy("explain_back", "answered_partly", L) == Turn(
        "hold", "reveal", "after_reveal", True
    )
    assert turn_policy("after_reveal", "answered_wrong", Ladder()) == Turn(
        "resolve", None, None, True
    )
    assert turn_policy("recall", "go_on", Ladder()) == Turn("reask", None, "recall", False)
    assert turn_policy("check", "go_on", Ladder()) == Turn("reask", None, "check", False)
    assert turn_policy("after_reveal", "go_on", Ladder()) == Turn(
        "say_back", None, "after_reveal", False
    )
    assert turn_policy("after_reveal", "go_on", Ladder(), said_back=True) == Turn(
        "resolve", None, None, False
    )
    assert turn_policy("after_reveal", "answered_wrong", Ladder(), said_back=True) == Turn(
        "resolve", None, None, True
    )
    assert turn_policy("after_reveal", "side_question", Ladder()) == Turn(
        "hold", None, "after_reveal", False
    )
    assert turn_policy("check", "unclear", Ladder()) == Turn("hold", None, "check", False)
    pair = Ladder()
    assert turn_policy("pair", "disputes", pair) == Turn("hold", None, "pair", False)
    assert pair.rung is None


def test_the_answer_text():
    question = MapQuestion(text="Why?", expects=["it holds"])
    ask = AskState(
        kind="check",
        ideas=["bayes"],
        question=question,
        ladder=Ladder(),
        attempts=["a"],
        held=None,
        scores={},
    )
    assert ask.answer_text() == "a"
    ask.attempts = ["a", "b"]
    assert ask.answer_text() == "Attempt 1: a\nAttempt 2: b"


def test_a_lost_ladder_goes_straight_to_the_reveal():
    for label in ("not_yet", "tell_me", "answered_wrong"):
        L = Ladder()
        assert L.next(label, lost=True) == "reveal"
        assert L.take(label, lost=True) == "reveal"
        assert turn_policy("check", label, Ladder(), lost=True) == Turn(
            "resolve", "reveal", None, True
        )
    hinted = Ladder()
    hinted.hint_given()
    assert hinted.take("not_yet", lost=True) == "reveal"
    climbed = Ladder()
    assert climbed.take("not_yet") == "hint"
    assert turn_policy("recall", "answered_wrong", climbed, lost=True) == Turn(
        "resolve", "reveal", None, True
    )


def test_a_partly_right_answer_climbs_a_lost_ladder_as_usual():
    L = Ladder()
    assert turn_policy("check", "answered_partly", L, lost=True) == Turn(
        "hold", "pump", "check", True
    )
    assert turn_policy("check", "answered_right", Ladder(), lost=True) == Turn(
        "resolve", None, None, True
    )
    assert turn_policy("after_reveal", "not_yet", Ladder(), lost=True) == Turn(
        "resolve", None, None, True
    )


def test_a_ladder_that_is_not_lost_is_unchanged():
    assert climb(Ladder(), "answered_wrong", "answered_wrong", "answered_wrong") == [
        "hint",
        "prompt",
        "reveal",
    ]
    L = Ladder()
    L.hint_given()
    assert [turn_policy("check", "not_yet", L, lost=False) for _ in range(2)] == [
        Turn("hold", "prompt", "check", True),
        Turn("hold", "reveal", "after_reveal", True),
    ]
    assert turn_policy("after_reveal", "not_yet", L) == Turn("resolve", None, None, True)


def test_a_taken_up_belief_still_climbs() -> None:
    assert turn_policy("explain_back", "answered_wrong", Ladder()) == Turn(
        "hold", "hint", "explain_back", True
    )
