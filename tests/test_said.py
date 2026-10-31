from tutor.said import (
    FILLERS,
    FORMATS,
    STAND_INS,
    asks,
    fillers,
    first_question_end,
    says_back,
    stand_ins,
)


def test_patterns_on_the_evidence() -> None:
    heard = (
        "In your own words explain what a probability close to zero means about future cases, "
        "answer in one or two sentences."
    )
    assert stand_ins(heard) == ["future cases", "answer in one"]
    assert stand_ins("has a certain condition") == []
    assert stand_ins("finds almost all true cases") == []
    assert not asks("Why? Because.")
    assert asks('What is it?"')
    assert first_question_end("Is it? Why?") == 6
    assert fillers("Got it, thanks.") == ["got it"]
    learner = "I think the test is wrong most of the time"
    assert says_back("So the test is wrong most of the time, you say.", learner)
    assert not says_back("So the test is wrong most often, you say.", learner)


def test_the_lists_are_the_spec() -> None:
    assert STAND_INS == (
        "the first thing",
        "the second piece",
        "future cases",
        "the group of cases",
        "a condition holds",
    )
    assert FORMATS == ("in one sentence", "answer in one", "answer in two", "say in a sentence")
    assert FILLERS == (
        "that makes sense",
        "thank you for",
        "that is completely okay",
        "it is very natural",
        "I hear you",
        "got it",
    )


def test_phrases_sit_on_word_boundaries_and_overlaps_both_count() -> None:
    assert stand_ins("THE FIRST THING you see") == ["the first thing"]
    assert stand_ins("the first things") == []
    assert stand_ins("rather the first thing") == ["the first thing"]
    assert stand_ins("answer in one sentence") == ["answer in one", "in one sentence"]
    assert stand_ins("in one\nsentence") == ["in one sentence"]
    assert fillers("I hear you. That makes sense, i hear you.") == [
        "I hear you",
        "that makes sense",
        "I hear you",
    ]
    assert fillers("forgot it") == []


def test_the_question_marks() -> None:
    assert asks("How many?  ")
    assert asks("Which one?'")
    assert not asks("")
    assert not asks("Is it? No.")
    assert first_question_end("No question.") is None
    assert first_question_end('He asked "why?" then left.') == 15
    assert first_question_end("") is None


def test_a_say_back_drops_punctuation_and_case() -> None:
    learner = "Well, the prior is the base rate - before any test."
    assert says_back("Right: THE PRIOR IS THE BASE RATE before testing.", learner)
    assert not says_back("The prior is the base rate.", "the prior is the base")
    assert not says_back("", learner)
    assert not says_back("the prior is the base rate before", "")


def test_closing_curly_quotes_end_a_question() -> None:
    assert asks('He said "is it A?\u201d')
    assert asks("is it A?\u2019")
    assert first_question_end("Is it A?\u201d Then B.") == 9
