import re

STAND_INS = (
    "the first thing",
    "the second piece",
    "future cases",
    "the group of cases",
    "a condition holds",
)
FORMATS = ("in one sentence", "answer in one", "answer in two", "say in a sentence")
FILLERS = (
    "that makes sense",
    "thank you for",
    "that is completely okay",
    "it is very natural",
    "I hear you",
    "got it",
)
SAY_BACK_WORDS = 6
QUOTES = "\"'\u201d\u2019"


def _pattern(phrase: str) -> re.Pattern[str]:
    words = r"\s+".join(re.escape(word) for word in phrase.split())
    return re.compile(rf"\b{words}\b", re.IGNORECASE)


STAND_IN_PATTERNS = [(phrase, _pattern(phrase)) for phrase in STAND_INS + FORMATS]
FILLER_PATTERNS = [(phrase, _pattern(phrase)) for phrase in FILLERS]


def _hits(patterns: list[tuple[str, re.Pattern[str]]], text: str) -> list[str]:
    found = [
        (match.start(), phrase) for phrase, pattern in patterns for match in pattern.finditer(text)
    ]
    return [phrase for _, phrase in sorted(found)]


def asks(text: str) -> bool:
    return text.rstrip().rstrip(QUOTES).rstrip().endswith("?")


def first_question_end(text: str) -> int | None:
    mark = text.find("?")
    if mark < 0:
        return None
    end = mark + 1
    while end < len(text) and text[end] in QUOTES:
        end += 1
    return end


def stand_ins(text: str) -> list[str]:
    return _hits(STAND_IN_PATTERNS, text)


def fillers(text: str) -> list[str]:
    return _hits(FILLER_PATTERNS, text)


def _words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", "", text.lower()).split()


def says_back(text: str, learner: str) -> bool:
    said = _words(text)
    runs = {tuple(said[k : k + SAY_BACK_WORDS]) for k in range(len(said) - SAY_BACK_WORDS + 1)}
    heard = _words(learner)
    return any(
        tuple(heard[k : k + SAY_BACK_WORDS]) in runs for k in range(len(heard) - SAY_BACK_WORDS + 1)
    )
