from itertools import groupby

import pytest

from tutor.direct.reply import (
    BARE,
    KEYWORDS,
    Data,
    ReplyPiece,
    ReplyReader,
    Speech,
    read_reply,
    spoken,
    written,
)

REPLIES = [
    "Here is an array.\nWhich pointer moves?",
    "ARRAY: 1, 3, 4 | left@1\nWhich moves?",
    "CLEAR\nNow a new case.\nEND",
    "The TABLE: idea is old.",
    "Table: step, sum",
    "STEPS are numbered.",
    "CLEARLY not.",
    "Which pointer w",
    "ARROWS no colon",
    "ARROWS",
    "Outlines",
    "Go on?\nHERE: 2",
    "One.\n\n\nTwo?",
    "ROW: 1, 2\r\nNext?",
    "Look.\nTABLE: step, sum\nROW: 1, 12\n  \nMARK: 1\nWhat is the sum?\nCLOSE: done\nEND\n",
    "The last line says END\nEach row is a STEP: one move.\nWe then CLEAR\n",
    "GRAPH: A-B, A-C\nQUEUE: A\nWhere do we start?\nVISIT: A\nDEQUEUE\nENQUEUE: B",
    "STACK: empty\nPUSH: A\nPOP\nPOP the top box.\nDEQUEUE: A\nThe QUEUE is empty.",
]


def one_by_one(reply: str) -> list[ReplyPiece]:
    reader = ReplyReader()
    pieces: list[ReplyPiece] = []
    for char in reply:
        pieces.extend(reader.feed(char))
    pieces.extend(reader.close())
    return pieces


def data(pieces: list[ReplyPiece]) -> list[Data]:
    return [piece for piece in pieces if isinstance(piece, Data)]


def in_order(pieces: list[ReplyPiece]) -> list[str | Data]:
    out: list[str | Data] = []
    for is_speech, run in groupby(pieces, lambda piece: isinstance(piece, Speech)):
        if not is_speech:
            out.extend(run)
        elif text := spoken(run):
            out.append(text)
    return out


def test_plain_speech_is_one_spoken_text() -> None:
    pieces = one_by_one("Here is an array.\nWhich pointer moves?")
    assert spoken(pieces) == "Here is an array. Which pointer moves?"
    assert data(pieces) == []


def test_a_data_line_is_never_spoken() -> None:
    pieces = one_by_one("ARRAY: 1, 3, 4 | left@1\nWhich moves?")
    assert data(pieces) == [Data(keyword="ARRAY", body="1, 3, 4 | left@1")]
    assert spoken(pieces) == "Which moves?"


def test_bare_keywords() -> None:
    assert in_order(one_by_one("CLEAR\nNow a new case.\nEND")) == [
        Data(keyword="CLEAR", body=""),
        "Now a new case.",
        Data(keyword="END", body=""),
    ]


def test_keyword_must_start_the_line() -> None:
    assert in_order(one_by_one("The TABLE: idea is old.")) == ["The TABLE: idea is old."]
    assert in_order(one_by_one("Look.\n TABLE: step, sum")) == ["Look. TABLE: step, sum"]


def test_keyword_must_be_capitals() -> None:
    assert in_order(one_by_one("Table: step, sum")) == ["Table: step, sum"]


@pytest.mark.parametrize("reply", ["STEPS are numbered.", "CLEARLY not."])
def test_a_word_that_starts_like_a_keyword_is_speech(reply: str) -> None:
    assert in_order(one_by_one(reply)) == [reply]


def test_speech_streams_before_its_line_ends() -> None:
    pieces = ReplyReader().feed("Which pointer w")
    assert data(pieces) == []
    assert spoken(pieces).startswith("Which")


def test_at_most_eight_characters_are_held_back() -> None:
    assert spoken(ReplyReader().feed("ARROWS no colon")).startswith("ARROWS")
    assert ReplyReader().feed("ARROWS") == []
    assert spoken(ReplyReader().feed("Outlines")) == "Outlines"


@pytest.mark.parametrize("keyword", [*KEYWORDS, *BARE])
def test_the_eighth_character_of_a_speech_line_is_through(keyword: str) -> None:
    line = f"{keyword} is a word"
    reader = ReplyReader()
    pieces: list[ReplyPiece] = []
    for char in line[:8]:
        pieces.extend(reader.feed(char))
    assert spoken(pieces) == line[:8].strip()


def test_a_last_line_with_no_newline() -> None:
    reader = ReplyReader()
    assert in_order(reader.feed("Go on?\nHERE: 2")) == ["Go on?"]
    assert reader.close() == [Data(keyword="HERE", body="2")]
    assert reader.close() == []


@pytest.mark.parametrize("reply", REPLIES)
def test_piece_by_piece_equals_whole(reply: str) -> None:
    whole = read_reply(reply)
    assert in_order(one_by_one(reply)) == in_order(whole)
    assert spoken(one_by_one(reply)) == spoken(whole)
    for at in range(len(reply) + 1):
        reader = ReplyReader()
        halves = [*reader.feed(reply[:at]), *reader.feed(reply[at:]), *reader.close()]
        assert in_order(halves) == in_order(whole)


def test_blank_lines_add_nothing() -> None:
    assert in_order(one_by_one("One.\n\n\nTwo?")) == ["One. Two?"]
    assert read_reply("One.\n\n\nTwo?") == [Speech(text="One. "), Speech(text="Two?")]


def test_carriage_returns() -> None:
    assert in_order(one_by_one("ROW: 1, 2\r\nNext?")) == [Data(keyword="ROW", body="1, 2"), "Next?"]
    assert in_order(one_by_one("CLEAR\r\nNext?\r\nEND\r\n")) == [
        Data(keyword="CLEAR", body=""),
        "Next?",
        Data(keyword="END", body=""),
    ]
    assert in_order(one_by_one("One.\r\nTwo?\r\n")) == ["One. Two?"]


@pytest.mark.parametrize("reply", REPLIES)
def test_a_speech_fragment_is_never_empty_and_holds_no_line_break(reply: str) -> None:
    for piece in [*one_by_one(reply), *read_reply(reply)]:
        if isinstance(piece, Speech):
            assert piece.text
            assert "\n" not in piece.text
            assert "\r" not in piece.text


@pytest.mark.parametrize("line", ["CLEAR ", "END ", " END", "END.", "CLEAR: now", "End", "END END"])
def test_a_bare_keyword_is_the_whole_line(line: str) -> None:
    assert in_order(one_by_one(f"Look.\n{line}\nGo on?")) == [f"Look. {line.strip()} Go on?"]


def test_new_keywords_are_data() -> None:
    assert read_reply("GRAPH: A-B") == [Data(keyword="GRAPH", body="A-B")]
    lines = "QUEUE: A, B\nSTACK: empty\nVISIT: A\nENQUEUE: C\nPUSH: D"
    assert data(one_by_one(lines)) == [
        Data(keyword="QUEUE", body="A, B"),
        Data(keyword="STACK", body="empty"),
        Data(keyword="VISIT", body="A"),
        Data(keyword="ENQUEUE", body="C"),
        Data(keyword="PUSH", body="D"),
    ]
    assert in_order(one_by_one("Take the front.\nDEQUEUE\nNow the top.\nPOP")) == [
        "Take the front.",
        Data(keyword="DEQUEUE", body=""),
        "Now the top.",
        Data(keyword="POP", body=""),
    ]
    assert in_order(one_by_one("POP the top box")) == ["POP the top box"]
    assert in_order(one_by_one("DEQUEUE: A\nPOP: A\nPUSH A")) == ["DEQUEUE: A POP: A PUSH A"]


def test_the_body_is_stripped_and_may_be_empty() -> None:
    assert read_reply("HERE:3\nMARK:   none  \nSTEP:\nADD: \t") == [
        Data(keyword="HERE", body="3"),
        Data(keyword="MARK", body="none"),
        Data(keyword="STEP", body=""),
        Data(keyword="ADD", body=""),
    ]


def test_a_colon_later_in_a_data_line_stays_in_the_body() -> None:
    assert read_reply("OUTLINE: basics: pointers; sums | proof: why it works") == [
        Data(keyword="OUTLINE", body="basics: pointers; sums | proof: why it works")
    ]


def test_a_reader_reads_a_second_reply_after_close() -> None:
    reader = ReplyReader()
    reader.feed("STEP: one")
    assert reader.close() == [Data(keyword="STEP", body="one")]
    assert in_order([*reader.feed("END"), *reader.close()]) == [Data(keyword="END", body="")]


def test_spoken_strips_the_ends_and_collapses_spaces() -> None:
    pieces = [Speech(text="  One. "), Data(keyword="CLEAR", body=""), Speech(text="  Two?  ")]
    assert spoken(pieces) == "One. Two?"
    assert spoken([]) == ""


@pytest.mark.parametrize(
    "line", [*BARE, "ARRAY: 1, 3, 4 | left@1", "CLOSE: done", "OUTLINE: basics: pointers; sums"]
)
def test_a_line_is_written_as_it_was_read(line: str) -> None:
    [data] = read_reply(line)
    assert written(data.keyword, data.body) == line
    assert read_reply(written(data.keyword, data.body)) == [data]


def test_a_padded_line_is_written_plain() -> None:
    [here, step] = read_reply("HERE:3\nSTEP:")
    assert written(here.keyword, here.body) == "HERE: 3"
    assert read_reply(written(step.keyword, step.body)) == [step]
