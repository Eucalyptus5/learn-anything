from tutor.direct.heard import Heard
from tutor.direct.reply import Data, read_reply, spoken

ROW = Data(keyword="ROW", body="1, 1, 11, 12")
CLEAR = Data(keyword="CLEAR", body="")
END = Data(keyword="END", body="")


def test_nothing_is_heard_before_it_sounds() -> None:
    heard = Heard()
    heard.clause(1, "One.")
    heard.sounds(1, 10.0)
    assert heard.text(9.9) == ""
    assert heard.text(10.0) == "One."


def test_clauses_join_with_one_space() -> None:
    heard = Heard()
    heard.clause(1, "One.")
    heard.clause(2, "Two?")
    heard.sounds(1, 10.0)
    heard.sounds(2, 12.5)
    assert heard.text(13.0) == "One. Two?"
    assert heard.text(11.0) == "One."


def test_a_line_sits_on_its_own_line() -> None:
    heard = Heard()
    heard.clause(1, "One.")
    row = heard.line(ROW)
    heard.clause(2, "Two?")
    heard.sounds(1, 10.0)
    heard.lands(row, 12.5)
    heard.sounds(2, 12.5)
    assert heard.text(13.0) == "One.\nROW: 1, 1, 11, 12\nTwo?"


def test_a_bare_keyword_is_written_bare() -> None:
    heard = Heard()
    clear = heard.line(CLEAR)
    heard.lands(clear, 10.0)
    assert heard.text(10.0) == "CLEAR"


def test_an_unlanded_line_is_left_out() -> None:
    heard = Heard()
    heard.clause(1, "One.")
    heard.line(ROW)
    mark = heard.line(Data(keyword="MARK", body="1"))
    heard.clause(2, "Two?")
    heard.sounds(1, 10.0)
    heard.sounds(2, 12.5)
    heard.lands(mark, 20.0)
    assert heard.text(15.0) == "One. Two?"
    assert heard.text(20.0) == "One.\nMARK: 1\nTwo?"


def test_a_line_seen_ahead_of_its_speech_is_kept() -> None:
    heard = Heard()
    heard.clause(1, "One.")
    heard.clause(2, "Two?")
    outline = heard.line(Data(keyword="OUTLINE", body="add the ones | add the tens"))
    heard.sounds(1, 10.0)
    heard.sounds(2, 30.0)
    heard.lands(outline, 11.0)
    assert heard.text(12.0) == "One.\nOUTLINE: add the ones | add the tens"


def test_end_never_survives_a_cut() -> None:
    heard = Heard()
    heard.clause(1, "One.")
    heard.clause(2, "Two?")
    end = heard.line(END)
    heard.sounds(1, 10.0, 12.0)
    heard.sounds(2, 12.0, 15.0)
    heard.lands(end, 12.0)
    assert heard.text(14.0) == "One. Two?"
    assert heard.text(15.0) == "One. Two?\nEND"


def test_over_needs_every_clause_done_and_line_landed() -> None:
    heard = Heard()
    heard.clause(1, "One.")
    row = heard.line(ROW)
    heard.clause(2, "Two?")
    heard.sounds(1, 10.0, 12.0)
    heard.lands(row, 12.0)
    heard.sounds(2, 12.0)
    assert not heard.over(99.0)
    heard.sounds(2, 12.0, 15.0)
    assert not heard.over(14.9)
    assert heard.over(15.0)
    clear = heard.line(CLEAR)
    assert not heard.over(99.0)
    heard.lands(clear, 16.0)
    assert not heard.over(15.9)
    assert heard.over(16.0)


def test_end_is_the_last_until() -> None:
    heard = Heard()
    heard.clause(1, "One.")
    heard.clause(2, "Two?")
    assert heard.end() is None
    heard.sounds(1, 10.0)
    assert heard.end() is None
    heard.sounds(1, 10.0, 12.0)
    heard.sounds(2, 12.0)
    assert heard.end() == 12.0
    heard.sounds(2, 12.0, 15.0)
    assert heard.end() == 15.0


def test_reread_matches_the_pieces() -> None:
    pieces = read_reply(
        "Line the two numbers up. Start with the ones.\n"
        "ROW: 1, 1, 11, 12\n"
        "What do the ones make?\n"
        "END"
    )
    row, end = (piece for piece in pieces if isinstance(piece, Data))
    heard = Heard()
    heard.clause(1, "Line the two numbers up.")
    heard.clause(2, "Start with the ones.")
    row_key = heard.line(row)
    heard.clause(3, "What do the ones make?")
    end_key = heard.line(end)
    heard.sounds(1, 10.0, 12.0)
    heard.sounds(2, 12.0, 14.0)
    heard.lands(row_key, 14.0)
    heard.sounds(3, 14.0, 16.0)
    heard.lands(end_key, 16.0)
    reread = read_reply(heard.text(16.0))
    assert [piece for piece in reread if isinstance(piece, Data)] == [row, end]
    assert spoken(reread) == spoken(pieces)
