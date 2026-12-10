import copy
from typing import Literal

from pydantic import BaseModel

from tutor.direct.board import Board, Part, Picture, Reason, Refusal
from tutor.direct.prompt import DIRECT_PROMPT
from tutor.direct.reply import (
    BARE,
    Data,
    ReplyPiece,
    ReplyReader,
    Speech,
    _read_with_starts,
    spoken,
)
from tutor.direct.scene import StageScene

Followup = Literal["close_refused", "no_outline", "no_question"]
LONG_AT_TOKENS = 150_000
STALE_AT_REPLIES = 2

PICTURE_LINES = frozenset({"ARRAY", "TABLE", "ROW", "STEP", "GRAPH", "QUEUE", "STACK"})
CHANGE_LINES = PICTURE_LINES | {
    "ARROWS",
    "MARK",
    "CLEAR",
    "VISIT",
    "ENQUEUE",
    "DEQUEUE",
    "PUSH",
    "POP",
}

NOT_DRAWN = 'the line "{line}" was not drawn: {reason}'
NO_OUTLINE = "your first reply gave no outline; give the OUTLINE line now and say nothing"
NO_QUESTION = "your reply asked nothing; ask your one question now"
STILL_OPEN = "these parts are still open: {parts}; go on with the lesson"
LONG = "this lesson is near its length limit; offer to close"
CUT_BY_LEARNER = "the learner spoke before your reply finished; only the words above were heard"
CUT_BY_FAULT = (
    "your reply was cut off by a fault; only the words above were heard; go on from there"
)
NO_WORDS = "a sound stopped your reply but no words were made out; go on from where you stopped"
SILENT = (
    "the learner has been silent since your question; point at where to look in the problem or"
    " the picture, state no answer and no step of it, do not ask the question again in the same"
    " words, then wait"
)
MINUTES = "about 35 minutes have passed"
NO_PICTURE = (
    "your opening drew nothing, so none of it was spoken; draw the problem before you speak of it"
)
STALE = "the stage has not changed for two replies"


class Turn(BaseModel):
    spoken: str
    refusals: list[Refusal]
    followup: Followup | None
    over: bool


class Shown(BaseModel):
    data: Data
    parts: list[Part]
    picture: Picture | None
    scene: StageScene | None
    refused: Reason | None


def _early_close(data: Data, board: Board) -> bool:
    return (data.keyword, data.body) == ("CLOSE", "done") and bool(board.open_parts())


class Draft:
    def __init__(self, board: Board, refuses: bool, opening: bool) -> None:
        self.refused = False
        self.undrawn_opening = False
        self._board = board
        self._refuses = refuses
        self._owes_picture = opening
        self._reader = ReplyReader()

    def feed(self, text: str) -> list[Speech | Shown]:
        return self._show(self._reader.feed(text))

    def close(self) -> list[Speech | Shown]:
        return self._show(self._reader.close())

    def _show(self, pieces: list[ReplyPiece]) -> list[Speech | Shown]:
        shown: list[Speech | Shown] = []
        for piece in pieces:
            if self.refused or self.undrawn_opening:
                break
            if isinstance(piece, Speech):
                if self._owes_picture and piece.text.strip():
                    self.undrawn_opening = True
                else:
                    shown.append(piece)
            elif self._refuses and _early_close(piece, self._board):
                self.refused = True
            else:
                board = self._board
                refusal = board.apply(piece)
                if refusal is None and piece.keyword in PICTURE_LINES:
                    self._owes_picture = False
                shown.append(
                    Shown(
                        data=piece,
                        parts=board.parts,
                        picture=board.picture,
                        scene=board.scene,
                        refused=refusal and refusal.reason,
                    )
                )
        return shown


class Lesson:
    def __init__(self, request: str) -> None:
        self.board = Board()
        self.counts: dict[str, int] = {}
        self._turns: list[tuple[str, str]] = []
        self._words = [request]
        self._notes: list[str] = []
        self._first = True
        self._followed = False
        self._hint = False
        self._close_refused = False
        self._long = False
        self._opening: Literal["first", "recalled"] | None = "first"
        self._unchanged = 0

    def messages(self) -> list[dict[str, str]]:
        turns = [("system", DIRECT_PROMPT), *self._turns, *self._open_turn()]
        return [{"role": role, "content": content} for role, content in turns]

    def hear(self, line: str) -> None:
        self._words.append(line)

    def note(self, text: str) -> None:
        self._notes.append(text)

    def draft(self) -> Draft:
        # a shallow copy is enough: Board replaces its parts, picture and scene, never changes them
        return Draft(copy.copy(self.board), self._refuses(), self._opening == "first")

    def unspoken(self) -> None:
        self._opening = "recalled"
        self.note(NO_PICTURE)
        self._count("opening_recalled")

    def take(self, reply: str) -> Turn:
        may_ask, first, hint = not self._followed, self._first, self._hint
        self._first = self._hint = False
        turn, accepted = self._record(reply, self._refuses())
        if self._opening == "recalled" and accepted.isdisjoint(PICTURE_LINES):
            self._count("opening_undrawn")
        self._opening = None
        answers = may_ask and not hint and self.board.closing is None
        self._unchanged = (
            self._unchanged + 1 if answers and accepted.isdisjoint(CHANGE_LINES) else 0
        )
        if turn.followup == "close_refused":
            self._close_refused = True
            still = "; ".join(f"{part.n} {part.name}" for part in self.board.open_parts())
            self.note(STILL_OPEN.format(parts=still))
        elif may_ask and not self.board.ended:
            if first and not self.board.parts:
                turn.followup = "no_outline"
                self.note(NO_OUTLINE)
            elif self.board.closing is None and not hint and not turn.spoken.endswith("?"):
                turn.followup = "no_question"
                self.note(NO_QUESTION)
        if turn.followup is not None:
            self._count(turn.followup)
        self._followed = turn.followup is not None
        if self._unchanged == STALE_AT_REPLIES:
            self._unchanged = 0
            self.note(STALE)
            self._count("stale")
        return turn

    def cut(self, heard: str, by: Literal["learner", "fault"]) -> Turn:
        turn, _ = self._record(heard, False)
        self.note(CUT_BY_LEARNER if by == "learner" else CUT_BY_FAULT)
        self._count(f"cut_{by}")
        self._followed = self._hint = False
        self._opening = None
        self._unchanged = 0
        return turn

    def silent(self) -> None:
        self.note(SILENT)
        self._count("hint")
        self._hint = True

    def faulted(self, data: Data, scene_id: str) -> None:
        if self.board.scene is not None and self.board.scene.scene_id == scene_id:
            self.board.scene = None
        line = data.keyword if data.keyword in BARE else f"{data.keyword}: {data.body}"
        self.note(NOT_DRAWN.format(line=line, reason="fault"))
        self._count("fault")

    def withdraw(self) -> None:
        self._first = self._first or NO_OUTLINE in self._notes
        self._notes = [
            note for note in self._notes if note not in (NO_OUTLINE, NO_QUESTION, SILENT)
        ]
        self._followed = self._hint = False

    def sized(self, prompt_tokens: int) -> None:
        if prompt_tokens >= LONG_AT_TOKENS and not self._long:
            self._long = True
            self.note(LONG)

    def _refuses(self) -> bool:
        return not (self._followed or self._close_refused)

    def _record(self, reply: str, refuses: bool) -> tuple[Turn, set[str]]:
        read = _read_with_starts(reply)
        pieces = [piece for _, piece in read]
        refusals: list[Refusal] = []
        accepted: set[str] = set()
        kept = reply
        followup: Followup | None = None
        for at, (start, piece) in enumerate(read):
            if not isinstance(piece, Data):
                continue
            if _early_close(piece, self.board):
                if refuses:
                    followup = "close_refused"
                    kept = reply[:start].rstrip("\r\n")
                    pieces = pieces[:at]
                    break
                self._count("close_open")
            refusal = self.board.apply(piece)
            if refusal is None:
                accepted.add(piece.keyword)
            else:
                refusals.append(refusal)
                self._count(refusal.reason)
        if kept.strip():
            self._turns += [*self._open_turn(), ("assistant", kept)]
            self._words, self._notes = [], []
        for refused in refusals:
            keyword = refused.keyword
            line = keyword if keyword in BARE else f"{keyword}: {refused.body}"
            self.note(NOT_DRAWN.format(line=line, reason=refused.reason))
        turn = Turn(
            spoken=spoken(pieces), refusals=refusals, followup=followup, over=self.board.ended
        )
        return turn, accepted

    def _open_turn(self) -> list[tuple[str, str]]:
        if not (self._words or self._notes):
            return []
        notes = [f"[room: {note}]" for note in self._notes]
        return [("user", "\n".join([*self._words, *notes]))]

    def _count(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1
