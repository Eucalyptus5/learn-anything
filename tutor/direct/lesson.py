import copy
from collections.abc import Iterator
from typing import Literal

from pydantic import BaseModel

from tutor.direct.board import Board, Part, Picture, Refusal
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
    "the learner has been silent since your question;"
    " give one small hint tied to the problem in front of them, then wait"
)
MINUTES = "about 35 minutes have passed"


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


def _early_close(data: Data, board: Board) -> bool:
    return (data.keyword, data.body) == ("CLOSE", "done") and bool(board.open_parts())


class Draft:
    def __init__(self, board: Board, refuses: bool) -> None:
        self.refused = False
        self._board = board
        self._refuses = refuses
        self._reader = ReplyReader()

    def feed(self, text: str) -> list[Speech | Shown]:
        return self._show(self._reader.feed(text))

    def close(self) -> list[Speech | Shown]:
        return self._show(self._reader.close())

    def _show(self, pieces: list[ReplyPiece]) -> list[Speech | Shown]:
        shown: list[Speech | Shown] = []
        for piece in pieces:
            if self.refused:
                break
            if isinstance(piece, Speech):
                shown.append(piece)
            elif self._refuses and _early_close(piece, self._board):
                self.refused = True
            else:
                board = self._board
                board.apply(piece)
                shown.append(
                    Shown(data=piece, parts=board.parts, picture=board.picture, scene=board.scene)
                )
        return shown


class Lesson:
    def __init__(self, request: str) -> None:
        self.board = Board()
        self.counts: dict[str, int] = {}
        self._turns: list[tuple[str, str]] = []
        self._words = [request]
        self._notes: list[str] = []
        self._staged: Iterator[tuple[Data, str]] = iter(())
        self._first = True
        self._followed = False
        self._hint = False
        self._close_refused = False
        self._long = False

    def messages(self) -> list[dict[str, str]]:
        turns = [("system", DIRECT_PROMPT), *self._turns, *self._open_turn()]
        return [{"role": role, "content": content} for role, content in turns]

    def hear(self, line: str) -> None:
        self._words.append(line)

    def note(self, text: str) -> None:
        self._notes.append(text)

    def draft(self) -> Draft:
        # a shallow copy is enough: Board replaces its parts, picture and scene, never changes them
        return Draft(copy.copy(self.board), self._refuses())

    def take(self, reply: str) -> Turn:
        may_ask, first, hint = not self._followed, self._first, self._hint
        self._first = self._hint = False
        turn = self._record(reply, self._refuses())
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
        return turn

    def cut(self, heard: str, by: Literal["learner", "fault"]) -> Turn:
        turn = self._record(heard, False)
        self.note(CUT_BY_LEARNER if by == "learner" else CUT_BY_FAULT)
        self._count(f"cut_{by}")
        self._followed = self._hint = False
        return turn

    def silent(self) -> None:
        self.note(SILENT)
        self._count("hint")
        self._hint = True

    def faulted(self, data: Data) -> None:
        # faults are told in reply order: reading on past the last gives a repeated line its scene
        scene_id = next((staged for line, staged in self._staged if line == data), None)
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

    def _record(self, reply: str, refuses: bool) -> Turn:
        read = _read_with_starts(reply)
        pieces = [piece for _, piece in read]
        refusals: list[Refusal] = []
        staged: list[tuple[Data, str]] = []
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
            if refusal is not None:
                refusals.append(refusal)
                self._count(refusal.reason)
            elif self.board.scene is not None:
                staged.append((piece, self.board.scene.scene_id))
        self._staged = iter(staged)
        if kept.strip():
            self._turns += [*self._open_turn(), ("assistant", kept)]
            self._words, self._notes = [], []
        for refused in refusals:
            keyword = refused.keyword
            line = keyword if keyword in BARE else f"{keyword}: {refused.body}"
            self.note(NOT_DRAWN.format(line=line, reason=refused.reason))
        return Turn(
            spoken=spoken(pieces), refusals=refusals, followup=followup, over=self.board.ended
        )

    def _open_turn(self) -> list[tuple[str, str]]:
        if not (self._words or self._notes):
            return []
        notes = [f"[room: {note}]" for note in self._notes]
        return [("user", "\n".join([*self._words, *notes]))]

    def _count(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1
