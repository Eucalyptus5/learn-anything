import re
from typing import Literal

from pydantic import BaseModel

from tutor.direct.board import Board, Refusal
from tutor.direct.prompt import DIRECT_PROMPT
from tutor.direct.reply import BARE, Data, read_reply, spoken

Followup = Literal["close_refused", "no_outline", "no_question"]
LONG_AT_TOKENS = 150_000

NOT_DRAWN = 'the line "{line}" was not drawn: {reason}'
NO_OUTLINE = "your first reply gave no outline; give the OUTLINE line now and say nothing"
NO_QUESTION = "your reply asked nothing; ask your one question now"
STILL_OPEN = "these parts are still open: {parts}; go on with the lesson"
LONG = "this lesson is near its length limit; offer to close"

# reply.py ends a line at a carriage return as well as at a newline
_CLOSE_LINE = re.compile(r"(?<![^\r\n])CLOSE:")


class Turn(BaseModel):
    spoken: str
    refusals: list[Refusal]
    followup: Followup | None
    over: bool


class Lesson:
    def __init__(self, request: str) -> None:
        self.board = Board()
        self.counts: dict[str, int] = {}
        self._turns: list[tuple[str, str]] = []
        self._words = [request]
        self._notes: list[str] = []
        self._first = True
        self._followed = False
        self._close_refused = False
        self._long = False

    def messages(self) -> list[dict[str, str]]:
        turns = [("system", DIRECT_PROMPT), *self._turns, *self._open_turn()]
        return [{"role": role, "content": content} for role, content in turns]

    def hear(self, line: str) -> None:
        self._words.append(line)

    def note(self, text: str) -> None:
        self._notes.append(f"[room: {text}]")

    def take(self, reply: str) -> Turn:
        pieces = read_reply(reply)
        may_ask, first = not self._followed, self._first
        self._first = False
        refusals: list[Refusal] = []
        kept = reply
        followup: Followup | None = None
        for at, piece in enumerate(pieces):
            if not isinstance(piece, Data):
                continue
            if (piece.keyword, piece.body) == ("CLOSE", "done") and self.board.open_parts():
                if may_ask and not self._close_refused:
                    self._close_refused = True
                    followup = "close_refused"
                    earlier = sum(
                        isinstance(before, Data) and before.keyword == "CLOSE"
                        for before in pieces[:at]
                    )
                    cut = [line.start() for line in _CLOSE_LINE.finditer(reply)][earlier]
                    kept = reply[:cut].rstrip()
                    pieces = pieces[:at]
                    break
                self._count("close_open")
            refusal = self.board.apply(piece)
            if refusal is not None:
                refusals.append(refusal)
                self._count(refusal.reason)
        if kept.strip():
            self._turns += [*self._open_turn(), ("assistant", kept)]
            self._words, self._notes = [], []
        for refused in refusals:
            keyword = refused.keyword
            line = keyword if keyword in BARE else f"{keyword}: {refused.body}"
            self.note(NOT_DRAWN.format(line=line, reason=refused.reason))
        said = spoken(pieces)
        if followup == "close_refused":
            still = "; ".join(f"{part.n} {part.name}" for part in self.board.open_parts())
            self.note(STILL_OPEN.format(parts=still))
        elif may_ask and not self.board.ended:
            if first and not self.board.parts:
                followup = "no_outline"
                self.note(NO_OUTLINE)
            elif self.board.closing is None and not said.endswith("?"):
                followup = "no_question"
                self.note(NO_QUESTION)
        if followup is not None:
            self._count(followup)
        self._followed = followup is not None
        return Turn(spoken=said, refusals=refusals, followup=followup, over=self.board.ended)

    def sized(self, prompt_tokens: int) -> None:
        if prompt_tokens >= LONG_AT_TOKENS and not self._long:
            self._long = True
            self.note(LONG)

    def _open_turn(self) -> list[tuple[str, str]]:
        if not (self._words or self._notes):
            return []
        return [("user", "\n".join([*self._words, *self._notes]))]

    def _count(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1
