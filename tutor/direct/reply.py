from collections.abc import Iterable

from pydantic import BaseModel

KEYWORDS = (
    "OUTLINE",
    "HERE",
    "PASSED",
    "ADD",
    "ARRAY",
    "ARROWS",
    "TABLE",
    "ROW",
    "STEP",
    "MARK",
    "CLOSE",
)
BARE = ("CLEAR", "END")


class Speech(BaseModel):
    text: str


class Data(BaseModel):
    keyword: str
    body: str


ReplyPiece = Speech | Data


def _may_be_data(start: str) -> bool:
    return any(bare.startswith(start) for bare in BARE) or any(
        f"{keyword}:".startswith(start[: len(keyword) + 1]) for keyword in KEYWORDS
    )


class ReplyReader:
    def __init__(self) -> None:
        self._held = ""
        self._speaking = False

    def feed(self, text: str) -> list[ReplyPiece]:
        *ended, rest = text.replace("\r", "\n").split("\n")
        pieces: list[ReplyPiece] = []
        for line in ended:
            self._held += line
            pieces.extend(self._end(" "))
        self._held += rest
        if self._speaking or not _may_be_data(self._held):
            if self._held:
                pieces.append(Speech(text=self._held))
            self._held, self._speaking = "", True
        return pieces

    def close(self) -> list[ReplyPiece]:
        return self._end("")

    def _end(self, gap: str) -> list[ReplyPiece]:
        line, speaking = self._held, self._speaking
        self._held, self._speaking = "", False
        if not speaking:
            if line in BARE:
                return [Data(keyword=line, body="")]
            keyword, colon, body = line.partition(":")
            if colon and keyword in KEYWORDS:
                return [Data(keyword=keyword, body=body.strip())]
        said = line + gap if speaking or line.strip() else ""
        return [Speech(text=said)] if said else []


def read_reply(text: str) -> list[ReplyPiece]:
    reader = ReplyReader()
    return reader.feed(text) + reader.close()


def spoken(pieces: Iterable[ReplyPiece]) -> str:
    return " ".join("".join(p.text for p in pieces if isinstance(p, Speech)).split())
