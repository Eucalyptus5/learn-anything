from math import inf

from tutor.direct.reply import BARE, Data


class Heard:
    def __init__(self) -> None:
        self._pieces: list[tuple[int, str | Data]] = []
        self._starts: dict[int, float] = {}
        self._stops: dict[int, float] = {}
        self._landed: dict[int, float] = {}

    def clause(self, chunk_id: int, text: str) -> None:
        self._pieces.append((chunk_id, text))

    def line(self, data: Data) -> int:
        key = len(self._pieces)
        self._pieces.append((key, data))
        return key

    def sounds(self, chunk_id: int, at: float, until: float | None = None) -> None:
        self._starts[chunk_id] = at
        if until is not None:
            self._stops[chunk_id] = until

    def lands(self, key: int, at: float) -> None:
        self._landed[key] = at

    def text(self, now: float) -> str:
        said = self._said(now)
        rows: list[str] = []
        joins = False
        for key, piece in self._pieces:
            if isinstance(piece, Data):
                keyword = piece.keyword
                if self._landed.get(key, inf) > now or (keyword == "END" and not said):
                    continue
                rows.append(keyword if keyword in BARE else f"{keyword}: {piece.body}")
                joins = False
            elif self._starts.get(key, inf) <= now:
                if joins:
                    rows[-1] += f" {piece}"
                else:
                    rows.append(piece)
                joins = True
        return "\n".join(rows)

    def over(self, now: float) -> bool:
        return self._said(now) and all(
            self._landed.get(key, inf) <= now
            for key, piece in self._pieces
            if isinstance(piece, Data)
        )

    def end(self) -> float | None:
        return max(self._stops.values(), default=None)

    def _said(self, now: float) -> bool:
        return all(
            self._stops.get(key, inf) <= now
            for key, piece in self._pieces
            if isinstance(piece, str)
        )
