import asyncio
import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)


class _RowLog:
    def __init__(self, path: Path, clock: Callable[[], float], name: str, failed: str) -> None:
        self._path = path
        self._clock = clock
        self._failed = failed
        self._start = clock()
        self._rows: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        self._writer = threading.Thread(target=self._write, name=name, daemon=True)
        self._writer.start()

    async def aclose(self) -> None:
        self._rows.put(None)
        await asyncio.to_thread(self._writer.join)

    def _put(self, **fields: object) -> None:
        t = round(self._clock() - self._start, 3)
        self._rows.put(json.dumps({"t": t, **fields}))

    def _write(self) -> None:
        drained = False
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("x", encoding="ascii", buffering=1) as file:
                for row in iter(self._rows.get, None):
                    file.write(row + "\n")
                drained = True
        except OSError as error:
            logger.error("%s error=%s", self._failed, type(error).__name__)
            if not drained:
                for _ in iter(self._rows.get, None):
                    pass


class CaptionLog(_RowLog):
    def __init__(self, path: Path, clock: Callable[[], float] = time.perf_counter) -> None:
        super().__init__(path, clock, "captions", "captions.failed")

    def add(self, who: Literal["tutor", "learner"], turn_id: str, text: str) -> None:
        self._put(who=who, turn_id=turn_id, text=text)


class StageLog(_RowLog):
    def __init__(self, path: Path, clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__(path, clock, "stage", "stage.failed")

    def add(
        self,
        turn_id: str,
        kind: Literal["line", "fault"],
        text: str,
        drawn: bool | None = None,
        reason: str | None = None,
    ) -> None:
        self._put(turn_id=turn_id, kind=kind, text=text, drawn=drawn, reason=reason)
