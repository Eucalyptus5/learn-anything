from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from moonshine_voice import ModelArch, MoonshineError, Transcriber
from moonshine_voice.transcriber import Error, LineTextChanged, Stream, TranscriptEvent

from tutor.constants import SAMPLE_RATE

MOONSHINE_ARCH = ModelArch.SMALL_STREAMING
UPDATE_INTERVAL_S = 0.5


def _joined(lines: dict[int, str]) -> str:
    return " ".join(text.strip() for _, text in sorted(lines.items()) if text.strip())


class RecognizerStream:
    def __init__(self, transcriber: Transcriber, on_partial: Callable[[str], None]) -> None:
        self._transcriber = transcriber
        self._on_partial = on_partial
        self._stream: Stream | None = None
        self._lines: dict[int, str] = {}
        self._error: Exception | None = None

    def feed(self, frame: np.ndarray) -> None:
        if self._error is not None:
            return
        try:
            if self._stream is None:
                self._stream = self._transcriber.create_stream(UPDATE_INTERVAL_S)
                self._stream.add_listener(self._event)
                self._stream.start()
            self._stream.add_audio((frame.astype(np.float32) / 32768.0).tolist(), SAMPLE_RATE)
        except MoonshineError as error:
            self._error = error

    def finish(self) -> str:
        lines: dict[int, str] = {}
        try:
            if self._error is None and self._stream is not None:
                transcript = self._stream.stop()
                if transcript is not None:
                    lines = {line.line_id: line.text for line in transcript.lines}
        finally:
            self.close()
        if self._error is not None:
            raise self._error
        return _joined(lines)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def _event(self, event: TranscriptEvent | Error) -> None:
        # stop() hands its own failure to the listeners instead of raising it
        if isinstance(event, Error):
            self._error = self._error or event.error
        elif isinstance(event, LineTextChanged):
            self._lines[event.line.line_id] = event.line.text
            self._on_partial(_joined(self._lines))


class Recognizer:
    def __init__(self, model_dir: Path) -> None:
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")
        self._transcriber = Transcriber(
            str(model_dir),
            MOONSHINE_ARCH,
            update_interval=UPDATE_INTERVAL_S,
            options={"vad_threshold": "0"},
        )

    def stream(self, on_partial: Callable[[str], None]) -> RecognizerStream:
        return RecognizerStream(self._transcriber, on_partial)

    def set_keyterms(self, terms: list[str]) -> None:
        kept = [term for term in terms if "," not in term]
        self._transcriber.set_keyterms(kept or None)

    def close(self) -> None:
        self._transcriber.close()
