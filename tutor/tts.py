import json
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from pocket_tts import TTSModel
from pocket_tts.utils.config import CONFIGS_DIR, load_config

from tutor.constants import TTS_SAMPLE_RATE

POCKET_VOICE = "alba"
SENTENCE_GAP_S = 0.25
WARM_UP_TEXT = "Warming up the voice."


def to_int16(audio: np.ndarray) -> np.ndarray:
    clamped = np.clip(audio, -1.0, 1.0)
    return (clamped * 32767).astype(np.int16)


def _local_config(model_dir: Path, path: Path) -> None:
    # JSON is valid YAML; load_model takes only a path, and relative paths resolve against the cwd
    config = load_config(CONFIGS_DIR / "english.yaml").model_dump(
        exclude={"weights_path_without_voice_cloning"}
    )
    config["weights_path"] = str(model_dir / "model.safetensors")
    config["flow_lm"]["lookup_table"]["tokenizer_path"] = str(model_dir / "tokenizer.json")
    path.write_text(json.dumps(config))


class PocketSynthesizer:
    def __init__(self, model_dir: Path, voice: str = POCKET_VOICE) -> None:
        torch.set_num_threads(1)
        model_dir = model_dir.resolve()
        with tempfile.TemporaryDirectory() as scratch:
            config = Path(scratch) / "english.yaml"
            _local_config(model_dir, config)
            self._model = TTSModel.load_model(config=config)
        if self._model.sample_rate != TTS_SAMPLE_RATE:
            raise ValueError(
                f"expected sample rate {TTS_SAMPLE_RATE}, got {self._model.sample_rate}"
            )
        # one 80 ms frame (1920 samples) per chunk; by default the decoder batches every frame
        # queued since its last pass, so chunks grow to multiples of 1920 under load
        self._model.max_decoder_frames_per_call = 1
        self._gap = np.zeros(int(SENTENCE_GAP_S * TTS_SAMPLE_RATE), dtype=np.int16)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pocket")
        self.worker.submit(self._prepare, model_dir / f"{voice}.safetensors").result()

    def _prepare(self, voice: Path) -> None:
        self._voice = self._model.get_state_for_audio_prompt(voice)
        for _ in self.stream(WARM_UP_TEXT, threading.Event()):
            pass

    def stream(self, text: str, stop: threading.Event) -> Iterator[np.ndarray]:
        chunks = self._model.generate_audio_stream(self._voice, text, stop=stop)
        try:
            for audio in chunks:
                if stop.is_set():
                    return
                yield to_int16(audio.numpy())
            if not stop.is_set():
                yield self._gap
        finally:
            # pocket's generation and decoder threads run until its generator is exhausted
            for _ in chunks:
                pass
