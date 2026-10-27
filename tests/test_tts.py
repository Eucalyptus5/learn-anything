import threading
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch
from pocket_tts.utils.config import Config, load_config

from tutor import tts
from tutor.constants import TTS_SAMPLE_RATE
from tutor.tts import WARM_UP_TEXT, PocketSynthesizer, to_int16

MODEL_DIR = Path("models/pocket")


class FakeTTSModel:
    loaded: ClassVar[list["FakeTTSModel"]] = []
    log: ClassVar[list[str]] = []
    rate = TTS_SAMPLE_RATE
    script: ClassVar[list[list[float]]] = [[0.1]]

    def __init__(self, config: Config) -> None:
        self.config = config
        self.sample_rate = FakeTTSModel.rate
        self.max_decoder_frames_per_call = 0
        self.prompts: list[Path] = []
        self.states: list[object] = []
        self.streams: list[tuple[object, str, threading.Event]] = []
        self.frames_per_call_at_stream: list[int] = []
        self.drained: list[bool] = []

    @classmethod
    def load_model(cls, config: str | Path) -> "FakeTTSModel":
        cls.log.append("load")
        model = cls(load_config(config))
        cls.loaded.append(model)
        return model

    def get_state_for_audio_prompt(self, voice: Path) -> object:
        self.prompts.append(voice)
        self.states.append(object())
        return self.states[-1]

    def generate_audio_stream(
        self, state: object, text: str, stop: threading.Event
    ) -> Iterator[torch.Tensor]:
        self.streams.append((state, text, stop))
        self.frames_per_call_at_stream.append(self.max_decoder_frames_per_call)
        self.drained.append(False)
        n = len(self.drained) - 1
        for values in FakeTTSModel.script:
            yield torch.tensor(values, dtype=torch.float32)
        self.drained[n] = True


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> type[FakeTTSModel]:
    monkeypatch.setattr(tts, "TTSModel", FakeTTSModel)
    monkeypatch.setattr(FakeTTSModel, "loaded", [])
    monkeypatch.setattr(FakeTTSModel, "log", [])
    monkeypatch.setattr(
        tts.torch, "set_num_threads", lambda n: FakeTTSModel.log.append(f"threads={n}")
    )
    return FakeTTSModel


def build(fake: type[FakeTTSModel]) -> tuple[PocketSynthesizer, FakeTTSModel]:
    synth = PocketSynthesizer(MODEL_DIR)
    return synth, fake.loaded[0]


def test_to_int16_clamps_and_scales() -> None:
    audio = np.array([-1.0, 0.0, 1.0, 0.5, 1.5, -2.0], dtype=np.float32)

    out = to_int16(audio)

    assert out.dtype == np.int16
    assert out.ndim == 1
    np.testing.assert_array_equal(
        out, np.array([-32767, 0, 32767, 16383, 32767, -32767], dtype=np.int16)
    )


def test_the_model_loads_from_the_local_dir_after_one_torch_thread_is_set(
    fake: type[FakeTTSModel],
) -> None:
    _, model = build(fake)

    local = MODEL_DIR.resolve()
    assert fake.log == ["threads=1", "load"]
    assert model.config.weights_path == str(local / "model.safetensors")
    assert model.config.weights_path_without_voice_cloning is None
    assert model.config.flow_lm.lookup_table.tokenizer_path == str(local / "tokenizer.json")
    packaged = load_config(tts.CONFIGS_DIR / "english.yaml")
    assert model.config.mimi == packaged.mimi
    assert model.config.flow_lm.transformer == packaged.flow_lm.transformer
    assert model.config.replace_characters == packaged.replace_characters
    assert model.max_decoder_frames_per_call == 1


def test_the_voice_state_is_computed_once_at_load(fake: type[FakeTTSModel]) -> None:
    synth, model = build(fake)

    list(synth.stream("Checking the acquire path.", threading.Event()))
    list(synth.stream("Then the release path.", threading.Event()))

    assert model.prompts == [MODEL_DIR.resolve() / "alba.safetensors"]
    assert [state for state, _, _ in model.streams] == model.states * 3


def test_load_runs_one_warm_up_generation(fake: type[FakeTTSModel]) -> None:
    _, model = build(fake)

    assert [text for _, text, _ in model.streams] == [WARM_UP_TEXT]
    assert model.drained == [True]
    assert model.frames_per_call_at_stream == [1]


def test_wrong_sample_rate_raises(
    fake: type[FakeTTSModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeTTSModel, "rate", 22050)

    with pytest.raises(ValueError):
        PocketSynthesizer(MODEL_DIR)


def test_stream_yields_int16_chunks_then_the_gap(
    fake: type[FakeTTSModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    synth, model = build(fake)
    monkeypatch.setattr(FakeTTSModel, "script", [[0.5, -2.0], [0.25]])

    out = list(synth.stream("Checking the acquire path.", threading.Event()))

    assert len(out) == 3
    np.testing.assert_array_equal(out[0], np.array([16383, -32767], dtype=np.int16))
    np.testing.assert_array_equal(out[1], np.array([8191], dtype=np.int16))
    np.testing.assert_array_equal(out[2], np.zeros(6000, dtype=np.int16))
    assert all(pcm.dtype == np.int16 and pcm.ndim == 1 for pcm in out)
    assert model.streams[-1][1] == "Checking the acquire path."


def test_a_set_stop_ends_the_stream_before_the_next_chunk_without_the_gap(
    fake: type[FakeTTSModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    synth, model = build(fake)
    monkeypatch.setattr(FakeTTSModel, "script", [[0.5], [0.25], [0.125]])
    stop = threading.Event()

    out: list[np.ndarray] = []
    for pcm in synth.stream("Checking the acquire path.", stop):
        out.append(pcm)
        stop.set()

    assert len(out) == 1
    np.testing.assert_array_equal(out[0], np.array([16383], dtype=np.int16))
    assert model.streams[-1][2] is stop
    assert model.drained[-1] is True
