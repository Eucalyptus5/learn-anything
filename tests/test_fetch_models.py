import hashlib
import importlib.util
import re
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "fetch_models.py"
_spec = importlib.util.spec_from_file_location("fetch_models", SCRIPT)
fetch_models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_models)

PAYLOAD = b"weights"


def write_payload(url: str, path: Path) -> None:
    path.write_bytes(PAYLOAD)


def test_every_entry_sits_under_models_with_a_64_hex_sha256() -> None:
    paths = [entry.path for entry in fetch_models.ENTRIES]

    assert len(set(paths)) == len(paths) == 12
    for entry in fetch_models.ENTRIES:
        assert entry.path.is_relative_to(fetch_models.MODELS)
        assert re.fullmatch(r"[0-9a-f]{64}", entry.sha256)
        assert entry.url.startswith("https://")
    pocket = [entry for entry in fetch_models.ENTRIES if entry.path.parent.name == "pocket"]
    assert sorted(entry.path.name for entry in pocket) == [
        "alba.safetensors",
        "model.safetensors",
        "tokenizer.json",
    ]
    assert all(fetch_models.POCKET_REVISION in entry.url for entry in pocket)
    moonshine = [entry for entry in fetch_models.ENTRIES if entry.path.parent.name == "moonshine"]
    assert sorted(entry.path.name for entry in moonshine) == [
        "adapter.ort",
        "cross_kv.ort",
        "decoder_kv.ort",
        "encoder.ort",
        "frontend.model.ort",
        "frontend.weights.ort",
        "streaming_config.json",
        "tokenizer.bin",
    ]
    assert all(
        entry.url == f"{fetch_models.MOONSHINE_URL}/{entry.path.name}" for entry in moonshine
    )


def test_a_wrong_hash_raises_and_leaves_nothing_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fetch_models, "download", write_payload)
    target = tmp_path / "pocket" / "model.safetensors"
    entry = fetch_models.Entry("https://example.invalid/model", target, "0" * 64)

    with pytest.raises(SystemExit):
        fetch_models.fetch(entry)

    assert list((tmp_path / "pocket").iterdir()) == []


def test_a_matching_download_lands_in_place_and_a_second_fetch_skips_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def counted(url: str, path: Path) -> None:
        calls.append(url)
        write_payload(url, path)

    monkeypatch.setattr(fetch_models, "download", counted)
    target = tmp_path / "pocket" / "tokenizer.json"
    entry = fetch_models.Entry(
        "https://example.invalid/tokenizer", target, hashlib.sha256(PAYLOAD).hexdigest()
    )

    fetch_models.fetch(entry)
    fetch_models.fetch(entry)

    assert target.read_bytes() == PAYLOAD
    assert calls == ["https://example.invalid/tokenizer"]
    assert list(target.parent.iterdir()) == [target]
