"""Fetches the pinned model files into models/ and checks each against its sha256: the Silero VAD
ONNX weights into models/silero/, and the Pocket TTS weights, tokenizer and alba voice state
(kyutai/pocket-tts-without-voice-cloning) flat into models/pocket/. A file already present with
the right hash is skipped. Whisper weights are not fetched here: tutor.stt.load_whisper passes
its model_dir as download_root and faster-whisper pulls Systran/faster-whisper-base.en into it on
first construction; the callers point it at models/whisper.
"""

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent
MODELS = REPO / "models"

SILERO_TAG = "v6.2.1"
POCKET_REVISION = "a7056f505a4a8ca72d8b5fb1440071d6f1a35739"
POCKET_URL = (
    "https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/"
    f"{POCKET_REVISION}/languages/english"
)


class Entry(NamedTuple):
    url: str
    path: Path
    sha256: str


ENTRIES = [
    Entry(
        "https://raw.githubusercontent.com/snakers4/silero-vad/"
        f"{SILERO_TAG}/src/silero_vad/data/silero_vad.onnx",
        MODELS / "silero" / "silero_vad.onnx",
        "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
    ),
    Entry(
        f"{POCKET_URL}/model.safetensors",
        MODELS / "pocket" / "model.safetensors",
        "4c56cbd171c63e8a26ea61f5d48b8a0cd8f3c51f4652c0ab9a19bfcced8c931d",
    ),
    Entry(
        f"{POCKET_URL}/tokenizer.json",
        MODELS / "pocket" / "tokenizer.json",
        "f498428e1eafee50492f7be13dc9bfafcfc12e508cd0eb1b01c92ecd5d8c6687",
    ),
    Entry(
        f"{POCKET_URL}/embeddings/alba.safetensors",
        MODELS / "pocket" / "alba.safetensors",
        "5850f417028fb2bf6de31e5e395e56ee7a21ac0e52ef31aebd4a6a2847d72e9c",
    ),
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, path: Path) -> None:
    with urllib.request.urlopen(url) as response, path.open("wb") as f:
        while block := response.read(1 << 20):
            f.write(block)


def fetch(entry: Entry) -> None:
    entry.path.parent.mkdir(parents=True, exist_ok=True)

    if entry.path.exists() and sha256_of(entry.path) == entry.sha256:
        print(f"present  {entry.path.resolve()}  {entry.path.stat().st_size} bytes")
        return

    tmp_path = entry.path.with_suffix(entry.path.suffix + ".part")
    download(entry.url, tmp_path)

    digest = sha256_of(tmp_path)
    if digest != entry.sha256:
        tmp_path.unlink()
        raise SystemExit(f"sha256 mismatch for {entry.path}: expected {entry.sha256}, got {digest}")

    os.replace(tmp_path, entry.path)
    print(f"downloaded  {entry.path.resolve()}  {entry.path.stat().st_size} bytes")


def main() -> None:
    for entry in ENTRIES:
        fetch(entry)


if __name__ == "__main__":
    main()
