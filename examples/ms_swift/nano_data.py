"""Local short-recording data and the optional four-clip example."""
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
import soundfile as sf

MODEL_ID = "FunAudioLLM/Fun-ASR-Nano-2512-hf"
REVISION = "63678b612a268c0617e1f33bff43024d06b58935"
AUDIO_URL = "https://modelscope.cn/datasets/FunAudioLLM/funasr-demo/resolve/master/audios/"
SAMPLES = {
    "train": {
        "IT0011W0002.wav": "f3d8d0d6cf1a05890757c9db31d1bcaedaf64ff16c3e3003a641e5d9b32c1aa4",
        "1688-142285-0002.wav": "20420db69fe2c2d052ab1fe9d1bc8a55691b64f1b1679ce979be329140f76641",
    },
    "val": {
        "IT0011W0004.wav": "2dc2fcf2200063f48a937a3820888d365aa62912930e91ea408d11c42fcef704",
        "1688-142285-0003.wav": "0ee0f1780e44c28ee6b520de6c4b9db6356583b27dd5884833018c49e6b53352",
    },
}


def checkpoint(model):
    if model is None:
        from huggingface_hub import constants, snapshot_download

        # A pinned revision can trigger a remote tree listing even in offline mode.
        model = snapshot_download(MODEL_ID, revision=REVISION, token=False,
                                  local_files_only=constants.HF_HUB_OFFLINE)
    path = Path(model).expanduser().resolve()
    config = path / "config.json"
    if not config.is_file() or json.loads(config.read_text(encoding="utf-8")).get("model_type") != "fun_asr_nano":
        raise ValueError(f"Expected {MODEL_ID} in {path}. The FunASR model.pt uses a different format.")
    return path


def read_audio(path):
    with sf.SoundFile(path) as audio:
        if audio.samplerate != 16000 or audio.channels != 1 or not 1600 <= len(audio) <= 480000:
            raise ValueError(f"{path} must be 0.1–30 seconds of mono audio at 16000 Hz")
        samples = audio.read(dtype="float32")
        if len(samples) != len(audio) or not np.isfinite(samples).all():
            raise ValueError(f"Incomplete or non-finite audio in {path}")
        return samples


def training_row(path, text):
    if not isinstance(text, str) or not text.strip() or "<|" in text or "<audio>" in text:
        raise ValueError("Expected a non-empty plain transcript without template markers")
    return {
        "audios": [str(path)],
        "messages": [{"role": "user", "content": "<audio>"}, {"role": "assistant", "content": text.strip()}],
    }


def read_split(manifest):
    """Resolve paths relative to the manifest. Never fetch URLs from user data."""
    rows = []
    with manifest.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("Expected a JSON object")
                if "messages" in item:
                    messages = item["messages"]
                    if not isinstance(messages, list) or len(messages) not in (2, 3):
                        raise ValueError("Expected a single-turn FunASR example")
                    user, reply = messages[-2:]
                    if user["role"] != "user" or reply["role"] != "assistant":
                        raise ValueError("Expected user and assistant turns")
                    match = re.fullmatch(r"[^<>]*<\|startofspeech\|>!([^<>]+)<\|endofspeech\|>", user["content"])
                    if not match:
                        raise ValueError("Expected exactly one FunASR speech span")
                    name, text = match[1], reply["content"]
                else:
                    name, text = item["audio"], item["text"]
                if not isinstance(name, str) or not name.strip() or "://" in name:
                    raise ValueError("Use a local audio path")
                path = (manifest.parent / Path(name).expanduser()).resolve(strict=True)
                if not path.is_file():
                    raise ValueError(f"Expected a recording at {path}")
                rows.append(training_row(path, text))
            except (ValueError, TypeError, KeyError, OSError) as exc:
                raise ValueError(f"{manifest}:{number}: {exc}") from exc
    if not rows:
        raise ValueError(f"No examples in {manifest}")
    return rows


def demo_split(split, folder):
    # Reuse the transcripts in the original recipe. Only download the four named WAVs.
    manifest = Path(__file__).resolve().parents[2] / "data" / f"{split}_example.jsonl"
    targets = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            user, reply = json.loads(line)["messages"][-2:]
            for name in SAMPLES[split]:
                if f"!{AUDIO_URL}{name}<|endofspeech|>" in user["content"]:
                    targets[name] = reply["content"]
    if targets.keys() != SAMPLES[split].keys():
        raise ValueError(f"Missing demo transcripts in {manifest}")
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for name, digest in SAMPLES[split].items():
        path = folder / name
        with urlopen(AUDIO_URL + name, timeout=60) as response:
            data = response.read(2_000_000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Demo recording changed: {name}")
        path.write_bytes(data)
        rows.append(training_row(path.resolve(), targets[name]))
    return rows


def check_splits(train, validation):
    def fingerprint(row):
        return hashlib.sha256(read_audio(row["audios"][0]).tobytes()).digest()

    training = {fingerprint(row) for row in train}
    for row in validation:
        if fingerprint(row) in training:
            raise ValueError(f"Training and validation share audio: {row['audios'][0]}")

