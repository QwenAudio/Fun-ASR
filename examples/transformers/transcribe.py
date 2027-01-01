"""Native Transformers example for short, authorized recordings; CPU by default."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

MODEL_ID = "FunAudioLLM/Fun-ASR-Nano-2512-hf"
REVISION = "d93b302ee7fd505e1b3576120fc142fc6f7820e1"
SAMPLE_MODEL = "FunAudioLLM/Fun-ASR-Nano-2512"
SAMPLE_REVISION = "272c57b82523ada6fd87095e955f8e29100979ab"
SAMPLE_RATE = 16000
MAX_SECONDS = 60


def prepare_audio(audio, sample_rate):
    import librosa

    audio = np.asarray(audio, dtype=np.float32)
    if sample_rate <= 0 or audio.ndim not in (1, 2) or not audio.size:
        raise ValueError("Audio must be non-empty mono or frames-by-channels audio")
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains non-finite samples")
    if len(audio) / sample_rate > MAX_SECONDS:
        raise ValueError("This short-file example accepts at most 60 seconds; no silent trimming")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE, res_type="soxr_hq")
    return np.ascontiguousarray(audio, dtype=np.float32)


def languages_for_batch(languages, count):
    if count < 1 or count > 4 or len(languages) not in (1, count):
        raise ValueError("Use 1-4 files and one language or one language per file")
    if any(language not in ("zh", "en", "ja") for language in languages):
        raise ValueError("Base Nano supports zh, en and ja; MLT is a separate checkpoint")
    return languages * count if len(languages) == 1 else languages


def validate_runtime(device, dtype, *, cuda_available=False, bf16_supported=False):
    if device not in ("cpu", "cuda") or dtype not in ("float32", "bfloat16"):
        raise ValueError("Choose cpu/cuda and float32/bfloat16 explicitly")
    if device == "cpu" and dtype != "float32":
        raise ValueError("This example supports float32 on CPU; use CUDA for bfloat16")
    if device == "cuda" and not cuda_available:
        raise ValueError("CUDA was requested but is unavailable; no CPU fallback")
    if device == "cuda" and dtype == "bfloat16" and not bf16_supported:
        raise ValueError("The selected CUDA device does not support bfloat16")


def read_recording(path, max_seconds):
    import soundfile as sf

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Choose an existing local recording: {path}")
    if path.suffix.lower() in (".m4a", ".mp4", ".mov"):
        # Decode one extra sample at most, so long recordings fail instead of being cut.
        limit = max_seconds * 16000
        try:
            pcm = subprocess.check_output([
                "ffmpeg", "-nostdin", "-v", "error", "-xerror",
                "-protocol_whitelist", "file", "-f", "mov", "-i", str(path.absolute()),
                "-map", "0:a:0", "-ac", "1", "-af", f"aresample=16000,atrim=end_sample={limit + 1}",
                "-f", "f32le", "pipe:1",
            ])
        except FileNotFoundError as exc:
            raise ValueError("Install FFmpeg on PATH for M4A, MP4 and MOV, or use WAV.") from exc
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"FFmpeg could not decode the first audio track in {path}") from exc
        audio = np.frombuffer(pcm, dtype="<f4")
        # The final AAC frame can extend past the track's presentation duration.
        try:
            probe = subprocess.check_output([
                "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
                "-select_streams", "a:0", "-show_entries", "stream=codec_name,duration",
                "-of", "json", str(path.absolute()),
            ])
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass  # Keep the decoded length when ffprobe is unavailable.
        else:
            for stream in json.loads(probe)["streams"]:
                if stream.get("codec_name") == "aac" and "duration" in stream:
                    duration = float(stream["duration"])
                    if 0 < duration <= max_seconds:
                        audio = audio[:round(duration * 16000)]
        if not 0 < len(audio) <= limit:
            raise ValueError(f"Use a non-empty recording of at most {max_seconds} seconds")
        return audio.copy(), 16000

    info = sf.info(path)
    if not info.frames or not 0 < info.duration <= max_seconds:
        raise ValueError(f"Use a non-empty recording of at most {max_seconds} seconds")
    return sf.read(path, dtype="float32")


def load_audio(path):
    return prepare_audio(*read_recording(path, MAX_SECONDS))


def looks_like_audio_path(keyword, *, has_files=False):
    """Require a stronger signal when a local recording is already selected."""
    suffixes = (
        ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus", ".aac", ".wma", ".mp4", ".mov",
    )
    audio_suffix = keyword.lower().endswith(suffixes)
    if has_files:
        return audio_suffix and os.path.isfile(keyword)
    return "/" in keyword or "\\" in keyword or audio_suffix


def speech_ranges(audio):
    """Return half-open sample ranges separated by at least two quiet seconds."""
    frame = SAMPLE_RATE // 50  # 20 ms
    starts = np.arange(0, len(audio), frame)
    power = np.add.reduceat(np.square(audio, dtype=np.float64), starts)
    rms = np.sqrt(power / np.minimum(frame, len(audio) - starts))
    active = np.flatnonzero(rms >= 10 ** (-45 / 20))
    if not active.size:
        return []
    cuts = np.flatnonzero(np.diff(active) - 1 >= 2 * SAMPLE_RATE // frame) + 1
    if not cuts.size:
        return [(0, len(audio))]
    pad = 3 * SAMPLE_RATE // 10  # 300 ms of context on each side
    return [
        (max(0, int(group[0]) * frame - pad),
         min(len(audio), (int(group[-1]) + 1) * frame + pad))
        for group in np.split(active, cuts)
    ]


def transcribe_segments(audio, language, decode):
    """Decode each group separately and retain its position in the input."""
    segments = []
    for start, end in speech_ranges(audio):
        result, = decode([audio[start:end]], [language])
        segments.append({"start_seconds": start / SAMPLE_RATE, "end_seconds": end / SAMPLE_RATE, **result})
    return {
        "text": "\n".join(item["text"] for item in segments),
        "reached_eos": bool(segments) and all(item["reached_eos"] for item in segments),
        "segments": segments,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="*", type=Path, help="Local audio files; default: pinned official English sample")
    parser.add_argument("--language", nargs="+", default=["en"], choices=["zh", "en", "ja"])
    parser.add_argument("--keywords", nargs="*", default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--split-on-silence", action="store_true",
                        help="Decode parts separated by at least two quiet seconds independently")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if not 1 <= args.max_new_tokens <= 1024:
        parser.error("--max-new-tokens must be between 1 and 1024")
    # An explicit separator keeps even a literal filename usable as a keyword.
    separated = bool(args.audio) and "--" in argv
    if not separated and any(
        looks_like_audio_path(word, has_files=bool(args.audio)) for word in args.keywords or []
    ):
        parser.error(
            "--keywords consumed a possible audio path. Put all audio files before --keywords. "
            "For a literal filename as a keyword, use --keywords name.wav -- recording.wav."
        )
    languages = languages_for_batch(args.language, len(args.audio) or 1)
    try:
        audio = [load_audio(path) for path in args.audio]
    except ValueError as exc:
        parser.error(str(exc))
    import torch

    cuda_available = args.device == "cuda" and torch.cuda.is_available()
    validate_runtime(args.device, args.dtype, cuda_available=cuda_available,
                     bf16_supported=cuda_available and torch.cuda.is_bf16_supported())
    if not args.audio:
        from huggingface_hub import hf_hub_download

        args.audio = [Path(hf_hub_download(SAMPLE_MODEL, "example/en.mp3", revision=SAMPLE_REVISION, token=False))]
        audio = [load_audio(args.audio[0])]
    if sum(len(item) for item in audio) > MAX_SECONDS * SAMPLE_RATE:
        raise ValueError("Keep total batch audio within 60 seconds for this example")

    import transformers
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=False, token=False)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_ID, revision=REVISION, trust_remote_code=False, token=False,
        dtype=getattr(torch, args.dtype),
    ).to(args.device).eval()

    def decode(audio, languages):
        inputs = processor.apply_transcription_request(
            audio=audio, language=languages, keywords=args.keywords, prompt=args.prompt,
            processor_kwargs={"return_tensors": "pt", "audio_kwargs": {"sampling_rate": SAMPLE_RATE},
                              "text_kwargs": {"padding": True}},
        ).to(args.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        new_tokens = generated[:, inputs.input_ids.shape[1]:]
        texts = processor.batch_decode(new_tokens, skip_special_tokens=True)
        eos = model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        return [
            {"text": text, "reached_eos": any(token in eos_ids for token in tokens)}
            for text, tokens in zip(texts, new_tokens.tolist())
        ]

    if args.split_on_silence:
        transcripts = [transcribe_segments(item, lang, decode) for item, lang in zip(audio, languages)]
    else:
        transcripts = decode(audio, languages)
    results = [{"file": str(path), "language": lang, **transcript}
               for path, lang, transcript in zip(args.audio, languages, transcripts)]
    print(json.dumps({"model": MODEL_ID, "revision": REVISION, "transformers": transformers.__version__,
                      "torch": torch.__version__, "device": str(next(model.parameters()).device),
                      "dtype": str(model.dtype), "results": results}, ensure_ascii=False, indent=2))
    if not all(row["reached_eos"] and row["text"].strip() for row in results) or any(
        not part["text"].strip() for row in results for part in row.get("segments", [])
    ):
        raise SystemExit("Incomplete generation: inspect empty text or missing EOS; do not treat this as a complete transcript")


if __name__ == "__main__":
    main()
