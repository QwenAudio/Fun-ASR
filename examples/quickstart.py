#!/usr/bin/env python3
"""Quickstart inference with funasr.AutoModel."""

import argparse
import math
import os
import sys
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pick_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="?", help="Audio file. Defaults to model example/zh.mp3")
    parser.add_argument("--model", default="FunAudioLLM/Fun-ASR-Nano-2512")
    parser.add_argument("--hub", default="hf", choices=["hf", "ms"])
    parser.add_argument(
        "--device",
        default="auto",
        help="Device such as cuda:0, cpu, mps, or auto",
    )
    parser.add_argument("--language", default="中文")
    parser.add_argument(
        "--hotwords",
        nargs="*",
        help="Space-separated hints. Only the bundled sample defaults to 开放时间.",
    )
    parser.add_argument("--no-itn", action="store_true", help="Disable inverse text normalization")
    parser.add_argument(
        "--output", type=Path, help="Save a new .srt, .vtt or .json from native timestamps"
    )
    parser.add_argument(
        "--vad", action="store_true",
        help="Transcribe speech regions separately with FSMN-VAD (extra model download)",
    )
    parser.add_argument(
        "--vad-silence-ms", type=int,
        help="Override the end-of-speech silence threshold in milliseconds (enables --vad)",
    )
    args = parser.parse_args()
    if args.vad_silence_ms is not None:
        if args.vad_silence_ms <= 0:
            parser.error("--vad-silence-ms must be positive")
        args.vad = True
    # nargs="*" also consumes a trailing recording, leaving the demo selected.
    if args.audio is None and args.hotwords:
        suffixes = (
            ".wav", ".wave", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus",
            ".wma", ".aif", ".aiff", ".mp4", ".mov", ".m4v", ".mkv", ".webm",
        )
        if any(
            word.lower().endswith(suffixes) or os.path.isfile(os.path.expanduser(word))
            for word in args.hotwords
        ):
            parser.error(
                "Put the audio file before --hotwords or separate it with --, "
                "e.g. --hotwords London -- clip.wav"
            )
    if args.audio is not None:
        args.audio = Path(args.audio).expanduser()
        if not args.audio.is_file():
            parser.error(f"Audio file not found: {args.audio}")
    if args.hotwords is None:
        args.hotwords = ["开放时间"] if args.audio is None else []
    if args.output is not None:
        args.output = args.output.expanduser()
        if args.output.suffix.lower() not in (".srt", ".vtt", ".json"):
            parser.error("--output must end in .srt, .vtt or .json")
        if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
            parser.error("--output needs a new filename in an existing directory")
    return args


# Scripts written without spaces between words, where a cue may end between tokens.
UNSPACED_SCRIPTS = ("CJK", "HIRAGANA", "KATAKANA", "IDEOGRAPHIC", "FULLWIDTH", "HALFWIDTH", "THAI")


def caption_rows(result):
    """Group native Nano timestamps into subtitle cues without estimating missing times."""
    items = result.get("timestamps")
    if not isinstance(items, list) or not items:
        raise ValueError("No timestamps. Use the current native Nano checkpoint with CTC weights.")

    rows = []
    previous_end = 0
    text = ""
    start = end = 0
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Invalid timestamp entry")
        token = item.get("token")
        times = (item.get("start_time"), item.get("end_time"))
        if not isinstance(token, str) or not token or "\x00" in token or any(
            type(t) not in (float, int) or t < 0 or not math.isfinite(t * 1000) for t in times
        ):
            raise ValueError("Invalid timestamp entry")
        left, right = (round(t * 1000) for t in times)
        if not previous_end <= times[0] <= times[1]:
            raise ValueError("Timestamps overlap or run backwards")

        previous_end = times[1]

        # Keep punctuation with the preceding cue and avoid cutting words apart.
        punct = all(unicodedata.category(c).startswith("P") for c in token.strip())
        word_piece = text and not any(
            c.isspace() or unicodedata.name(c, "").startswith(UNSPACED_SCRIPTS)
            for c in (text[-1], token[0])
        )
        # A separator can precede a word without a space. Keep 12,345, 12:30 and URL paths intact.
        if text.endswith((",", ":")) and token[0].isalnum():
            word_piece = text[-2:-1].isdecimal() and token[0].isdecimal()
        elif text.endswith((";", '"', "”", "」", "』")):
            word_piece = False
        boundary = text.endswith(("。", "！", "？", "!", "?")) or (
            text.endswith(".") and token[0].isspace()
        )
        # Prefer a phrase boundary or a pause over an arbitrary duration cut.
        gap = left - end
        phrase = end - start >= 2000 and (gap >= 500 or text.endswith(("、", "，", ",")))
        split = boundary or phrase or gap >= 1000 or right - start > 5000 or len(text) >= 42
        if split and text.strip() and end > start and not punct and (boundary or not word_piece):
            rows.append(dict(start=start, end=end, text=text.strip()))
            text = ""
        if not text:
            start = left
        text += token
        end = right
    if text.strip():
        if end <= start:
            raise ValueError("No positive timestamp span for the last cue")
        rows.append(dict(start=start, end=end, text=text.strip()))

    transcript = "".join(item["token"] for item in items)
    if not rows or transcript != result.get("text"):
        raise ValueError("Incomplete timestamps. Check the native model and alignment.")
    return rows


def vad_caption_rows(result):
    """Group each region separately without adding its offset a second time."""
    regions = result.get("sentence_info")
    tokens = result.get("timestamps")
    if not regions or not tokens:
        raise ValueError("Missing VAD timestamps. Check for speech and use a current FunASR build.")

    # AutoModel inserts spaces between regions that have no corresponding CTC token.
    text = " ".join(region["text"] for region in regions)
    if text.split() != result["text"].split():
        raise ValueError("Incomplete transcript in VAD timestamps")

    rows = []
    offset = 0
    for region in regions:
        spans = region.get("timestamp") or []
        aligned = tokens[offset:offset + len(spans)]
        if not spans or len(aligned) != len(spans):
            raise ValueError("Incomplete timestamps in a speech region")
        cues = caption_rows({"text": region["text"], "timestamps": aligned})
        # Region pairs are milliseconds. Transcript tokens use absolute seconds.
        for pair, item in zip(spans, aligned):
            if len(pair) != 2 or any(
                abs(ms - item[key] * 1000) > 1
                for ms, key in zip(pair, ("start_time", "end_time"))
            ):
                raise ValueError("Mismatched VAD and token timestamps")
        if rows and cues[0]["start"] < rows[-1]["end"]:
            raise ValueError("VAD timestamps overlap")
        rows.extend(cues)
        offset += len(spans)
    if offset != len(tokens):
        raise ValueError("Unmatched token timestamps after the last speech region")
    return rows


def main() -> None:
    args = parse_args()
    from funasr import AutoModel

    if args.output is not None:
        # Some hub loaders use the toolkit registry without importing remote_code.
        # Register the checkout's Nano class before AutoModel resolves the name.
        from model import FunASRNano

    device = pick_device(args.device)
    model_options = {"vad_model": "fsmn-vad"} if args.vad else {}
    model = AutoModel(
        model=args.model,
        trust_remote_code=True,
        remote_code=str(ROOT / "model.py"),
        device=device,
        hub=args.hub,
        **model_options,
    )

    if args.output is not None and not isinstance(model.model, FunASRNano):
        raise SystemExit("Caption export requires the native Nano model from this checkout.")
    wav_path = args.audio
    if wav_path is None:
        wav_path = Path(model.model_path) / "example" / "zh.mp3"
        if not wav_path.is_file():
            raise SystemExit(f"Audio file not found: {wav_path}")
    options = {"merge_byte_tokens": True} if args.output is not None else {}
    if args.vad:
        options["merge_vad"] = False
        if args.vad_silence_ms is not None:
            options["max_end_silence_time"] = args.vad_silence_ms
        if args.output is not None:
            options["sentence_timestamp"] = "vad"
    res = model.generate(
        input=[str(wav_path)],
        cache={},
        batch_size=1,
        hotwords=args.hotwords,
        language=args.language,
        itn=not args.no_itn,
        **options,
    )
    print(res[0]["text"])
    if args.output is not None:
        from client_python import SessionError, save_rows

        try:
            rows = vad_caption_rows(res[0]) if args.vad else caption_rows(res[0])
            save_rows(args.output, rows)
        except (ValueError, SessionError) as exc:
            raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
