#!/usr/bin/env python3
"""Run Fun-ASR-Nano with VAD and CAM++ speaker labels."""

import argparse
import json
import sys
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
        "--speakers", type=int, choices=range(1, 16), metavar="N",
        help="Known speaker count (1-15). Omit to estimate automatically.",
    )
    parser.add_argument(
        "--turns-json", type=Path, metavar="FILE",
        help="Save meeting-wide speaker turns in milliseconds to a new JSON file",
    )
    args = parser.parse_args()
    if args.turns_json:
        path = args.turns_json.expanduser()
        if path.exists() or path.is_symlink() or not path.parent.is_dir():
            parser.error("--turns-json needs a new filename in an existing directory")
        args.turns_json = path
    if args.audio is not None:
        args.audio = Path(args.audio).expanduser()
        if not args.audio.is_file():
            parser.error(f"Audio file not found: {args.audio}")
    return args


def main() -> None:
    args = parse_args()
    from funasr import AutoModel

    device = pick_device(args.device)
    model = AutoModel(
        model=args.model,
        trust_remote_code=True,
        remote_code=str(ROOT / "model.py"),
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        spk_model="cam++",
        spk_mode="vad_segment",
        device=device,
        hub=args.hub,
    )

    wav_path = args.audio
    if wav_path is None:
        wav_path = Path(model.model_path) / "example" / "zh.mp3"
        if not wav_path.is_file():
            raise SystemExit(f"Audio file not found: {wav_path}")
    options = {"preset_spk_num": args.speakers} if args.speakers is not None else {}
    res = model.generate(
        input=[str(wav_path)], cache={}, batch_size=1, language=args.language, **options
    )
    if not res:
        raise SystemExit("No transcription result returned.")
    segments = res[0].get("sentence_info")
    if not segments and res[0].get("text", "").strip():
        raise SystemExit("Speech was transcribed without speaker labels. Check the CAM++ setup.")
    if segments and args.speakers is not None:
        count = len({sent["spk"] for sent in segments})
        if count != args.speakers:
            warning = (
                f"Speaker count mismatch (requested {args.speakers}, observed {count}). "
                "Check the count and whether the recording has enough separate speech segments."
            )
            if args.turns_json:
                raise SystemExit(
                    f"{warning} No turns saved. You can pass a reviewed meeting "
                    "timeline to align_speakers.py."
                )
            print(warning, file=sys.stderr)
    if args.turns_json:
        turns = [
            {key: int(segment[key]) for key in ("start", "end", "spk")}
            for segment in segments or []
        ]
        try:
            with args.turns_json.open("x", encoding="utf-8") as output:
                json.dump(turns, output, indent=2)
        except OSError as error:
            raise SystemExit(f"Cannot save speaker turns: {error}") from error
    if not segments:
        print("No speech detected.", file=sys.stderr)
        return
    for sent in segments:
        print(
            f"Speaker {sent['spk']}: "
            f"[{sent['start']}ms - {sent['end']}ms] {sent['sentence']}"
        )


if __name__ == "__main__":
    main()
