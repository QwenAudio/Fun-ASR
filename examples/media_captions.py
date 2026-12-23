"""Prepare one local audio channel or add selectable captions without re-encoding video."""

import argparse
from html import unescape
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import wave


# Force the expected demuxer. Do not accept playlists, URLs or input pipes.
FORMATS = {
    ".m4a": "mov", ".mp4": "mov", ".mov": "mov", ".m4v": "mov",
    ".webm": "matroska", ".mkv": "matroska", ".wav": "wav",
    ".flac": "flac", ".mp3": "mp3",
}
FFMPEG = ["ffmpeg", "-nostdin", "-n", "-v", "error", "-xerror"]
RATE = 16000


def media_args(path):
    """Keep media reads local and make even leading '-' in a filename unambiguous."""
    if not path.is_file():
        raise ValueError("choose an existing local file")
    fmt = FORMATS.get(path.suffix.lower())
    if not fmt:
        raise ValueError("expected one of " + ", ".join(FORMATS))
    return ["-protocol_whitelist", "file", "-f", fmt, "-i", str(path.absolute())]


def run(args):
    """Run a media tool without a shell. Propagate decoder and muxer failures."""
    try:
        return subprocess.check_output(args, stdin=subprocess.DEVNULL)
    except FileNotFoundError as exc:
        raise ValueError(f"{args[0]} is missing. Install FFmpeg with ffprobe on PATH.") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"{args[0]} failed. Check the local file, codecs and output format.") from exc


def probe(path):
    """Read stream order, channel counts and the source presentation clock."""
    return json.loads(run([
        "ffprobe", "-v", "error", "-of", "json", "-show_entries",
        "stream=index,codec_type,codec_name,channels,start_time,duration:"
        "stream_disposition=attached_pic:format=start_time,duration", *media_args(path)
    ]))


def clock_args(info):
    """Keep negative codec pre-roll out of the presentation timeline."""
    # Opus can start at -7 ms. Rebasing to that packet would add silence
    # before the first sample and shift every video frame by 7 ms as well.
    return ["-copyts"] if float(info["format"].get("start_time", 0)) < 0 else []


def prepare(src, dest, track, channel):
    """Decode just one track to a mono 16 kHz PCM16 WAV on the file timeline."""
    if dest.suffix.lower() != ".wav":
        raise ValueError("prepare needs a new .wav output")
    info = probe(src)
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if not 1 <= track <= len(audio):
        raise ValueError(f"found {len(audio)} audio tracks. Choose an available track starting at 1")
    stream = audio[track - 1]
    channels = stream["channels"]
    if channel == "mix" and channels != 2:
        raise ValueError("--channel mix requires exactly two channels")
    if channel == "2" and channels < 2:
        raise ValueError("the selected audio track has no channel 2")
    pan = {"1": "c0", "2": "c1", "mix": "0.5*c0+0.5*c1"}[channel]
    # Match FFmpeg's input start offset. Fill any delay between video and audio
    # with silence. Resample *after* selecting the channel.
    filters = [f"pan=mono|c0={pan}", f"aresample={RATE}:async=1:first_pts=0"]
    # For standalone MP3s, ffprobe may underestimate duration from the bitrate.
    if "duration" in stream and src.suffix.lower() != ".mp3":
        # A decoded AAC frame can extend past the end of an MP4 edit.
        origin = max(0, float(info["format"].get("start_time", 0)))
        start = float(stream.get("start_time", origin))
        end = round((start - origin + float(stream["duration"])) * RATE)
        filters.append(f"atrim=end_sample={end}")
    run([*FFMPEG, *clock_args(info), *media_args(src), "-map", f"0:a:{track - 1}", "-map_metadata", "-1",
         "-map_chapters", "-1", "-af", ",".join(filters), "-c:a", "pcm_s16le", str(dest)])
    with wave.open(str(dest), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("unexpected output audio format")
        if not wav.getnframes():
            raise ValueError("the selected track has no decoded audio")
        print(f"Track {track} of {len(audio)}, channel {channel}, {wav.getnframes() / RATE:.3f} s")


def read_cues(text, vtt=False):
    """Validate plain client output, including all cue boundaries, before muxing."""
    def millis(stamp):
        sep = r"\." if vtt else ","
        m = re.fullmatch(r"(\d{2,}):([0-5]\d):([0-5]\d)" + sep + r"(\d{3})", stamp)
        if not m:
            raise ValueError("expected hours, minutes, seconds and milliseconds")
        h, m, s, ms = map(int, m.groups())
        return ((h * 60 + m) * 60 + s) * 1000 + ms

    blocks = re.split(r"\n[ \t]*\n+", text.strip())
    if vtt and blocks.pop(0) != "WEBVTT":
        raise ValueError("expected a WEBVTT header")
    cues = []
    for i, block in enumerate(blocks, 1):
        lines = block.splitlines()
        if not vtt and lines and lines[0].isdigit():
            lines.pop(0)
        if len(lines) < 2 or lines[0].count(" --> ") != 1:
            raise ValueError(f"invalid plain subtitle at cue {i}")
        a, b = map(millis, lines[0].split(" --> "))
        if a >= b or (cues and a < cues[-1][1]):
            raise ValueError(f"cue {i} needs increasing times without overlaps")
        words = "\n".join(lines[1:])
        if vtt:
            words = unescape(words)
        if not words.strip() or "\x00" in words:
            raise ValueError(f"invalid text at cue {i}")
        cues.append((a, b, words))
    if not cues:
        raise ValueError("no captions to add")
    return cues


def mux(src, captions, dest):
    """Append one switchable track, preserving existing streams and checking its timing."""
    suffix = dest.suffix.lower()
    if suffix not in (".mp4", ".mkv"):
        raise ValueError("mux needs a new .mp4 or .mkv output")
    ext = captions.suffix.lower()
    if not captions.is_file() or ext not in (".srt", ".vtt"):
        raise ValueError("choose a local .srt or .vtt file")
    cues = read_cues(captions.read_text(encoding="utf-8-sig"), ext == ".vtt")
    info = probe(src)
    streams = info["streams"]
    if not any(s["codec_type"] == "video" and not s["disposition"]["attached_pic"]
               for s in streams):
        raise ValueError("mux needs video, not just audio or cover art")
    duration = float(info["format"].get("duration", 0))
    if not math.isfinite(duration) or cues[-1][1] > round(duration * 1000):
        raise ValueError("check media duration and the last caption's end time")
    index = sum(s["codec_type"] == "subtitle" for s in streams)
    codec = "mov_text" if suffix == ".mp4" else "srt"
    run([*FFMPEG, *clock_args(info), *media_args(src), "-protocol_whitelist", "file", "-f",
         "webvtt" if ext == ".vtt" else "srt", "-i", str(captions.absolute()),
         "-map", "0", "-map", "1:s:0", "-c", "copy", f"-c:s:{index}", codec,
         f"-metadata:s:s:{index}", "title=Fun-ASR", f"-disposition:s:{index}", "0",
         "-avoid_negative_ts", "disabled", str(dest)])
    # Reject silent cue loss, markup conversion or changes in the media clock.
    out = run([*FFMPEG, "-copyts", *media_args(dest), "-map", f"0:s:{index}", "-f", "srt", "-"])
    if read_cues(out.decode("utf-8-sig")) != cues:
        raise ValueError("the output changed subtitle timing or text. Keep the original sidecar")
    print(f"Verified {len(cues)} cues on subtitle track {index + 1}")


def main():
    """Handle local conversion only. Never send media or replace an existing file."""
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    audio = actions.add_parser("prepare", help="make a WAV for the file client")
    audio.add_argument("media", type=Path)
    audio.add_argument("output", type=Path)
    audio.add_argument("--audio-track", type=int, default=1, help="audio track number, starting at 1")
    audio.add_argument("--channel", choices=("1", "2", "mix"), default="1")
    video = actions.add_parser("mux", help="copy video and add an SRT or WebVTT track")
    video.add_argument("media", type=Path)
    video.add_argument("captions", type=Path)
    video.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.absolute()
    try:
        if os.path.lexists(out) or not out.parent.is_dir():
            raise ValueError("choose a new file in an existing directory")
        with tempfile.TemporaryDirectory(dir=out.parent) as folder:
            dest = Path(folder) / ("result" + out.suffix.lower())
            if args.command == "prepare":
                prepare(args.media, dest, args.audio_track, args.channel)
            else:
                mux(args.media, args.captions, dest)
            # A competing writer can still win between the preflight and publication.
            os.link(dest, out)
    except (OSError, ValueError, wave.Error, EOFError) as exc:
        sys.exit(f"Media conversion failed: {exc}")


if __name__ == "__main__":
    main()
