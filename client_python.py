#!/usr/bin/env python3
"""Fun-ASR-Nano Python WebSocket Client.

Supports real-time microphone recording and audio file streaming.

Usage:
    # Microphone mode
    python client_python.py --server ws://localhost:10095 --mic

    # File mode
    python client_python.py --server ws://localhost:10095 --file audio.wav

    # Right channel only, or use --channel mix to average both sides of a stereo file
    python client_python.py --file call.wav --channel 2

    # Save just the final sentences
    python client_python.py --file audio.wav --output captions.srt

    # Decode a local video with FFmpeg before connecting
    python client_python.py --ffmpeg --file meeting.mp4 --output meeting.srt

    # With hotwords
    python client_python.py --server ws://localhost:10095 --file audio.wav --hotwords "张三,李四,北京"

    # Disable speaker diarization display
    python client_python.py --server ws://localhost:10095 --mic --no-spk
"""

import asyncio
import argparse
from html import escape
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

try:
    import websockets
    from websockets.exceptions import ConnectionClosed
except ImportError:
    websockets = None  # Offline examples also use the subtitle writer.


SAMPLE_RATE = 16000
CHUNK_DURATION_MS = 100
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)

SPK_COLORS = [
    "\033[36m", "\033[35m", "\033[33m", "\033[32m",
    "\033[34m", "\033[91m", "\033[96m", "\033[95m",
]
RESET = "\033[0m"
GRAY = "\033[90m"
GREEN = "\033[92m"


def format_time(ms):
    s = ms / 1000
    return f"{s:.1f}s"


def print_result(data, show_spk=True, *, recording=True, finishing=False):
    """Print ASR result to terminal."""
    sentences = data.get("sentences", [])
    partial = data.get("partial", "")
    partial_start = data.get("partial_start_ms", 0)
    is_final = data.get("is_final", False)

    sys.stdout.write("\033[2J\033[H")

    print(f"{GREEN}Fun-ASR-Nano Streaming ASR{RESET}")
    print(f"{GRAY}{'─' * 60}{RESET}")

    for s in sentences:
        start = s.get("start", s.get("start_ms", 0))
        end = s.get("end", s.get("end_ms", 0))
        spk = s.get("spk", -1)
        text = s["text"]

        time_str = f"{GRAY}[{format_time(start)}-{format_time(end)}]{RESET}"
        spk_str = ""
        if show_spk and spk >= 0:
            color = SPK_COLORS[spk % len(SPK_COLORS)]
            spk_str = f" {color}SPK{spk}{RESET}"

        print(f"  {time_str}{spk_str} {text}")

    if partial:
        print(f"  {GRAY}[{format_time(partial_start)}-...] {partial}{RESET}")

    if is_final:
        print(f"\n{GRAY}{'─' * 60}{RESET}")
        if data.get("failed_segments"):
            print("Incomplete transcript (for review only).")
        else:
            print(f"{GREEN}Done.{RESET} {len(sentences)} sentences")
    else:
        status = "Recording... Press Ctrl+C to stop" if recording else "Processing file..."
        if finishing:
            status = "Waiting for final result..."
        print(f"\n{GRAY}{status}{RESET}")

    sys.stdout.flush()


async def run_mic(args):
    """Stream from microphone."""
    try:
        import sounddevice as sd
    except ImportError:
        print("Please install sounddevice: pip install sounddevice")
        sys.exit(1)

    async def send_chunks(ws):
        loop = asyncio.get_running_loop()
        audio_queue = asyncio.Queue()
        stop = asyncio.Event()

        def audio_callback(indata, frames, time_info, status):
            # PortAudio owns the buffer and invokes us on a different thread.
            loop.call_soon_threadsafe(audio_queue.put_nowait, indata.tobytes())

        def request_stop(signum, frame):
            loop.call_soon_threadsafe(stop.set)

        async def capture():
            try:
                with sd.InputStream(
                    samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                    blocksize=CHUNK_SAMPLES, callback=audio_callback,
                ):
                    previous = signal.signal(signal.SIGINT, request_stop)
                    try:
                        print("Recording... Press Ctrl+C to stop\n", flush=True)
                        await stop.wait()
                    finally:
                        signal.signal(signal.SIGINT, previous)
            finally:
                # Queue the marker behind callbacks posted as the device closed.
                loop.call_soon(audio_queue.put_nowait, None)

        # A slow socket must not keep the microphone open after Ctrl+C.
        producer = asyncio.create_task(capture())
        try:
            while True:
                chunk = await audio_queue.get()
                if chunk is None:
                    await producer  # Propagate device errors before sending STOP.
                    return
                await ws.send(chunk)
        finally:
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)

    await stream_session(args, send_chunks, recording=True)


async def run_file(args):
    """Stream an audio file."""
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        print("Please install soundfile: pip install soundfile")
        sys.exit(1)

    try:
        if args.ffmpeg:
            # Reuse the standalone converter and delete the WAV before connecting.
            converter = Path(__file__).resolve().parent / "examples" / "media_captions.py"
            with tempfile.TemporaryDirectory() as temp:
                wav = Path(temp) / "speech.wav"
                subprocess.run([sys.executable, str(converter), "prepare",
                                str(Path(args.file).absolute()), str(wav),
                                "--audio-track", str(args.audio_track),
                                "--channel", args.channel or "1"], check=True)
                audio, sr = sf.read(wav)
        else:
            audio, sr = sf.read(args.file)
    except subprocess.CalledProcessError as exc:
        raise SessionError("FFmpeg preparation failed before upload") from exc
    except (OSError, RuntimeError) as exc:
        raise SessionError("cannot read the local file. For MP4 or M4A, install FFmpeg "
                           "and try --ffmpeg with the full checkout") from exc
    if len(audio) == 0:
        raise SessionError("input contains no audio frames")
    # Select before resampling. Preserve the first-channel default so an
    # existing command never starts transmitting another channel silently.
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    selection = "1" if args.ffmpeg else (args.channel or "1")
    if selection == "mix":
        if channels != 2:
            raise SessionError("--channel mix needs exactly two channels")
        audio = audio.mean(axis=1)
    elif int(selection) > channels:
        raise SessionError("--channel 2 needs a file with at least two channels")
    elif channels > 1:
        audio = audio[:, int(selection) - 1]
    if channels > 1:
        print(f"File has {channels} channels. Sending {selection}. "
              "Use --channel 1 or 2 to select one, or --channel mix for stereo.")
    if not np.isfinite(audio).all():
        raise SessionError("selected audio contains non-finite samples")
    if sr != SAMPLE_RATE:
        try:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        except ImportError:
            print(f"Audio is {sr}Hz, need 16kHz. Install librosa: pip install librosa")
            sys.exit(1)
    audio = audio.astype(np.float32)

    duration = len(audio) / SAMPLE_RATE
    print(f"File: {args.file} ({duration:.1f}s)")

    async def send_chunks(ws):
        scaled = audio * 32768
        if selection == "mix":
            # Match the browser's Math.round for half-sample averages.
            scaled = np.floor(scaled + 0.5)
        int16 = scaled.clip(-32768, 32767).astype(np.int16)
        for i in range(0, len(int16), CHUNK_SAMPLES):
            await ws.send(int16[i:i+CHUNK_SAMPLES].tobytes())
            await asyncio.sleep(CHUNK_DURATION_MS / 1000 * 0.5)

    await stream_session(args, send_chunks, recording=False)


async def stream_session(args, send_chunks, *, recording):
    """Keep a single result reader alive from the first chunk through STOP."""
    print("Connecting to WebSocket server...")

    async with websockets.connect(args.server, ping_interval=None) as ws:
        async def expect_event(command, expected):
            await ws.send(command)
            try:
                message = await asyncio.wait_for(ws.recv(), args.response_timeout)
            except asyncio.TimeoutError as exc:
                raise SessionError(f"timed out waiting for {expected}") from exc
            if parse_response(message).get("event") != expected:
                raise SessionError(f"expected {expected} acknowledgement")

        await expect_event("START", "started")
        if args.hotwords:
            await expect_event(f"HOTWORDS:{args.hotwords}", "hotwords_set")

        stop_requested = False

        async def send_audio():
            nonlocal stop_requested
            await send_chunks(ws)
            stop_requested = True
            await ws.send("STOP")

        async def recv_results():
            async for msg in ws:
                data = parse_response(msg)
                if data.get("is_final") is True:
                    if not stop_requested or not isinstance(data.get("sentences"), list):
                        raise SessionError("unexpected final result")
                    return data
                if data.get("event") == "stopped":
                    raise SessionError("server stopped without a final result")
                if "is_final" in data and data["is_final"] is not False:
                    raise SessionError("invalid is_final flag")
                if "sentences" in data:
                    print_result(data, show_spk=args.spk, recording=recording,
                                 finishing=recording and stop_requested)
            # A normal WebSocket close doesn't guarantee a final transcript.
            raise SessionError(f"connection ended without a final result (code={ws.close_code})")

        sender = asyncio.create_task(send_audio())
        receiver = asyncio.create_task(recv_results())
        try:
            # Capture and upload time do not count against the response deadline.
            await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
            if receiver.done():
                receiver.result()
            await sender
            try:
                final = await asyncio.wait_for(receiver, args.response_timeout)
            except asyncio.TimeoutError as exc:
                raise SessionError("timed out waiting for a final result") from exc
            if final.get("failed_segments", []) != []:
                rows = final_rows(final, args.spk)
                reason = incomplete_message(final)
                print_result(dict(final, sentences=rows), show_spk=args.spk)
                raise SessionError(reason)
            if getattr(args, "output", None) is not None:
                save_final(args.output, final, args.spk)
            print_result(final, show_spk=args.spk)
        finally:
            sender.cancel()
            receiver.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)


class SessionError(Exception):
    pass


def incomplete_message(data):
    """Report audio offsets from START without echoing server error details."""
    failed = data["failed_segments"]
    if not isinstance(failed, list):
        raise SessionError("invalid failed_segments")
    ranges = []
    for segment in failed:
        if not isinstance(segment, dict):
            raise SessionError("invalid failed segment")
        start, end = segment.get("start_ms"), segment.get("end_ms")
        used = segment.get("used_partial")
        if (type(start) is not int or type(end) is not int or type(used) is not bool
                or not 0 <= start < end <= data["duration_ms"]):
            raise SessionError("invalid failed segment")
        label = "preview only" if used else "no transcript"
        ranges.append(f"{start}-{end} ms ({label})")
    return ("final decoding failed at " + ", ".join(ranges)
            + " from START. Retry the file or record those parts again.")


def final_rows(data, show_spk):
    """Keep only final, timed sentences. Both supported servers use milliseconds."""
    duration = data.get("duration_ms")
    sentences = data.get("sentences")
    if (data.get("is_final") is not True or not isinstance(sentences, list)
            or type(duration) is not int or duration < 0):
        raise SessionError("export requires final sentences and an integer duration_ms")

    rows = []
    previous = 0
    for i, sentence in enumerate(sentences, 1):
        if not isinstance(sentence, dict):
            raise SessionError(f"invalid sentence {i}")
        row = {}
        for field in ("start", "end"):
            keys = (field, field + "_ms")
            times = [sentence[key] for key in keys if key in sentence]
            if not times or any(type(t) is not int or t != times[0] for t in times):
                raise SessionError(f"sentence {i} needs an unambiguous integer {field} in milliseconds")
            row[field] = times[0]
        if not previous <= row["start"] < row["end"] <= duration:
            raise SessionError(f"invalid time range in sentence {i}")
        previous = row["start"]
        text = sentence.get("text")
        if not isinstance(text, str) or not text.strip() or "\x00" in text:
            raise SessionError(f"invalid text in sentence {i}")
        row["text"] = text
        if show_spk and "spk" in sentence:
            if type(sentence["spk"]) is not int:
                raise SessionError(f"invalid speaker ID in sentence {i}")
            row["spk"] = sentence["spk"]
        rows.append(row)
    return rows


def render_export(rows, suffix):
    """Produce UTF-8 transcript text or a plain subtitle track."""
    if suffix == ".json":
        return json.dumps({"sentence_info": rows}, ensure_ascii=False, indent=2) + "\n"

    vtt = suffix == ".vtt"
    separator = "." if vtt else ","

    def clock(value):
        seconds, ms = divmod(value, 1000)
        hours, seconds = divmod(seconds, 3600)
        return f"{hours:02}:{seconds // 60:02}:{seconds % 60:02}{separator}{ms:03}"

    blocks = ["WEBVTT\n\n"] if vtt else []
    for index, row in enumerate(rows, 1):
        if not vtt:
            blocks.append(f"{index}\n")
        blocks.append(f'{clock(row["start"])} --> {clock(row["end"])}\n')
        text = " ".join(row["text"].split())
        blocks.append((escape(text, quote=False) if vtt else text.replace("-->", "→")) + "\n\n")
    return "".join(blocks)


def save_final(path, data, show_spk):
    """Publish a complete file without replacing a concurrent writer's result."""
    if data.get("failed_segments", []) != []:
        raise SessionError("cannot export an incomplete transcript")
    save_rows(path, final_rows(data, show_spk))


def save_rows(path, rows):
    """Atomically save validated millisecond cues without overwriting an existing file."""
    try:
        content = render_export(rows, path.suffix.lower()).encode("utf-8")
        tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with tmp:
                tmp.write(content)
            # Publish only after close. Never overwrite a file created during upload.
            os.link(tmp.name, path)
        finally:
            os.unlink(tmp.name)
    except (OSError, UnicodeError) as exc:
        raise SessionError(f"cannot save final result to {path}: {exc}") from exc


def parse_response(message):
    try:
        value = json.loads(message)
    except ValueError as exc:
        raise SessionError("invalid JSON response") from exc
    if not isinstance(value, dict):
        raise SessionError("expected a JSON object")
    return value


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number of seconds")
    return seconds


def main():
    if websockets is None:
        sys.exit("Please install websockets: pip install websockets")
    parser = argparse.ArgumentParser(description="Fun-ASR-Nano Python Client")
    parser.add_argument("--server", type=str, default="ws://localhost:10095")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mic", action="store_true", help="Use microphone input")
    source.add_argument("--file", type=str, help="Audio file to transcribe")
    parser.add_argument("--ffmpeg", action="store_true",
                        help="Decode local media with FFmpeg before connecting (file only)")
    parser.add_argument("--audio-track", type=int, help="Audio track for --ffmpeg, starting at 1")
    parser.add_argument("--channel", choices=("1", "2", "mix"),
                        help="File only. Send channel 1 (default), 2, or the stereo average (mix)")
    parser.add_argument("--response-timeout", type=positive_seconds, default=60.0, metavar="SECONDS",
                        help="Wait per acknowledgement and after STOP (default: 60 seconds)")
    parser.add_argument("--hotwords", type=str, default="", help="Hotwords (comma-separated)")
    parser.add_argument("--spk", action="store_true", default=True, help="Show speaker IDs")
    parser.add_argument("--no-spk", dest="spk", action="store_false")
    parser.add_argument("--output", type=Path, metavar="PATH",
                        help="Save final sentences to a new .srt, .vtt or .json file")
    args = parser.parse_args()
    if args.ffmpeg and args.mic:
        parser.error("--ffmpeg requires --file")
    if args.audio_track is not None and (not args.ffmpeg or args.audio_track < 1):
        parser.error("--audio-track requires --ffmpeg and a positive track number")
    args.audio_track = args.audio_track or 1
    if args.mic and args.channel is not None:
        parser.error("--channel requires --file")
    if args.output is not None:
        if args.output.suffix.lower() not in {".srt", ".vtt", ".json"}:
            parser.error("--output must end in .srt, .vtt or .json")
        if os.path.lexists(args.output) or not args.output.parent.is_dir():
            parser.error("--output needs a new file in an existing directory")

    mode = "Microphone" if args.mic else "File"
    try:
        asyncio.run(run_mic(args) if args.mic else run_file(args))
    except ConnectionClosed as exc:
        # Without a received close frame the local status is 1006. Don't
        # display the peer's free-form reason or a raw exception message.
        code = exc.rcvd.code if exc.rcvd is not None else 1006
        sys.exit(f"{mode} session failed: connection closed before completion (code={code})")
    except SessionError as exc:
        sys.exit(f"{mode} session failed: {exc}")
    except KeyboardInterrupt:
        print(f"\n{RESET}Interrupted.")
        sys.exit(130)


if __name__ == "__main__":
    main()
