"""File-mode CLI contracts over loopback, without a model or microphone."""

import asyncio
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import wave

import pytest
from websockets.legacy.server import serve


CLIENT = Path(__file__).resolve().parents[1] / "client_python.py"


@pytest.fixture
def client():
    spec = importlib.util.spec_from_file_location("local_client", CLIENT)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    return client


def test_file_and_microphone_are_mutually_exclusive(client, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["client_python.py", "--file", "chosen.wav", "--mic"])

    def forbidden(coro):
        coro.close()
        pytest.fail("ambiguous input reached an input handler")

    monkeypatch.setattr(asyncio, "run", forbidden)
    with pytest.raises(SystemExit) as exc:
        client.main()
    assert exc.value.code == 2


def test_interrupted_file_is_not_success(client, monkeypatch):
    def interrupt(coro):
        coro.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(sys, "argv", ["client_python.py", "--file", "chosen.wav"])
    monkeypatch.setattr(asyncio, "run", interrupt)
    with pytest.raises(SystemExit) as exc:
        client.main()
    assert exc.value.code == 130


@pytest.mark.parametrize("case,expected", [
    ("started", 1), ("hotwords_set", 1), ("not_json", 1),
    ("stopped", 1), ("closed", 1), ("early_final", 1), ("invalid_final", 1),
    ("silent_start", 1), ("silent_final", 1), ("complete", 0), ("empty_transcript", 0),
    ("failed_without_export", 1),
    ("closed_at_start", 1), ("string_flag", 1), ("partial_only", 1), ("silent_hotwords", 1),
    ("server_error", 1), ("transport_lost", 1),
])
def test_file_session(tmp_path, case, expected):
    pcm = b"\x01\x02" * 16000
    wav = tmp_path / "sample.wav"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(pcm)
    events = []

    async def run():
        async def handler(ws, path=None):
            async for msg in ws:
                events.append(msg)
                if msg == "START":
                    if case == "closed_at_start":
                        await ws.close()
                        break
                    if case == "silent_start":
                        continue
                    if case == "not_json":
                        await ws.send("not an event")
                    else:
                        event = "stopped" if case == "started" else "started"
                        await ws.send(json.dumps({"event": event}))
                elif msg == "HOTWORDS:test":
                    if case == "silent_hotwords":
                        continue
                    event = "stopped" if case == "hotwords_set" else "hotwords_set"
                    await ws.send(json.dumps({"event": event}))
                elif isinstance(msg, bytes) and case == "early_final":
                    if sum(isinstance(e, bytes) for e in events) == 1:
                        await ws.send(json.dumps({"is_final": True, "sentences": []}))
                elif msg == "STOP":
                    if case == "server_error":
                        await ws.close(code=1011, reason="PRIVATE-CLOSE-DETAIL")
                        return
                    if case == "transport_lost":
                        ws.transport.abort()
                        await ws.wait_closed()
                        return
                    if case == "silent_final":
                        continue
                    if case in ("string_flag", "partial_only"):
                        await ws.send(json.dumps({"is_final": "false" if case == "string_flag" else False,
                                                  "sentences": [{"text": "a partial result"}]}))
                    if case == "failed_without_export":
                        await ws.send(json.dumps({"is_final": True, "duration_ms": 1000, "sentences": [],
                            "failed_segments": [{"start_ms": 25, "end_ms": 960, "used_partial": False}]}))
                    elif case in ("complete", "empty_transcript", "invalid_final"):
                        reply = {"is_final": True}
                        if case != "invalid_final":
                            reply["sentences"] = [] if case == "empty_transcript" else [{"text": "local fixture"}]
                        await ws.send(json.dumps(reply))
                    if case != "closed":
                        await ws.send(json.dumps({"event": "stopped"}))
                    await ws.close()

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            args = [sys.executable, str(CLIENT), "--server", f"ws://127.0.0.1:{port}",
                    "--file", str(wav), "--hotwords", "test"]
            if case.startswith("silent_") or case == "empty_transcript":
                args.extend(["--response-timeout", "0.2"])
            proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE,
                                                        stderr=asyncio.subprocess.PIPE)
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=10)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            return proc.returncode, stdout.decode(), stderr.decode()

    code, stdout, stderr = asyncio.run(run())
    assert code == expected, (stdout, stderr)
    if case in ("started", "not_json", "silent_start", "closed_at_start"):
        assert events == ["START"]
    elif case in ("hotwords_set", "silent_hotwords"):
        assert events == ["START", "HOTWORDS:test"]
    elif case == "early_final":
        assert "STOP" not in events
    else:
        assert events[0:2] == ["START", "HOTWORDS:test"] and events[-1] == "STOP"
        assert b"".join(e for e in events if isinstance(e, bytes)) == pcm
    if expected == 0:
        assert "Done." in stdout
    else:
        assert "Done." not in stdout and "File session" in stderr
    if case == "failed_without_export":
        assert "25-960 ms" in stderr and "no transcript" in stderr and "retry" in stderr.lower()
    if case.startswith("silent_"):
        assert "timed out" in stderr
    codes = {"closed_at_start": 1000, "closed": 1000, "server_error": 1011, "transport_lost": 1006}
    if case in codes:
        assert f"code={codes[case]}" in stderr
        assert "PRIVATE-CLOSE-DETAIL" not in stdout + stderr
    if case == "stopped":
        assert "code=" not in stderr
    if case == "partial_only":
        assert "Processing file..." in stdout and "Recording..." not in stdout


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_response_deadline_must_be_finite_and_positive(value):
    result = subprocess.run([sys.executable, str(CLIENT), "--file", "not-opened.wav",
                             "--response-timeout", value], capture_output=True, timeout=10)
    assert result.returncode == 2 and b"finite positive" in result.stderr


@pytest.mark.parametrize("flags,expected", [
    ([], (0, -1000, 32767, -32768)),
    (["--channel", "1"], (0, -1000, 32767, -32768)),
    (["--channel", "2"], (3111, 2001, 32767, -32768)),
    (["--channel", "mix"], (1556, 501, 32767, -32768)),
])
@pytest.mark.parametrize("backend", [[], pytest.param(["--ffmpeg"], marks=pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs FFmpeg"))])
def test_stereo_file_sends_selected_pcm(tmp_path, flags, expected, backend):
    audio = tmp_path / "call.wav"
    with wave.open(str(audio), "wb") as f:
        f.setparams((2, 2, 16000, 0, "NONE", ""))
        f.writeframes(struct.pack("<8h", 0, 3111, -1000, 2001, 32767, 32767, -32768, -32768) * 400)
    chunks = []

    async def run():
        async def handler(ws, path=None):
            async for msg in ws:
                if isinstance(msg, bytes):
                    chunks.append(msg)
                elif msg == "START":
                    await ws.send('{"event":"started"}')
                elif msg == "STOP":
                    await ws.send('{"is_final":true,"sentences":[]}')
                    return

        async with serve(handler, "127.0.0.1", 0) as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(CLIENT), "--server", url, "--file", str(audio),
                "--response-timeout", "2", *flags, *backend,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), 10)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            assert proc.returncode == 0, (stdout, stderr)

    asyncio.run(run())
    assert b"".join(chunks) == struct.pack("<4h", *expected) * 400


@pytest.mark.parametrize("channels,selection", [(1, "2"), (1, "mix"), (3, "mix")])
def test_unavailable_channel_stops_before_network(tmp_path, channels, selection):
    audio = tmp_path / "invalid.wav"
    with wave.open(str(audio), "wb") as f:
        f.setparams((channels, 2, 16000, 0, "NONE", ""))
        f.writeframes(b"\x01\x00" * channels * 1600)
    result = subprocess.run([sys.executable, str(CLIENT), "--file", str(audio),
                             "--channel", selection], capture_output=True, timeout=10)
    assert result.returncode == 1 and b"channel" in result.stderr
    assert b"Connecting" not in result.stdout


def test_channel_option_requires_a_file(client, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["client_python.py", "--mic", "--channel", "2"])

    def forbidden(coro):
        coro.close()
        pytest.fail("a file channel must never start the microphone")

    monkeypatch.setattr(asyncio, "run", forbidden)
    with pytest.raises(SystemExit) as exc:
        client.main()
    assert exc.value.code == 2
    assert "--file" in capsys.readouterr().err.splitlines()[-1]


@pytest.mark.parametrize("sample", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_samples_stop_before_connecting(client, tmp_path, monkeypatch, sample):
    import soundfile as sf
    from types import SimpleNamespace

    path = tmp_path / "float.wav"
    sf.write(path, [0.0, sample, 0.5], 16000, subtype="FLOAT")

    async def unexpected_connection(*args, **kwargs):
        pytest.fail("invalid samples reached the WebSocket session")

    monkeypatch.setattr(client, "stream_session", unexpected_connection)
    args = SimpleNamespace(file=path, channel=None, ffmpeg=False)
    with pytest.raises(client.SessionError, match="non-finite"):
        asyncio.run(client.run_file(args))


def test_empty_file_stops_before_connecting(tmp_path):
    path = tmp_path / "empty.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    result = subprocess.run([sys.executable, str(CLIENT), "--file", str(path)],
                            capture_output=True, timeout=10)
    assert result.returncode == 1 and b"no audio frames" in result.stderr
    assert b"Connecting" not in result.stdout


@pytest.mark.parametrize("suffix,flags", [
    (".json", []), (".JSON", ["--no-spk"]), (".srt", []), (".vtt", []),
])
@pytest.mark.parametrize("case", ["final", "empty", "invalid", "stopped", "fallback"])
def test_export_only_after_stop(tmp_path, suffix, flags, case):
    out = tmp_path / ("字幕 A" + suffix)
    audio = tmp_path / "short.wav"
    with wave.open(str(audio), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(b"\x01\x00" * 3200)
    observed = []

    async def run():
        async def handler(ws, path=None):
            async for message in ws:
                observed.append((message, out.exists()))
                if message == "START":
                    await ws.send('{"event":"started"}')
                elif message == "STOP":
                    if case == "stopped":
                        await ws.send('{"event":"stopped"}')
                        return
                    rows = [{"start": 5, "end": 120, "spk": 0, "text": "你好\n\n世界"},
                            {"start_ms": 115, "end_ms": 200, "text": "A & B"}]
                    if case == "invalid":
                        rows[-1]["end_ms"] = 201
                    reply = {"is_final": True, "duration_ms": 200,
                             "sentences": [] if case == "empty" else rows}
                    if case == "fallback":
                        reply["failed_segments"] = [{"start_ms": 115, "end_ms": 200, "used_partial": True}]
                    await ws.send(json.dumps(reply))
                else:
                    await ws.send(json.dumps({"is_final": False, "partial": "DRAFT",
                                              "sentences": [{"text": "provisional"}]}))

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(CLIENT), "--server", f"ws://127.0.0.1:{port}",
                "--file", str(audio), "--output", str(out), *flags,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), 10)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            return proc.returncode, stdout.decode(), stderr.decode()

    code, stdout, stderr = asyncio.run(run())
    assert code == (0 if case in ("final", "empty") else 1), stderr
    assert observed[0][0] == "START" and observed[-1][0] == "STOP"
    assert not any(exists for _, exists in observed)
    assert "DRAFT" in stdout and "Traceback" not in stderr
    assert ("Done." in stdout) == (code == 0)
    if case == "fallback":
        assert "你好" in stdout and "A & B" in stdout
        assert "115-200 ms" in stderr and "preview" in stderr
    if code:
        assert not out.exists() and list(tmp_path.iterdir()) == [audio]
        return
    text = out.read_text(encoding="utf-8")
    assert "DRAFT" not in text and "provisional" not in text and "\x1b" not in text
    if suffix.lower() == ".json":
        first = {"start": 5, "end": 120, "text": "你好\n\n世界"}
        if not flags:
            first["spk"] = 0
        expected = [first, {"start": 115, "end": 200, "text": "A & B"}]
        assert json.loads(text) == {"sentence_info": [] if case == "empty" else expected}
    elif suffix == ".srt":
        assert text == ("" if case == "empty" else
                        "1\n00:00:00,005 --> 00:00:00,120\n你好 世界\n\n"
                        "2\n00:00:00,115 --> 00:00:00,200\nA & B\n\n")
    else:
        assert text == ("WEBVTT\n\n" if case == "empty" else
                        "WEBVTT\n\n00:00:00.005 --> 00:00:00.120\n你好 世界\n\n"
                        "00:00:00.115 --> 00:00:00.200\nA &amp; B\n\n")


@pytest.mark.parametrize("path", ["old.json", "unsupported.txt", "missing/track.vtt"])
def test_bad_output_stops_before_input_or_upload(tmp_path, path):
    old = tmp_path / "old.json"
    old.write_bytes(b"keep")
    result = subprocess.run([sys.executable, str(CLIENT), "--file", "not-opened.wav",
                             "--output", str(tmp_path / path)], capture_output=True, timeout=10)
    assert result.returncode == 2 and b"unrecognized arguments" not in result.stderr
    assert b"Connecting" not in result.stdout and b"Traceback" not in result.stderr
    assert old.read_bytes() == b"keep"


def test_export_race_and_time_format(client, tmp_path):
    path = tmp_path / "lecture.srt"
    data = {"is_final": True, "duration_ms": 3600500,
            "sentences": [{"start": 3599999, "end": 3600500, "text": "new"}]}
    client.save_final(path, data, True)
    before = path.read_bytes()
    assert before == b"1\n00:59:59,999 --> 01:00:00,500\nnew\n\n"
    data["sentences"][0]["text"] = "replacement"
    with pytest.raises(client.SessionError):
        client.save_final(path, data, True)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("bad", [
    {"start": True}, {"start": -1}, {"start": 10}, {"end": 0}, {"end": "9"},
    {"end": 10.0}, {"end": 11}, {"start_ms": 1}, {"text": None}, {"text": " "},
    {"text": "bad\x00cue"}, {"spk": "0"}, {"spk": False},
])
def test_malformed_export_never_publishes(client, tmp_path, bad):
    row = {"start": 0, "end": 10, "text": "valid"}
    data = {"is_final": True, "duration_ms": 10, "sentences": [row, dict(row, **bad)]}
    with pytest.raises(client.SessionError):
        client.save_final(tmp_path / "output.vtt", data, True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failures", [None, {}, [{"start_ms": 0, "end_ms": 99, "used_partial": False}]])
def test_export_rejects_failed_segments(client, tmp_path, failures):
    output = tmp_path / "incomplete.srt"
    with pytest.raises(client.SessionError):
        client.save_final(output, {"duration_ms": 100, "is_final": True,
                                   "sentences": [], "failed_segments": failures}, True)
    assert not output.exists()


def test_export_rejects_nonfinal_and_decreasing_cues(client, tmp_path):
    out = tmp_path / "output.vtt"
    row = {"start": 1, "end": 10, "text": "<b> & -->"}
    result = {"is_final": True, "duration_ms": 10, "sentences": [row]}
    for bad in [dict(result, is_final=1), dict(result, sentences=[row, dict(row, start=0)]),
                dict(result, duration_ms=True), dict(result, sentences=[None])]:
        with pytest.raises(client.SessionError):
            client.save_final(out, bad, True)
        assert not out.exists()
    client.save_final(out, result, True)
    assert "&lt;b&gt; &amp; --&gt;" in out.read_text(encoding="utf-8")


MEDIA = CLIENT.parent / "examples" / "media_captions.py"
with_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="media tests need ffmpeg and ffprobe",
)


def run_media(*args, ok=True):
    result = subprocess.run([sys.executable, str(MEDIA), *args], timeout=20,
                            capture_output=True, text=True)
    assert "Traceback" not in result.stderr, result.stderr
    assert (result.returncode == 0) == ok, (result.stdout, result.stderr)
    return result.stderr


def test_media_prepare_requires_local_files(tmp_path):
    output = tmp_path / "clip.wav"
    err = run_media("prepare", "https://example.invalid/voice.mp4", output, ok=False)
    assert "local file" in err and not output.exists()
    output.write_bytes(b"keep")
    run_media("prepare", CLIENT.parent / "runtime/llama.cpp/tests/sample.wav", output, ok=False)
    assert output.read_bytes() == b"keep"


@pytest.mark.parametrize("args", [["--mic", "--ffmpeg"], ["--file", "x", "--audio-track", "2"]])
def test_ffmpeg_cli_rejects_ambiguous_options(args):
    result = subprocess.run([sys.executable, str(CLIENT), *args], capture_output=True, timeout=10)
    assert result.returncode == 2 and b"requires" in result.stderr and b"--ffmpeg" in result.stderr
    assert b"Connecting" not in result.stdout


def test_media_default_decode_error_has_a_local_next_step(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not media")
    result = subprocess.run([sys.executable, str(CLIENT), "--file", bad], timeout=10,
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "Traceback" not in result.stderr and "--ffmpeg" in result.stderr
    assert "Connecting" not in result.stdout


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-n", *args], timeout=15)


def video_input(folder, seconds):
    path = folder / "black.yuv"
    path.write_bytes(bytes(64 * 48 * 3 // 2 * 25 * seconds))
    return ["-f", "rawvideo", "-video_size", "64x48", "-pix_fmt", "yuv420p",
            "-framerate", "25", "-i", path]


def audio_input(folder, name, seconds, sample, rate=48000):
    path = folder / (name + ".wav")
    with wave.open(str(path), "wb") as w:
        w.setparams((len(sample), 2, rate, 0, "NONE", ""))
        w.writeframes(struct.pack("<" + "h" * len(sample), *sample) * int(seconds * rate))
    return ["-i", path]


@with_ffmpeg
@pytest.mark.parametrize("channel,enabled", [([], False), (["--channel", "2"], True),
                                             (["--channel", "mix"], True)])
def test_media_stereo_selection_and_leading_silence(tmp_path, channel, enabled):
    video = tmp_path / "有 空格.mkv"
    out = tmp_path / "speech.wav"
    ffmpeg(*video_input(tmp_path, 1), "-itsoffset", "0.25",
           *audio_input(tmp_path, "stereo", 0.5, (0, 16384)),
           "-c:v", "ffv1", "-c:a", "pcm_s16le", video)
    run_media("prepare", video, out, *channel)
    with wave.open(str(out)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 16000, 2)
        assert w.readframes(3900) == bytes(7800)
        w.setpos(5000)
        sample, = struct.unpack("<h", w.readframes(1))
        assert sample == (8192 if "mix" in channel else 16384 if enabled else 0)


@with_ffmpeg
def test_media_prepare_keeps_full_vbr_mp3(tmp_path):
    recording = tmp_path / "recording.mp3"
    out = tmp_path / "speech.wav"
    # A pipe prevents the encoder from writing the final duration into a Xing header.
    recording.write_bytes(ffmpeg(
        "-f", "lavfi", "-i", "anoisesrc=r=16000:d=2:seed=1,apad=pad_dur=4",
        "-q:a", "4", "-f", "mp3", "-"))
    expected = ffmpeg("-i", recording, "-f", "s16le", "-")
    run_media("prepare", recording, out)
    with wave.open(str(out)) as w:
        assert w.getnframes() == len(expected) // 2
        assert w.readframes(w.getnframes()) == expected


@with_ffmpeg
def test_media_track_selection_and_no_network_on_failure(tmp_path):
    recording = tmp_path / "memo.m4a"
    ffmpeg(*audio_input(tmp_path, "quiet", 1, (0,), 44100),
           *audio_input(tmp_path, "voice", 1, (9000,), 44100), "-map", "0:a", "-map", "1:a",
           "-c:a", "aac", recording)
    for track in (1, 2):
        out = tmp_path / f"{track}.wav"
        run_media("prepare", recording, out, "--audio-track", str(track))
        with wave.open(str(out)) as w:
            assert w.getnframes() == 16000
            assert any(w.readframes(16000)) == (track == 2)
    for flags in (["--audio-track", "3"], ["--channel", "2"], ["--channel", "mix"]):
        out = tmp_path / "never.wav"
        run_media("prepare", recording, out, *flags, ok=False)
        assert not out.exists()
        r = subprocess.run([sys.executable, str(CLIENT), "--ffmpeg", "--file", recording, *flags],
                           capture_output=True, text=True, timeout=15)
        assert r.returncode and "Connecting" not in r.stdout and "Traceback" not in r.stderr


@with_ffmpeg
@pytest.mark.parametrize("suffix", ["mp4", "mkv"])
@pytest.mark.parametrize("ext", ["srt", "vtt"])
def test_media_mux_preserves_packets_and_cues(tmp_path, client, suffix, ext):
    video = tmp_path / "before.mp4"
    out = tmp_path / f"after.{suffix}"
    track = tmp_path / f"words.{ext}"
    ffmpeg(*video_input(tmp_path, 2), *audio_input(tmp_path, "left", 2, (5000,)),
           "-c:v", "mpeg4", "-c:a", "aac", video)
    rows = [dict(start=10, end=901, text="欢迎"), dict(start=1203, end=2000, text="Ready?")]
    track.write_text(client.render_export(rows, "." + ext), encoding="utf-8")
    run_media("mux", video, track, out)
    def packets(path, stream):
        return ffmpeg("-i", path, "-map", "0:" + stream, "-c", "copy", "-f", "data", "-")

    for stream in ("a:0", "v:0"):
        assert packets(video, stream) == packets(out, stream)
    # Read stored presentation times. A negative AAC priming packet can make
    # a second FFmpeg invocation move every stream forward without -copyts.
    captions = ffmpeg("-copyts", "-i", out, "-map", "0:s:0", "-f", "srt", "-").decode()
    for path in (video, out):
        start = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=start_time", "-of", "csv=p=0", path,
        ], timeout=10)
        assert float(start) == 0.0
    assert captions.strip() == client.render_export(rows, ".srt").strip()
    run_media("mux", video, track, out, ok=False)
    for bad in ("", "not subtitles", client.render_export(rows[::-1], ".srt"),
                client.render_export([rows[0], rows[0]], ".srt"),
                client.render_export([dict(rows[0], end=3000)], ".srt")):
        bad_track = tmp_path / "bad.srt"
        bad_track.write_text(bad, encoding="utf-8")
        rejected = tmp_path / "bad.mkv"
        run_media("mux", video, bad_track, rejected, ok=False)
        assert not rejected.exists()


@with_ffmpeg
def test_media_remux_retains_existing_track(tmp_path, client):
    original = tmp_path / "slides.mkv"
    ffmpeg(*video_input(tmp_path, 2), "-c:v", "ffv1", original)
    for n in (1, 2):
        track = tmp_path / f"{n}.srt"
        rows = [dict(start=250, end=1500, text=f"Track {n}")]
        track.write_text(client.render_export(rows, ".srt"), encoding="utf-8")
        output = tmp_path / f"{n}.mkv"
        run_media("mux", original, track, output)
        original = output
    for n in (1, 2):
        raw = ffmpeg("-i", original, "-map", f"0:s:{n - 1}", "-f", "srt", "-")
        assert raw.decode().strip() == (tmp_path / f"{n}.srt").read_text().strip()


@with_ffmpeg
def test_media_quickstart(tmp_path):
    source = MEDIA.with_name("reading.mp4")
    track = source.with_suffix(".srt")
    out = tmp_path / "watch.mp4"
    wav = tmp_path / "listen.wav"
    run_media("prepare", source, wav)
    with wave.open(str(wav)) as w:
        assert w.getnframes() == 9 * 16000
    run_media("mux", source, track, out)
    assert ffmpeg("-copyts", "-i", out, "-map", "0:s:0", "-f", "srt", "-").decode().strip() == (
        track.read_text(encoding="utf-8").strip()
    )


def test_media_cli_handles_missing_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    out = tmp_path / "audio.wav"
    err = run_media("prepare", MEDIA.with_name("reading.mp4"), out, ok=False)
    assert "Install FFmpeg" in err and not out.exists()
