import asyncio
import importlib.util
import logging
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch


SERVICE_PATH = Path(__file__).resolve().parents[1] / "serve_realtime_ws.py"


def load_service_module(monkeypatch):
    for package_name in (
        "funasr",
        "funasr.models",
        "funasr.models.fsmn_vad_streaming",
    ):
        package = types.ModuleType(package_name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, package_name, package)

    dynamic_vad_stub = types.ModuleType("funasr.models.fsmn_vad_streaming.dynamic_vad")
    dynamic_vad_stub.DynamicStreamingVAD = object
    monkeypatch.setitem(
        sys.modules,
        "funasr.models.fsmn_vad_streaming.dynamic_vad",
        dynamic_vad_stub,
    )
    monkeypatch.setitem(
        sys.modules,
        "websockets",
        types.SimpleNamespace(
            exceptions=types.SimpleNamespace(ConnectionClosed=Exception),
            serve=lambda *args, **kwargs: None,
        ),
    )

    module_name = "serve_realtime_ws_under_test"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, SERVICE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class SilentVad:
    current_speech_start = None

    def feed(self, audio, is_final=False):
        return []

    def finalize(self):
        return []

    def reset(self):
        pass


class SegmentVad(SilentVad):
    def __init__(self, sample_rate, segment_end_sample):
        self.sample_rate = sample_rate
        self.segment_end_sample = segment_end_sample
        self.total_samples = 0

    def feed(self, audio, is_final=False):
        self.total_samples += len(audio)
        if self.total_samples == self.segment_end_sample:
            end_ms = int(self.total_samples * 1000 / self.sample_rate)
            return [[end_ms - 1000, end_ms]]
        return []


class DummyTokenizer:
    def encode(self, text):
        return []

    def decode(self, token_ids, skip_special_tokens=True):
        return ""


class DummyEngine:
    def __init__(self):
        self._engine = types.SimpleNamespace(tokenizer=DummyTokenizer())
        self.input_lengths = []

    def generate(self, inputs, **kwargs):
        self.input_lengths.extend(len(audio) for audio in inputs)
        return [{"text": "hello"}]


def test_two_hour_session_keeps_audio_bounded_and_duration_absolute(monkeypatch):
    module = load_service_module(monkeypatch)
    sample_rate = 10
    session = module.RealtimeASRSession(
        vllm_engine=DummyEngine(),
        asr_kwargs={},
        vad=SilentVad(),
        sample_rate=sample_rate,
        chunk_ms=1000,
        audio_lookback_sec=5,
    )
    one_second = np.zeros(sample_rate, dtype=np.int16).tobytes()

    for _ in range(2 * 60 * 60):
        session.add_audio(one_second)

    assert session.total_samples == 2 * 60 * 60 * sample_rate
    assert len(session.audio_buffer) <= 5 * sample_rate
    assert session.audio_buffer_start_sample == session.total_samples - len(session.audio_buffer)
    assert session._build_response(is_final=False)["duration_ms"] == 2 * 60 * 60 * 1000


def test_completed_segment_uses_absolute_offsets_after_audio_compaction(monkeypatch):
    module = load_service_module(monkeypatch)
    sample_rate = 16000
    vad = SegmentVad(sample_rate=sample_rate, segment_end_sample=11 * sample_rate)
    engine = DummyEngine()
    session = module.RealtimeASRSession(
        vllm_engine=engine,
        asr_kwargs={},
        vad=vad,
        sample_rate=sample_rate,
        chunk_ms=1000,
        audio_lookback_sec=2,
    )
    one_second = np.zeros(sample_rate, dtype=np.int16).tobytes()

    for _ in range(11):
        session.add_audio(one_second)

    assert engine.input_lengths == [sample_rate]
    assert session.locked_sentences == [{"text": "hello", "start": 10000, "end": 11000}]
    assert session._build_response(is_final=False)["duration_ms"] == 11000
    assert session.audio_buffer_start_sample > 0


def test_partial_decode_uses_recent_window(monkeypatch):
    module = load_service_module(monkeypatch)

    class ActiveVad(SilentVad):
        current_speech_start = 0

    sample_rate = 16000
    session = module.RealtimeASRSession(
        vllm_engine=DummyEngine(),
        asr_kwargs={},
        vad=ActiveVad(),
        sample_rate=sample_rate,
        partial_window_sec=2,
    )
    session.audio_buffer = np.arange(sample_rate * 5, dtype=np.float32)
    session.total_samples = len(session.audio_buffer)

    audio, start_ms = session.get_partial_decode_audio()

    assert start_ms == 3000
    np.testing.assert_array_equal(audio, session.audio_buffer[-sample_rate * 2:])


def test_final_decode_releases_audio_without_resetting_duration(monkeypatch):
    module = load_service_module(monkeypatch)
    sample_rate = 10
    for sample_count in (5, 100):
        session = module.RealtimeASRSession(
            vllm_engine=DummyEngine(),
            asr_kwargs={},
            vad=SilentVad(),
            sample_rate=sample_rate,
            chunk_ms=1000,
            audio_lookback_sec=5,
        )
        session.add_audio(np.zeros(sample_count, dtype=np.int16).tobytes())

        response = session.decode(is_final=True)

        assert response["duration_ms"] == sample_count * 100
        assert len(session.audio_buffer) == 0
        assert session.audio_buffer_start_sample == session.total_samples


@pytest.mark.parametrize("failure_point", ["live", "stop"])
def test_failed_segment_cannot_be_reported_as_a_complete_transcript(monkeypatch, failure_point):
    module = load_service_module(monkeypatch)

    class TwoSegmentVad(SilentVad):
        def feed(self, audio, is_final=False):
            return [[0, 200], [200, 400]] if failure_point == "live" else [[0, 200]]

        def finalize(self):
            return [[200, 400]] if failure_point == "stop" else []

    engine = DummyEngine()
    engine.generate = Mock(side_effect=[[{"text": "hello"}], RuntimeError("second segment failed")])
    session = module.RealtimeASRSession(engine, {}, TwoSegmentVad())
    with pytest.raises(RuntimeError, match="second segment failed"):
        session.add_audio(bytes(6400 * 2))
        session.decode(is_final=True)
    assert session.locked_sentences == [{"text": "hello", "start": 0, "end": 200}]


def test_preview_failure_and_blank_final_text_are_recoverable(monkeypatch):
    module = load_service_module(monkeypatch)

    class OpenVad(SilentVad):
        current_speech_start = 0

    engine = DummyEngine()
    engine.generate = Mock(side_effect=[RuntimeError("preview failed"), [{"text": ""}]])
    session = module.RealtimeASRSession(engine, {}, OpenVad())
    session.add_audio(bytes(16000 * 2))
    assert session.decode()["is_final"] is False
    result = session.decode(is_final=True)
    assert engine.generate.call_count == 2
    assert result["is_final"] is True
    assert result["sentences"] == []


@pytest.mark.parametrize("confirmed", ["hello", ""])
@pytest.mark.parametrize("next_start", [1800, 1300])
def test_closed_segment_cannot_supply_the_next_preview(monkeypatch, confirmed, next_start):
    """A short new utterance or a failed preview must not repeat an old draft."""
    module = load_service_module(monkeypatch)

    class NextVad(SilentVad):
        current_speech_start = 0
        calls = 0

        def feed(self, audio, is_final=False):
            self.calls += 1
            if self.calls == 2:
                self.current_speech_start = next_start
                return [[0, 1200]]
            return []

    engine = DummyEngine()
    replies = [[{"text": "hello"}], [{"text": confirmed}]]
    if next_start == 1300:
        replies.append(RuntimeError("preview failed"))
    replies.append([{"text": "hello"}])
    engine.generate = Mock(side_effect=replies)
    session = module.RealtimeASRSession(engine, {}, NextVad())
    session.add_audio(bytes(16000 * 2))
    assert session.decode()["partial"] == "hello"

    session.add_audio(bytes(16000 * 2))
    result = session.decode()
    assert [row["text"] for row in result["sentences"]] == ([confirmed] if confirmed else [])
    assert result["partial"] == ""
    assert result["partial_start_ms"] == next_start

    # Identical words in a subsequent utterance are still valid.
    session.add_audio(bytes(16000 * 2))
    again = session.decode()
    assert again["partial"] == "hello"
    assert again["partial_start_ms"] == next_start


def test_stop_flushes_short_speech_without_including_vad_padding(monkeypatch):
    module = load_service_module(monkeypatch)

    class BufferedVad(SilentVad):
        def finalize(self):
            # A final signal may include the 10 ms of silence used to flush VAD.
            return [[100, 610]]

    engine = DummyEngine()
    session = module.RealtimeASRSession(engine, {}, BufferedVad())
    session.add_audio(np.ones(9600, dtype=np.int16).tobytes())

    assert session.decode()["sentences"] == []
    assert engine.input_lengths == []
    result = session.decode(is_final=True)
    assert result["duration_ms"] == 600
    assert result["sentences"] == [{"text": "hello", "start": 100, "end": 600}]
    assert engine.input_lengths == [8000]


def test_stop_assigns_speakers_to_flushed_and_open_segments_once(monkeypatch):
    module = load_service_module(monkeypatch)

    class TailVad(SilentVad):
        current_speech_start = 100

        def finalize(self):
            self.current_speech_start = 1000
            return [[100, 700]]

    assigned = []

    class Speaker:
        def assign_streaming(self, samples, start, end, sentence):
            assigned.append((len(samples), start, end))
            sentence["spk"] = len(assigned)

        def finalize(self, sentences):
            assert [s["spk"] for s in sentences] == [1, 2]
            return sentences

    engine = DummyEngine()
    session = module.RealtimeASRSession(engine, {}, TailVad(), spk_tracker=Speaker())
    session.add_audio(np.ones(32000, dtype=np.int16).tobytes())

    result = session.decode(is_final=True)
    assert result["sentences"] == [
        {"text": "hello", "start": 100, "end": 700, "spk": 1},
        {"text": "hello", "start": 1000, "end": 2000, "spk": 2},
    ]
    assert assigned == [(9600, 0.1, 0.7), (16000, 1.0, 2.0)]
    assert engine.input_lengths == [9600, 16000]
    assert session.vad.current_speech_start is None
    assert len(session.audio_buffer) == 0


def test_speaker_history_and_identity_state_have_hard_limits(monkeypatch):
    utils_stub = types.ModuleType("funasr.models.campplus.utils")
    utils_stub.sv_chunk = lambda segments: segments

    def postprocess(segments, vad_segments, labels, embeddings, return_spk_center=False):
        output = [[segment[0], segment[1], int(label)] for segment, label in zip(segments, labels)]
        centers = torch.stack(
            [embeddings[labels == label].mean(0) for label in sorted(set(labels.tolist()))]
        )
        return (output, centers) if return_spk_center else output

    def distribute_spk(sentences, speaker_segments):
        for sentence in sentences:
            sentence["spk"] = int(speaker_segments[-1][2])
        return sentences

    utils_stub.postprocess = postprocess
    utils_stub.distribute_spk = distribute_spk
    cluster_stub = types.ModuleType("funasr.models.campplus.cluster_backend")

    class FakeClusterBackend:
        def __init__(self, merge_thr):
            pass

        def to(self, device):
            return self

        def __call__(self, embeddings, oracle_num=None):
            return np.zeros(len(embeddings), dtype=np.int64)

    cluster_stub.ClusterBackend = FakeClusterBackend
    monkeypatch.setitem(sys.modules, "funasr.models.campplus.utils", utils_stub)
    monkeypatch.setitem(sys.modules, "funasr.models.campplus.cluster_backend", cluster_stub)
    module = load_service_module(monkeypatch)

    class FakeSpeakerModel:
        def generate(self, input, **kwargs):
            return [{"spk_embedding": torch.tensor([[1.0, 0.0]])} for _ in input]

    tracker = module.HybridSpeakerTracker(
        spk_model=FakeSpeakerModel(),
        device="cpu",
        max_history_chunks=3,
        max_speakers=2,
    )
    tracker.sv_chunk = lambda segments: segments
    tracker.cluster_backend = lambda embeddings, oracle_num=None: np.zeros(
        len(embeddings), dtype=np.int64
    )

    for index in range(6):
        sentence = {"text": f"segment {index}", "start": index * 1000, "end": (index + 1) * 1000}
        tracker.assign_streaming(
            np.ones(16000, dtype=np.float32),
            index,
            index + 1,
            sentence,
        )

    tracker._map_cluster_centers(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), update=True)
    tracker._map_cluster_centers(torch.tensor([[-1.0, 0.0]]), update=True)

    assert len(tracker.all_chunks) == 3
    assert len(tracker.all_embeddings) == 3
    assert all(len(chunk) == 2 for chunk in tracker.all_chunks)
    assert len(tracker.speaker_centers) == 2

    finalized = tracker.finalize(
        [{"text": "abcdef", "start": 0, "end": 6000, "spk": 1}]
    )
    assert finalized == [
        {"text": "abc", "start": 0, "end": 3000, "spk": 1},
        {"text": "def", "start": 3000, "end": 6000, "spk": 0},
    ]


@pytest.mark.parametrize("late_error", [False, True])
def test_cancelled_session_cannot_release_a_running_worker(monkeypatch, late_error):
    module = load_service_module(monkeypatch)

    async def exercise():
        args = types.SimpleNamespace()
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        queued = Mock()
        order = []

        def decode():
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise TimeoutError("worker did not get released")
            order.append("finished")
            if late_error:
                raise RuntimeError("disconnected during decode")

        active = asyncio.create_task(module.run_session_work(args, decode))
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            active.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(active, timeout=1)
            assert args._session_work_lock.locked()

            waiting = asyncio.create_task(module.run_session_work(args, queued))
            await asyncio.sleep(0)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            next_session = asyncio.create_task(
                module.run_session_work(args, order.append, "next")
            )
            await asyncio.sleep(0)
            assert not next_session.done()
        finally:
            release.set()

        await asyncio.wait_for(next_session, timeout=2)
        assert order == ["finished", "next"]
        queued.assert_not_called()
        assert not args._session_work_lock.locked()

    asyncio.run(exercise())


def test_active_worker_error_reaches_the_handler_and_unlocks(monkeypatch):
    module = load_service_module(monkeypatch)

    async def exercise():
        args = types.SimpleNamespace()
        with pytest.raises(RuntimeError, match="model error"):
            await module.run_session_work(args, Mock(side_effect=RuntimeError("model error")))
        assert await module.run_session_work(args, str, 42) == "42"

    asyncio.run(exercise())


def test_stop_without_audio_ignores_late_pcm_until_next_start(monkeypatch):
    module = load_service_module(monkeypatch)
    monkeypatch.setattr(module, "load_models", lambda args: (object(), {}, object(), None))
    received = []

    class Vad(SilentVad):
        def feed(self, audio, is_final=False):
            received.append(len(audio))
            return []

    class Socket:
        async def __aiter__(self):
            for message in ("START", "STOP", bytes(32000), "STOP", "START", bytes(6400), "STOP"):
                yield message

        async def send(self, message):
            replies.append(module.json.loads(message))

    replies = []
    monkeypatch.setattr(module, "DynamicStreamingVAD", lambda model: Vad())
    args = types.SimpleNamespace(device="cpu", disable_spk=True, decode_interval=0.48)
    asyncio.run(module.handle_client(Socket(), args))

    assert received == [3200]
    assert [reply.get("event") for reply in replies] == [
        "started", "stopped", "stopped", "started", None, "stopped"
    ]
    assert replies[-2]["is_final"] is True
    assert replies[-2]["duration_ms"] == 200


def test_handler_is_responsive_and_serializes_shared_model_work(monkeypatch):
    module = load_service_module(monkeypatch)

    class BlockingSession:
        active_workers = 0
        max_active_workers = 0
        worker_lock = threading.Lock()

        def __init__(self, *args, **kwargs):
            self.is_active = False

        def reset(self):
            pass

        def add_audio(self, message):
            with self.worker_lock:
                type(self).active_workers += 1
                type(self).max_active_workers = max(
                    type(self).max_active_workers,
                    type(self).active_workers,
                )
            try:
                time.sleep(0.2)
            finally:
                with self.worker_lock:
                    type(self).active_workers -= 1

        def should_decode(self):
            return False

    class FakeWebSocket:
        remote_address = ("127.0.0.1", 12345)

        def __init__(self):
            self.messages = iter(["START", b"audio"])
            self.sent = []

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.messages)
            except StopIteration as error:
                raise StopAsyncIteration from error

        async def send(self, message):
            self.sent.append(message)

    monkeypatch.setattr(module, "load_models", lambda args: (object(), {}, object(), None))
    monkeypatch.setattr(module, "DynamicStreamingVAD", lambda model: object())
    monkeypatch.setattr(module, "RealtimeASRSession", BlockingSession)

    async def exercise_handler():
        stop = False
        gaps = []

        async def ticker():
            previous = asyncio.get_running_loop().time()
            while not stop:
                await asyncio.sleep(0.005)
                current = asyncio.get_running_loop().time()
                gaps.append(current - previous)
                previous = current

        ticker_task = asyncio.create_task(ticker())
        await asyncio.sleep(0.01)
        args = types.SimpleNamespace(
            device="cpu",
            decode_interval=0.48,
            disable_spk=True,
            partial_window_sec=15.0,
        )
        await asyncio.gather(
            module.handle_client(FakeWebSocket(), args),
            module.handle_client(FakeWebSocket(), args),
        )
        stop = True
        await ticker_task
        return gaps

    gaps = asyncio.run(exercise_handler())

    assert gaps
    assert max(gaps) < 0.08
    assert BlockingSession.max_active_workers == 1


@pytest.mark.parametrize("code,internal_error", [(1000, False), (1006, False), (1011, False), (1011, True)])
def test_disconnect_log_uses_only_status_and_elapsed_time(monkeypatch, caplog, code, internal_error):
    from websockets.exceptions import ConnectionClosed
    from websockets.legacy.client import connect
    from websockets.legacy.server import serve

    module = load_service_module(monkeypatch)
    module.websockets.exceptions.ConnectionClosed = ConnectionClosed
    monkeypatch.setattr(module, "load_models", lambda args: (object(), {}, object(), None))
    monkeypatch.setattr(module, "DynamicStreamingVAD", lambda model: SilentVad())
    # Advance only the server's clock. The WebSocket transport runs in real time.
    ticks = iter([10.0, 1510.0])
    monkeypatch.setattr(module, "time", types.SimpleNamespace(monotonic=lambda: next(ticks), time=time.time))
    args = types.SimpleNamespace(device="cpu", disable_spk=True, decode_interval=0.48)

    def fail_session(self, message):
        raise RuntimeError("PRIVATE-CONTENT")

    if internal_error:
        monkeypatch.setattr(module.RealtimeASRSession, "add_audio", fail_session)

    async def exercise():
        async def handler(socket):
            await module.handle_client(socket, args)

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                for cmd in ("START", "HOTWORDS:PRIVATE-CONTENT", "LANGUAGE:PRIVATE-CONTENT"):
                    await ws.send(cmd)
                    await ws.recv()
                if internal_error:
                    await ws.send(b"\0\0")
                    await asyncio.wait_for(ws.wait_closed(), timeout=5)
                    assert ws.close_code == 1011 and not ws.close_reason
                elif code == 1006:
                    ws.transport.abort()
                    await ws.wait_closed()
                else:
                    await ws.close(code=code, reason="PRIVATE-CONTENT")

    with caplog.at_level(logging.INFO, logger=module.__name__):
        asyncio.run(exercise())
    messages = [record.getMessage() for record in caplog.records if record.name == module.__name__]
    assert messages.count(f"WebSocket closed code={code} duration=1500.0s") == 1
    assert all("PRIVATE-CONTENT" not in m and "127.0.0.1" not in m for m in messages)
    assert "PRIVATE-CONTENT" not in caplog.text


@pytest.mark.parametrize("peer_initiated", [False, True])
def test_keepalive_timeout_log_ignores_peer_close_reason(monkeypatch, caplog, peer_initiated):
    from websockets.exceptions import ConnectionClosed
    from websockets.legacy.client import WebSocketClientProtocol, connect
    from websockets.legacy.server import serve

    module = load_service_module(monkeypatch)
    module.websockets.exceptions.ConnectionClosed = ConnectionClosed
    monkeypatch.setattr(module, "load_models", lambda args: (object(), {}, object(), None))
    monkeypatch.setattr(module, "DynamicStreamingVAD", lambda model: SilentVad())
    args = types.SimpleNamespace(device="cpu", disable_spk=True, decode_interval=0.48)

    class NoPong(WebSocketClientProtocol):
        async def pong(self, data=b""):
            pass

    async def exercise():
        async def handler(socket):
            await module.handle_client(socket, args)

        async with serve(handler, "127.0.0.1", 0, ping_interval=0.05, ping_timeout=0.1) as server:
            port = server.sockets[0].getsockname()[1]
            protocol = WebSocketClientProtocol if peer_initiated else NoPong
            async with connect(f"ws://127.0.0.1:{port}", create_protocol=protocol) as ws:
                if peer_initiated:
                    await ws.close(code=1011, reason="keepalive ping timeout")
                await asyncio.wait_for(ws.wait_closed(), timeout=5)
                assert ws.close_code == 1011

    with caplog.at_level(logging.INFO, logger=module.__name__):
        asyncio.run(exercise())
    messages = [record.getMessage() for record in caplog.records if record.name == module.__name__]
    closes = [message for message in messages if message.startswith("WebSocket closed code=")]
    assert len(closes) == 1
    assert ("keepalive_timeout=true" in closes[0]) is not peer_initiated
    assert all("keepalive ping timeout" not in message for message in messages)
