"""Check the local Nano inference path without downloading weights."""

from types import SimpleNamespace

import pytest
import torch

import model


@pytest.fixture
def nano(monkeypatch):
    instance = object.__new__(model.FunASRNano)
    torch.nn.Module.__init__(instance)
    instance.use_low_frame_rate = False
    instance.ctc_decoder = None
    instance.encode = instance.audio_adaptor = lambda x, lengths: (x, lengths)
    instance.llm = torch.nn.Identity()
    instance.llm.config = SimpleNamespace(pad_token_id=None, eos_token_id=0)
    instance.llm.model = SimpleNamespace(
        get_input_embeddings=lambda: lambda ids: torch.zeros(*ids.shape, 1)
    )
    # Echo an audio feature so dropped, reordered and repeated clips are observable.
    instance.llm.generate = lambda inputs_embeds, **kw: inputs_embeds[:, 1, :].long()
    monkeypatch.setattr(model, "load_audio_text_image_video", lambda audio, **kw: audio)
    monkeypatch.setattr(
        model, "extract_fbank", lambda x, **kw: (x.view(1, -1, 1), torch.tensor([len(x)]))
    )
    return instance


@pytest.mark.parametrize("phrase", ["滨海新区", "Open Source"])
def test_single_hotword_string_keeps_the_whole_phrase(nano, phrase):
    prompt = nano.get_prompt(phrase)
    assert prompt == nano.get_prompt([phrase])
    assert f"热词列表：[{phrase}]\n" in prompt


def test_multiple_hotwords(nano):
    words = ["滨海新区", "Open Source"]
    assert nano.get_prompt(words) == nano.get_prompt(tuple(words))
    assert "热词列表：[滨海新区, Open Source]\n" in nano.get_prompt(words)


@pytest.mark.parametrize("hotwords", [None, "", "  \t", [], ()])
def test_empty_hotwords_skip_context(nano, hotwords):
    assert nano.get_prompt(hotwords) == "语音转写："


def transcribe(nano, clips, **kwargs):
    tokenizer = SimpleNamespace(
        encode=lambda text: [1],
        batch_decode=lambda ids, **kw: [str(ids.item())],
    )
    frontend = SimpleNamespace(fs=16000, frame_shift=10, lfr_n=1)
    return nano.inference(clips, tokenizer=tokenizer, frontend=frontend, device="cpu", **kwargs)


@pytest.mark.parametrize("budget", [300000, 120000])
def test_vad_budget_is_not_the_number_of_clips(nano, budget):
    # AutoModel can pass the duration budget in ms even for one CPU segment.
    rows, meta = transcribe(nano, [torch.ones(2)], key=["a"], batch_size=budget)
    assert [(row["key"], row["text"]) for row in rows] == [("a", "1")]
    assert meta["batch_data_time"] == pytest.approx(0.02)


@pytest.mark.parametrize("with_ctc", [True, False])
def test_every_clip_keeps_its_key_text_and_alignment(nano, monkeypatch, with_ctc):
    if with_ctc:
        nano.blank_id = 0
        nano.ctc_decoder = lambda x, lengths: (
            torch.nn.functional.one_hot(x[..., 0].long(), 3).float(), lengths
        )
        nano.ctc = SimpleNamespace(log_softmax=lambda x: x)
        nano.ctc_tokenizer = SimpleNamespace(
            encode=lambda text: [int(text)], decode=lambda ids: str(ids[0])
        )
        monkeypatch.setattr(
            model, "forced_align",
            lambda x, ids, blank: [{"token": ids.item(), "start_time": 0, "end_time": len(x)}],
        )

    clips = [torch.full((3,), 2.0), torch.ones(2)]
    rows, meta = transcribe(nano, clips, key=[["b", "a"]], batch_size=2)
    assert [(row["key"], row["text"]) for row in rows] == [("b", "2"), ("a", "1")]
    for field in ("timestamps", "ctc_timestamps"):
        if with_ctc:
            assert [row[field][0]["token"] for row in rows] == ["2", "1"]
            assert [row[field][0]["end_time"] for row in rows] == pytest.approx([0.18, 0.12])
        else:
            assert all(field not in row for row in rows)
    assert meta["batch_data_time"] == pytest.approx(0.05)
    assert "encoder_out" not in meta


@pytest.mark.parametrize(
    "text, expected",
    [
        ("नमस्ते, आप कैसे हैं?", "नमस्ते आप कैसे हैं"),
        ("สวัสดีครับ!", "สวัสดีครับ"),
        ("Xin cha\u0300o, ba\u0323n!", "Xin cha\u0300o ba\u0323n"),
        ("你好，世界。don't ❤\ufe0f", "你好世界dont "),
    ],
)
def test_text_tn_drops_punctuation_but_not_vowel_signs_or_tones(nano, text, expected):
    tokenizer = SimpleNamespace(encode=lambda _: [1], batch_decode=lambda ids, **kw: [text])
    frontend = SimpleNamespace(fs=16000, frame_shift=10, lfr_n=1)
    rows, _ = nano.inference(
        [torch.ones(2)], key=["a"], tokenizer=tokenizer, frontend=frontend, device="cpu"
    )
    assert rows[0]["text"] == text
    assert rows[0]["text_tn"] == expected


def test_batch_does_not_reuse_lengths_or_mutable_options(nano, monkeypatch):
    seen = []
    original = nano.inference_prepare

    def prepare(data_in, data_lengths, key, tokenizer, frontend, **kwargs):
        assert len(data_in) == kwargs["batch_size"] == 1
        assert not kwargs["cache"]
        kwargs["cache"]["previous"] = key[0]
        assert not kwargs["llm_kwargs"]["bad_words_ids"]
        kwargs["llm_kwargs"]["bad_words_ids"].append([1])
        seen.append((data_lengths.tolist(), key[0]))
        prepared = original(data_in, data_lengths, key, tokenizer, frontend, **kwargs)
        prepared[-1].update(load_data="0.012", extract_feat="0.034")
        return prepared

    monkeypatch.setattr(nano, "inference_prepare", prepare)
    options = {"cache": {}, "llm_kwargs": {"bad_words_ids": []}, "batch_size": 120000}
    rows, meta = transcribe(
        nano, [torch.ones(2), torch.ones(3)], data_lengths=torch.tensor([2, 3]), **options
    )
    assert len(rows) == 2 and rows[0]["key"] != rows[1]["key"]
    assert seen == [([2], rows[0]["key"]), ([3], rows[1]["key"])]
    assert options == {"cache": {}, "llm_kwargs": {"bad_words_ids": []}, "batch_size": 120000}
    assert float(meta["load_data"]) == pytest.approx(0.024)
    assert float(meta["extract_feat"]) == pytest.approx(0.068)


def test_empty_batch_skips_decoding(nano):
    assert transcribe(nano, [], batch_size=120000) == ([], {})


def test_cached_audio_embeddings_follow_their_recordings(nano):
    nano.encode = lambda *args: pytest.fail("Cached clips must skip encoding")
    rows, _ = transcribe(
        nano,
        [torch.ones(2), torch.ones(2)],
        key=["first", "second"],
        audio_embedding=torch.tensor([[[2.0], [2.0]], [[1.0], [1.0]]]),
        audio_embedding_lens=torch.tensor([2, 2]),
    )
    assert [row["text"] for row in rows] == ["2", "1"]


def test_empty_transcript_keeps_its_position(nano):
    clips = [torch.zeros(1), torch.ones(2)]
    tokenizer = SimpleNamespace(
        encode=lambda text: [1], batch_decode=lambda ids, **kw: ["second" if ids.item() else ""]
    )
    rows, _ = nano.inference(
        clips, key=["silent", "speech"], tokenizer=tokenizer, device="cpu",
        frontend=SimpleNamespace(fs=16000, frame_shift=10, lfr_n=1),
    )
    assert [(row["key"], row["text"]) for row in rows] == [("silent", ""), ("speech", "second")]


def test_repeated_singleton_keys_preserve_both_clips(nano):
    rows, _ = transcribe(nano, [torch.ones(2), torch.full((2,), 2.0)], key=[["a"], ["a"]])
    assert [(r["key"], r["text"]) for r in rows] == [("a", "1"), ("a", "2")]


def test_mismatched_keys_cannot_silently_relabel_clips(nano):
    with pytest.raises(ValueError, match="key"):
        transcribe(nano, [torch.ones(1), torch.ones(2)], key=["a"])


def test_only_transcript_punctuation_moves_before_a_pause(nano):
    # The greedy CTC alignment and transcript both place the comma at frame 5.
    pieces = {1: "好", 2: "，", 3: "来", 4: "。"}
    nano.blank_id = 0
    nano.ctc_decoder = lambda x, lengths: (
        torch.nn.functional.one_hot(x[..., 0].long(), 5).float() * 12, lengths
    )
    nano.ctc = SimpleNamespace(log_softmax=lambda x: x.log_softmax(-1))
    nano.ctc_tokenizer = SimpleNamespace(
        encode=lambda text: list(pieces),
        decode=lambda ids: "".join(pieces[i] for i in ids),
    )
    tokenizer = SimpleNamespace(encode=lambda text: [1], batch_decode=lambda *a, **kw: ["好，来。"])
    rows, _ = nano.inference(
        [torch.tensor([1, 0, 0, 0, 0, 2, 3, 4], dtype=torch.float32)],
        tokenizer=tokenizer,
        frontend=SimpleNamespace(fs=16000, frame_shift=10, lfr_n=1),
        device="cpu",
    )
    row = rows[0]
    assert row["text"] == row["ctc_text"] == "好，来。"
    assert row["ctc_timestamps"][1] == {
        "token": "，", "start_time": 0.3, "end_time": 0.36, "score": 1.0
    }
    expected = [item.copy() for item in row["ctc_timestamps"]]
    expected[1].update(start_time=0.06, end_time=0.06)
    assert row["timestamps"] == expected


@pytest.mark.parametrize("token", ["郗", "�", "++", "$", "A.", "🎸"])
def test_internal_punctuation_keeps_spoken_and_special_spans(token):
    tokens = ["!", token, "，", "?!", "<sil>", "好", "。", "<sil>"]
    timestamps = [
        dict(token=text, start_time=i, end_time=i + 1, score=0.8)
        for i, text in enumerate(tokens)
    ]
    expected = [item.copy() for item in timestamps]
    for i in (2, 3):
        expected[i].update(start_time=2, end_time=2)
    model._anchor_punctuation(timestamps)
    assert timestamps == expected


class ByteTokenizer:
    """A small byte vocabulary with a merged prefix and literal U+FFFD."""

    def __init__(self):
        self.encoding = SimpleNamespace(decode_single_token_bytes=self.pieces.__getitem__)

    pieces = {
        1: b"Hi ",
        2: "郗".encode()[:2],
        3: "郗".encode()[2:],
        4: b"!",
        5: "�".encode(),
        6: b"\xf0",
        7: b"\x9f\x8e",
        8: b"\xb8",
        9: b"\xff",
        10: b" A\xe9",
    }

    def decode(self, ids):
        return b"".join(self.pieces[i] for i in ids).decode(errors="replace")


@pytest.mark.parametrize("readable", [True, False, None])
def test_ctc_byte_timestamps_preserve_text_and_span(nano, readable):
    ids = [1, 2, 3, 6, 7, 8, 4]
    nano.blank_id = 0
    nano.ctc_decoder = lambda x, lengths: (
        torch.nn.functional.one_hot(x[..., 0].long(), 11).float() * 12, lengths
    )
    nano.ctc = SimpleNamespace(log_softmax=lambda x: x.log_softmax(-1))
    nano.ctc_tokenizer = ByteTokenizer()
    nano.ctc_tokenizer.encode = lambda text: ids
    tokenizer = SimpleNamespace(encode=lambda text: [1], batch_decode=lambda *a, **k: ["Hi 郗🎸!"])
    options = {} if readable is None else {"merge_byte_tokens": readable}
    rows, _ = nano.inference(
        [torch.tensor([1, 2, 0, 3, 6, 7, 8, 4], dtype=torch.float32)],
        tokenizer=tokenizer,
        frontend=SimpleNamespace(fs=16000, frame_shift=10, lfr_n=1),
        device="cpu",
        **options,
    )
    assert rows[0]["text"] == rows[0]["ctc_text"] == "Hi 郗🎸!"
    for field in ("timestamps", "ctc_timestamps"):
        items = rows[0][field]
        if readable:
            assert [item["token"] for item in items] == ["Hi ", "郗", "🎸", "!"]
            assert [(x["start_time"], x["end_time"]) for x in items] == [
                (0, 0.06), (0.06, 0.24), (0.24, 0.42), (0.42, 0.48)
            ]
        else:
            assert [item["token"] for item in items] == ["Hi ", "�", "�", "�", "��", "�", "!"]
        assert all(x["score"] == 1.0 for x in items)


def test_merge_preserves_literal_replacement_and_incomplete_input():
    def decode(ids):
        items = [
            dict(token=token, start_time=i, end_time=i + 1, score=round(0.9 - i / 10, 2))
            for i, token in enumerate(ids)
        ]
        return model._decode_timestamp_tokens(items, ByteTokenizer(), merge_byte_tokens=True)

    assert decode([]) == []
    assert [x["token"] for x in decode([5, 2, 3, 5, 2, 4, 9, 6])] == [
        "�", "郗", "�", "�", "!", "�", "�"
    ]
    assert decode([10, 3])[0]["token"] == " A�"
    assert decode([6, 7, 8]) == [
        {"token": "🎸", "start_time": 0, "end_time": 0.18, "score": 0.7}
    ]
