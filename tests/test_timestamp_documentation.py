from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
READMES = ("README.md", "README_zh.md", "README_ja.md", "README_ko.md", "README_vi.md")
CURRENT = "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/ed5c98c5b042d340472622e03ae56e40ff752bb2"
OLD = "272c57b82523ada6fd87095e955f8e29100979ab"


def test_all_readmes_document_native_timestamp_weights_and_cache_refresh():
    for name in READMES:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert CURRENT in text, name
        note = next(line for line in text.splitlines() if CURRENT in line)
        for value in (
            "ModelScope", "Hugging Face", 'hub="ms"', 'hub="hf"', "86", "CTC",
            "81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499",
        ):
            assert value in note, (name, value)
        # The audio sample URL also contains this revision. Check the checkpoint warning.
        legacy = next(line for line in text.splitlines() if "55ae0d2fee369f0f11cce0795f6927934ad17cf11b278a7e56a51272074160bb" in line)
        assert OLD in legacy and "timestamps" in legacy, name
        for field in ("timestamps", "token", "start_time", "end_time", "score"):
            assert f'["{field}"]' in text, (name, field)


def test_readme_does_not_claim_every_released_checkpoint_lacks_ctc_weights():
    text = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "The released Fun-ASR-Nano `model.pt` checkpoint does not include" not in text
