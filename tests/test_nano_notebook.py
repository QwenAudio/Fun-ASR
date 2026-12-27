"""Keep the CPU training notebook runnable without embedding any local outputs."""
import json
from pathlib import Path
import re
from zipfile import ZipFile

import pytest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "examples/ms_swift/quickstart.ipynb"


def code_cells():
    book = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return {c["id"]: "".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"}


def test_run_all_and_links():
    book = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = book["cells"]
    assert len({c["id"] for c in cells}) == len(cells)
    for cell in cells:
        if cell["cell_type"] == "code":
            assert not cell["outputs"] and cell["execution_count"] is None
            compile("".join(cell["source"]), cell["id"], "exec")
    code = code_cells()
    assert list(code) == ["environment", "train", "pack", "listen", "download"]
    assert re.search(r'revision = "[a-f0-9]{40}"', code["environment"])
    assert "train.py" in code["train"] and "transcribe.py" in code["listen"]
    link = "https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/ms_swift/quickstart.ipynb"
    for folder in (ROOT, NOTEBOOK.parent):
        for name in ("README.md", "README_zh.md"):
            assert link in (folder / name).read_text(encoding="utf-8")


def fake_run(tmp_path):
    run = tmp_path / "output"
    last = run / "checkpoint-4"
    last.mkdir(parents=True)
    (run / "logging.jsonl").write_text('{"global_step": 2}\n{"global_step": 4}\n')
    (last / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": str(tmp_path / "private"), "r": 4, "peft_type": "LORA",
    }))
    (last / "adapter_model.safetensors").write_bytes(b"sample weights")
    for filename in ("args.json", "training_args.bin", "trainer_state.json", "meeting.wav"):
        (last / filename).write_text("private")
    return dict(run_dir=run, base_id="test-base", base_revision="a" * 40)


def test_download_contains_only_portable_adapter_and_reopens_for_comparison(tmp_path):
    env = fake_run(tmp_path)
    exec(code_cells()["pack"], env)
    with ZipFile(env["archive"]) as package:
        assert sorted(package.namelist()) == ["adapter_config.json", "adapter_model.safetensors"]
        config = json.loads(package.read("adapter_config.json"))
        assert config == {"base_model_name_or_path": "test-base", "revision": "a" * 40,
                          "r": 4, "peft_type": "LORA"}
        for file in package.namelist():
            assert (env["restored"] / file).read_bytes() == package.read(file)
    original = env["run_dir"] / "checkpoint-4/adapter_config.json"
    assert "private" in original.read_text()


def test_no_stale_download_if_rerun_fails(tmp_path):
    env = fake_run(tmp_path)
    exec(code_cells()["pack"], env)
    (env["run_dir"] / "checkpoint-4/adapter_model.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        exec(code_cells()["pack"], env)
    assert env["archive"] is None and env["restored"] is None

