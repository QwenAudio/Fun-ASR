import re
from pathlib import Path
from urllib.parse import unquote, urlparse


ROOT = Path(__file__).resolve().parents[1]


DOCS = [
    "README.md",
    "README_zh.md",
    "docs/finetune.md",
    "docs/finetune_zh.md",
    "docs/vllm_guide.md",
    "docs/vllm_guide_zh.md",
    "examples/README.md",
]


def test_funasr_requirement_uses_current_release_floor():
    requirements = (ROOT / "requirements.txt").read_text()
    assert "funasr>=1.3.26" in requirements
    assert "funasr>=1.3.0" not in requirements
    assert "funasr>=1.3.19" not in requirements
    assert "funasr>=1.3.23" not in requirements


def test_docs_use_quoted_current_funasr_install_commands():
    for relpath in DOCS:
        text = (ROOT / relpath).read_text()
        assert "funasr>=1.3.0" not in text
        assert "funasr>=1.3.3" not in text
        assert "funasr>=1.3.19" not in text
        assert "funasr>=1.3.23" not in text
        assert not re.search(r"pip install funasr>=", text)

    assert '"funasr>=1.3.26"' in (ROOT / "README.md").read_text()
    assert (ROOT / "examples/README.md").read_text().count('"funasr>=1.3.26"') == 2


def test_finetune_guides_install_requirements_before_normalization():
    for name in ("finetune.md", "finetune_zh.md", "finetune_vi.md"):
        text = (ROOT / "docs" / name).read_text()
        before, command, _ = text.partition("python tools/whisper_mix_normalize.py")
        assert command, name
        assert "pip install -r requirements.txt" in before, name


def test_readmes_link_toolkit_and_deployment_paths():
    required = [
        "https://pypi.org/project/funasr/",
        "[requirements.txt](requirements.txt)",
        "MOSS-Transcribe-Diarize",
        "https://www.funasr.com/deploy/moss-transcribe-diarize.html",
        "runtime-llamacpp-v0.2.6",
    ]
    for relpath in ("README.md", "README_zh.md", "README_ja.md", "README_ko.md", "README_vi.md"):
        text = (ROOT / relpath).read_text()
        for marker in required:
            assert marker in text, f"{relpath} is missing {marker}"
        # Release announcements should not prescribe an exact toolkit version.
        assert not re.search(r"^(?:-|>) .*pip install[^\n]*funasr==", text, re.M)
        assert "funasr==1.3.28" not in text
        assert "funasr==1.3.27" not in text
        assert "funasr==1.4.13" not in text


def test_whats_new_excludes_historical_release_notes():
    sections = {
        "README.md": ("# What's New", "# Core Features"),
        "README_zh.md": ("# 最新动态", "# 核心特性"),
    }
    for path, (start, end) in sections.items():
        text = (ROOT / path).read_text()
        whats_new = text.split(start, 1)[1].split(end, 1)[0]
        assert "2025/12:" not in whats_new
        assert "2024/7:" not in whats_new


def test_docs_relative_markdown_links_point_to_existing_files():
    link_pattern = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for relpath in DOCS:
        doc_path = ROOT / relpath
        for target in link_pattern.findall(doc_path.read_text()):
            parsed = urlparse(target)
            if parsed.scheme or parsed.netloc or target.startswith("#"):
                continue
            link_path = unquote(parsed.path)
            if not link_path or link_path.startswith("#"):
                continue
            resolved = (doc_path.parent / link_path).resolve()
            assert resolved.exists(), f"{relpath} links to missing file: {target}"
