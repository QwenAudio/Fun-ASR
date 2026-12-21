# Transcribe a recording on CPU with BentoML

[中文](README_zh.md)

Run Fun-ASR-Nano locally and send an audio file to `POST /v1/audio/transcriptions`.
Use BentoML directly, or choose OpenLLM if you already use its model catalogs.
Both start the same service with one CPU worker and one concurrent request.

## Prepare a separate environment

Start at the Fun-ASR repository root on Linux x86-64 with Python 3.12, FFmpeg,
libsndfile, curl and Bash. The OpenLLM option also needs Git (tested with 2.43).
Download the CPU wheels separately so both installers can find them.

```bash
cd examples/bentoml
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install uv==0.13.15
python -m pip download --no-deps --only-binary=:all: -d .venv/cpu-wheels \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.10.0+cpu torchaudio==2.10.0+cpu
export UV_FIND_LINKS="$PWD/.venv/cpu-wheels"
```

Choose one launch command below. The first start downloads the Nano and VAD
models from Hugging Face. FunASR loads model code with `trust_remote_code=True`.
Use trusted sources and keep the unauthenticated endpoint on loopback.
This service imports a private FunASR module. Use the tested dependencies in
[requirements.txt](requirements.txt) and check the import in [service.py](service.py)
before upgrading FunASR.

## Start with BentoML

```bash
uv pip install bentoml==1.4.8 -r requirements.txt
bentoml serve service:NanoASR --host 127.0.0.1 --port 18417
```

## Alternatively, start with OpenLLM

In the prepared environment, keep `UV_FIND_LINKS` set for the separate
service environment that OpenLLM creates.

```bash
uv pip install openllm==0.6.30 bentoml==1.4.8 typer==0.20.0 setuptools==80.9.0 uv==0.13.15
bash serve-openllm.sh
```

The [launcher](serve-openllm.sh) builds a Bento and registers a temporary local
Git catalog for OpenLLM 0.6.30. It keeps your configured catalogs intact and
removes the temporary one on exit. This example uses a custom catalog. Ignore
the chat link printed by the CLI and use the audio endpoint below.

If your temporary storage is on a shared filesystem, set `TMPDIR` to a local
directory with room for the service environment. This avoids cleanup errors
when another process still has a shared library open.

## Try one recording

In another terminal, wait for `/v1/models` to list `fun-asr-nano`, then send the
[English sample](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/ed5c98c5b042d340472622e03ae56e40ff752bb2/example).

```bash
base=http://127.0.0.1:18417/v1
curl -fsS "$base/models"
curl -fL 'https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/resolve/ed5c98c5b042d340472622e03ae56e40ff752bb2/example/en.mp3' -o nano-en.mp3
curl -fsS "$base/audio/transcriptions" \
    -F model=fun-asr-nano -F response_format=json -F file=@nano-en.mp3
```

The sample returned this JSON on CPU.

```json
{"text":"The tribal chieftain called for the boy, and presented him with fifty pieces of gold."}
```

For your own recording, replace `@nano-en.mp3` with `@recording.wav`. To set
the language explicitly, add `-F language=en`, `-F language=zh` or
`-F language=ja`. Stop the service with Ctrl+C. If installation cannot find
`torch==2.10.0+cpu`, check that both wheels are in `$UV_FIND_LINKS` in the
terminal that starts the server.
