# Regression tests

Run each runtime tool on a fixed clip (`sample.wav`, ~6 s) and diff the output against
the frozen golden in `golden/`. Catches regressions in the ggml graphs, the FSMN-VAD
state machine, the CIF predictor and CTC decode.

## Run
```bash
# from runtime/llama.cpp/, after building (cmake --build build):
./tests/run_regression.sh              # VAD (tiny model auto-fetched) + any tool whose GGUF is already local
RUN_FULL=1 ./tests/run_regression.sh   # also download the ASR GGUFs from Hugging Face and test every tool
ALIGN_PYTHON=1 ./tests/run_regression.sh  # additionally align --stream VAD boundaries with
                                         # python DynamicStreamingVAD (needs funasr + torch)
```
`BIN_DIR` / `MODELS_DIR` override where binaries and GGUFs are found. Exit code is
non-zero if any test fails; tools with no binary or no model are skipped.

## Token timestamps

From the repository root, run the C++17 alignment and Python export tests
with `python -m unittest discover -s tests -p test_gguf_timestamps.py`.
The recording tests also need the [standalone build and timing weights](../README.md#token-timestamps).
To include them, point to the directory with the encoder, Q8_0 decoder,
CTC head and FSMN-VAD:

```bash
NANO_TIMESTAMPS_CLI=runtime/llama.cpp/build/bin/llama-funasr-cli \
NANO_TIMESTAMPS_DIR=runtime/llama.cpp/gguf \
python -m unittest discover -s tests -p test_gguf_timestamps.py -v
```

The tests compare plain text and timed JSON, check the first token against
the sample recording and use a second copy after three seconds of silence
to catch timestamps that restart at zero. They also check incompatible weights
and reject timing in streaming mode.

## Streaming (llama-funasr-cli --stream)

`nano-stream` feeds `sample.wav` as raw s16le PCM (60ms chunks via `wav2pcm.py`) into
`llama-funasr-cli --stream` and checks `READY`, preview delivery, the exact `LOCKED` text
and `DONE` against `golden/nano-stream.txt`. Pending previews can be replaced
while the decoder is busy, so their number and wording vary. Only consecutive
nonempty previews are collapsed. The `nano-stream-final` check also verifies that the locked text,
concatenated, equals the offline transcript (`golden/nano.txt`).

`align_streaming_vad.py` cross-checks the streamed segment boundaries against FunASR's
python `DynamicStreamingVAD` (the wrapper used by `serve_realtime_ws.py`) within 100ms,
mirroring the realtime websocket server contract. It requires the `funasr` python package
and torch (CPU is fine) and only runs under `ALIGN_PYTHON=1`.

## Golden
Captured on Linux x86-64 (the reference platform) with the f16 GGUFs published at
`FunAudioLLM/*-GGUF`. Update a golden file only with a deliberate, reviewed output change.
