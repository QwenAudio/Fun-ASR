# Fun-ASR-Nano on llama.cpp / GGUF

Run **Fun-ASR-Nano** entirely on the [llama.cpp](https://github.com/ggml-org/llama.cpp)
/ ggml stack — **CPU, edge, a single binary, no Python at runtime**. This is to
Fun-ASR what [whisper.cpp](https://github.com/ggml-org/whisper.cpp) is to Whisper.

## Why this exists

Fun-ASR-Nano normally runs on PyTorch / vLLM (GPU). That is great for a server
serving many requests, but it cannot run where there is no GPU and no Python.
This runtime ports the model to **ggml + GGUF**, so Fun-ASR-Nano can run:

- on a laptop / phone / Raspberry Pi / edge box, offline, CPU-only;
- embedded directly into a C/C++ application (one static binary);
- with quantized weights (Q8 / Q4), shrinking the model to ~1.3 GB total.

| | vLLM (existing) | this runtime (llama.cpp) |
|---|---|---|
| target | GPU server, high QPS | CPU / edge / embedded |
| deps | Python + CUDA + PyTorch | none (C/C++ single binary) |
| weights | HF fp16/bf16 | GGUF, quantized |
| best for | online service, batch | offline, on-device |

## Architecture

Fun-ASR-Nano = **SenseVoice SAN-M encoder (70 layers) + adaptor + Qwen3-0.6B LLM**.
The whole pipeline runs in C++:

```
 audio.wav (16k mono)
      │  kaldi 80-mel fbank + LFR            (C++)
      ▼
   features [T, 560]
      │  SAN-M encoder + adaptor             (ggml)   ── funasr-encoder.gguf
      ▼
   audio embeds [T', 1024]
      │  keep first fake_token_len frames (low-frame-rate)
      ▼
 [ prefix tokens | audio embeds | suffix tokens ]
      │  Qwen3-0.6B, embeds injected via llama_decode (llava/mtmd style)  ── qwen3-0.6b.gguf
      ▼
   transcription
```

The audio embeddings are fed into the LLM through `llama_decode`'s embedding-input
path — exactly how llava/mtmd inject vision embeddings.

## First CPU transcript

Transcribe a [six-second Mandarin recording](tests/sample.wav) on **Linux x86-64**. This uses the [v0.2.6 Linux x64 CPU package](https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.6), a 469 MB encoder and an 805 MB Q8 decoder. The recording stays local. You can run the example without a GPU, Python or a source checkout.

在 Linux x86-64 上用 CPU 转写[六秒普通话样本](tests/sample.wav)。首次下载约 1.28 GB，之后可离线运行。只需 Bash、curl、tar 和 sha256sum。选择下方指定的通用 CPU 包，其中包含 `llama-funasr-cli`。

Paste this block into Bash in a writable directory. It creates a new `nano-cpu` folder, verifies all four downloads with `sha256sum` and runs the transcription. If the folder already exists, use the offline command below or start from another directory.

在可写目录里用 Bash 执行下方命令。它会新建 `nano-cpu` 目录，校验四个文件并开始转写。如果该目录已存在，可使用下方的离线命令，或换一个目录重新下载。

```bash
(
  set -eu
  mkdir nano-cpu
  cd nano-cpu
  release=https://github.com/modelscope/FunASR/releases/download/runtime-llamacpp-v0.2.6
  weights=https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/46e849502a867080d66d351b8dfb1018b607e509
  source_url=https://raw.githubusercontent.com/QwenAudio/Fun-ASR/815f5568112bae7acd0675115f41203a636d8288
  curl -fL --retry 2 -o runtime.tar.gz "$release/funasr-llamacpp-linux-x64.tar.gz"
  curl -fL --retry 2 -o sample.wav "$source_url/runtime/llama.cpp/tests/sample.wav"
  for file in funasr-encoder-f16.gguf qwen3-0.6b-q8_0.gguf
  do
    curl -fL --retry 2 -o "$file" "$weights/$file?download=true"
  done
  sha256sum -c - <<'SUMS'
779967de1c528c2be966bcc47f246e7d3e6fcdb748d9491263062f4120f35e52  runtime.tar.gz
ea03e1f473ad1618a03da3327a545369cb8f6f06cb0f4115535e5a866167d47e  sample.wav
f92f91d01a24fbed6c863495b2ee8c6a6788144a02858b75743f0946668de8a2  funasr-encoder-f16.gguf
819f385dc0e035dccc3d9e7edaf6b7b044b8ba7ace63cbcbf84c7e397eecbf27  qwen3-0.6b-q8_0.gguf
SUMS
  tar --no-same-owner -xzf runtime.tar.gz ./llama-funasr-cli
  ./llama-funasr-cli --enc funasr-encoder-f16.gguf -m qwen3-0.6b-q8_0.gguf -a sample.wav
)
```

Compare the text with the [reference transcript](tests/golden/nano.txt). 这段录音的参考转写是 **我想问我在滨海新区有房**。

To run offline from the same parent directory, use the command below. To try your own short recording, replace `sample.wav` with the full path to a 16 kHz mono WAV file.

回到创建 `nano-cpu` 的目录，运行下方命令即可离线转写。要试自己的短录音，把 `sample.wav` 换成 16 kHz 单声道 WAV 文件的绝对路径。

```bash
(cd nano-cpu && ./llama-funasr-cli --enc funasr-encoder-f16.gguf -m qwen3-0.6b-q8_0.gguf -a sample.wav)
```

## Long recordings and alternate weights

For longer recordings, use [FSMN-VAD](https://huggingface.co/FunAudioLLM/fsmn-vad-GGUF) to split speech into segments. Download `fsmn-vad.gguf` into `nano-cpu` and add `--vad fsmn-vad.gguf` to the command inside the parentheses. For example, if you have the Hugging Face CLI installed, run this in the parent directory.

```bash
hf download FunAudioLLM/fsmn-vad-GGUF fsmn-vad.gguf --local-dir nano-cpu
```

The [Nano GGUF repository](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF) also offers other decoder sizes. To get the encoder, one decoder and FSMN-VAD with the Hugging Face CLI, run this from the repository root.

```bash
bash runtime/llama.cpp/download-funasr-model.sh nano ./gguf q8_0
llama-funasr-cli --enc ./gguf/funasr-encoder-f16.gguf -m ./gguf/qwen3-0.6b-q8_0.gguf --vad ./gguf/fsmn-vad.gguf -a runtime/llama.cpp/tests/sample.wav
```

Use the path to your executable if `llama-funasr-cli` is outside your PATH. For a smaller decoder, replace `q8_0` in both commands with `q4km` or `q5km`. Omitting the last download argument or passing `all` keeps the original behavior and fetches every precision.

To convert the encoder yourself, run `python convert-funasr-to-gguf.py nano-encoder --wtype f16` from `runtime/llama.cpp`. This checkout also includes the FSMN-VAD exporter. For Paraformer or SenseVoice, use the [full FunASR runtime](https://github.com/modelscope/FunASR/tree/main/runtime/llama.cpp).

### Download from ModelScope

For ModelScope, install the [ModelScope CLI](https://github.com/modelscope/modelscope)
with `python -m pip install -U modelscope` and add `--hub modelscope` before
the model name. This selects the same source for speech recognition and VAD.
The files available on each hub can differ. Use Q8 or F16 for SenseVoice and
Paraformer, and Q8_0 or Q4_K_M for Nano on ModelScope.

```bash
# From the Fun-ASR repository root
bash runtime/llama.cpp/download-funasr-model.sh --hub modelscope nano ./gguf q8_0
```

国内用户可选用上面的 ModelScope 命令。同一次下载会取回编码器、Q8 解码器及 VAD。
将转写命令中的三个模型路径指向 `./gguf` 即可。省略 `--hub` 仍使用 Hugging Face。

## Build (standalone, CI-friendly)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release      # fetches pinned llama.cpp; static, self-contained
cmake --build build -j                          # -> build/bin/llama-funasr-*
```

## Token timestamps

Build the standalone CLI above **from this checkout** in `runtime/llama.cpp`.
The v0.2.6 download in [First CPU transcript](#first-cpu-transcript) predates this
option. Keep your Nano encoder and decoder. For file timestamps, add the
[77 MiB CTC weights](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF/tree/main/timestamps)
([ModelScope mirror](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF/files)).
The CTC head uses the same encoder pass as transcription. There is no Python
dependency at inference time.

```bash
# From runtime/llama.cpp. Skip the first line if you have these files in ./gguf.
bash download-funasr-model.sh nano ./gguf q8_0
curl -fL --retry 2 -o gguf/funasr-ctc-f16.gguf https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/main/timestamps/funasr-ctc-f16.gguf
echo '6d6cfdf0a1deaa84e753e9c6683ee602bd2dc20f403eff803ff660ede11f4d1f  gguf/funasr-ctc-f16.gguf' | sha256sum -c - &&
build/bin/llama-funasr-cli --enc gguf/funasr-encoder-f16.gguf -m gguf/qwen3-0.6b-q8_0.gguf \
  --timestamps gguf/funasr-ctc-f16.gguf -a tests/sample.wav > transcript.json
```

For ModelScope, add `--hub modelscope` before `nano` and use
[this download](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/master/timestamps/funasr-ctc-f16.gguf)
in the curl command. On macOS, use `shasum -a 256 -c -` for the checksum.

The sample reads **我想问我在滨海新区有房**. In the JSON object, `text` holds
the transcript and `timestamps` holds entries like
`{"token":"滨","start_time":4.140,"end_time":4.200}`. Times are in seconds
from the start of the file. Join the tokens without a separator to recover
the text. A token may include several characters or a leading space.

- For interviews, add `--vad gguf/fsmn-vad.gguf` to keep pauses on the original
  timeline. A fixed `--chunk 30` also works, but may split a word. Each window
  must fit within 60 seconds. Alignment can only locate text the decoder produced.
- CTC uses a 60 ms frame grid. Many labels occupy a single frame. These are
  approximate anchors for editing, not speech durations or confidence scores.
  Group tokens into readable cues and check the audio before exporting subtitles.
- This path targets **Fun-ASR-Nano-2512** file input. It does not support MLT or
  `--stream`. Omit `--timestamps` for plain text. A mismatched head or an
  impossible alignment returns a nonzero exit status without a partial JSON result.

To build the optional GGUF yourself, use the
[original Nano checkpoint](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/20f42c348597488bb9f5a11f1bae073b6b14a440)
with trained CTC tensors. Put `model.pt` and `multilingual.tiktoken` in the
same folder. The following assumes a default standalone CMake build.

```bash
python -m pip install torch ./build/_deps/llama-src/gguf-py
python export_ctc_gguf.py /path/to/Fun-ASR-Nano-2512 --out gguf/funasr-ctc-f16.gguf
```

## Quickstart

**1. Build** with the same llama.cpp revision as the standalone build.
Newer revisions can change the sampler API used by `funasr-cli`.

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 8086439a4cea94c71a5dfb8fe4ad1546aebd640f
cp -r /path/to/runtime/llama.cpp/funasr-common examples/   # shared audio loader (miniaudio); each example CMake adds ../funasr-common
cp -r /path/to/runtime/llama.cpp/funasr-cli examples/
echo 'add_subdirectory(funasr-cli)' >> examples/CMakeLists.txt
cmake -B build -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build build -j --target llama-funasr-cli
```

**2. Convert weights to GGUF** (one-time). Stay in the llama.cpp checkout
from step 1. Install its conversion requirements and set `model` to your
local `FunAudioLLM/Fun-ASR-Nano-2512` snapshot. Its `Qwen3-0.6B` directory
contains the configuration and tokenizer. Extract the decoder weights from
`model.pt` into a new directory alongside copies of those files.

```bash
model=/path/to/Fun-ASR-Nano-2512
python - "$model" <<'PY'
import shutil
import sys
from pathlib import Path

import torch

model = Path(sys.argv[1])
state = torch.load(model / "model.pt", map_location="cpu", weights_only=True)
decoder = {k.removeprefix("llm."): v for k, v in state.items() if k.startswith("llm.")}
shutil.copytree(model / "Qwen3-0.6B", "nano-decoder")
torch.save(decoder, "nano-decoder/pytorch_model.bin")
PY
python convert_hf_to_gguf.py nano-decoder \
    --outfile qwen3-0.6b-f32.gguf --outtype f32
cmake --build build --target llama-quantize
build/bin/llama-quantize qwen3-0.6b-f32.gguf qwen3-0.6b-q8_0.gguf Q8_0   # smaller, recommended

# audio half — SenseVoice encoder + adaptor
python /path/to/runtime/llama.cpp/export_encoder_gguf.py \
    --model_pt "$model/model.pt" --out funasr-encoder.gguf              # f32, 935 MB
python /path/to/runtime/llama.cpp/export_encoder_gguf.py \
    --model_pt "$model/model.pt" --out funasr-encoder-f16.gguf --wtype f16   # 469 MB
```

**3. Transcribe:**
```bash
build/bin/llama-funasr-cli \
    --enc funasr-encoder.gguf -m qwen3-0.6b-q8_0.gguf \
    -a audio.wav --chunk 15
```
Expected output (one of the benchmark clips):
```
我想问我在滨海新区有房我一直没有照顾孩子但是我想要抚养权...你觉得这是正常的想法吗
[done] 7.40s ; chunk=15s
```

**Long audio — built-in FSMN-VAD (recommended, no Python front end):**
```bash
python runtime/llama.cpp/export_vad_gguf.py \
    --model_pt <fsmn-vad>/model.pt --mvn <fsmn-vad>/am.mvn --out fsmn-vad.gguf
build/bin/llama-funasr-cli --enc funasr-encoder.gguf -m qwen3-0.6b-q8_0.gguf \
    -a long.wav --vad fsmn-vad.gguf            # segments internally (replaces --chunk)
```
`--vad` runs a native ggml FSMN-VAD inside the binary (segment boundaries within ~10 ms
of the PyTorch front end) and decodes each speech segment — closing the fixed-window gap
(full-184 micro-CER **8.30**, vs 9.5 % with `--chunk 15`). See [BENCHMARKS.md](BENCHMARKS.md).

**Realtime streaming (`--stream`, mirrors `serve_realtime_ws.py`):**
```bash
cat audio.pcm | build/bin/llama-funasr-cli \
    --enc funasr-encoder.gguf -m qwen3-0.6b-q8_0.gguf --vad fsmn-vad.gguf --stream
```
stdin takes raw 16 kHz mono s16le PCM; the encoder/LLM/VAD load once and stay resident.
stdout is a line protocol: `LOCKED <text>` when the streaming VAD confirms a segment
(irreversible, decoded once), `PARTIAL <text>` refreshes of the in-progress segment,
`DONE` after EOF flushes the trailing speech. Cadence and budgets follow the python
`RealtimeASRSession` (first decode at 480 ms, then every 960 ms of audio; 15 s partial
window cap; 200/512-token budgets for partial/locked decodes; DynamicStreamingVAD
silence schedule). Segment boundaries align with `DynamicStreamingVAD` (see
`tests/align_streaming_vad.py`), and `--lang <language>` maps to the
`语音转写成<language>：` prompt variant.

## Models & sizes

| file | dtype | size |
|---|---|---|
| funasr-encoder.gguf | f32 | 935 MB |
| funasr-encoder-f16.gguf | f16 (matmul weights) | 469 MB |
| qwen3-0.6b-f32.gguf | f32 | 3.0 GB |
| qwen3-0.6b-q8_0.gguf | Q8_0 | 805 MB |
| qwen3-0.6b-q4km.gguf | Q4_K_M | 484 MB |

Fully-quantized config (f16 encoder + Q8 LLM) ≈ **1.3 GB**, edge-friendly.

## Accuracy & validation

Validated against the PyTorch reference on the 184-file benchmark:

- **Encoder + adaptor (ggml) vs PyTorch:** cosine **1.000000**, max_abs_diff **5e-3** (f32).
- **kaldi fbank (C++) vs torchaudio:** cosine **1.000000**.
- **End-to-end CER, identical conditions (f32 LLM, 15 s chunking):**
  C++ macro 17.41% / micro 11.68%  vs  PyTorch macro 17.42% / micro 11.70%
  → aggregate CER matches to **0.02%**; the port is faithful.
- Best practical config (Q8 LLM + 15 s chunking): **micro-CER 9.51%** (production
  VAD-segmented reference is ~8.2%; the gap is fixed-window vs VAD, not the port).

## Tips & gotchas

- **Use `--vad fsmn-vad.gguf`** for long audio (built-in FSMN-VAD, best CER); `--chunk 15`
  is the simpler fixed-window fallback. Decoding a whole 60 s clip in one segment is
  out-of-distribution and makes greedy decoding loop; VAD/chunking fix it
  (micro-CER 29% → 8.3% with VAD, 9.5% with 15 s windows).
- **Low-frame-rate truncation** is required: only the first `fake_token_len`
  adaptor frames are real audio tokens. The CLI does this automatically; feeding
  all frames makes the LLM repeat.
- **Use bf16/fp32, avoid fp16 for the audio path** — the adaptor output has large
  magnitude (std ≈ 28, |max| ≈ 1187); fp16 can overflow. The GGUFs here are f32/f16
  weights with f32 activations, which is safe.
- **WAV input** currently assumes 16 kHz mono PCM16. Resample first if needed.
- Q8 quantization slightly *helps* greedy stability (quant noise regularizes away
  from repetition loops), so Q8 is a good default.

## Implementation notes

- FSMN depthwise memory is an exact f32 shift-accumulate (avoids the F16-only,
  upstream-flagged `ggml_conv_1d_dw`).
- LayerNorm eps = 1e-5; sinusoidal position encoding depth = input feature dim (560),
  positions start at 1; encoder input pre-scaled by sqrt(512).
- Prompt is fed as tokens via `llama_tokenize(parse_special=true)` (prefix = 18
  tokens, matching the HF tokenizer), so no Python embedding table is needed.

## Files
```
funasr-cli/        integrated binary: WAV → transcription
funasr-encoder/    encoder+adaptor only (ggml) — validation/debugging
funasr-embd/       LLM decode from precomputed embeds — validation/debugging
export_encoder_gguf.py   export the audio encoder + adaptor to GGUF
funasr-vad/        built-in FSMN-VAD tool + --vad library (funasr-common/funasr_vad.h)
export_vad_gguf.py export the FSMN-VAD encoder + CMVN to GGUF
```

## Roadmap
- ✅ **Built-in FSMN-VAD segmentation** (`--vad`, native ggml) — done; bare binary 8.30 micro-CER.
- Arbitrary WAV formats / resampling; encoder Q8 quantization; single packaged GGUF.

## Further reading

See [DESIGN.md](DESIGN.md) for the full system design — architecture, the shared SAN-M encoder, GGUF weight format, numerical-fidelity and validation methodology, design trade-offs, and gotchas.
