# Fun-ASR-Nano with Transformers

Transcribe Chinese, English or Japanese with the native Hugging Face processor
and generation API. No FunASR toolkit, repository-local `model.py`, or remote
Python code is needed. The first model load downloads about 1.66 GB of weights.

[Online demo](https://huggingface.co/spaces/FunAudioLLM/Fun-ASR-Nano) ·
[Notebook](../colab/fun_asr_nano_transformers.ipynb) ·
[中文指南](https://www.funasr.com/docs/native-transformers.html)

## First transcript

Clone the **QwenAudio/Fun-ASR code repository**, not a Hugging Face weight
repository. Run all commands below from this repository's root:

```bash
git clone https://github.com/QwenAudio/Fun-ASR.git
cd Fun-ASR
```

Already have matching torch and torchaudio builds? Start with the
`pip install -r` step to keep compatible packages. For a fresh Linux x86-64
CPU environment, run the full block. Keep your serving environment separate.

```bash
python3.12 -m venv .venv-native
. .venv-native/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
python -m pip install -r examples/transformers/requirements.txt
python -m pip check
python examples/transformers/transcribe.py
```

The default input is the pinned official English sample. A successful result
contains `text` and `reached_eos: true`. No access token is required for this
public checkpoint. The model itself also runs through the short, no-clone
[Python recipe](https://www.funasr.com/en/docs/native-transformers.html).

## Use the Transformers pipeline API

After the CPU installation above, this Python example also works without a
repository clone. Explicitly select **`any-to-any`**: it uses the native processor
and the checkpoint's structured transcription chat template.

<!-- native-example: pipeline -->
```python
from copy import deepcopy
import torch
from transformers import pipeline

torch.set_num_threads(4)
transcriber = pipeline(
    "any-to-any",
    model="FunAudioLLM/Fun-ASR-Nano-2512-hf",
    revision="d93b302ee7fd505e1b3576120fc142fc6f7820e1",
    device="cpu", dtype=torch.float32, trust_remote_code=False, token=False,
)
messages = [{"role": "user", "content": [
    {"type": "audio", "url": "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/resolve/272c57b82523ada6fd87095e955f8e29100979ab/example/en.mp3"},
    {"type": "language", "language": "英文"},
]}]
generation_config = deepcopy(transcriber.model.generation_config)
generation_config.update(max_new_tokens=128, do_sample=False, num_beams=1)
result = transcriber(
    text=messages, return_full_text=False,
    generate_kwargs={"generation_config": generation_config},
    processor_kwargs={"audio_kwargs": {"sampling_rate": 16000}},
)
print(result[0]["generated_text"])
```

For a local recording, replace the audio entry with
`{"type": "audio", "path": "recording.wav"}`. In this checkpoint's chat template,
the language field uses `中文`, `英文` or `日文`; the higher-level
`apply_transcription_request` helper additionally accepts ISO codes.
`return_full_text=False` excludes the input conversation from the generated text.

On Transformers 5.17.0, `pipeline("automatic-speech-recognition", ...)` is a
different processing path: our pinned-checkpoint test fails with a floating-point
token-index error. Do not replace `any-to-any` with that task or rely on automatic
task inference. The example above was checked on the public English sample with
CPU float32; it is not a pipeline GPU/batching, accuracy or capacity evaluation.
The 128-token limit is for this short sample, not a completeness guarantee. Use
the CLI below for explicit audio limits and EOS diagnostics.

## Your recordings and batches

```bash
python examples/transformers/transcribe.py recording.wav --language zh --keywords 开放时间
python examples/transformers/transcribe.py "voice memo.m4a" --language en
python examples/transformers/transcribe.py examples/reading.mp4 --language en
python examples/transformers/transcribe.py chinese.wav english.wav --language zh en
python examples/transformers/transcribe.py english.wav --language en --prompt 'A conversation about opening hours.'
```

Put **all recordings before** `--keywords`, which takes every following word
until the next option or `--`. To transcribe two clips with the same hint, use
`python examples/transformers/transcribe.py first.wav second.wav --keywords London`.
If a keyword is also the name of a local audio file, put `--` before all inputs,
as in `python examples/transformers/transcribe.py --keywords second.wav -- first.wav`.
Only `first.wav` is transcribed in this last command.

For M4A phone recordings, MP4 or MOV, put `ffmpeg` on PATH. The CLI and
[notebook](../colab/fun_asr_nano_transformers.ipynb) decode the first audio
track to mono 16 kHz float32 in memory. WAV and MP3 use SoundFile without
FFmpeg, average channels to mono and resample with `soxr_hq` when needed.

Original files stay unchanged. The CLI accepts 1–4 files and rejects batches
over 60 decoded seconds. Split longer recordings before transcription or
choose a [serving recipe](https://www.funasr.com/en/deploy/).

Output order matches input order. One language applies to all files, or give one
per file. `keywords` and `prompt` are hints, not enforced vocabulary. Missing EOS
or empty text produces a nonzero exit after printing the diagnostic result.
EOS is a generation boundary, not proof that every word was recognized.

### Check for missed speech after a long pause

If the transcript stops after the first sentence, listen beyond the pause.
A decoder can emit EOS while later speech is still missing. Compare the
ordinary result with a second run on the same file.

```bash
python examples/transformers/transcribe.py recording.wav --language zh
python examples/transformers/transcribe.py recording.wav --language zh --split-on-silence
```

The second command checks 20 ms frames. It splits on internal gaps of at
least two seconds below −45 dBFS RMS and keeps up to 300 ms of context
around each group. With a single group it decodes the original clip.
It processes groups separately in order, so this can be slower. The same
60-second total applies **before** splitting. The token limit applies to
each group. The prompt and keywords are reused.

The output keeps one result per file. Its `text` joins segments with line
breaks. Check each `segments` entry against the recording using `start_seconds`
and `end_seconds`. These times describe the audio sent to the model.
An empty segment, missing EOS or no audio above the threshold gives a
nonzero exit. A fixed threshold can miss quiet voices or fail to separate
speech with background music. Keep the original recording for comparison.

#### Try it with two public clips

Save [the welcome message](https://www.funasr.com/assets/audio/speech-sample.a1bd32dc7849.wav)
as `welcome.wav` and [the housing question](https://www.funasr.com/assets/audio/gguf-sample.ea03e1f473ad.wav)
as `question.wav` in an empty directory. Run this Python snippet there.
It puts the question between two copies of the welcome message.

```python
import numpy as np
import soundfile as sf

recording = np.zeros(30 * 16000, dtype="int16")
for second, name in [(0, "welcome.wav"), (12, "question.wav"), (24, "welcome.wav")]:
    samples, rate = sf.read(name, dtype="int16")
    assert rate == 16000 and samples.ndim == 1
    start = second * rate
    recording[start:start + len(samples)] = samples
sf.write("recording.wav", recording, 16000, subtype="PCM_16")
```

Pass the path to `recording.wav` to both commands above. On CPU with the
pinned checkpoint and float32, a whole-file run returned only the greeting
and reached EOS. The split run produced three segments, including the
question about 滨海新区 and the repeated greeting. Check for the second
greeting even if it matches the first. This example tests coverage of
the three parts. Different recordings can benefit from keeping the context
of the entire clip.

## CUDA: an isolated, tested recipe

For an existing CUDA environment with matching torch and torchaudio builds,
start at the `pip install -r` step. For a fresh environment, choose the wheel
index for your driver. The example below uses CUDA 12.8.

The original checks used Linux x86-64, Python 3.12, an NVIDIA H100 80 GB,
driver **550.127.08**, PyTorch/torchaudio **2.11.0+cu128** and Transformers
**5.17.0**. The commands can install newer packages. Validate your combination
before deployment.

```bash
python3.12 -m venv .venv-native-gpu
. .venv-native-gpu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchaudio
python -m pip install -r examples/transformers/requirements-gpu.txt
python -m pip check
python examples/transformers/transcribe.py --device cuda --dtype float32
python examples/transformers/transcribe.py chinese.wav english.wav --language zh en --device cuda --dtype bfloat16
```

The last command uses your local files. Without device flags, the CLI still uses
CPU float32. CUDA requests fail if CUDA is unavailable; they never silently fall
back to CPU. BF16 also requires device support. Model weights and processor
tensors are moved to the selected device without converting integer token IDs
to a floating dtype. JSON output records the actual device, dtype and versions.

On 2026-09-10, both float32 and BF16 passed English, Chinese, Chinese with
keywords, and padded Chinese/English batch inference using the pinned public
samples. Outputs were nonempty and reached EOS. The Chinese sample still
transcribed `开放时间` as `开饭时间`, including with the keyword hint; these checks
do not establish accuracy or keyword benefit. They are not throughput, minimum
VRAM or concurrency benchmarks. Float16 and other accelerators were not tested.

Transformers emitted an attention-implementation warning in this environment.
Successful inference does not verify the attention kernel of every component;
this recipe makes no Flash Attention or all-SDPA performance claim. The online
demo and notebook linked above do not imply a verified hosted GPU environment.

## Select a backend, not just a suffix

| Need | Artifact and entry point |
| --- | --- |
| Native Transformers | `FunAudioLLM/Fun-ASR-Nano-2512-hf`, `AutoProcessor` + `AutoModelForSpeechSeq2Seq` |
| FunASR pipelines and existing services | `FunAudioLLM/Fun-ASR-Nano-2512`, `funasr.AutoModel` |
| Native vLLM serving | `FunAudioLLM/Fun-ASR-Nano-2512-vllm`, [native vLLM guide](https://www.funasr.com/en/docs/official-native-vllm.html) |
| C++ / edge | Converted GGUF, [llama.cpp guide](https://www.funasr.com/en/llama-cpp.html) |

The native `-hf` export produces transcription text. It does not add word
timestamps, speaker identities, a streaming protocol or an HTTP server. The
31-language MLT checkpoint is a separate model, not an alternate name for this
zh/en/ja export. The CUDA recipe above covers the stated functional cases only;
attention kernels and serving throughput require separate hardware evaluation.

## Verification

Transformers **5.17.0** is a released package containing `fun_asr_nano`.
The examples pin native checkpoint revision
`d93b302ee7fd505e1b3576120fc142fc6f7820e1` and set
`trust_remote_code=False`. Chinese/English public-sample inference, keywords
and padded batching were functionally exercised on CPU on 2026-09-09; these
checks are not CER/WER or capacity evaluation.

[Upstream model documentation](https://huggingface.co/docs/transformers/v5.17.0/en/model_doc/fun_asr_nano)
and [model card](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf)
describe the native interface. Keep the runtime, model revision and raw output
with your own evaluation. Never publish private recordings in a bug report.
