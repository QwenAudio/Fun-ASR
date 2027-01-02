# Fun-ASR

「[简体中文](README_zh.md)」|「English」|「[日本語](README_ja.md)」|「[한국어](README_ko.md)」|「[Tiếng Việt](README_vi.md)」

Fun-ASR is a family of speech recognition models from Tongyi Lab. Use **Nano** for Chinese (including Cantonese), English or Japanese. Choose **MLT-Nano** for 31 languages, including Korean, [Arabic](docs/arabic.md) and Vietnamese.

[Play the English example](https://funaudiollm-fun-asr-nano.hf.space/?demo=nano-en) and click **Transcribe**. Listen for “fifty pieces of gold” at the end. Try the same clip with [MLT-Nano](https://funaudiollm-fun-asr-nano.hf.space/?demo=mlt-en) or [SenseVoiceSmall](https://funaudiollm-fun-asr-nano.hf.space/?demo=sensevoice-en), or switch to [Korean](https://funaudiollm-fun-asr-nano.hf.space/?demo=mlt-ko). No upload is needed.

<details>
<summary>Transcribe a short clip locally on CPU · no repository checkout</summary>

Use the current FunASR package and matching PyTorch and torchaudio builds. The first run downloads about 2 GB. Audio stays on your computer.

```bash
python -m pip install torch torchaudio funasr
```

```python
from funasr import AutoModel

model = AutoModel(
    model="FunAudioLLM/Fun-ASR-Nano-2512", hub="hf", device="cpu",
    trust_remote_code=False, disable_update=True,
)
clip = f"{model.model_path}/example/en.mp3"
result = model.generate(
    input=clip, language="英文",
    llm_kwargs={"do_sample": False},
)
print(result[0]["text"])
```

For your own recording, replace the `clip` value with `"my recording.wav"`. Omit `language` for automatic detection within this checkpoint. Use `hub="ms"` to download from ModelScope.

</details>

[Dictate into a desktop app with Handy](https://github.com/modelscope/FunASR/blob/main/docs/community_projects.md#handy) · Select **Fun-ASR Nano** for English, Mandarin or Japanese. For Cantonese, Korean or Arabic, choose **Fun-ASR Nano Multilingual**. No Python required.

**[Windows 10/11 x64 · Offline subtitles without Python](https://www.funasr.com/en/deploy/llama-cpp.html#windows-subtitles)**. The app includes **SenseVoiceSmall Q8**. Verify the ZIP’s SHA-256, extract everything and open `FunASR.exe`. Drop in a WAV, MP3 or FLAC file and choose **Save SRT…**.

[Fun-ASR Nano on Windows (MP3 to SRT)](#windows-subtitles) · [Python subtitle export](examples/README.md#local-subtitles) · [31 languages to SRT on CPU](https://www.funasr.com/en/docs/command-line.html#multilingual-transcription-on-cpu)

<div align="center">
<img src="images/funasr-v2.png">
</div>

<div align="center">
<h4>
<a href="https://www.funasr.com/en/"> Homepage </a>
｜<a href="#core-features"> Core Features </a>
｜<a href="#performance-evaluation"> Performance Evaluation </a>
｜<a href="#environment-setup"> Environment Setup </a>
｜<a href="#usage-tutorial"> Usage Tutorial </a>

</h4>

Model repositories: **Fun-ASR-Nano** ([ModelScope](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512), [HF / Transformers](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf) · [HF / FunASR](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512)) · **Fun-ASR-MLT-Nano** ([ModelScope](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-MLT-Nano-2512), [Hugging Face](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512))


[ModelScope demo](https://modelscope.cn/studios/FunAudioLLM/Fun-ASR-Nano) — The default **Fun-ASR-Nano** supports Chinese (including Cantonese), English and Japanese. SenseVoiceSmall is also available.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/colab/fun_asr_nano_transformers.ipynb)

[Fine-tune Nano on a Colab CPU](https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/ms_swift/quickstart.ipynb). Listen to two clips, compare the transcripts before and after training, and download the LoRA adapter.

[Runnable examples](examples/README.md) cover quickstart inference, direct inference, speaker diarization, vLLM batch inference, and the streaming SDK.

[Serve the transcription API on CPU with BentoML or OpenLLM](examples/bentoml/)

[Show live captions on a projector or in OBS](docs/realtime_demo_en.md#show-captions-on-a-second-screen). Rehearse offline with one HTML file.

[Turn a video or phone recording into subtitles](docs/realtime_demo_en.md#from-a-phone-recording-or-video-to-subtitles) · [Try a nine-second clip offline](examples/README.md#media-example)

[Save a WebSocket transcript as SRT, WebVTT or JSON](docs/realtime_demo_en.md) and jump to clips in the original recording.

</div>

|                                                                           Model Name                                                                            |                                                                                                                                                                                                       Task Details                                                                                                                                                                                                       |         Training Data          | Parameters |
| :-------------------------------------------------------------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: | :----------------------------: | :--------: |
|       Fun-ASR-Nano <br> ([⭐](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512) [HF / Transformers](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf) · [HF / FunASR](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512))       | Speech recognition supports Chinese, English, and Japanese. Chinese includes support for 7 dialects (Wu, Cantonese, Min, Hakka, Gan, Xiang, Jin) and 26 regional accents (Henan, Shanxi, Hubei, Sichuan, Chongqing, Yunnan, Guizhou, Guangdong, Guangxi and more than 20 other regions). English and Japanese cover multiple regional accents. Additional features include lyric recognition and rap speech recognition. |   Tens of millions of hours    |    800M    |
| Fun-ASR-MLT-Nano <br> ([⭐](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-MLT-Nano-2512) [🤗](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512)) | Speech recognition supports Chinese, English, Cantonese, Japanese, Korean, Vietnamese, Indonesian, Thai, Malay, Filipino, Arabic, Hindi, Bulgarian, Croatian, Czech, Danish, Dutch, Estonian, Finnish, Greek, Hungarian, Irish, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Slovak, Slovenian, and Swedish: 31 languages in total. | Hundreds of thousands of hours |    800M    |

<a name="What's News"></a>

# What's New 🔥

- **MOSS-Transcribe-Diarize** is a third-party OpenMOSS model for offline long-form transcription, timestamps, and anonymous speaker labels, with FunASR service, Docker, Kubernetes, vLLM, SGLang, LocalAI, and FunClip deployment paths. [Deploy MOSS ->](https://www.funasr.com/deploy/moss-transcribe-diarize.html)
- **Production deployment** covers realtime WebSocket serving, native vLLM batch/streaming paths, and verified llama.cpp / GGUF packages for Linux, macOS, and Windows. [Runtime v0.2.6 ->](https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.6) · [vLLM guide ->](docs/vllm_guide.md)

# Native Transformers quickstart

Use Transformers 5.17.0 or later. The command keeps compatible packages already installed. Use matching torch and torchaudio builds for your hardware. No toolkit installation or remote Python code is needed. Base Nano supports Chinese, English and Japanese; the 31-language MLT checkpoint is separate.

```bash
python -m pip install "transformers>=5.17.0" torch torchaudio numpy librosa soundfile
```

[Full Python recipe](https://www.funasr.com/en/docs/native-transformers.html) · [Local audio, batches and keywords](examples/transformers/) · [Notebook](examples/colab/fun_asr_nano_transformers.ipynb) · [Space](https://huggingface.co/spaces/FunAudioLLM/Fun-ASR-Nano)

```python
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

torch.set_num_threads(4)
model_id = "FunAudioLLM/Fun-ASR-Nano-2512-hf"
revision = "d93b302ee7fd505e1b3576120fc142fc6f7820e1"
audio = "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/resolve/272c57b82523ada6fd87095e955f8e29100979ab/example/en.mp3"

processor = AutoProcessor.from_pretrained(
    model_id, revision=revision, trust_remote_code=False, token=False
)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id, revision=revision, trust_remote_code=False, token=False,
    dtype=torch.float32,
).to("cpu").eval()
inputs = processor.apply_transcription_request(
    audio=audio, language="en",
    processor_kwargs={
        "return_tensors": "pt",
        "audio_kwargs": {"sampling_rate": 16000},
        "text_kwargs": {"padding": True},
    },
)
with torch.inference_mode():
    generated = model.generate(**inputs, max_new_tokens=128, do_sample=False)
new_tokens = generated[:, inputs.input_ids.shape[1]:]
print(processor.batch_decode(new_tokens, skip_special_tokens=True)[0])
```

<a name="core-features"></a>

# Core Features 🎯

**Fun-ASR** focuses on high-precision speech recognition, checkpoint-specific multilingual support, and industry customization capabilities.

- **Far-field High-noise Recognition:** Deeply optimized for far-distance sound pickup and high-noise scenarios (such as conference rooms, in-vehicle environments, industrial sites, etc.), improving recognition accuracy to **93%**.
- **Chinese Dialects and Regional Accents:**
  - Supports **7 major dialects**: Wu, Cantonese, Min, Hakka, Gan, Xiang, Jin
  - Covers **26 regional accents**: including Henan, Shaanxi, Hubei, Sichuan, Chongqing, Yunnan, Guizhou, Guangdong, Guangxi and more than 20 other regions
- **Checkpoint-specific language coverage:** Fun-ASR-Nano supports Chinese, English, Japanese, and Chinese dialects and accents. Fun-ASR-MLT-Nano supports **31 languages**, with emphasis on East and Southeast Asian languages.
- **Music Background Lyric Recognition:** Enhanced speech recognition performance under music background interference, supporting accurate recognition of lyric content in songs.

<a name="environment-setup"></a>

# Environment Setup 🐍

The [FunASR Python toolkit](https://pypi.org/project/funasr/) and the model weights are separate downloads. For this source checkout, install the dependencies listed in [requirements.txt](requirements.txt).

```shell
git clone https://github.com/QwenAudio/Fun-ASR.git
cd Fun-ASR
pip install -r requirements.txt
```

<a name="usage-tutorial"></a>

# Capability boundaries

- [x] Native token timestamps
  > Use the current native `FunAudioLLM/Fun-ASR-Nano-2512` on [Hugging Face](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/ed5c98c5b042d340472622e03ae56e40ff752bb2) (`hub="hf"`) or [ModelScope](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512) (`hub="ms"`). Both copies contain all 86 trained CTC tensors. The `model.pt` SHA-256 is `81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499`.
  >
  > If `timestamps` is missing, download a fresh copy and use the current `model.py`. The older revision [`272c57b82523ada6fd87095e955f8e29100979ab`](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/272c57b82523ada6fd87095e955f8e29100979ab) (SHA-256 `55ae0d2fee369f0f11cce0795f6927934ad17cf11b278a7e56a51272074160bb`) supports transcription only. [#70](https://github.com/QwenAudio/Fun-ASR/issues/70) · [FunASR #3496](https://github.com/modelscope/FunASR/issues/3496)
- [ ] Checkpoint-native speaker diarization
  > Fun-ASR-Nano and Fun-ASR-MLT-Nano do not emit speaker labels by themselves. Compose them in FunASR with the separate `fsmn-vad` and `cam++` models, as shown below.
  > For one-pass anonymous diarization with transcription and timestamps, use the third-party OpenMOSS [MOSS-Transcribe-Diarize deployment guide](https://www.funasr.com/deploy/moss-transcribe-diarize.html). It is a separate model rather than a Fun-ASR-Nano checkpoint feature.
- [x] Model training

# Usage 🛠️

[Turn a short recording into subtitles on CPU](examples/README.md#local-subtitles) using the native Nano checkpoint. The command writes a new SRT, WebVTT or timed JSON file without a WebSocket server.

```bash
python examples/quickstart.py --device cpu --output sample.srt
```

<details>
<summary>Read timestamps on CPU with the bundled Japanese recording</summary>

Run from the repository root. Each row gives a token, its start and end in seconds, and an alignment score. Between spoken tokens, sentence punctuation has zero duration at the end of the preceding token. If speech goes missing after a pause, [try separate speech regions with `--vad`](examples/README.md#speech-after-a-pause). This example uses the native Nano checkpoint. MLT-Nano, Transformers and vLLM use separate packages.

```python
from funasr import AutoModel

model = AutoModel(
    model="FunAudioLLM/Fun-ASR-Nano-2512",
    hub="hf",
    trust_remote_code=True,
    remote_code="./model.py",
    device="cpu",
)
result = model.generate(
    input=[f"{model.model_path}/example/ja.mp3"], cache={}, batch_size=1, language="日文"
)
for item in result[0]["timestamps"]:
    print(item["token"], item["start_time"], item["end_time"], item["score"])
```

</details>

## Inference

### Run on CPU / edge — llama.cpp / GGUF (no GPU, no Python)

[Transcribe a six-second sample on Linux x86-64](runtime/llama.cpp/README.md#first-cpu-transcript) with Fun-ASR-Nano. The first run downloads and verifies the [CPU executable](https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.6), two [GGUF weights](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF) and the clip, about 1.28 GB in total. The [reference transcript](runtime/llama.cpp/tests/golden/nano.txt) is **我想问我在滨海新区有房**.

After setup, rerun offline from the directory containing `nano-cpu`. Replace `sample.wav` with an absolute path to try a short 16 kHz mono WAV of your own.

```bash
(cd nano-cpu && ./llama-funasr-cli --enc funasr-encoder-f16.gguf -m qwen3-0.6b-q8_0.gguf -a sample.wav)
```

[Get token times for an audio file](runtime/llama.cpp/README.md#token-timestamps) with a source build of the Nano CLI. Reuse the two models above and add the optional 77 MiB CTC file. The v0.2.6 binary only supports plain text here.

[Other platforms](https://www.funasr.com/llama-cpp.html) · [Long recordings](runtime/llama.cpp/README.md#long-recordings-and-alternate-weights) · [FSMN-VAD weights](https://huggingface.co/FunAudioLLM/fsmn-vad-GGUF) · [Build and benchmarks](runtime/llama.cpp/)

<a id="windows-subtitles"></a>
<details>
<summary>Fun-ASR Nano · MP3 to SRT from the Windows x64 command line</summary>

1. Extract the [FunASR v0.2.6 CPU package](https://github.com/modelscope/FunASR/releases/download/runtime-llamacpp-v0.2.6/funasr-llamacpp-windows-x64.zip) into an empty folder. Its `llama-funasr-cli.exe` supports `--srt`. The CLI built from this repository does not.
2. Save the [encoder](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/51dcf4922439c10e0c2e59bc99be8a343d2fe71f/funasr-encoder-f16.gguf), [Q4 decoder](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/51dcf4922439c10e0c2e59bc99be8a343d2fe71f/qwen3-0.6b-q4km.gguf) and [voice activity detector](https://modelscope.cn/models/FunAudioLLM/fsmn-vad-GGUF/resolve/f04fc3013641c8d59c156e2cbf171c1ad596f74d/fsmn-vad.gguf) (955 MB total) next to the executable. Copy your MP3 there as `my recording.mp3`.
3. Open Command Prompt (`cmd.exe`) in that folder and paste the entire block. It saves `meeting.srt` only after successful transcription. If the file already exists, rename it first to keep both versions. If transcription fails, check the filenames and try again.

```bat
set "srt_tmp=meeting-%RANDOM%-%RANDOM%.tmp"
if exist "meeting.srt" (
  echo meeting.srt already exists.
) else if not exist "%srt_tmp%" (
  .\llama-funasr-cli.exe --enc funasr-encoder-f16.gguf -m qwen3-0.6b-q4km.gguf --vad fsmn-vad.gguf -a "my recording.mp3" --srt > "%srt_tmp%" && (
    findstr /C:" --> " "%srt_tmp%" >nul && ren "%srt_tmp%" "meeting.srt"
  )
  if exist "%srt_tmp%" del "%srt_tmp%"
  if not exist "meeting.srt" echo No subtitles saved.
)
```

</details>

### Using funasr for inference

With this repository's `model.py`, pass multiple phrases to `model.generate`
as `hotwords=["滨海新区", "Open Source"]`. A single string such as
`hotwords="Open Source"` stays together as one phrase, including the space.

```python
from funasr import AutoModel


def main():
    model_dir = "FunAudioLLM/Fun-ASR-Nano-2512"
    model = AutoModel(
        model=model_dir,
        trust_remote_code=True,
        remote_code="./model.py",
        device="cuda:0",
        # hub：download models from ms (for ModelScope) or hf (for Hugging Face).
        hub="hf"
    )

    wav_path = f"{model.model_path}/example/zh.mp3"
    res = model.generate(
        input=[wav_path],
        cache={},
        batch_size=1,
        hotwords=["开放时间"],
        # 中文、英文、日文 for Fun-ASR-Nano-2512
        # 中文、英文、粤语、日文、韩文、越南语、印尼语、泰语、马来语、菲律宾语、阿拉伯语、
        # 印地语、保加利亚语、克罗地亚语、捷克语、丹麦语、荷兰语、爱沙尼亚语、芬兰语、希腊语、
        # 匈牙利语、爱尔兰语、拉脱维亚语、立陶宛语、马耳他语、波兰语、葡萄牙语、罗马尼亚语、
        # 斯洛伐克语、斯洛文尼亚语、瑞典语 for Fun-ASR-MLT-Nano-2512
        language="中文",
        itn=True, # or False
    )
    text = res[0]["text"]
    print(text)

    model = AutoModel(
        model=model_dir,
        hub="hf",
        trust_remote_code=True,
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        remote_code="./model.py",
        device="cuda:0",
    )
    res = model.generate(input=[wav_path], cache={}, batch_size=1)
    text = res[0]["text"]
    print(text)


if __name__ == "__main__":
    main()
```

### Transcribe VAD segments with PyTorch

Run this from the repository root. Replace the sample path with a longer
recording to try several speech segments. `batch_size_s` sets the audio
duration budget in seconds for grouping VAD segments. FunASR schedules one
segment at a time on CPU. When several segments arrive together, this
repository's `model.py` decodes them individually to preserve their order
and any CTC timestamps.

```python
from funasr import AutoModel

model = AutoModel(
    model="FunAudioLLM/Fun-ASR-Nano-2512",
    hub="ms",
    trust_remote_code=True,
    remote_code="./model.py",
    vad_model="fsmn-vad",
    device="cpu",
)
res = model.generate(
    input=[f"{model.model_path}/example/zh.mp3"],
    cache={},
    language="中文",
    batch_size_s=120,
)
print(res[0]["text"])
```

### Speaker Diarization

[Run the speaker example](examples/README.md#speaker-diarization) on CPU or GPU.
FSMN-VAD splits the recording, Fun-ASR-Nano transcribes it, and CAM++ assigns
anonymous speaker labels. Each `start` and `end` pair marks a VAD segment in
milliseconds. A speaker change within a segment can be missed.
For a short two-person interview, try `--speakers 2` in the example script.
For meetings split into requests, [align each response with one speaker timeline](examples/README.md#keep-speaker-labels-across-requests).

```python
from funasr import AutoModel


def main():
    model_dir = "FunAudioLLM/Fun-ASR-Nano-2512"
    model = AutoModel(
        model=model_dir,
        trust_remote_code=True,
        remote_code="./model.py",
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        spk_model="cam++",
        spk_mode="vad_segment",
        device="cuda:0",
        hub="hf",
    )

    wav_path = f"{model.model_path}/example/zh.mp3"
    res = model.generate(input=[wav_path], cache={}, batch_size=1, language="中文")

    # A silent recording can have no sentence_info field.
    for sent in res[0].get("sentence_info", []):
        print(f"Speaker {sent['spk']}: [{sent['start']}ms - {sent['end']}ms] {sent['sentence']}")


if __name__ == "__main__":
    main()
```

### Direct Inference

```python
from model import FunASRNano


def main():
    model_dir = "FunAudioLLM/Fun-ASR-Nano-2512"
    m, kwargs = FunASRNano.from_pretrained(model=model_dir, hub="hf", device="cuda:0")
    m.eval()

    wav_path = f"{kwargs['model_path']}/example/zh.mp3"
    res = m.inference(data_in=[wav_path], **kwargs)
    text = res[0][0]["text"]
    print(text)


if __name__ == "__main__":
    main()
```

<details><summary> Parameter Description (click to expand) </summary>

- `model_dir`: Model name or local disk model path.
- `trust_remote_code`: Whether to trust remote code for loading custom model implementations.
- `remote_code`: Specify the location of specific model code (e.g., `model.py` in the current directory), supporting both absolute and relative paths.
- `device`: Specify the device to use, such as "cuda:0" or "cpu".

</details>


# vLLM High-Throughput Inference 🚀

Fun-ASR natively integrates the [vLLM](https://github.com/vllm-project/vllm) engine for high-throughput batch inference and production-grade real-time streaming service.

> Full guide: [docs/vllm_guide.md](docs/vllm_guide.md) | API docs: [modelscope.github.io/FunASR/vllm.html](https://modelscope.github.io/FunASR/vllm.html)

### Three Modes

| Mode | Use Case | Entry |
|------|----------|-------|
| **Offline Batch** | Large-scale transcription | `AutoModelVLLM` |
| **Streaming SDK** | Real-time subtitles | `FunASRNanoStreamingVLLM` |
| **WebSocket Service** | Production deployment | `serve_realtime_ws.py` |

### Offline Batch Inference (3-5x faster)

```python
from funasr.auto.auto_model_vllm import AutoModelVLLM

model = AutoModelVLLM(
    model="FunAudioLLM/Fun-ASR-Nano-2512",
    tensor_parallel_size=2,      # Multi-GPU
    gpu_memory_utilization=0.8,
)

results = model.generate(
    ["audio1.wav", "audio2.wav", "audio3.wav"],
    language="中文",
    hotwords=["张三", "北京"],
)
for r in results:
    print(f"[{r['key']}] {r['text']}")
```

> **Long audio:** `AutoModelVLLM` decodes each input in a single pass, so a long
> recording (e.g. a multi-minute meeting) can be truncated — pre-segment it with
> VAD and pass the segments, or use the high-level
> `AutoModel(model=..., vad_model="fsmn-vad")`, which segments long audio
> automatically.

### Real-time WebSocket Service

```bash
# Start server (with dynamic VAD + speaker diarization)
python serve_realtime_ws.py --port 10095 --language 中文 --tensor-parallel-size 2

# Browser client
open client_mic.html

# File client in another terminal with the authorized local service running
python client_python.py --server ws://127.0.0.1:10095 --file runtime/llama.cpp/tests/sample.wav --output meeting.srt
```

See the [file and microphone guide](docs/realtime_demo_en.md) for client setup,
export options and how to check for a complete response.

**WebSocket Protocol:**
```
Client: "START" → Server: {"event":"started"}
Client: [audio bytes] → Server: {"sentences":[...], "partial":"..."}
Client: "STOP" → Server: {"sentences":[...], "is_final":true}
```

### Streaming SDK

```python
from funasr.models.fun_asr_nano.inference_vllm_streaming import FunASRNanoStreamingVLLM

engine = FunASRNanoStreamingVLLM.from_pretrained(
    model="FunAudioLLM/Fun-ASR-Nano-2512", chunk_ms=720
)

for result in engine.streaming_generate("audio.wav", language="中文"):
    print(f"[{result['audio_duration_ms']:.0f}ms] {result['fixed_text']}")
```

### Performance

| Method | Time (184 files, 11,541s) | RTFx | CER |
|--------|---------------------|------|-----|
| PyTorch native | 550s | 21x | 8.06% |
| **vLLM (ours)** | **34s** | **340x** | **8.20%** |

> **16x faster** than PyTorch with nearly identical accuracy (CER diff < 0.2%)

### Install

```bash
pip install "funasr>=1.3.26" "vllm>=0.12.0"
```

# Finetune

Adapt Nano on CPU or one GPU with [ms-swift and LoRA](examples/ms_swift/README.md). The four-clip example trains an adapter, reloads it and transcribes a held-out recording.

For checkpoints with `model.pt`, use the [FunASR training guide](docs/finetune.md).

<a name="performance-evaluation"></a>

# Performance 📝

**Lower word error rate (WER) is better.** Compare models within the same row. On AIShell1, for example, Seed-ASR reports 0.68% and Fun-ASR-nano reports 1.80%. The separate Seed-ASR\* column uses the official API. These comparisons apply to the listed test sets and evaluation settings.

The Fun-ASR-nano column refers to the 0.8B model. The last column reports results for the 7.7B Fun-ASR model. See the [Fun-ASR Technical Report](https://arxiv.org/abs/2509.12508) for background.

### 1. Open-Source Dataset Performance (WER %)

| Test set            | GLM-ASR-nano | GLM-ASR-nano\* | Whisper-large-v3 | Seed-ASR | Seed-ASR\* | Kimi-Audio | Step-Audio2 | FireRed-ASR | Fun-ASR-nano | Fun-ASR |
| :------------------ | :----------: | :------------: | :--------------: | :------: | :--------: | :--------: | :---------: | :---------: | :----------: | :-----: |
| **Model Size**      |     1.5B     |      1.5B      |       1.6B       |    -     |     -      |     -      |      -      |    1.1B     |     0.8B     |  7.7B   |
| **OpenSource**      |      ✅      |       ✅       |        ✅        |    ❌    |     ❌     |     ✅     |     ✅      |     ✅      |      ✅      |   ❌    |
| AIShell1            |     1.81     |      2.17      |       4.72       |   0.68   |    1.63    |    0.71    |    0.63     |    0.54     |     1.80     |  1.22   |
| AIShell2            |      -       |      3.47      |       4.68       |   2.27   |    2.76    |    2.86    |    2.10     |    2.58     |     2.75     |  2.39   |
| Fleurs-zh           |      -       |      3.65      |       5.18       |   3.43   |    3.23    |    3.11    |    2.68     |    4.81     |     2.56     |  2.53   |
| Fleurs-en           |     5.78     |      6.95      |       6.23       |   9.39   |    9.39    |    6.99    |    3.03     |    10.79    |     5.96     |  4.74   |
| Librispeech-clean   |     2.00     |      2.17      |       1.86       |   1.58   |    2.8     |    1.32    |    1.17     |    1.84     |     1.76     |  1.51   |
| Librispeech-other   |     4.19     |      4.43      |       3.43       |   2.84   |    5.69    |    2.63    |    2.42     |    4.52     |     4.33     |  3.03   |
| WenetSpeech Meeting |     6.73     |      8.21      |      18.39       |   5.69   |    7.07    |    6.24    |    4.75     |    4.95     |     6.60     |  6.17   |
| WenetSpeech Net     |      -       |      6.33      |      11.89       |   4.66   |    4.84    |    6.45    |    4.67     |    4.94     |     6.01     |  5.46   |

> _Note: Seed-ASR\* results are evaluated using the official API on volcengine; GLM-ASR-nano\* results are evaluated using the open-source checkpoint._

### 2. Industry Dataset Performance (WER %)

| Test set           | GLM-ASR-Nano | Whisper-large-v3 | Seed-ASR  | FireRed-ASR | Kimi-Audio | Paraformer v2 | Fun-ASR-nano |  Fun-ASR  |
| :----------------- | :----------: | :--------------: | :-------: | :---------: | :--------: | :-----------: | :----------: | :-------: |
| **Model Size**     |     1.5B     |       1.6B       |     -     |    1.1B     |     8B     |     0.2B      |     0.8B     |   7.7B    |
| **OpenSource**     |      ✅      |        ✅        |    ❌     |     ✅      |     ✅     |      ✅       |      ✅      |    ❌     |
| Nearfield          |    16.95     |      16.58       |   7.20    |    10.10    |    9.02    |     8.11      |     7.79     |   6.31    |
| Farfield           |     9.44     |      22.21       |   4.59    |    7.49     |   10.95    |     9.55      |     5.79     |   4.34    |
| Complex Background |    23.79     |      32.57       |   12.90   |    15.56    |   15.56    |     15.19     |    14.59     |   11.45   |
| English General    |    16.47     |      18.56       |   15.65   |    21.62    |   18.12    |     19.48     |    15.28     |   13.73   |
| Opensource         |     4.67     |       7.05       |   3.83    |    5.31     |    3.79    |     6.23      |     4.22     |   3.38    |
| Dialect            |    54.21     |      66.14       |   29.45   |    52.82    |   71.94    |     41.16     |    28.18     |   15.21   |
| Accent             |    19.78     |      36.03       |   10.23   |    14.05    |   27.20    |     17.80     |    12.90     |   10.31   |
| Lyrics             |    46.56     |      54.82       |   30.26   |    42.87    |   65.18    |     50.14     |    30.85     |   21.00   |
| Hiphop             |    43.32     |      46.56       |   29.46   |    33.88    |   57.25    |     43.79     |    30.87     |   28.58   |
| **Average**        |  **26.13**   |    **33.39**     | **15.95** |  **22.63**  | **31.00**  |   **23.49**   |  **16.72**   | **12.70** |

<div align="center">
<img src="images/compare_en.png" width="800" />
</div>

## Remarkable Third-Party Work

- **[Fun-ASR-vllm](https://github.com/yuekaizhang/Fun-ASR-vllm)** ([@yuekaizhang](https://github.com/yuekaizhang)) — a community vLLM implementation of Fun-ASR (~50% speedup over PyTorch), with batch inference and an NVIDIA Triton Inference Server integration for high-concurrency production deployment. See [#34](https://github.com/QwenAudio/Fun-ASR/issues/34).

> Native vLLM support is also built in — see [vLLM High-Throughput Inference 🚀](#vllm-high-throughput-inference-) above for the `AutoModelVLLM` batch engine, the streaming SDK, and the WebSocket service.

<!-- qwen-audio-guide:start -->
## Qwen Audio Model Guide

<table>
<thead>
<tr>
<th align="left" scope="col" width="19%">Category</th>
<th align="left" scope="col" width="81%">Model repositories</th>
</tr>
</thead>
<tbody>
<tr>
<th align="left" scope="row">Speech to Text</th>
<td><strong><a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR</a>（<a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR-Nano</a>、<a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR-MLT-Nano</a>）</strong> · <a href="https://github.com/QwenAudio/SenseVoice">SenseVoice</a></td>
</tr>
<tr>
<th align="left" scope="row">Text to Speech</th>
<td><a href="https://github.com/QwenAudio/CosyVoice">CosyVoice model</a>（<a href="https://github.com/QwenAudio/CosyVoice">Fun-CosyVoice 3.0</a>、<a href="https://github.com/QwenAudio/CosyVoice">CosyVoice 2.0</a>、<a href="https://github.com/QwenAudio/CosyVoice">CosyVoice 1.0</a>）</td>
</tr>
<tr>
<th align="left" scope="row">Voice conversation</th>
<td><a href="https://github.com/QwenAudio/Fun-Audio-Chat">Fun-Audio-Chat</a></td>
</tr>
<tr>
<th align="left" scope="row">Audio Decisions &amp; Creation</th>
<td><a href="https://github.com/QwenAudio/ThinkSound">ThinkSound</a> · <a href="https://github.com/QwenAudio/FunCineForge">FunCineForge</a> · <a href="https://github.com/QwenAudio/FunMusic">FunMusic</a> · <a href="https://github.com/QwenAudio/OmniAudio">OmniAudio</a></td>
</tr>
</tbody>
</table>

<p><strong>Related tools</strong> · <a href="https://github.com/modelscope/FunASR">FunASR</a> · <a href="https://github.com/modelscope/FunClip">FunClip</a></p>

> [!NOTE]
> **Official commercial API services** — Alongside the open-source models above, the team offers independently developed, closed-source flagship models. Choose an API for speech recognition, speech synthesis, or real-time conversation. <kbd>Paid API · Closed-Source</kbd>
> - **Commercial model series:** Speech recognition: [Qwen-Audio-3.1 ASR series](https://docs.qwencloud.com/developer-guides/speech/speech-to-text-models) · Speech synthesis: [Qwen-Audio-3.1 TTS series](https://docs.qwencloud.com/developer-guides/speech/tts-models) · Real-time conversation: [Qwen-Audio-3.1 Realtime series](https://docs.qwencloud.com/developer-guides/speech/s2s-models)
> - **Paid API & Commercial Apps:** See API pricing and docs on [QwenCloud](https://docs.qwencloud.com/developer-guides/getting-started/model-selection#speech) and [Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio/models#speech); try commercial apps at [CosyVoice APP, PC, and Studio](https://cosyvoice.net/?lang=en) <kbd>Commercial App</kbd>.
<!-- qwen-audio-guide:end -->

<a href="https://star-history.com/#QwenAudio/Fun-ASR&modelscope/FunASR&QwenAudio/SenseVoice&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=QwenAudio/Fun-ASR,modelscope/FunASR,QwenAudio/SenseVoice&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=QwenAudio/Fun-ASR,modelscope/FunASR,QwenAudio/SenseVoice&type=Date" />
    <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=QwenAudio/Fun-ASR,modelscope/FunASR,QwenAudio/SenseVoice&type=Date" />
  </picture>
</a>

## License

- Source code in this repository is licensed under the [Apache License 2.0](./LICENSE).
- Model weights are distributed separately and follow the license metadata on their model cards. The official [Fun-ASR-Nano](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512) and [Fun-ASR-MLT-Nano](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512) cards currently list Apache-2.0; review the card for the specific artifact you download.

## Citations

```bibtex
@misc{an2025funasrtechnicalreport,
      title={Fun-ASR Technical Report},
      author={Keyu An and Yanni Chen and Zhigao Chen and Chong Deng and Zhihao Du and Changfeng Gao and Zhifu Gao and Bo Gong and Xiangang Li and Yabin Li and Ying Liu and Xiang Lv and Yunjie Ji and Yiheng Jiang and Bin Ma and Haoneng Luo and Chongjia Ni and Zexu Pan and Yiping Peng and Zhendong Peng and Peiyao Wang and Hao Wang and Haoxu Wang and Wen Wang and Wupeng Wang and Yuzhong Wu and Biao Tian and Zhentao Tan and Nan Yang and Bin Yuan and Jieping Ye and Jixing Yu and Qinglin Zhang and Kun Zou and Han Zhao and Shengkui Zhao and Jingren Zhou and Yanqiao Zhu},
      year={2025},
      eprint={2509.12508},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2509.12508},
}
```
