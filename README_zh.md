# Fun-ASR

「简体中文」|「[English](README.md)」|「[日本語](README_ja.md)」|「[한국어](README_ko.md)」|「[Tiếng Việt](README_vi.md)」

Fun-ASR 是通义实验室的语音识别模型系列。转写中文（含粤语等方言）、英文和日文可选 **Nano**。**MLT-Nano** 支持韩语、越南语、[阿拉伯语](docs/arabic.md)等 31 种语言。

试听[普通话](https://funaudiollm-fun-asr-nano.hf.space/?demo=nano-zh)或[粤语](https://funaudiollm-fun-asr-nano.hf.space/?demo=nano-yue)，点击 **Transcribe** 即可查看结果，无需上传录音。想试多语言版，可以听[韩语示例](https://funaudiollm-fun-asr-nano.hf.space/?demo=mlt-ko)。

<details>
<summary>在本机用 CPU 转写短录音，无需克隆仓库</summary>

请使用当前版 FunASR 和相互匹配的 PyTorch、torchaudio。首次运行下载约 2 GB 的模型，录音在本机处理。

```bash
python -m pip install torch torchaudio funasr
```

```python
from funasr import AutoModel

model = AutoModel(
    model="FunAudioLLM/Fun-ASR-Nano-2512", hub="ms", device="cpu",
    trust_remote_code=False, disable_update=True,
)
sample = f"{model.model_path}/example/zh.mp3"
clip = sample
result = model.generate(
    input=clip, language="中文",
    hotwords=["开放时间"] if clip == sample else [],
    llm_kwargs={"do_sample": False},
)
print(result[0]["text"])
```

把 `clip = sample` 改成 `clip = "我的录音.wav"` 即可转写自己的中文录音，示例热词会自动停用。删除 `language` 参数可在模型支持的语言范围内自动识别。使用 `hub="hf"` 可从 Hugging Face 下载。

</details>

[用 Handy 在电脑上听写](https://github.com/modelscope/FunASR/blob/main/docs/community_projects_zh.md#handy) · 普通话、英语或日语可选 **Fun-ASR Nano**，粤语、韩语或阿拉伯语选 **Fun-ASR Nano Multilingual**。无需安装 Python。

**[Windows 10/11 x64 离线字幕，无需 Python](https://www.funasr.com/deploy/llama-cpp.html#windows-subtitles)**。程序内置 **SenseVoiceSmall Q8**。核对 ZIP 的 SHA-256，完整解压后打开 `FunASR.exe`，拖入一个 WAV、MP3 或 FLAC 文件，点击**保存字幕…**。

[Windows 命令行用 Fun-ASR Nano 把 MP3 转成 SRT](#windows-subtitles) · [用 Python 导出字幕](examples/README.md#local-subtitles) · [用 CPU 为 31 种语言生成字幕](https://www.funasr.com/docs/command-line.html#multilingual-transcription-on-cpu)

<div align="center">
<img src="images/funasr-v2.png">
</div>

<div align="center">
<h4>
<a href="https://www.funasr.com/"> Homepage </a>
｜<a href="#核心特性"> 核心特性 </a>
｜<a href="#性能评测"> 性能评测 </a>
｜<a href="#环境安装"> 环境安装 </a>
｜<a href="#用法教程"> 用法教程 </a>

</h4>

模型仓库：**Fun-ASR-Nano**（[ModelScope](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512)、[HF / Transformers](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf) · [HF / FunASR](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512)） · **Fun-ASR-MLT-Nano**（[ModelScope](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-MLT-Nano-2512)、[Hugging Face](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512)）


[魔搭创空间](https://modelscope.cn/studios/FunAudioLLM/Fun-ASR-Nano) 默认使用 **Fun-ASR-Nano**，支持中文（含粤语）、英语和日语。还可选用 SenseVoiceSmall。

[在 Colab 上用 CPU 微调 Nano](https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/ms_swift/quickstart.ipynb)，试听两段录音、对比微调前后的转写并下载 LoRA 适配器。

[可运行示例脚本](examples/README.md) 覆盖快速上手、直接推理、说话人分离、vLLM 批量推理和 Streaming SDK。

[用 BentoML 或 OpenLLM 在 CPU 上启动转写接口](examples/bentoml/README_zh.md)

[把实时字幕投到第二块屏幕或叠加到 OBS 画面](docs/realtime_demo.md#投屏或用-obs-显示字幕)。下载一个 HTML 文件即可离线排练。

[从视频或手机录音生成字幕](docs/realtime_demo.md#手机录音和视频字幕) · [九秒样例，离线试用](examples/README.md#media-example)

[把 WebSocket 转写存为 SRT、WebVTT 或 JSON](docs/realtime_demo.md#保存字幕或结构化终稿)，在原录音中定位需要复听的片段。

</div>

|                                                                              模型                                                                               |                                                                                                                                                    介绍                                                                                                                                                    |  训练数据  | 参数 |
| :-------------------------------------------------------------------------------------------------------------------------------------------------------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: | :--------: | :--: |
|       Fun-ASR-Nano <br> ([⭐](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512) [HF / Transformers](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf) · [HF / FunASR](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512))       |         支持中文、英文、日文。中文包含 7 种方言（吴语、粤语、闽语、客家话、赣语、湘语、晋语）及 26 种地域口音支持（河南、陕西、湖北、四川、重庆、云南、贵州、广东、广西、河北、天津、山东、安徽、南京、江苏、杭州、甘肃、宁夏）。英文、日文涵盖多种地域口音。额外功能包括歌词识别与说唱语音识别。          | 数千万小时 | 8 亿 |
| Fun-ASR-MLT-Nano <br> ([⭐](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-MLT-Nano-2512) [🤗](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512)) | 支持中文、英文、粤语、日文、韩文、越南语、印尼语、泰语、马来语、菲律宾语、阿拉伯语、印地语、保加利亚语、克罗地亚语、捷克语、丹麦语、荷兰语、爱沙尼亚语、芬兰语、希腊语、匈牙利语、爱尔兰语、拉脱维亚语、立陶宛语、马耳他语、波兰语、葡萄牙语、罗马尼亚语、斯洛伐克语、斯洛文尼亚语、瑞典语，共 31 种语言。 | 数十万小时 | 8 亿 |

<a name="最新动态"></a>

<!-- qwen-audio-guide:start -->
## Qwen Audio 模型导览

<table>
<thead>
<tr>
<th align="left" scope="col" width="19%">方向</th>
<th align="left" scope="col" width="81%">模型仓库</th>
</tr>
</thead>
<tbody>
<tr>
<th align="left" scope="row">语音转文字</th>
<td><strong><a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR</a>（<a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR-Nano</a>、<a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR-MLT-Nano</a>）</strong> · <a href="https://github.com/QwenAudio/SenseVoice">SenseVoice</a></td>
</tr>
<tr>
<th align="left" scope="row">文字转语音</th>
<td><a href="https://github.com/QwenAudio/CosyVoice">CosyVoice model</a>（<a href="https://github.com/QwenAudio/CosyVoice">Fun-CosyVoice 3.0</a>、<a href="https://github.com/QwenAudio/CosyVoice">CosyVoice 2.0</a>、<a href="https://github.com/QwenAudio/CosyVoice">CosyVoice 1.0</a>）</td>
</tr>
<tr>
<th align="left" scope="row">语音对话</th>
<td><a href="https://github.com/QwenAudio/Fun-Audio-Chat">Fun-Audio-Chat</a></td>
</tr>
<tr>
<th align="left" scope="row">音频理解与生成</th>
<td><a href="https://github.com/QwenAudio/ThinkSound">ThinkSound</a> · <a href="https://github.com/QwenAudio/FunCineForge">FunCineForge</a> · <a href="https://github.com/QwenAudio/FunMusic">FunMusic</a> · <a href="https://github.com/QwenAudio/OmniAudio">OmniAudio</a></td>
</tr>
</tbody>
</table>

> [!NOTE]
> **官方商业 API 服务** — 除上表中的开源模型外，团队还提供独立研发的闭源旗舰模型。你可以按任务选择语音识别、语音合成或实时对话 API。 <kbd>商用付费 API · 未开源</kbd>
> - **商业模型系列：** 语音识别：[Qwen-Audio-3.1 ASR 系列](https://platform.qianwenai.com/docs/developer-guides/speech/speech-to-text-models) · 语音合成：[Qwen-Audio-3.1 TTS 系列](https://platform.qianwenai.com/docs/developer-guides/speech/tts-models) · 实时对话：[Qwen-Audio-3.1 Realtime 系列](https://platform.qianwenai.com/docs/developer-guides/speech/s2s-models)
> - **接入与商业产品：** 付费 API 文档见 [千问 AI 平台](https://platform.qianwenai.com/docs/developer-guides/getting-started/model-selection#%E8%AF%AD%E9%9F%B3) 与 [阿里云百炼](https://help.aliyun.com/zh/model-studio/models#%E8%AF%AD%E9%9F%B3)；终端商业应用见 [CosyVoice APP / PC / Studio](https://cosyvoice.net.cn/?lang=zh-CN) <kbd>商业产品</kbd>。
<!-- qwen-audio-guide:end -->

# 最新动态 🔥

- **MOSS-Transcribe-Diarize** 是 OpenMOSS 的第三方模型，可离线完成长音频转写、时间戳和匿名说话人标签；FunASR 已提供服务、Docker、Kubernetes、vLLM、SGLang、LocalAI 与 FunClip 部署路径。[部署 MOSS ->](https://www.funasr.com/deploy/moss-transcribe-diarize.html)
- **工业部署** 覆盖实时 WebSocket 服务、原生 vLLM 批量/流式路径，以及已校验的 Linux、macOS、Windows llama.cpp / GGUF 包。[Runtime v0.2.6 ->](https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.6) · [vLLM 指南 ->](docs/vllm_guide_zh.md)

# Transformers 原生快速开始

使用 Transformers 5.17.0 或更高版本。下方命令会保留已安装且满足要求的包。请确保 torch 与 torchaudio 的版本和硬件后端匹配。无需安装 FunASR 工具库或执行模型仓库的远程 Python 代码。基础 Nano 支持中、英、日；31 语言 MLT 是另一个 checkpoint。

```bash
python -m pip install "transformers>=5.17.0" torch torchaudio numpy librosa soundfile
```

[完整 Python 示例](https://www.funasr.com/docs/native-transformers.html) · [本地音频、批处理与热词](examples/transformers/) · [Notebook](examples/colab/fun_asr_nano_transformers.ipynb) · [Space](https://huggingface.co/spaces/FunAudioLLM/Fun-ASR-Nano)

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

<a name="核心特性"></a>

# 核心特性 🎯

**Fun-ASR** 专注于高精度语音识别、checkpoint 级多语言支持和行业定制化能力。

- **远场高噪声识别：** 针对远距离拾音及高噪声场景（如会议室、车载环境、工业现场等）进行深度优化，识别准确率提升至 **93%**。
- **中文方言与地方口音：**
  - 支持 **7 大方言**：吴语、粤语、闽语、客家话、赣语、湘语、晋语
  - 覆盖 **26 个地区口音**：包括河南、陕西、湖北、四川、重庆、云南、贵州、广东、广西等 20 多个地区
- **按 checkpoint 区分语言范围：** Fun-ASR-Nano 支持中文、英文、日文及中文方言和地域口音；Fun-ASR-MLT-Nano 支持 **31 种语言**，重点覆盖东亚与东南亚语种。
- **音乐背景歌词识别：** 强化在音乐背景干扰下的语音识别性能，支持对歌曲中歌词内容的精准识别。

<a name="环境安装"></a>

# 环境安装 🐍

[FunASR Python 工具包](https://pypi.org/project/funasr/)和模型权重需要分别下载。使用本仓库源码时，按 [requirements.txt](requirements.txt) 安装依赖。

```shell
git clone https://github.com/QwenAudio/Fun-ASR.git
cd Fun-ASR
pip install -r requirements.txt
```

<a name="用法教程"></a>

# 能力边界

- [x] 原生时间戳
  > 从 [Hugging Face](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/ed5c98c5b042d340472622e03ae56e40ff752bb2) (`hub="hf"`) 或 [ModelScope](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512) (`hub="ms"`) 下载最新的原生 `FunAudioLLM/Fun-ASR-Nano-2512`。两边都含 86 个训练好的 CTC 张量，`model.pt` 的 SHA-256 为 `81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499`。
  >
  > 如果缺少 `timestamps`，请将新版下载到新目录并使用当前仓库的 `model.py`。旧版本 [`272c57b82523ada6fd87095e955f8e29100979ab`](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/272c57b82523ada6fd87095e955f8e29100979ab)（SHA-256 为 `55ae0d2fee369f0f11cce0795f6927934ad17cf11b278a7e56a51272074160bb`）仅支持转写。 [#70](https://github.com/QwenAudio/Fun-ASR/issues/70) · [FunASR #3496](https://github.com/modelscope/FunASR/issues/3496)
- [ ] checkpoint 原生说话人分离
  > Fun-ASR-Nano 和 Fun-ASR-MLT-Nano 本身不输出说话人标签。用 [FSMN-VAD 和 CAM++ 示例](examples/README.md#speaker-diarization) 可在 CPU 或 GPU 上为每个语音段标注匿名说话人。已知是双人短访谈时，可给脚本加 `--speakers 2`。同一语音段内的说话人切换仍可能漏掉。
  > 长会议分段转写时，各段的“说话人 0”可能指不同的人。用[整场会议的说话人时间线](examples/README.md#keep-speaker-labels-across-requests)对齐保存的转写结果，重叠或无法归属的句子会保留原文并标记为待复核。
  > 如需一次完成转写、时间戳和匿名说话人标签，可使用第三方 OpenMOSS 的 [MOSS-Transcribe-Diarize 部署指南](https://www.funasr.com/deploy/moss-transcribe-diarize.html)。它是独立模型，不是 Fun-ASR-Nano checkpoint 的原生能力。
- [x] 支持模型训练

# 用法 🛠️

[用 CPU 把短录音转成字幕](examples/README.md#local-subtitles)。使用原生 Nano 权重即可导出 SRT、WebVTT 或带时间的 JSON，无需启动 WebSocket 服务。

```bash
python examples/quickstart.py --device cpu --output sample.srt
```

<details>
<summary>在 CPU 上读取自带日语录音的时间戳</summary>

在仓库根目录运行。每行依次输出文本单元、起止时间（秒）和对齐分数。两个语音单元之间的句读标点对齐到前一个单元的结束时间，时长为零。若停顿后漏句，可[使用 `--vad` 分段转写](examples/README.md#speech-after-a-pause)。示例使用原生 Nano 权重，MLT-Nano、Transformers 和 vLLM 使用各自的模型包。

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

## 推理

### CPU / 边缘设备运行 — llama.cpp / GGUF（无 GPU、无 Python 运行时）

[用 Linux x86-64 的 CPU 转写六秒普通话录音](runtime/llama.cpp/README.md#first-cpu-transcript)。首次运行会下载并校验 [CPU 程序](https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.6)、两份 [GGUF 权重](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF)和录音，合计约 1.28 GB。[参考转写](runtime/llama.cpp/tests/golden/nano.txt)为 **我想问我在滨海新区有房**。

完成以上步骤后，在 `nano-cpu` 的上级目录中执行下方命令即可离线转写。要试自己的短录音，可将 `sample.wav` 换成 16 kHz 单声道 WAV 文件的绝对路径。

```bash
(cd nano-cpu && ./llama-funasr-cli --enc funasr-encoder-f16.gguf -m qwen3-0.6b-q8_0.gguf -a sample.wav)
```

想知道“滨海新区”出现在录音的第几秒？[用新版源码编译 Nano 命令行程序](runtime/llama.cpp/README.md#token-timestamps)，复用原有编码器和解码器，再下载 77 MiB 的 CTC 权重。加上 `--timestamps` 和权重路径即可输出带时间的 JSON。上面的 v0.2.6 预编译程序尚无此选项。

[其他平台](https://www.funasr.com/llama-cpp.html) · [长录音分段](runtime/llama.cpp/README.md#long-recordings-and-alternate-weights) · [FSMN-VAD 权重](https://huggingface.co/FunAudioLLM/fsmn-vad-GGUF) · [编译与性能测试](runtime/llama.cpp/)

<a id="windows-subtitles"></a>
<details>
<summary>Fun-ASR Nano · 用 Windows x64 命令行把 MP3 转成 SRT 字幕</summary>

1. 将 [FunASR v0.2.6 CPU 预编译包](https://github.com/modelscope/FunASR/releases/download/runtime-llamacpp-v0.2.6/funasr-llamacpp-windows-x64.zip)解压到空文件夹。包内的 `llama-funasr-cli.exe` 支持 `--srt`，从本仓库源码编译的同名程序不支持该参数。
2. 将[编码器](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/51dcf4922439c10e0c2e59bc99be8a343d2fe71f/funasr-encoder-f16.gguf)、[Q4 解码器](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/51dcf4922439c10e0c2e59bc99be8a343d2fe71f/qwen3-0.6b-q4km.gguf)和[语音端点检测模型](https://modelscope.cn/models/FunAudioLLM/fsmn-vad-GGUF/resolve/f04fc3013641c8d59c156e2cbf171c1ad596f74d/fsmn-vad.gguf)（共约 955 MB）保存到程序所在目录。将自己的 MP3 复制到同一目录，命名为 `my recording.mp3`。
3. 在该目录打开命令提示符（`cmd.exe`），粘贴下方整段命令。转写成功后才会生成 `meeting.srt`。如果已有同名文件，先将其改名再运行即可保留两份字幕。若转写失败，检查文件名后重试。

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

### 使用 funasr 推理

使用本仓库的 `model.py` 时，可在 `model.generate` 中用 `hotwords=["滨海新区", "Open Source"]` 传入多个热词。单个字符串（如 `hotwords="Open Source"`）会作为一个完整短语，保留其中的空格。

```python
from funasr import AutoModel


def main():
    model_dir = "FunAudioLLM/Fun-ASR-Nano-2512"
    model = AutoModel(
        model=model_dir,
        trust_remote_code=True,
        remote_code="./model.py",
        device="cuda:0",
        hub="ms"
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

### 直接推理

```python
from model import FunASRNano


def main():
    model_dir = "FunAudioLLM/Fun-ASR-Nano-2512"
    m, kwargs = FunASRNano.from_pretrained(model=model_dir, device="cuda:0")
    m.eval()

    wav_path = f"{kwargs['model_path']}/example/zh.mp3"
    res = m.inference(data_in=[wav_path], **kwargs)
    text = res[0][0]["text"]
    print(text)


if __name__ == "__main__":
    main()
```

<details><summary> 参数说明（点击展开）</summary>

- `model_dir`：模型名称，或本地磁盘中的模型路径。
- `trust_remote_code`：是否信任远程代码，用于加载自定义模型实现。
- `remote_code`：指定模型具体代码的位置（例如，当前目录下的 `model.py`），支持绝对路径与相对路径。
- `device`：指定使用的设备，如 "cuda:0" 或 "cpu"。

</details>

# 微调

用 [ms-swift 和 LoRA](examples/ms_swift/README_zh.md) 在 CPU 或单张 GPU 上微调 Nano。默认示例使用四段中英文录音，完成训练后自动重载适配器并识别一段验证录音。

使用带 `model.pt` 的权重请查看 [FunASR 微调指南](docs/finetune_zh.md)。

<a name="性能评测"></a>

# 性能评测 📝

**词错误率（WER）越低越好。** 请在同一行比较不同模型。例如，AIShell1 这一行中 Seed-ASR 为 0.68%，Fun-ASR-nano 为 1.80%。带星号的 Seed-ASR\* 列使用官方 API 评测。结果对应表中的测试集和评测条件。

Fun-ASR-nano 一列对应 0.8B 模型，最后一列 Fun-ASR 对应 7.7B 模型。模型背景见 [Fun-ASR 技术报告](https://arxiv.org/abs/2509.12508)。

### 1. 开源数据集性能 (WER %)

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

> _注：Seed-ASR\* 结果使用 volcengine 上的官方 API 评估；GLM-ASR-nano\* 结果使用开源 checkpoint 评估。_

### 2. 工业数据集性能 (WER %)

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
<img src="images/compare_zh.png" width="800" />
</div>

## 优秀三方工作

- **[Fun-ASR-vllm](https://github.com/yuekaizhang/Fun-ASR-vllm)**（[@yuekaizhang](https://github.com/yuekaizhang)）— 社区实现的 Fun-ASR vLLM 方案，支持批量推理和 NVIDIA Triton Inference Server 高并发部署。参见 [#34](https://github.com/QwenAudio/Fun-ASR/issues/34)。

> Fun-ASR 也已内置原生 vLLM 支持，包括 `AutoModelVLLM` 批量推理、Streaming SDK 和 WebSocket 服务；请参考 [vLLM 中文指南](docs/vllm_guide_zh.md) 与 [可运行示例脚本](examples/README.md)。

## 许可证

- 本仓库源码采用 [Apache License 2.0](./LICENSE)。
- 模型权重单独发布，并以各模型卡标注的许可证为准。官方 [Fun-ASR-Nano](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512) 与 [Fun-ASR-MLT-Nano](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512) 模型卡目前均标注 Apache-2.0；请在下载具体制品前再次核对对应模型卡。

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
