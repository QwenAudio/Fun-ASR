# Fun-ASR

「[简体中文](README_zh.md)」|「[English](README.md)」|「日本語」|「[한국어](README_ko.md)」|「[Tiếng Việt](README_vi.md)」

Fun-ASR は通義実験室の音声認識モデルです。日本語、英語、中国語（広東語を含む）には **Nano**、韓国語やベトナム語を含む 31 言語には **MLT-Nano** を使えます。

[日本語の音声サンプル](https://funaudiollm-fun-asr-nano.hf.space/?demo=nano-ja)を再生し、**Transcribe** を押すと、書き起こしを確認できます。「五十円」の部分を聞いてみてください。ファイルのアップロードは不要です。

<details>
<summary>CPU で日本語の短い音声を書き起こす（クローン不要）</summary>

最新版の FunASR と互換性のある PyTorch、torchaudio を使います。初回は約 2 GB のモデルをダウンロードします。音声は端末内で処理されます。

```bash
python -m pip install torch torchaudio funasr
```

```python
from funasr import AutoModel

model = AutoModel(
    model="FunAudioLLM/Fun-ASR-Nano-2512", hub="hf", device="cpu",
    trust_remote_code=False, disable_update=True,
)
clip = f"{model.model_path}/example/ja.mp3"
result = model.generate(
    input=clip, language="日文",
    llm_kwargs={"do_sample": False},
)
print(result[0]["text"])
```

自分の日本語の音声を使うには、`clip` の値を `"録音.wav"` に変更します。`language` を省略すると、モデルの対応範囲内で言語を自動判定します。

</details>

[Handy でデスクトップアプリに音声入力する](https://github.com/modelscope/FunASR/blob/main/docs/community_projects.md#handy) · 日本語には **Fun-ASR Nano** を選びます。Python は不要です。

**[Windows 10/11 x64 でオフライン字幕を作成（Python 不要）](https://www.funasr.com/en/deploy/llama-cpp.html#windows-subtitles)**。アプリには **SenseVoiceSmall Q8** が含まれています。ZIP の SHA-256 を確認し、すべて展開して `FunASR.exe` を開きます。WAV、MP3 または FLAC ファイルを 1 つドロップし、**Save SRT…** を選びます。

[Windows のコマンドラインで Fun-ASR Nano を使って MP3 を SRT に変換](#windows-subtitles) · [Python で字幕を保存](examples/README.md#local-subtitles) · [CPU で 31 言語の SRT 字幕を作成](https://www.funasr.com/en/docs/command-line.html#multilingual-transcription-on-cpu)

<div align="center">
<img src="images/funasr-v2.png">
</div>

<div align="center">
<h4>
<a href="https://www.funasr.com/en/"> ホームページ </a>
｜<a href="#主要機能"> 主要機能 </a>
｜<a href="#性能評価"> 性能評価 </a>
｜<a href="#環境構築"> 環境構築 </a>
｜<a href="#使い方"> 使い方 </a>

</h4>

モデルリポジトリ：**Fun-ASR-Nano**（[ModelScope](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512)、[HF / Transformers](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf) · [HF / FunASR](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512)、[GGUF](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF)） · **Fun-ASR-MLT-Nano**（[ModelScope](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-MLT-Nano-2512)、[Hugging Face](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512)）


[ModelScope デモ](https://modelscope.cn/studios/FunAudioLLM/Fun-ASR-Nano) の初期設定は **Fun-ASR-Nano** で、日本語、中国語（広東語を含む）、英語に対応しています。SenseVoiceSmall も選択できます。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/colab/fun_asr_nano_transformers.ipynb)

[実行可能なサンプル](examples/README.md) では、クイックスタート推論、直接推論、話者分離、vLLM バッチ推論、Streaming SDK を確認できます。

</div>

> **MOSS-Transcribe-Diarize:** OpenMOSS の第三者モデルで、オフライン長時間転写、timestamp、匿名 speaker label を一度に処理します。FunASR service、Docker、Kubernetes、vLLM、SGLang、LocalAI、FunClip のデプロイパスを利用できます。[MOSS をデプロイ ->](https://www.funasr.com/deploy/moss-transcribe-diarize.html)

| モデル | 対応タスク | 学習データ | パラメータ |
| :---: | :---: | :---: | :---: |
| Fun-ASR-Nano <br> ([⭐](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512) [HF / Transformers](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf) · [HF / FunASR](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512)) | 中国語・英語・日本語の音声認識。中国語は7方言・26地域アクセント対応。英語・日本語も複数地域アクセントに対応。歌詞認識・ラップ音声認識も搭載。 | 数千万時間 | 8億 |
| Fun-ASR-MLT-Nano <br> ([⭐](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-MLT-Nano-2512) [🤗](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512)) | 中・英・粤・日・韓、ベトナム語、インドネシア語、タイ語、マレー語、フィリピン語、アラビア語、ヒンディー語など31言語の音声認識。 | 数十万時間 | 8億 |

CPU/エッジ端末では、Fun-ASR-Nano を llama.cpp / GGUF ランタイムで単一バイナリとして実行できます（Python/GPU 不要、内蔵 FSMN-VAD）。[funasr.com/llama-cpp](https://www.funasr.com/llama-cpp.html) · [Nano GGUF](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF) · [FSMN-VAD GGUF](https://huggingface.co/FunAudioLLM/fsmn-vad-GGUF)

<a id="windows-subtitles"></a>
<details>
<summary>Fun-ASR Nano · Windows x64 のコマンドラインで MP3 を SRT に変換</summary>

1. [FunASR v0.2.6 の CPU 版](https://github.com/modelscope/FunASR/releases/download/runtime-llamacpp-v0.2.6/funasr-llamacpp-windows-x64.zip)を空のフォルダーに展開します。同梱の `llama-funasr-cli.exe` は `--srt` に対応しています。このリポジトリからビルドした同名のプログラムでは使えません。
2. [エンコーダー](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/51dcf4922439c10e0c2e59bc99be8a343d2fe71f/funasr-encoder-f16.gguf)、[Q4 デコーダー](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/51dcf4922439c10e0c2e59bc99be8a343d2fe71f/qwen3-0.6b-q4km.gguf)、[音声区間検出モデル](https://modelscope.cn/models/FunAudioLLM/fsmn-vad-GGUF/resolve/f04fc3013641c8d59c156e2cbf171c1ad596f74d/fsmn-vad.gguf)（合計約 955 MB）を実行ファイルと同じフォルダーに保存します。手元の MP3 も `my recording.mp3` という名前でそこにコピーします。
3. このフォルダーでコマンドプロンプト（`cmd.exe`）を開き、以下のブロック全体を貼り付けます。文字起こしが成功した場合のみ `meeting.srt` を保存します。同名のファイルがあるときは、先に名前を変更すると両方を残せます。失敗した場合はファイル名を確認して再実行してください。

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

# Transformers ネイティブクイックスタート

Transformers 5.17.0 以降を使用します。以下のコマンドは要件を満たす既存のパッケージを保持します。ハードウェアに合わせて torch と torchaudio のバージョンを揃えてください。FunASR toolkit やリモート Python コードは不要です。Nano は中国語・英語・日本語に対応し、31 言語の MLT は別 checkpoint です。

```bash
python -m pip install "transformers>=5.17.0" torch torchaudio numpy librosa soundfile
```

[Python ガイド](https://www.funasr.com/en/docs/native-transformers.html) · [ローカル音声・バッチ・キーワード](examples/transformers/) · [Notebook](examples/colab/fun_asr_nano_transformers.ipynb) · [Space](https://huggingface.co/spaces/FunAudioLLM/Fun-ASR-Nano)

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

<a name="主要機能"></a>

# 主要機能 🎯

- **遠距離・高ノイズ環境対応**：会議室、車内、工場など高ノイズ環境に最適化、認識精度 **93%** 達成
- **中国語方言・地域アクセント**：7大方言 + 26地域アクセントに対応
- **31言語多言語対応（MLT-Nano）**：東アジア・東南アジア言語を中心に31言語を認識
- **音楽背景下の歌詞認識**：音楽干渉下での音声認識性能を強化
- **ホットワード機能**：ドメイン固有用語の認識精度を向上
- **FunASRパイプラインによる話者分離**：独立したFSMN-VADとCAM++を組み合わせて話者ラベルを生成
- **vLLM推論エンジン**：バッチ推論で最大340倍リアルタイム速度

<a name="環境構築"></a>

# 環境構築 🐍

[FunASR の Python パッケージ](https://pypi.org/project/funasr/)とモデルの重みは別々に配布されています。このソースを使う場合は [requirements.txt](requirements.txt) に従って依存関係をインストールしてください。Python を使わない場合は [llama.cpp ランタイム](https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.6)もあります。

```shell
git clone https://github.com/QwenAudio/Fun-ASR.git
cd Fun-ASR
pip install -r requirements.txt
```

<a name="使い方"></a>

# 機能の境界

- [x] モデル内蔵のタイムスタンプ
  > [Hugging Face](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/ed5c98c5b042d340472622e03ae56e40ff752bb2) (`hub="hf"`) または [ModelScope](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512) (`hub="ms"`) で配布している最新版の `FunAudioLLM/Fun-ASR-Nano-2512` には、学習済みの CTC テンソルが 86 個すべて含まれています。`model.pt` の SHA-256 は `81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499` です。
  >
  > `timestamps` がない場合は、新しいディレクトリに再ダウンロードし、このリポジトリの最新の `model.py` を使ってください。旧版 [`272c57b82523ada6fd87095e955f8e29100979ab`](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/272c57b82523ada6fd87095e955f8e29100979ab)（SHA-256 は `55ae0d2fee369f0f11cce0795f6927934ad17cf11b278a7e56a51272074160bb`）は文字起こしのみに対応しています。 [#70](https://github.com/QwenAudio/Fun-ASR/issues/70) · [FunASR #3496](https://github.com/modelscope/FunASR/issues/3496)
- **話者分離**：Nano/MLT checkpoint自体は話者ラベルを出力しません。FunASRで`fsmn-vad`と`cam++`を組み合わせます。

# 使い方 🛠️

[CPU で短い録音に字幕を付ける](examples/README.md#local-subtitles)。ネイティブの Nano モデルで SRT、WebVTT、時刻付き JSON を保存できます。WebSocket サーバーは不要です。

```bash
python examples/quickstart.py --device cpu --output sample.srt
```

<details>
<summary>付属の日本語音声でタイムスタンプを確認する（CPU）</summary>

リポジトリのルートで実行してください。各行にはトークン、開始時刻と終了時刻（秒）、アライメントスコアが表示されます。発話の途中にある句読点は、直前のトークンの終了時刻に合わせ、長さを 0 秒とします。無音の後で発話が抜ける場合は、[`--vad` で音声を区間ごとに認識](examples/README.md#speech-after-a-pause)してみてください。この例では Nano のネイティブ版を使います。MLT-Nano、Transformers、vLLM はそれぞれ別のパッケージです。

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

## 基本的な推論

```python
from funasr import AutoModel

model = AutoModel(
    model="FunAudioLLM/Fun-ASR-Nano-2512",
    trust_remote_code=True,
    device="cuda:0",
    hub="hf"
)

result = model.generate(
    input=["audio.wav"],
    batch_size=1,
    language="日文",
)
print(result[0]["text"])
```

## FunASRパイプラインによる話者分離

この例ではFSMN-VADが音声を分割し、Fun-ASRが文字起こしし、CAM++が話者ラベルを付与します。`sentence_info`の区間はVADセグメント境界であり、checkpoint由来の文字単位タイムスタンプではありません。

```python
from funasr import AutoModel

model = AutoModel(
    model="FunAudioLLM/Fun-ASR-Nano-2512",
    trust_remote_code=True,
    remote_code="./model.py",
    device="cuda:0",
    hub="hf",
    vad_model="fsmn-vad",
    spk_model="cam++",
    spk_mode="vad_segment",
)

result = model.generate(input=["meeting.wav"], batch_size=1)
for item in result:
    if 'sentence_info' in item:
        for sent in item['sentence_info']:
            print(f"[話者{sent['spk']}] {sent['sentence']}")
```

## vLLM 高速推論

```python
from funasr.auto.auto_model_vllm import AutoModelVLLM

model = AutoModelVLLM(
    model="FunAudioLLM/Fun-ASR-Nano-2512",
    tensor_parallel_size=2,
)

results = model.generate(["audio1.wav", "audio2.wav"], language="日文")
```

詳細は [vLLM推論ガイド](docs/vllm_guide.md) をご参照ください。

<a name="性能評価"></a>

# 性能評価 📊

| モデル | GPUスピード | CPUスピード | vs Whisper-large-v3 |
|--------|-----------|-----------|-------------------|
| Fun-ASR-Nano (vLLM) | **340x** リアルタイム | — | 🚀 **26倍高速** |
| SenseVoice-Small | **170x** リアルタイム | **17x** リアルタイム | 🚀 **13倍高速** |
| Whisper-large-v3 | 13x リアルタイム | ❌ | 基準 |

<!-- qwen-audio-guide:start -->
## Qwen Audio モデルガイド

<table>
<thead>
<tr>
<th align="left" scope="col" width="19%">分野</th>
<th align="left" scope="col" width="81%">モデルリポジトリ</th>
</tr>
</thead>
<tbody>
<tr>
<th align="left" scope="row">音声認識</th>
<td><strong><a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR</a>（<a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR-Nano</a>、<a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR-MLT-Nano</a>）</strong> · <a href="https://github.com/QwenAudio/SenseVoice">SenseVoice</a></td>
</tr>
<tr>
<th align="left" scope="row">音声合成</th>
<td><a href="https://github.com/QwenAudio/CosyVoice">CosyVoice model</a>（<a href="https://github.com/QwenAudio/CosyVoice">Fun-CosyVoice 3.0</a>、<a href="https://github.com/QwenAudio/CosyVoice">CosyVoice 2.0</a>、<a href="https://github.com/QwenAudio/CosyVoice">CosyVoice 1.0</a>）</td>
</tr>
<tr>
<th align="left" scope="row">音声対話</th>
<td><a href="https://github.com/QwenAudio/Fun-Audio-Chat">Fun-Audio-Chat</a></td>
</tr>
<tr>
<th align="left" scope="row">音声理解・音声生成</th>
<td><a href="https://github.com/QwenAudio/ThinkSound">ThinkSound</a> · <a href="https://github.com/QwenAudio/FunCineForge">FunCineForge</a> · <a href="https://github.com/QwenAudio/FunMusic">FunMusic</a> · <a href="https://github.com/QwenAudio/OmniAudio">OmniAudio</a></td>
</tr>
</tbody>
</table>

<p><strong>関連ツール</strong> · <a href="https://github.com/modelscope/FunASR">FunASR</a> · <a href="https://github.com/modelscope/FunClip">FunClip</a></p>

> [!NOTE]
> **公式商用 API サービス** — 上記のオープンソースモデルに加え、チームは独自開発のクローズドソースのフラッグシップモデルも提供しています。用途に応じて、音声認識、音声合成、リアルタイム対話の API を選択できます。 <kbd>商用 API · 非公開</kbd>
> - **商用モデルシリーズ：** 音声認識：[Qwen-Audio-3.1 ASR シリーズ](https://docs.qwencloud.com/developer-guides/speech/speech-to-text-models) · 音声合成：[Qwen-Audio-3.1 TTS シリーズ](https://docs.qwencloud.com/developer-guides/speech/tts-models) · リアルタイム対話：[Qwen-Audio-3.1 Realtime シリーズ](https://docs.qwencloud.com/developer-guides/speech/s2s-models)
> - **API 接続・商用製品：** 有料 API ドキュメントは [QwenCloud](https://docs.qwencloud.com/developer-guides/getting-started/model-selection#speech) および [Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio/models#speech)、商用アプリは [CosyVoice APP / PC / Studio](https://cosyvoice.net/?lang=en) <kbd>商用製品</kbd> をご覧ください。
<!-- qwen-audio-guide:end -->

## ライセンス

[Apache 2.0](LICENSE)
