# Fun-ASR

「[简体中文](README_zh.md)」|「[English](README.md)」|「[日本語](README_ja.md)」|「한국어」|「[Tiếng Việt](README_vi.md)」

Fun-ASR는 Tongyi Lab의 음성 인식 모델 제품군입니다. 한국어를 비롯한 31개 언어에는 **MLT-Nano**를 사용하세요. **Nano**는 중국어(광둥어 포함), 영어, 일본어를 지원합니다.

[한국어 음성 예제](https://funaudiollm-fun-asr-nano.hf.space/?demo=mlt-ko)를 재생한 뒤 **Transcribe**를 누르세요. 별도의 파일을 올리지 않아도 **Fun-ASR-MLT-Nano**의 한국어 인식 결과를 확인할 수 있습니다.

<details>
<summary>저장소를 복제하지 않고 CPU로 한국어 음성 받아쓰기</summary>

최신 FunASR와 서로 호환되는 PyTorch 및 torchaudio를 사용하세요. 처음 실행할 때 약 2 GB의 모델을 내려받습니다. 녹음은 내 컴퓨터에서 처리합니다.

```bash
python -m pip install torch torchaudio funasr
```

```python
from funasr import AutoModel

model = AutoModel(
    model="FunAudioLLM/Fun-ASR-MLT-Nano-2512", hub="hf", device="cpu",
    trust_remote_code=False, disable_update=True,
)
clip = f"{model.model_path}/example/ko.mp3"
result = model.generate(
    input=clip, language="韩文",
    llm_kwargs={"do_sample": False},
)
print(result[0]["text"])
```

내 한국어 녹음 파일을 사용하려면 `clip` 값을 `"녹음.wav"` 로 바꾸세요. `language` 인수를 생략하면 모델이 지원하는 언어 중에서 자동으로 감지합니다. 이 모델은 토큰별 타임스탬프를 제공하지 않습니다.

</details>

[Handy로 데스크톱 앱에 음성 입력하기](https://github.com/modelscope/FunASR/blob/main/docs/community_projects.md#handy) · 한국어는 **Fun-ASR Nano Multilingual**을 선택하세요. Python을 설치할 필요가 없습니다.

[CPU에서 31개 언어의 SRT 자막 만들기](https://www.funasr.com/en/docs/command-line.html#multilingual-transcription-on-cpu)

**[Windows 10/11 x64에서 오프라인 자막 만들기 (Python 불필요)](https://www.funasr.com/en/deploy/llama-cpp.html#windows-subtitles)**. 앱에는 **SenseVoiceSmall Q8**이 포함되어 있습니다. ZIP의 SHA-256을 확인하고 압축을 모두 푼 다음 `FunASR.exe`를 엽니다. WAV, MP3 또는 FLAC 파일 하나를 끌어다 놓고 **Save SRT…** 를 선택하세요.

[Windows 명령줄에서 Fun-ASR Nano로 중국어·영어·일본어 MP3를 SRT로 변환하기](#windows-subtitles)

<div align="center">
<img src="images/funasr-v2.png">
</div>

<div align="center">
<h4>
<a href="https://www.funasr.com/en/"> 홈페이지 </a>
｜<a href="#주요-기능"> 주요 기능 </a>
｜<a href="#성능-평가"> 성능 평가 </a>
｜<a href="#환경-설정"> 환경 설정 </a>
｜<a href="#사용법"> 사용법 </a>

</h4>

모델 저장소: **Fun-ASR-Nano**([ModelScope](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512), [HF / Transformers](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf) · [HF / FunASR](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512), [GGUF](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF)) · **Fun-ASR-MLT-Nano**([ModelScope](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-MLT-Nano-2512), [Hugging Face](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512))


[ModelScope 데모](https://modelscope.cn/studios/FunAudioLLM/Fun-ASR-Nano)의 기본 모델 `Fun-ASR-Nano`는 중국어(광둥어 포함), 영어, 일본어를 지원합니다. SenseVoiceSmall도 선택할 수 있습니다.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/colab/fun_asr_nano_transformers.ipynb)

[실행 가능한 예제](examples/README.md)는 quickstart 추론, 직접 추론, 화자 분리, vLLM 배치 추론, Streaming SDK를 다룹니다.

</div>

> **MOSS-Transcribe-Diarize:** OpenMOSS의 서드파티 모델로 오프라인 장시간 전사, timestamp, 익명 speaker label을 한 번에 처리합니다. FunASR service, Docker, Kubernetes, vLLM, SGLang, LocalAI, FunClip 배포 경로를 사용할 수 있습니다. [MOSS 배포 ->](https://www.funasr.com/deploy/moss-transcribe-diarize.html)

| 모델 | 지원 작업 | 학습 데이터 | 파라미터 |
| :---: | :---: | :---: | :---: |
| Fun-ASR-Nano <br> ([⭐](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512) [HF / Transformers](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf) · [HF / FunASR](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512)) | 중국어·영어·일본어 음성 인식. 중국어 7개 방언 + 26개 지역 억양 지원. 영어·일본어도 다양한 억양 대응. 가사 인식·랩 음성 인식 탑재. | 수천만 시간 | 8억 |
| Fun-ASR-MLT-Nano <br> ([⭐](https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-MLT-Nano-2512) [🤗](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512)) | 중국어, 영어, 광둥어, 일본어, 한국어, 베트남어, 인도네시아어, 태국어, 말레이어, 필리핀어, 아랍어, 힌디어 등을 포함한 31개 언어 음성 인식. | 수십만 시간 | 8억 |

CPU/엣지 환경에서는 Fun-ASR-Nano를 llama.cpp / GGUF 런타임으로 단일 바이너리 실행할 수 있습니다(Python/GPU 불필요, FSMN-VAD 내장). 이 GGUF 경로는 Nano의 중국어·영어·일본어 및 중국어 방언 범위에 해당하며, 한국어 인식은 위의 MLT-Nano/FunASR GPU 경로를 사용하세요. [funasr.com/llama-cpp](https://www.funasr.com/llama-cpp.html) · [Nano GGUF](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF) · [FSMN-VAD GGUF](https://huggingface.co/FunAudioLLM/fsmn-vad-GGUF)

<a id="windows-subtitles"></a>
<details>
<summary>Fun-ASR Nano · Windows x64 명령줄에서 MP3를 SRT로 변환하기</summary>

1. [FunASR v0.2.6 CPU 패키지](https://github.com/modelscope/FunASR/releases/download/runtime-llamacpp-v0.2.6/funasr-llamacpp-windows-x64.zip)를 빈 폴더에 압축 해제합니다. 패키지에 포함된 `llama-funasr-cli.exe`는 `--srt`를 지원합니다. 이 저장소의 소스로 빌드한 같은 이름의 프로그램은 이 옵션을 지원하지 않습니다.
2. [인코더](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/51dcf4922439c10e0c2e59bc99be8a343d2fe71f/funasr-encoder-f16.gguf), [Q4 디코더](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/51dcf4922439c10e0c2e59bc99be8a343d2fe71f/qwen3-0.6b-q4km.gguf), [음성 구간 검출 모델](https://modelscope.cn/models/FunAudioLLM/fsmn-vad-GGUF/resolve/f04fc3013641c8d59c156e2cbf171c1ad596f74d/fsmn-vad.gguf)(총 약 955 MB)을 실행 파일과 같은 폴더에 저장합니다. 중국어, 영어 또는 일본어 MP3 파일도 `my recording.mp3`라는 이름으로 이 폴더에 복사합니다.
3. 이 폴더에서 명령 프롬프트(`cmd.exe`)를 열고 아래 코드 전체를 붙여 넣으세요. 변환이 성공해야 `meeting.srt`가 저장됩니다. 같은 이름의 파일이 있으면 먼저 이름을 바꿔 두 파일을 모두 보관하세요. 변환에 실패하면 파일 이름을 확인하고 다시 실행하세요.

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

# Transformers 네이티브 빠른 시작

Transformers 5.17.0 이상을 사용하세요. 아래 명령은 요구 사항을 충족하는 기존 패키지를 유지합니다. 하드웨어에 맞는 동일한 버전의 torch와 torchaudio를 사용하세요. FunASR toolkit 설치나 원격 Python 코드가 필요 없습니다. 기본 Nano는 중국어·영어·일본어를 지원하며 31개 언어의 MLT는 별도 checkpoint입니다.

```bash
python -m pip install "transformers>=5.17.0" torch torchaudio numpy librosa soundfile
```

[Python 가이드](https://www.funasr.com/en/docs/native-transformers.html) · [로컬 오디오·배치·키워드](examples/transformers/) · [Notebook](examples/colab/fun_asr_nano_transformers.ipynb) · [Space](https://huggingface.co/spaces/FunAudioLLM/Fun-ASR-Nano)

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

<a name="주요-기능"></a>

# 주요 기능 🎯

- **원거리·고소음 환경 대응**: 회의실, 차량, 공장 등 고소음 환경에 최적화, 인식 정확도 **93%** 달성
- **31개 언어 다국어 지원(MLT-Nano)**: 동아시아·동남아시아 언어를 중심으로 31개 언어 인식
- **한국어 지원**: Fun-ASR-MLT-Nano를 통한 한국어 음성 인식
- **핫워드 기능**: 도메인 특정 용어의 인식 정확도 향상
- **FunASR 파이프라인 화자 분리**: 별도의 FSMN-VAD와 CAM++를 조합해 화자 레이블 생성
- **vLLM 추론 엔진**: 배치 추론으로 최대 340배 실시간 속도

<a name="환경-설정"></a>

# 환경 설정 🐍

[FunASR Python 패키지](https://pypi.org/project/funasr/)와 모델 가중치는 별도로 배포됩니다. 이 저장소의 소스 코드를 사용할 때는 [requirements.txt](requirements.txt)에 명시된 의존성을 설치하세요. Python을 사용하지 않는 경우에는 [llama.cpp 런타임](https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.6)도 있습니다.

```shell
git clone https://github.com/QwenAudio/Fun-ASR.git
cd Fun-ASR
pip install -r requirements.txt
```

<a name="사용법"></a>

# 기능 범위

- [x] 토큰별 타임스탬프
  > [Hugging Face](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/ed5c98c5b042d340472622e03ae56e40ff752bb2) (`hub="hf"`) 또는 [ModelScope](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512) (`hub="ms"`)에서 제공하는 최신 `FunAudioLLM/Fun-ASR-Nano-2512`에는 학습된 CTC 텐서 86개가 모두 포함되어 있습니다. `model.pt`의 SHA-256은 `81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499`입니다.
  >
  > `timestamps`가 없으면 새 폴더에 다시 다운로드하고 이 저장소의 최신 `model.py`를 사용하세요. 이전 버전 [`272c57b82523ada6fd87095e955f8e29100979ab`](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/272c57b82523ada6fd87095e955f8e29100979ab)(SHA-256 `55ae0d2fee369f0f11cce0795f6927934ad17cf11b278a7e56a51272074160bb`)은 전사만 지원합니다. [#70](https://github.com/QwenAudio/Fun-ASR/issues/70) · [FunASR #3496](https://github.com/modelscope/FunASR/issues/3496)
- **화자 분리**: Nano/MLT 체크포인트 자체는 화자 레이블을 출력하지 않습니다. FunASR에서 `fsmn-vad`와 `cam++`를 조합합니다.

# 사용법 🛠️

[CPU에서 짧은 녹음으로 자막 만들기](examples/README.md#local-subtitles). 기본 Nano 모델로 WebSocket 서버 없이 SRT, WebVTT 또는 타임스탬프가 포함된 JSON을 저장할 수 있습니다. 기본 모델의 중국어 예제로 시작합니다.

```bash
python examples/quickstart.py --device cpu --output sample.srt
```

<details>
<summary>CPU에서 예제 일본어 음성의 타임스탬프 확인하기</summary>

저장소 루트에서 실행하세요. 각 행은 토큰, 시작 및 종료 시간(초), 정렬 점수를 표시합니다. 발화 중간의 문장 부호는 앞 토큰이 끝나는 시점에 표시되며 길이는 0초입니다. 정적 이후 발화가 누락되면 [`--vad`로 구간별 인식](examples/README.md#speech-after-a-pause)을 시도해 보세요. 이 예제는 기본 Nano 모델을 사용합니다. 한국어용 MLT-Nano와 Transformers, vLLM은 각각 별도 패키지를 사용합니다.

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

## 기본 추론

```python
from funasr import AutoModel

model = AutoModel(
    model="FunAudioLLM/Fun-ASR-MLT-Nano-2512",  # 한국어는 MLT 모델 사용
    trust_remote_code=True,
    device="cuda:0",
    hub="hf"
)

result = model.generate(
    input=["audio.wav"],
    batch_size=1,
    language="韩文",
)
print(result[0]["text"])
```

## FunASR 파이프라인을 사용한 화자 분리

이 예제에서는 FSMN-VAD가 오디오를 분할하고, Fun-ASR가 전사하며, CAM++가 화자 레이블을 지정합니다. `sentence_info` 구간은 VAD 세그먼트 경계이며 체크포인트 기반 문자 단위 타임스탬프가 아닙니다.

```python
from funasr import AutoModel

model = AutoModel(
    model="FunAudioLLM/Fun-ASR-MLT-Nano-2512",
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
            print(f"[화자{sent['spk']}] {sent['sentence']}")
```

<a name="성능-평가"></a>

# 성능 평가 📊

| 모델 | GPU 속도 | CPU 속도 | vs Whisper-large-v3 |
|------|---------|---------|-------------------|
| Fun-ASR-Nano (vLLM) | **340x** 실시간 | — | 🚀 **26배 빠름** |
| SenseVoice-Small | **170x** 실시간 | **17x** 실시간 | 🚀 **13배 빠름** |
| Whisper-large-v3 | 13x 실시간 | ❌ | 기준 |

<!-- qwen-audio-guide:start -->
## Qwen Audio 모델 가이드

<table>
<thead>
<tr>
<th align="left" scope="col" width="19%">분야</th>
<th align="left" scope="col" width="81%">모델 저장소</th>
</tr>
</thead>
<tbody>
<tr>
<th align="left" scope="row">음성 인식</th>
<td><strong><a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR</a>（<a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR-Nano</a>、<a href="https://github.com/QwenAudio/Fun-ASR">Fun-ASR-MLT-Nano</a>）</strong> · <a href="https://github.com/QwenAudio/SenseVoice">SenseVoice</a></td>
</tr>
<tr>
<th align="left" scope="row">음성 합성</th>
<td><a href="https://github.com/QwenAudio/CosyVoice">CosyVoice model</a>（<a href="https://github.com/QwenAudio/CosyVoice">Fun-CosyVoice 3.0</a>、<a href="https://github.com/QwenAudio/CosyVoice">CosyVoice 2.0</a>、<a href="https://github.com/QwenAudio/CosyVoice">CosyVoice 1.0</a>）</td>
</tr>
<tr>
<th align="left" scope="row">음성 대화</th>
<td><a href="https://github.com/QwenAudio/Fun-Audio-Chat">Fun-Audio-Chat</a></td>
</tr>
<tr>
<th align="left" scope="row">오디오 이해 및 생성</th>
<td><a href="https://github.com/QwenAudio/ThinkSound">ThinkSound</a> · <a href="https://github.com/QwenAudio/FunCineForge">FunCineForge</a> · <a href="https://github.com/QwenAudio/FunMusic">FunMusic</a> · <a href="https://github.com/QwenAudio/OmniAudio">OmniAudio</a></td>
</tr>
</tbody>
</table>

<p><strong>관련 도구</strong> · <a href="https://github.com/modelscope/FunASR">FunASR</a> · <a href="https://github.com/modelscope/FunClip">FunClip</a></p>

> [!NOTE]
> **공식 상용 API 서비스** — 위 오픈소스 모델과 함께 팀이 자체 개발한 비공개 플래그십 모델도 제공합니다. 작업에 따라 음성 인식, 음성 합성 또는 실시간 대화 API를 선택할 수 있습니다. <kbd>상용 API · 비공개</kbd>
> - **상용 모델 시리즈:** 음성 인식: [Qwen-Audio-3.1 ASR 시리즈](https://docs.qwencloud.com/developer-guides/speech/speech-to-text-models) · 음성 합성: [Qwen-Audio-3.1 TTS 시리즈](https://docs.qwencloud.com/developer-guides/speech/tts-models) · 실시간 대화: [Qwen-Audio-3.1 Realtime 시리즈](https://docs.qwencloud.com/developer-guides/speech/s2s-models)
> - **유료 API 및 상용 앱:** API 문서는 [QwenCloud](https://docs.qwencloud.com/developer-guides/getting-started/model-selection#speech) 및 [Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio/models#speech)에서, 상용 애플리케이션은 [CosyVoice APP / PC / Studio](https://cosyvoice.net/?lang=en) <kbd>상용 제품</kbd>에서 확인하세요.
<!-- qwen-audio-guide:end -->

## 라이선스

[Apache 2.0](LICENSE)
