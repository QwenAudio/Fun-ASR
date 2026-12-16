# Runnable examples

## Native Transformers (start here for the Hugging Face API)

Use the [native quickstart](transformers/) for the released `transformers==5.17.0`
package and the official `Fun-ASR-Nano-2512-hf` checkpoint. It includes a tested
CPU script, local audio, batching, keywords and an [upload notebook](colab/fun_asr_nano_transformers.ipynb).
This path does not require the FunASR toolkit or repository-local remote code.

## Media example

Try [the nine-second video](reading.mp4) and its [bilingual captions](reading.srt)
from the repository root with Python 3.12, FFmpeg and ffprobe.
Choose new output names. These two commands run locally without a model or server.

```bash
python3 examples/media_captions.py prepare examples/reading.mp4 listen.wav
python3 examples/media_captions.py mux examples/reading.mp4 examples/reading.srt watch.mp4
```

Enable the new track in your player. At 3 s and 6 s you should hear the
noise change and see the label switch. These cues describe the edits.
[Transcribe a real recording](../docs/realtime_demo_en.md#from-a-phone-recording-or-video-to-subtitles) · [手机录音和视频字幕](../docs/realtime_demo.md#手机录音和视频字幕)

**Audio credit**　[LibriSpeech test-clean](https://www.openslr.org/12/)
`6930-75918-0000`, read by Nolan Fout. Vassil Panayotov, Guoguo Chen,
Daniel Povey and Sanjeev Khudanpur. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The first three seconds were repeated with two levels of added noise,
encoded as AAC and paired with a waveform visualization.

## Local transcription API on CPU

[Start the service with BentoML or OpenLLM](bentoml/) and send an audio file with curl.
The service uses its own Python environment. [中文指南](bentoml/README_zh.md)

## FunASR toolkit examples

The remaining scripts use the original toolkit checkpoint and a separate
environment. Install the base requirements for these scripts only:

```bash
pip install -r requirements.txt
```

Run commands from the repository root. Each script defaults to the bundled
`example/zh.mp3` audio inside the downloaded model and accepts a custom audio
path when you want to test your own file.

## Quickstart with `funasr.AutoModel`

```bash
python examples/quickstart.py --hub hf --device cuda:0
python examples/quickstart.py path/to/audio.wav --language 中文 --hotwords 开放时间
```

## Direct model inference

Use this when you want to call `model.py` directly without the high-level
`AutoModel` wrapper.

```bash
python examples/direct_inference.py --device cuda:0
python examples/direct_inference.py path/to/audio.wav
```

## Speaker diarization

This example enables VAD, CAM++ speaker labels, and punctuation restoration.

```bash
python examples/speaker_diarization.py --hub hf --device cuda:0
python examples/speaker_diarization.py path/to/meeting.wav
```

## vLLM offline batch inference

Install vLLM before running this example:

```bash
pip install "funasr>=1.3.26" "vllm>=0.12.0"
python examples/vllm_batch.py --tensor-parallel-size 1
python examples/vllm_batch.py audio1.wav audio2.wav --hotwords 张三 北京
```

`AutoModelVLLM` decodes each input in a single pass. For long meetings, segment
the audio first or use the `AutoModel(..., vad_model="fsmn-vad")` path.

## Streaming SDK

Install vLLM before running this example:

```bash
pip install "funasr>=1.3.26" "vllm>=0.12.0"
python examples/streaming_sdk.py --hub hf --chunk-ms 720
python examples/streaming_sdk.py path/to/audio.wav
```
