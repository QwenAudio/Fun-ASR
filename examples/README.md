# Runnable examples

## Native Transformers (start here for the Hugging Face API)

Use the [native quickstart](transformers/) with Transformers 5.17.0 or later
and the official `Fun-ASR-Nano-2512-hf` checkpoint. It includes a tested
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
python examples/quickstart.py --device cpu
python examples/quickstart.py clip.wav --device cpu --language 英文
python examples/quickstart.py clip.wav --device cpu --language 中文 --hotwords 滨海新区
```

Your own recordings use no hotwords by default. Put the file path before
`--hotwords` or separate it with `--`, as in
`python examples/quickstart.py --hotwords London -- clip.wav`.
The bundled Mandarin sample uses
`开放时间` when you omit the file path. Pass `--hotwords` with no values to
clear that hint. The script checks your file path before loading the model.

## Local subtitles

Use the original **Fun-ASR-Nano-2512** toolkit checkpoint with CTC weights.
Run from the checkout after the toolkit setup above. Try the bundled Mandarin
clip first. No WebSocket server, GPU or FFmpeg is needed for the sample.

```bash
python examples/quickstart.py --device cpu --output sample.srt
```

For a short English recording, replace `clip.wav` with your file. Each run
transcribes the audio once. Pick one output format and a new filename.

```bash
python examples/quickstart.py clip.wav --device cpu --language 英文 --output clip.vtt
python examples/quickstart.py clip.wav --device cpu --language 英文 --output clip.json
```

- SRT and WebVTT are plain subtitle tracks. JSON has a `sentence_info` array
  with `start`, `end` in milliseconds and `text`. Inspect the draft before use.
  Cues split at sentence ends, pauses and approximate length limits. The
  [live client](../docs/realtime_demo_en.md) handles streaming sessions.
- Export uses the transcript alignment. A missing or incomplete alignment
  stops the export instead of inventing timings. Check the
  [checkpoint and cache](../README.md#capability-boundaries) if this happens.
  The separate Transformers export ending in `-hf` lacks these CTC weights.
- To listen back, open your recording and SRT or WebVTT in the
  [local subtitle preview](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/sync.html#files).
  To review audio quality, use [Jev-Tiny](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/docs/transcript-review.md)
  with the same mono 16 kHz PCM16 WAV and any of the three files. Ratings
  describe sound quality, not transcription accuracy.

### Timestamps for split characters

For example, decoding the two token IDs for `郗` separately gives `��`.
Caption export joins the bytes before displaying the character. For the
same behavior in Python, import the local model from the checkout before
constructing `AutoModel` and pass `merge_byte_tokens=True` to `generate`.

```python
from funasr import AutoModel
from model import FunASRNano  # Register this checkout's implementation.

model = AutoModel(model="FunAudioLLM/Fun-ASR-Nano-2512", hub="hf", device="cpu",
                  trust_remote_code=True, remote_code="./model.py")
result = model.generate(input=["clip.wav"], cache={}, batch_size=1, merge_byte_tokens=True)
print(result[0]["timestamps"])
```

Both `timestamps` and `ctc_timestamps` use seconds. A joined entry spans the
first fragment's start through the last fragment's end. Its score is the
minimum fragment score. Omit the option to keep one entry per aligned ID.
Complete tokens keep their original boundaries and scores.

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
