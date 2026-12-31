# Runnable examples

## Native Transformers (start here for the Hugging Face API)

Use the [native quickstart](transformers/) with Transformers 5.17.0 or later
and the official `Fun-ASR-Nano-2512-hf` checkpoint. It includes a tested
CPU script, local audio, batching, keywords and an [upload notebook](colab/fun_asr_nano_transformers.ipynb).
This path does not require the FunASR toolkit or repository-local remote code.

## Fine-tune Nano with ms-swift

[Run in Colab](https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/ms_swift/quickstart.ipynb) · [Train and reload a LoRA adapter](ms_swift/README.md) using four demo clips or your own recordings and transcripts. [中文指南](ms_swift/README_zh.md)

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

Run commands from the repository root. The inference scripts default to the bundled
`example/zh.mp3` audio inside the downloaded model and accept a custom audio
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

### Transcribe a waveform in memory

Run this from the repository root with the toolkit checkpoint. If you already
have a mono NumPy array or CPU tensor, pass it with its original sample rate
in `fs`. The model resamples it for the frontend.

```python
import soundfile as sf
from funasr import AutoModel
from model import FunASRNano  # Register the implementation from this checkout.

model = AutoModel(
    model="FunAudioLLM/Fun-ASR-Nano-2512", device="cpu",
    trust_remote_code=True, remote_code="./model.py",
)
samples, rate = sf.read("runtime/llama.cpp/tests/sample.wav", dtype="float32")
result = model.generate(input=samples, fs=rate, cache={}, language="中文")
print(result[0]["text"])  # 我想问我在滨海新区有房
```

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

### Speech after a pause

If the transcript skips a sentence after a pause, try the same recording with
`--vad`. Run this command from the repository root with a current FunASR
installation. Replace `call.wav` with your recording.

```bash
python examples/quickstart.py call.wav --device cpu --language 中文 --vad --output call.srt
```

The first run downloads FSMN-VAD from the selected hub. Nano transcribes each
detected speech region separately. Subtitle times stay relative to the start
of the file. Omit `--output call.srt` to print just the transcript. The default
command without `--vad` still processes the whole clip in one pass.

Check the result in the [local subtitle player](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/sync.html#files).
Select **Include words in preview and downloads** to keep the text when saving
a timing correction. Otherwise you get numbered placeholders such as `Cue 1`.

In a CPU test with two Mandarin clips separated by 2.5 seconds of silence,
the single pass missed the second sentence. With `--vad`, the first sentence
ended at 5.81 s and the next began at 9.28 s.

**Still missing speech?** Try replacing `--vad` with `--vad-silence-ms 800`
and choose a new output filename. With 650 ms of added silence, the default
detector returned one region. Setting this threshold recovered the second
sentence but also split the first into two regions. Compare both transcripts
before choosing a threshold. See the [Python API guide](https://www.funasr.com/en/docs/python-api.html#nano-merge-vad)
to inspect the detected boundaries.

**停顿之后漏句时**，用上面的命令逐段识别。首次运行会从所选模型站下载
FSMN-VAD，字幕时间从文件开头算起。短停顿仍漏句时，可以把 `--vad` 换成
`--vad-silence-ms 800`，更换输出文件名后重试。这也可能把完整的句子切开，
建议[对照分段结果](https://www.funasr.com/docs/python-api.html#nano-merge-vad)。
在[本地字幕校时页](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/sync.html?lang=zh#files)
勾选“在预览和下载中保留字幕原文”，导出的文件才会包含原文。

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

Try the bundled Mandarin clip, then pass your own meeting recording.
Use `--hub ms` for ModelScope or `--device cuda:0` for a GPU.

```bash
python examples/speaker_diarization.py --device cpu
python examples/speaker_diarization.py path/to/meeting.wav
python examples/speaker_diarization.py interview.wav --speakers 2
```

For a short interview with two known speakers, try `--speakers 2`. Automatic
detection can assign both voices the same label. Omit the option if unsure.
The count (1–15) guides clustering. A wrong count can split or merge voices.
Older toolkits can ignore the count on short clips.

FSMN-VAD splits the recording into speech segments. Nano transcribes each
segment and CAM++ assigns one anonymous speaker label, such as `Speaker 0`.
The times are VAD boundaries in milliseconds. A change of speaker within a
segment can be missed. This mode needs no separate punctuation model.
A silent file prints `No speech detected.` and exits normally.
If an older toolkit logs `Missing punc_model` despite printing speaker labels,
upgrade FunASR with `python -m pip install -U funasr`.

### Keep speaker labels across requests

Each request can call a different person `Speaker 0`. Use one speaker timeline
for the entire meeting, then match each saved response by time. This does not
require sending the recording to a service again.

1. Run the speaker example once on the **original, uncut** recording. Use the
   toolkit setup above. For English meetings, add `--language 英文`. Add
   `--speakers 2` only if you know there are two voices.

   ```bash
   python examples/speaker_diarization.py meeting.wav --device cpu --turns-json turns.json
   ```

   Check the printed speaker changes. Silence produces an empty list.
   If the detected count differs from the count you supplied, no file is
   written. You can use turns from another full-recording diarizer or a
   reviewed timeline such as `[{"start":100,"end":900,"spk":0},{"start":240100,"end":240900,"spk":1}]`.
   Times are integer milliseconds from the start of the meeting.

2. Pass each file with its **actual** start offset in milliseconds. For two
   requests cut at four minutes, run this from the repository root.

   ```bash
   python examples/align_speakers.py turns.json \
     --chunk 0 first.json --chunk 240000 second.json > aligned.json
   ```

   The alignment step uses only the Python standard library. For
   [Qwen-Audio-4-ASR with diarization](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-asr-http-api),
   use the original response JSON. For example, both files could contain
   `{"sentences":[{"begin_time":100,"end_time":900,"text":"Hi","speaker_id":0}]}`.
   With the timeline above, the first sentence belongs to speaker 0 and
   the second to speaker 1. The script ignores request-local IDs.

The script accepts top-level `sentences` in milliseconds, `sentence_info` from
`quickstart.py --output clip.json` in milliseconds, or timed `words` in seconds
such as `{"words":[{"word":"Hi","start":0.1,"end":0.9}]}`. Use offset 0 for
times already relative to the whole meeting. Remove duplicated content from
overlapping chunks first.

Each result has absolute `start_ms`, `end_ms`, `text`, `speaker` and `status`.
A word goes to the speaker covering the most time. A sentence spanning
different speakers stays unresolved because sentence times cannot locate a
speaker change inside the text. Review rows with `speaker: null` for gaps,
ties, simultaneous speech or multiple speakers. Coverage is insufficient
when unlabeled time equals or exceeds the winning speaker’s duration.
Accuracy depends on the supplied turns. A missed change or overlap inside
one VAD segment cannot be recovered by matching timestamps.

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
