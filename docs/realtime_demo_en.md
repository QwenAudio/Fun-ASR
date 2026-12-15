# Save subtitles from a WebSocket transcription

[中文](realtime_demo.md) · [Client](../client_python.py) · [Server setup](vllm_guide.md)

Start with a running, authorized [Fun-ASR WebSocket server](../serve_realtime_ws.py).
The example assumes a local endpoint on port 10095. The client sends audio
to that endpoint. Only send recordings you have permission to process.
The server runs the model separately. The client needs no GPU or weights.

## Send one recording

On Linux with Bash and Python 3.12, clone the repository and install the client
dependencies. These steps require network access. If you already have the
checkout, start inside its root and skip the first two lines.

```bash
git clone https://github.com/QwenAudio/Fun-ASR.git
cd Fun-ASR
python3.12 -m venv .venv-client
source .venv-client/bin/activate
python -m pip install 'numpy==1.26.4' 'soundfile==0.13.1' 'librosa==0.11.0' 'websockets==16.0'
python -m pip check
```

Choose one output before uploading. The following command sends the bundled
six-second WAV and saves a new subtitle file. For your own recording, replace
the WAV path. For multichannel files the client takes the first channel.

```bash
python client_python.py --server ws://127.0.0.1:10095 \
  --file runtime/llama.cpp/tests/sample.wav --output meeting.srt
```

Wait for `Done.` and exit status 0. Open the subtitles with the original recording.
Check the first and last lines against what you hear, especially across pauses.
[How to check subtitle timing](https://www.funasr.com/en/blog/generate-subtitles-srt-vtt-from-audio-video.html)

| Output name | Contents |
| --- | --- |
| `meeting.srt` | Numbered subtitles with comma-separated milliseconds |
| `meeting.vtt` | WebVTT with escaped cue text |
| `meeting.json` | An object containing `sentence_info`, a list of sentences with `text`, integer `start` and `end` in milliseconds and an optional integer `spk` |

SRT and WebVTT collapse whitespace and omit speaker IDs. SRT changes `-->`
in text to `→` to keep timing lines unambiguous. Choose JSON to preserve the
original text and line breaks. Add `--no-spk` to omit speaker IDs from JSON.
Without `--output`, the client displays results in the terminal only.
The output contains the transcript and should be kept private.

## What counts as complete?

After uploading, the client sends `STOP`. Only a final reply with
`is_final` set to true and a list of sentences is saved. Interim updates
may repeat or change. An empty final list produces an empty SRT, a WebVTT
header alone or `{"sentence_info":[]}`. A successful request can contain
no detected speech.

- For export, the server must include integer `duration_ms`. Sentence starts
  must be nondecreasing. Each end must follow its start and fall within the
  recording. Overlaps are allowed. Timing is sentence-level.
- Choose a new file in an existing local directory that supports hard links.
  Existing paths, missing directories and unsupported extensions are rejected
  before connecting. The client closes a temporary file before linking it
  under the requested name, so it cannot replace a file created during upload.
- If export fails, the final reply is missing or the session times out, the
  client exits with an error. Check the server and filesystem before retrying.
  Avoid automatic reuploads. `--response-timeout 60` bounds each acknowledgement
  and the wait for the final response in seconds, excluding upload time.
- With recording and transmission permission, `--mic` can replace
  `--file PATH`. Install PortAudio and `sounddevice` first. Press Ctrl+C once
  to finish recording, then wait for `Done.`. This mode does not save audio.

## Replay low-rated clips

Use the same mono 16 kHz PCM16 WAV and any one of the three outputs with
[Qwen-Audio-Jev](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/06e45804628b52eb85532b297de0ae33302023c7/docs/transcript-review.md).
In that checkout, substitute the paths to the matching files. For a stereo
source, keep the first channel and preserve the time origin.

```bash
python examples/review_transcript.py --audio /path/to/meeting.wav \
  --transcript /path/to/meeting.srt --validate-only
```

This step uses Python alone. It validates the time ranges and counts clips
from 1 to 30 seconds as `ready`. It cannot verify the words or detect a
different recording of the same length. The linked guide covers the separate
weights needed for scoring and how to jump to a clip in the original video.
