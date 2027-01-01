# Save subtitles from a WebSocket transcription

[中文](realtime_demo.md) · [Client](../client_python.py) · [Server setup](vllm_guide.md)

## From a phone recording or video to subtitles

**Try it offline.** From the repository root on Linux, use Python 3.12
and FFmpeg with `ffprobe` on PATH. The [standalone helper](../examples/media_captions.py)
needs no Python packages, model or server. Use trusted local files and new
output names. Start at low volume.

```bash
python3 examples/media_captions.py prepare examples/reading.mp4 listen.wav
python3 examples/media_captions.py mux examples/reading.mp4 examples/reading.srt watch.mp4
```

Play `listen.wav`. The same reading repeats with more noise at 3 s and
less noise at 6 s. Open `watch.mp4` in a player such as VLC and enable the
subtitle track. The [three bilingual labels](../examples/reading.srt)
describe the edits. No recognition took place. [Audio source and license](../examples/README.md#media-example)

**Transcribe your own file.** Follow [client setup](#send-one-recording)
and confirm that you can share the selected audio with the running server.
Choose one of these paths.

- **Listen first.** Run `python examples/media_captions.py prepare call.m4a call.wav`.
  For a video with two audio tracks, append `--audio-track 2` to select the second.
  Play the WAV before sending it with
  `python client_python.py --server ws://127.0.0.1:10095 --file call.wav --output call.srt`.
- **Send directly.** With permission to transmit, use the full checkout.
  The client decodes to a temporary WAV, reads it into memory and removes it
  before connecting. The server receives mono 16 kHz PCM16 and any requested hotwords.
  FFmpeg is only used when you specify `--ffmpeg`.

```bash
python client_python.py --server ws://127.0.0.1:10095 --ffmpeg --file meeting.mp4 --output meeting.srt
```

An audio track can hold several channels. Both paths default to track 1,
channel 1. Use `--channel 2` for the second channel or `--channel mix` to
average a stereo pair. Check the result for cancellation. Leave enough
space for the WAV and memory for the entire decoded clip. Try a short file
first. Supported inputs include M4A, MP4, MOV, MKV, WebM, WAV, FLAC and MP3
when your FFmpeg build can decode them.

**Put the subtitles back.** After a successful final result, check the
beginning and end. If the delay is constant, [preview and shift the file
locally](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/sync.html#files).
If your browser cannot play the video, use the prepared WAV for timing.
Substitute the corrected filename if needed.

```bash
python examples/media_captions.py mux meeting.mp4 meeting.srt captioned.mp4
```

Use a nonempty plain UTF-8 SRT or WebVTT from the client with ordered,
non-overlapping cues. The helper copies all existing streams, including
other audio and subtitle tracks. Review them and the metadata before sharing.
It adds a selectable text track and checks the stored words and times.
Use MP4 for compatible streams or try `captioned.mkv` for Matroska.
Player support varies. Some players count codec pre-roll differently.
For complex edits, incompatible codecs, overlapping lines or a failed
readback, keep the original video and separate captions together.

## Show captions on a second screen

Save [client_mic.html](../client_mic.html) locally and open it in a desktop
browser. You can rehearse without a model, audio or internet access.

1. Choose **Try offline sample**, then **Open captions**. Allow the pop-up.
   **Fun-ASR Captions** shows three preset lines one by one. The English
   question appears at 2.6 s and the final Chinese line at 5.5 s. Click
   **Try offline sample** again to replay. Save any real transcript first.
2. Move **Fun-ASR Captions** to the projector. For OBS Studio, try **Window
   Capture** on that window alone. Crop out browser controls. For an overlay,
   select **Green screen** on the main page and key out green in the capture.
   Check a private preview before going live. If the browser opens a tab,
   move it to a separate window. Use a font that covers the expected languages.
3. For real speech, follow the [connection steps](#try-captions-in-a-browser).
   Opening the caption window during transcription shows the latest sentence.
   If the window is already open, starting a session blanks it. Choose
   **Show text** when ready. Only share speech you have permission to show.

The window shows the end of one sentence (up to three lines at normal
sizes). The last line stays visible after completion. **Hide text** clears
the view immediately without stopping transcription. **Show drafts** opts
in to provisional words in amber in place of the latest sentence. They can
change and never enter the downloads. Every new session resets this option.

The main page retains the server address, file name, speaker labels and
history. Keep it private. The additional window opens no second connection.
It clears on failure or cancellation. Closing it leaves transcription and
downloads available. For the full timed track use the final SRT or WebVTT.

## Try captions in a browser

Save [client_mic.html](../client_mic.html) locally and open it in your browser.
Select **Try offline sample** to download SRT, WebVTT or JSON from three
preset lines. This works without a server, microphone or model.

For your own audio, confirm the server address and permission to send the
recording. Select a language hint or a hotword TXT file (one word per line)
if supported by the server. Switching the interface language does not change
the hint.

1. Select **Choose audio file** and pick the [six-second WAV](../runtime/llama.cpp/tests/sample.wav).
2. Select **Send file**. The browser decodes the selected channel locally and
   sends 16 kHz mono PCM and any selected hotwords to the configured address.
3. Wait for **Done** and download `transcript.srt`, `transcript.vtt` or
   `transcript.json`. The speaker checkbox affects the screen and JSON.
   Both caption files contain just timing and text. Save your result before
   starting again or trying the sample.

**Only hearing one side of a call?** Choose a file, set **File channel**
and click **Preview locally**. Start at low volume and press play.
**Save WAV** keeps a copy of the selected audio as mono 16 kHz PCM16.
Previewing and saving use no microphone or server and leave previous captions
available. Choosing a new file resets the selection to channel 1.

| Audio to send | Browser | Python file mode |
| --- | --- | --- |
| Mono or left side of stereo | 1 (default) | Omit the option or use `--channel 1` |
| Right side of stereo | 2 | `--channel 2` |
| Average of both stereo channels | Mix left and right | `--channel mix` |

Mixing combines both sides into one stream. Send a mix only if both sides
may be shared. Opposite phases can cancel out, so listen first. Channel 2
requires at least two channels and mixing requires exactly two. A mismatch
stops the client before it connects. The microphone cannot use `--channel`.

Use **Start microphone** only with permission to record and transmit.
The browser requires device access, usually in a secure context. Choose
**Finish recording** and wait for the final reply. Connecting, each server
acknowledgement and the final reply have separate 60-second timeouts.
A timeout, disconnect before the final reply or cancellation leaves no
download. Check the service before retrying. A successful final reply with no
detected speech produces an empty SRT file.

**Incomplete transcript** means the server reported one or more failures in
`failed_segments`. Some text may come from a preview. Neither client exports
a file, and the Python client exits with an error. Copy any text you want to
review before retrying. The intervals are in milliseconds from the start of
the file or recording. Check the server before resending the file or
recording those parts again.

## Before you connect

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
the WAV path. The default is channel 1.

```bash
python client_python.py --server ws://127.0.0.1:10095 \
  --file runtime/llama.cpp/tests/sample.wav --output meeting.srt
```

For the right side of an authorized stereo recording named `call.wav`,
use this command instead. To send both sides together, replace `2`
with `mix` and choose another unused output name.

```bash
python client_python.py --server ws://127.0.0.1:10095 \
  --file call.wav --channel 2 --output right.srt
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

After uploading, the client sends `STOP`. The client saves only replies with
`is_final` set to true, a list of sentences and no reported failures.
Interim updates may repeat or change. An empty final list produces an empty SRT, a WebVTT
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

## If a connection ends early

If a client loses the connection before the final reply, note the close
code in the browser or terminal. Compare it with the server's
`WebSocket closed code=… duration=…s` line. Duration measures the connection,
not the uploaded audio. A normal close (1000) can still leave an unfinished
transcript. A close frame without a code gives 1005. Without a close frame
you may see 1006. Neither identifies the cause. This server sends 1011 if
the session handler fails. If the same log line includes `keepalive_timeout=true`,
the server timed out waiting for a pong. The client may receive 1011 while
the server logs 1006. Leave private audio, URLs and transcripts out of bug reports.

Check which server you launched. The [script in this repository](../serve_realtime_ws.py)
enables speaker tracking by default. For a comparison, restart it with
`--disable-spk`. The default `--ws-ping-timeout` is 120 seconds. Setting it
to `0` disables that timeout. The separate FunASR service has different
options. Do not pass `--enable-spk` or `--log-session-stats-interval` to this script.

## Replay low-rated clips

Use the same mono 16 kHz PCM16 WAV and any one of the three outputs with
[Qwen-Audio-Jev](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/ecf455eb1b32b90da8e4c84bcf38b4dba29c7e02/docs/transcript-review.md).
In that checkout, substitute the paths to the matching files. Use the same
channel selection and time origin. For a browser upload, use the WAV saved
from the preview. You can also [try three clips online](https://qwenaudio.github.io/qwen-audio-jev/speech-quality/?lang=en).

```bash
python examples/review_transcript.py --audio /path/to/meeting.wav \
  --transcript /path/to/meeting.srt --validate-only
```

This step uses Python alone. It validates the time ranges and counts clips
from 1 to 30 seconds as `ready`. It cannot verify the words or detect a
different recording of the same length. The linked guide covers the separate
weights needed for scoring and how to jump to a clip in the original video.

For the browser regression tests, use Node.js 18+ with `playwright` (including Chromium) and `ws` installed. Run `node --test tests/browser_client.cjs` from the repository root. The tests use loopback, simulated capture and fixed replies without accessing a microphone or running an ASR model.
