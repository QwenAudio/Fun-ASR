# 把一段录音发给 Fun-ASR WebSocket 服务

[English](realtime_demo_en.md)

浏览器和 Python 客户端都对接仓库里的 [WebSocket 服务](../serve_realtime_ws.py)。上传结束后还需等服务端返回终稿。

## 手机录音和视频字幕

**先离线试一次。** 在 Linux 仓库根目录运行下方命令，使用 Python 3.12，确保能从命令行调用 FFmpeg 和 `ffprobe`。[转换脚本](../examples/media_captions.py)只用 Python 标准库，无需模型、服务或联网。请使用可信的本地文件和未占用的输出名，播放前调低音量。

```bash
python3 examples/media_captions.py prepare examples/reading.mp4 listen.wav
python3 examples/media_captions.py mux examples/reading.mp4 examples/reading.srt watch.mp4
```

播放 `listen.wav`。同一句朗读重复三次，第 3 秒起噪声变大，第 6 秒起变小。用 VLC 等播放器打开 `watch.mp4`，在字幕菜单里打开新字幕轨。[中英双语字幕](../examples/reading.srt)描述剪辑变化，使用预设文字，没有运行语音识别。[音频来源与许可](../examples/README.md#media-example)

**转写自己的文件。** 先[准备客户端](#准备客户端)，确认服务正在运行且有权发送录音。下面两种方式任选一种。

- **先试听。** 运行 `python examples/media_captions.py prepare call.m4a call.wav`。如果视频有多条音轨，可加 `--audio-track 2` 选第二轨。试听后再用 `python client_python.py --server ws://127.0.0.1:10095 --file call.wav --output call.srt` 发送。
- **直接发送。** 确认授权后，在完整仓库中使用下方命令。加上 `--ffmpeg` 才会启用外部解码。客户端将临时 WAV 读入内存，删除临时文件后再连接服务。发送的是 16 kHz 单声道 PCM16 音频和用户指定的热词。

```bash
python client_python.py --server ws://127.0.0.1:10095 --ffmpeg --file meeting.mp4 --output meeting.srt
```

一条音轨上可有多个声道。两种方式默认都取第 1 音轨的第 1 声道。`--channel 2` 选第 2 声道，`--channel mix` 取双声道均值。混合前请检查是否会相互抵消。建议先用短文件，预留 WAV 占用的磁盘空间和整段解码音频所需的内存。可处理 M4A、MP4、MOV、MKV、WebM、WAV、FLAC 和 MP3 等格式，实际支持取决于本机 FFmpeg。

**把字幕放回视频。** 收到终稿后核对开头和结尾。固定偏差可以[在浏览器中预览和校准](https://qwenaudio.github.io/qwen-audio-jev/caption-gaps/sync.html?lang=zh#files)。浏览器打不开原视频时，可改用导出的 WAV 校对。调整后把下方字幕名换成校准后的文件名。

```bash
python examples/media_captions.py mux meeting.mp4 meeting.srt captioned.mp4
```

使用客户端导出的非空 UTF-8 纯文本 SRT 或 WebVTT，字幕应按时间排序且互不重叠。脚本会复制原有的所有流，包括其他音轨和字幕轨，新增一条可切换的文字字幕，并读回检查文字和时间。分享前检查所有轨道和元数据。原编码兼容 MP4 时可输出 MP4，也可试用 `captioned.mkv`。播放器处理编码预留时间的方式可能不同。遇到复杂剪辑、编码不兼容、字幕重叠或读回校验失败时，请保留原视频和独立字幕文件。

## 投屏或用 OBS 显示字幕

把 [client_mic.html](../client_mic.html) 保存到本机，用桌面浏览器打开。排练无需模型、录音或联网。

1. 点 **离线试用示例**，再点 **打开字幕窗口**，允许弹窗。**Fun-ASR Captions** 会逐句显示三条预设字幕。第 2.6 秒切换到英文问句，第 5.5 秒显示最后一句中文。再点一次 **离线试用示例** 可重播。已有转写请先下载保存。
2. 把字幕窗口移到投影屏。使用 OBS Studio 时，试用 **窗口采集** 只选这个窗口，裁掉浏览器边框。要叠加到画面上，在主页面勾选 **绿幕**，再在采集端去掉绿色背景。若浏览器打开了新标签，可把标签拖成独立窗口。先私下预览，检查字体和显示范围。
3. 处理真实语音时，按[连接步骤](#先在浏览器试字幕)操作。转写途中打开字幕窗口即可看到最近一句。如果窗口已经打开，开始新会话会自动隐藏文字。确认可以分享后点 **恢复显示**。只展示获准公开的内容。

窗口只保留最新一句，通常最多显示末尾三行。结束后末句仍会保留。点 **隐藏文字** 可立即清屏并继续转写。勾选 **显示临时结果** 可优先显示琥珀色的临时文字。临时结果可能变化，不写入下载文件，每次新会话都会取消勾选。

服务地址、文件名、说话人标签及历史记录保留在主页面。请勿分享主页面。字幕窗口不额外连接服务，取消或出错会清屏。关闭它不会影响转写与下载。需要完整时间轴时，请下载终稿 SRT 或 WebVTT。

## 先在浏览器试字幕

下载 [client_mic.html](../client_mic.html) 到本机，用浏览器打开，点 **离线试用示例**。页面用三句预设文本演示导出，不连接服务，不调用麦克风。选 **SRT**、**WebVTT** 或 **JSON** 下载到本地。切换界面语言不会改变录音的语言提示。

处理自己的录音时，请先确认服务地址和发送权限。

1. 在页面填写已获授权的 WebSocket 地址。需要时可选语言和热词 TXT 文件，每行一个词。实际支持范围取决于服务端模型。
2. 点 **选择音频文件**，选中仓库的[六秒 WAV](../runtime/llama.cpp/tests/sample.wav)，确认后点 **发送文件**。浏览器在本机解码，将所选声道转成 16 kHz 单声道 PCM。点击发送后，音频和所选热词会发往页面上的服务。
3. 等待 **已完成**，再下载 `transcript.srt`、`transcript.vtt` 或 `transcript.json`。说话人开关同时控制页面和 JSON。两种字幕只包含文字和时间。开始新会话或再次试用示例前请先保存。

**双声道通话只听到一方？** 先选文件，再用 **文件声道** 切换。点 **本地试听**，调低音量后点播放器的播放键。点 **保存 WAV** 可将选中的声音另存为 16 kHz 单声道 PCM16 文件。这两步不连接服务器，不打开麦克风，也不会清除上一次的字幕。换文件会重置为声道 1。

| 要听的内容 | 浏览器 | Python 文件模式 |
| --- | --- | --- |
| 单声道或双声道左侧 | 1，默认 | 省略参数或 `--channel 1` |
| 双声道右侧 | 2 | `--channel 2` |
| 双声道两侧的平均值 | 混合左右声道 | `--channel mix` |

混合会把两侧合成一路，不能保留独立声道。仅在两侧都允许上传时发送混音。两个声道相位相反时可能互相抵消，请先试听。声道 2 要求至少两个声道，混合只接受恰好两个声道。不匹配时客户端在连接前报错。麦克风模式不能使用 `--channel`。

仅在有权录音和传输时选择 **开始麦克风转写**。浏览器需要允许访问设备，通常需要安全上下文。点 **结束录音并获取终稿** 后继续等待。如果页面显示超时、断开或取消，本次会话不会提供下载。建立连接、等待各项确认和等待终稿的时限各为 60 秒。先检查服务再决定是否重试。成功识别后没有检测到语音时，SRT 为空文件。

**终稿不完整** 表示服务端在 `failed_segments` 中报告了失败片段。即使有文字，也可能只是初稿。浏览器和命令行都不会导出字幕，命令行以非零状态退出。先复制需要复核的文字，再按提示的毫秒区间重录，或检查服务后重发文件。时间从本次录音或文件开头算起。

## 准备客户端

需要一个已经运行、允许你发送样例音频的服务地址。下面假定它在本机 `ws://127.0.0.1:10095`。还没有服务时，先看 [vLLM 部署指南](vllm_guide_zh.md)；安装客户端不会启动模型。远端服务涉及上传数据，只使用得到授权的地址和录音，不要把本地示例端口直接暴露到公网。

以下是 Linux、Bash、Python 3.12 的文件客户端环境。它可以只用 CPU；首次获取源码和安装依赖需要网络许可，不下载模型权重。模型及其运行环境在服务端单独准备。

```bash
set -eu
git clone https://github.com/QwenAudio/Fun-ASR.git
cd Fun-ASR
python3.12 -m venv .venv-client
source .venv-client/bin/activate
python -m pip install 'numpy==1.26.4' 'soundfile==0.13.1' 'librosa==0.11.0' 'websockets==16.0'
python -m pip check
```

## 发送一段文件

留在同一终端和仓库根目录。用仓库自带的 [六秒 WAV](../runtime/llama.cpp/tests/sample.wav) 先走通流程，再换成自己有权发送的本地文件。已备齐依赖和音频时，客户端不需要再去模型站下载，但仍须能连到指定服务。

```bash
SERVER='ws://127.0.0.1:10095'
AUDIO='runtime/llama.cpp/tests/sample.wav'
python client_python.py --server "$SERVER" --file "$AUDIO" --response-timeout 60
```

运行时可能先显示临时文字。只有全部音频发送完毕、客户端请求停止后收到 `is_final: true`、含 `sentences` 列表且没有报告失败片段的结果，才显示 `Done.` 并以 0 退出。列表可以为空：服务完成了请求，不等于检测到了语音。不要把临时文字、仅有的 `stopped` 通知或正常断线当作完整转写。

- `--response-timeout` 是正的有限秒数，默认 60。它分别限制等待启动确认、可选热词确认和发送 `STOP` 后等待最终结果的时间，不限制整段录音的发送时长。
- 可选 `--hotwords '张三,北京'` 会在音频前发送热词。服务没有确认启动或热词时，客户端不会开始发送音频。
- 出错或超时是非零退出。先核对协议、端口和服务日志；服务在 `STOP` 后可能仍在解码，不要无条件重发同一录音。手动中断文件模式也不算成功。
- `--file` 和 `--mic` 只能选一个。文件模式不需要麦克风权限；只有在用户明确授权录音时才选麦克风模式。

## 保存字幕或结构化终稿

发送前选一个新文件名。默认只发送第一声道。同一段录音只需发送一次。以下命令替代上方的发送命令，适用于已有授权的本机服务。

```bash
python client_python.py --server ws://127.0.0.1:10095 \
  --file runtime/llama.cpp/tests/sample.wav --output meeting.srt
```

如果授权的双声道录音 `call.wav` 只需要右侧，改用下方命令。需要两侧时，可将 `2` 换成 `mix` 并另选新文件名。

```bash
python client_python.py --server ws://127.0.0.1:10095 \
  --file call.wav --channel 2 --output right.srt
```

出现 `Done.` 且退出码为 0 后，把生成的字幕和原音视频一起打开，核对第一句、最后一句和停顿。时间来自服务端的句子区间，单位为毫秒。终端上反复更新的临时文字不会写进文件。[如何检查字幕时间](https://www.funasr.com/blog/generate-subtitles-srt-vtt-from-audio-video.html)

| 需要的结果 | 文件名示例 | 内容 |
| --- | --- | --- |
| 播放器字幕 | `meeting.srt` | 从 1 开始的序号和逗号分隔的毫秒 |
| 网页字幕 | `meeting.vtt` | WebVTT，正文中的标记按普通文字转义 |
| 程序处理 | `meeting.json` | `sentence_info` 列表，每句有 `text`、`start`、`end`，可选整数 `spk` |

两种字幕都把连续空白合为一个空格，不加入说话人编号。SRT 正文将 `-->` 换为 `→`，防止它被误读成时间行。需要保留原文和换行时选 JSON。加 `--no-spk` 可省略 JSON 里的说话人编号。收到空终稿时，SRT 为空文件，VTT 只有文件头，JSON 为 `{"sentence_info":[]}`。

仅在发完音频并请求 `STOP` 后保存 `is_final` 为真的最终回复。服务需提供整数 `duration_ms`，各句的起点不能倒退，终点须晚于起点且不超过总时长。文件名后缀不支持、目标已存在或父目录不存在时，客户端会在连接前退出。请使用支持硬链接的本地目录。写入失败、终稿缺失或时间无效时会以非零状态退出，不覆盖已有文件。先核对错误，避免自动重传录音。输出含转写内容，请妥善保管。

三种格式都能与同一时间原点的单声道 16 kHz PCM16 WAV 一起用于 [Jev 按音质复听](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/ecf455eb1b32b90da8e4c84bcf38b4dba29c7e02/docs/transcript-review.md#中文指南)。使用浏览器时，可将发送前保存的 WAV 与同一声道的字幕配对。也可以先[试听三段公开录音](https://qwenaudio.github.io/qwen-audio-jev/speech-quality/?lang=zh)。在 Jev 仓库根目录用下面的命令检查字幕时间是否落在录音范围内。将两个路径换成实际文件路径。这一步只需要 Python，不会加载模型或上传文件。检查 `ready` 了解有多少段满足 1 到 30 秒的评分长度要求。它无法判断文字正误或区分时长相同的不同录音。

```bash
python examples/review_transcript.py --audio /path/to/meeting.wav \
  --transcript /path/to/meeting.srt --validate-only
```

## 用麦克风录音并拿到最后一句

先用上面的文件确认服务可用。麦克风模式会将声音实时发送给指定服务。请先取得录音和传输许可，确认 `SERVER` 指向可信地址。在同一客户端环境里，准备好系统的 PortAudio 库和支持 16 kHz 单声道输入的默认设备，再运行以下命令。

```bash
python -m pip install sounddevice
python client_python.py --server "$SERVER" --mic --response-timeout 60
```

需要导出时可在上方命令末尾添加 `--output meeting.json`。麦克风模式只保存转写，不保存录音。

看到 `Recording...` 后说一句话，按一次 **Ctrl+C** 停止录音。客户端会关闭输入设备、发完已采集的音频，再发送一次 `STOP`。等到 `Done.` 再读取最后的句子。等待最终结果时再次中断会退出，可能拿不到末句。

如果显示 `0 sentences`，说明服务返回了空列表。先检查默认输入设备和音量。如果显示 `Microphone session failed`，请根据提示检查启动确认、热词确认或最终结果。超时参数的含义与文件模式相同，不限制录音时长。

客户端测试用生成的 WAV、模拟录音回调和本地 WebSocket 回复检查协议，不测真实设备、识别准确率或服务延迟。服务端的连接保活参数 `--ws-ping-interval` 和 `--ws-ping-timeout` 与上述结果超时是不同的设置。

浏览器回归测试使用本机回环连接、模拟录音回调和固定回复。在已有 Node.js 18+、`playwright`（含 Chromium）及 `ws` 的测试环境中，从仓库根目录运行 `node --test tests/browser_client.cjs`。测试不访问真实麦克风，不运行识别模型。

## 收到终稿前断线怎么办

记下浏览器或终端显示的关闭码，与服务端的 `WebSocket closed code=… duration=…s` 对照。时长按连接计算，可能与音频长度不同。1000 表示连接正常关闭，仍有可能缺少终稿。1005 表示关闭帧没有携带状态码，1006 表示未收到关闭帧。仅凭这些数字无法判断断线原因。会话处理程序发生异常时，本服务端会发送 1011。若同一行有 `keepalive_timeout=true`，说明服务端等候心跳回应超时。此时客户端可能收到 1011，而服务端记录 1006。反馈问题时请勿附上私人录音、服务地址或转写内容。

先核对启动脚本。[本仓根目录的服务](../serve_realtime_ws.py)默认启用说话人区分，可加 `--disable-spk` 重启作对照。`--ws-ping-timeout` 默认为 120 秒，设为 `0` 可关闭这项超时。另一套 FunASR 服务的 `--enable-spk` 和 `--log-session-stats-interval` 参数不适用于本脚本。
