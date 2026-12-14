# 把一段录音发给 Fun-ASR WebSocket 服务

文件上传完，和拿到最终转写，是两件事。下面从文件发起一次转写，以客户端输出 `Done.` 并正常退出作为成功判据。这个客户端对接的是仓库里的 [WebSocket 服务](../serve_realtime_ws.py)，不是 OpenAI HTTP 转写接口。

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

运行时可能先显示临时文字。只有全部音频发送完毕、客户端请求停止后收到 `is_final: true` 且含 `sentences` 列表的结果，才显示 `Done.` 并以 0 退出。列表可以为空：服务完成了请求，不等于检测到了语音。不要把临时文字、仅有的 `stopped` 通知或正常断线当作完整转写。

- `--response-timeout` 是正的有限秒数，默认 60。它分别限制等待启动确认、可选热词确认和发送 `STOP` 后等待最终结果的时间，不限制整段录音的发送时长。
- 可选 `--hotwords '张三,北京'` 会在音频前发送热词。服务没有确认启动或热词时，客户端不会开始发送音频。
- 出错或超时是非零退出。先核对协议、端口和服务日志；服务在 `STOP` 后可能仍在解码，不要无条件重发同一录音。手动中断文件模式也不算成功。
- `--file` 和 `--mic` 只能选一个。文件模式不需要麦克风权限；只有在用户明确授权录音时才选麦克风模式。有浏览器交互需求时可另看 [浏览器客户端](../client_mic.html)。

## 用麦克风录音并拿到最后一句

先用上面的文件确认服务可用。麦克风模式会将声音实时发送给指定服务。请先取得录音和传输许可，确认 `SERVER` 指向可信地址。在同一客户端环境里，准备好系统的 PortAudio 库和支持 16 kHz 单声道输入的默认设备，再运行以下命令。

```bash
python -m pip install sounddevice
python client_python.py --server "$SERVER" --mic --response-timeout 60
```

看到 `Recording...` 后说一句话，按一次 **Ctrl+C** 停止录音。客户端会关闭输入设备、发完已采集的音频，再发送一次 `STOP`。等到 `Done.` 再读取最后的句子。等待最终结果时再次中断会退出，可能拿不到末句。

如果显示 `0 sentences`，说明服务返回了空列表。先检查默认输入设备和音量。如果显示 `Microphone session failed`，请根据提示检查启动确认、热词确认或最终结果。超时参数的含义与文件模式相同，不限制录音时长。

客户端测试用生成的 WAV、模拟录音回调和本地 WebSocket 回复检查协议，不测真实设备、识别准确率或服务延迟。服务端的连接保活参数 `--ws-ping-interval` 和 `--ws-ping-timeout` 与上述结果超时是不同的设置，详见[服务端源码](../serve_realtime_ws.py)。
