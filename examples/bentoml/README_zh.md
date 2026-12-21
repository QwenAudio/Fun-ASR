# 用 BentoML 在 CPU 上转写录音

[English](README.md)

在本机启动 Fun-ASR-Nano，把录音发送到 `POST /v1/audio/transcriptions` 即可得到文字。
可以直接用 BentoML 启动。如果已经在用 OpenLLM 管理模型，也可以通过它启动同一个服务。
示例使用一个 CPU 工作进程，一次处理一个请求。

## 准备独立环境

从 Fun-ASR 仓库根目录开始。使用 Linux x86-64、Python 3.12、FFmpeg、libsndfile、curl 和 Bash。
OpenLLM 启动方式还需要 Git（实测版本为 2.43）。先把两个 CPU 轮包下载到独立目录，供安装程序使用。

```bash
cd examples/bentoml
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install uv==0.13.15
python -m pip download --no-deps --only-binary=:all: -d .venv/cpu-wheels \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.10.0+cpu torchaudio==2.10.0+cpu
export UV_FIND_LINKS="$PWD/.venv/cpu-wheels"
```

下面两种启动方式任选一种。首次启动会从 Hugging Face 下载 Nano 和 VAD 模型。
FunASR 通过 `trust_remote_code=True` 加载模型代码，请使用可信来源。
服务没有身份验证，请保持仅监听本机。此服务依赖 FunASR 的内部模块。
请使用 [requirements.txt](requirements.txt) 中已测试的依赖，升级 FunASR 前核对 [service.py](service.py) 中的导入路径。

## 用 BentoML 启动

```bash
uv pip install bentoml==1.4.8 -r requirements.txt
bentoml serve service:NanoASR --host 127.0.0.1 --port 18417
```

## 或者用 OpenLLM 启动

在准备好的环境中执行下面的命令。请保留 `UV_FIND_LINKS`，让 OpenLLM 创建的服务环境也能找到 CPU 轮包。

```bash
uv pip install openllm==0.6.30 bentoml==1.4.8 typer==0.20.0 setuptools==80.9.0 uv==0.13.15
bash serve-openllm.sh
```

[启动脚本](serve-openllm.sh)构建 Bento，并在 OpenLLM 0.6.30 中临时注册本机 Git 模型目录。
脚本保留你原有的目录配置，退出时清理临时目录。此示例使用自定义目录。
启动日志中的聊天链接与转写无关，使用下面的音频接口即可。

如果默认临时目录在共享文件系统上，请先把 `TMPDIR` 指向有足够空间的本机目录，
避免其他进程占用依赖文件导致清理失败。

## 试一段录音

另开一个终端，等 `/v1/models` 返回的列表包含 `fun-asr-nano` 后，发送[英文样例](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/ed5c98c5b042d340472622e03ae56e40ff752bb2/example)。

```bash
base=http://127.0.0.1:18417/v1
curl -fsS "$base/models"
curl -fL 'https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/resolve/ed5c98c5b042d340472622e03ae56e40ff752bb2/example/en.mp3' -o nano-en.mp3
curl -fsS "$base/audio/transcriptions" \
    -F model=fun-asr-nano -F response_format=json -F file=@nano-en.mp3
```

这段录音在 CPU 上的返回结果如下。

```json
{"text":"The tribal chieftain called for the boy, and presented him with fifty pieces of gold."}
```

把 `@nano-en.mp3` 换成 `@recording.wav` 即可测试自己的录音。
如需指定语言，可追加 `-F language=zh`、`-F language=en` 或 `-F language=ja`。
按 Ctrl+C 停止服务。如果安装时找不到 `torch==2.10.0+cpu`，请在启动服务的终端检查
`$UV_FIND_LINKS` 目录中是否包含两个轮包。
