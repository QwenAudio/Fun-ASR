# 用 ms-swift 微调 Fun-ASR-Nano

[English](README.md) · [模型权重](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf) · [直接识别录音](../transformers/README.md)

准备音频和对应的转写，就能用 LoRA 微调 Nano 的语言模型。这套示例通过 ms-swift v4 的外部插件接口注册 `fun_asr_nano`，使用 Transformers 原生权重 `FunAudioLLM/Fun-ASR-Nano-2512-hf`。如果手里已有带 `model.pt` 的权重，请使用 [FunASR 训练脚本](../../docs/finetune_zh.md)。

## 在浏览器里试跑

[在 Colab 中打开微调笔记本](https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/ms_swift/quickstart.ipynb)，选择 CPU 运行时并点击**全部运行**。用两段录音训练，再试听另外两段录音并比较微调前后的转写。笔记本会从打包后的适配器重新加载权重。关闭运行时前，请保存 `nano-lora.zip`。适配器需要搭配原始 Nano 底座使用。

在本地按下文安装依赖后，在 Fun-ASR 仓库根目录将压缩包解压到新目录，用一段 16 kHz 单声道录音测试。

```bash
python -m zipfile -e nano-lora.zip downloaded-adapter
python examples/ms_swift/transcribe.py sample.wav --adapter downloaded-adapter
```

## 在 CPU 上试跑

建议使用独立的 Python 3.12 环境。ms-swift 4.6.2 会调用 PyTorch 2.16 已移除的 `torch.jit.script`。如果其他项目需要新版 PyTorch，请先创建独立环境，避免改动原有安装。已有兼容的 PyTorch 和 TorchAudio 可以保留。纯 CPU 的 Linux 环境也可以先从 [CPU 安装源](https://download.pytorch.org/whl/cpu) 安装 `"torch<2.16" torchaudio`。

```bash
git clone https://github.com/QwenAudio/Fun-ASR.git
cd Fun-ASR
python -m pip install -r examples/ms_swift/requirements.txt
python examples/ms_swift/train.py --output ./nano-lora
```

首次运行从 Hugging Face 下载约 1.66 GB 的模型权重，从[魔搭示例数据集](https://modelscope.cn/datasets/FunAudioLLM/funasr-demo)下载四段中英文录音并校验文件。转写取自仓库已有的[训练清单](../../data/train_example.jsonl)和[验证清单](../../data/val_example.jsonl)，两段用来训练，另两段用于验证。

完成两步训练后，终端会打印 `Adapter:` 和保存目录，随后在新进程里重新加载适配器，识别第一条验证录音。示例用于验证训练到重载的完整流程。评估识别效果请另准备独立测试集，比较微调前后的字错率或词错率。

## 换成自己的数据

准备两个 UTF-8 编码的 JSONL 文件，每个非空行包含一条本地路径和对应的转写。相对路径以清单文件所在目录为准。比如在 `train.jsonl` 里写入一条训练样本。

```json
{"audio":"audio/meeting-01.wav","text":"今天的会议九点开始。"}
```

在 `val.jsonl` 里使用另一段录音和它的转写。

```json
{"audio":"audio/meeting-02.wav","text":"请把会议纪要发给我。"}
```

在仓库根目录执行以下命令，每次训练使用新输出目录。

```bash
python examples/ms_swift/train.py --train train.jsonl --validation val.jsonl --output ./meeting-lora
```

- 使用 16 kHz 单声道音频，每条 0.1 至 30 秒。更长的录音请按转写边界切分。同一段录音不能同时用于训练和验证。
- 也可以读取 FunASR 单轮 `messages` 格式，本地录音写为 `<|startofspeech|>!path.wav<|endofspeech|>`。仅提取音频和助手轮次的转写，统一采用 Nano 默认转写提示词。自定义指令、语言提示和热词不会传入模型。
- 离线训练时提供两份本地清单，并加上 `--model /path/to/your/local-hf-checkpoint`。推理时也要指定同一份底座权重。通过 `--epochs`、`--batch-size` 和 `--learning-rate` 调整训练参数。
- 如使用支持 BF16 的单张 CUDA 显卡，请先安装兼容的 GPU 版 PyTorch 和 TorchAudio，再追加 `--device cuda`。显存不足时先减小批量大小。

## 用同一段录音做对比

选一段训练和验证都没用过的录音。下面以默认示例为例，训练自己的数据时将 `--adapter` 改为实际打印的目录。

```bash
python examples/ms_swift/transcribe.py sample.wav
python examples/ms_swift/transcribe.py sample.wav --adapter ./nano-lora/checkpoint-2
```

[插件](plugin.py)使用和原生推理一致的输入前缀，只有转写正文和结束符参与损失计算。秩为 4 的 LoRA 只作用于 `model.language_model` 下的 56 个查询和值投影层，训练 573,440 个参数。音频编码器和连接层保持冻结。加载适配器需要原始底座，默认通过 `--save_only_model true` 省略优化器状态。
