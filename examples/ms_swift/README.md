# Fine-tune Fun-ASR-Nano with ms-swift

[简体中文](README_zh.md) · [Model](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf) · [Transcribe without training](../transformers/README.md)

Use a short recording and a reference transcript to adapt Nano's language model. This recipe registers `fun_asr_nano` through the ms-swift v4 external plugin interface. It uses the native Transformers checkpoint `FunAudioLLM/Fun-ASR-Nano-2512-hf`. For a toolkit checkpoint containing `model.pt`, follow the [FunASR recipe](../../docs/finetune.md).

## Run in a browser

[Open the training notebook in Colab](https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/ms_swift/quickstart.ipynb) and select a CPU runtime. Choose **Run all** to train on two recordings and compare transcripts on two separate clips. Save `nano-lora.zip` before disconnecting. The notebook reloads the exported weights for the comparison. They still require the original Nano base model.

To use the download locally, install the dependencies below. In the Fun-ASR repository root, unpack the ZIP into a new directory and transcribe a 16 kHz mono recording.

```bash
python -m zipfile -e nano-lora.zip downloaded-adapter
python examples/ms_swift/transcribe.py sample.wav --adapter downloaded-adapter
```

## First run on CPU

Use a fresh Python 3.12 environment. ms-swift 4.6.2 uses `torch.jit.script`, removed in PyTorch 2.16. Use a separate environment if other projects need newer PyTorch. Keep a compatible PyTorch and TorchAudio pair if already installed. For Linux CPU-only environments, you can install `"torch<2.16" torchaudio` from the [CPU wheel index](https://download.pytorch.org/whl/cpu) first.

```bash
git clone https://github.com/QwenAudio/Fun-ASR.git
cd Fun-ASR
python -m pip install -r examples/ms_swift/requirements.txt
python examples/ms_swift/train.py --output ./nano-lora
```

The first run fetches about 1.66 GB of model weights from Hugging Face and four short Chinese and English recordings from the [ModelScope demo dataset](https://modelscope.cn/datasets/FunAudioLLM/funasr-demo). It checks their hashes and reads the transcripts from the repository's [training](../../data/train_example.jsonl) and [validation](../../data/val_example.jsonl) examples. Two examples train the adapter and two are held out.

After two steps, look for `Adapter:` and the transcript of the first validation recording. The launcher starts a new process to reload the saved weights. This small example checks the training and reload path. Use an independent test set and CER or WER to measure recognition quality.

## Train on your recordings

Create two UTF-8 JSONL files. Each nonblank line pairs one local file with its exact transcript. Paths are relative to the JSONL file. Use separate recordings in the two splits. For example, put this line in `train.jsonl`:

```json
{"audio":"audio/meeting-01.wav","text":"今天的会议九点开始。"}
```

Put a different recording and its transcript in `val.jsonl`:

```json
{"audio":"audio/meeting-02.wav","text":"请把会议纪要发给我。"}
```

Run from the repository root, using a new output directory each time:

```bash
python examples/ms_swift/train.py --train train.jsonl --validation val.jsonl --output ./meeting-lora
```

- Use mono, 16 kHz audio from 0.1 to 30 seconds. Split longer files at transcript boundaries. Keep each audio file in one split.
- The converter also reads the single-turn FunASR `messages` format with a local `<|startofspeech|>!path.wav<|endofspeech|>` span. It uses the recording and assistant transcript. All examples use Nano's default transcription prompt. Custom instructions, language hints and hotwords are not carried over.
- To run offline, supply both local manifests and `--model /path/to/your/local-hf-checkpoint`. Use the same base for inference. To change the training schedule, set `--epochs`, `--batch-size` or `--learning-rate`.
- For one BF16-capable CUDA GPU, install a matching CUDA build of PyTorch and TorchAudio and append `--device cuda`. Reduce the batch size if memory is limited.

## Compare on the same recording

Use a recording outside both splits. Pass the checkpoint directory printed by the launcher. The example below uses the default demo adapter.

```bash
python examples/ms_swift/transcribe.py sample.wav
python examples/ms_swift/transcribe.py sample.wav --adapter ./nano-lora/checkpoint-2
```

The [plugin](plugin.py) builds the same prefix as the native processor does for generation. Only the transcript and end token contribute to the loss. Rank-4 LoRA targets the 56 query and value projections under `model.language_model` (573,440 trainable parameters). Audio encoder and projection weights stay frozen. The saved adapter requires the original base model. Training uses `--save_only_model true` and omits optimizer state.
