"""Fine-tune the native Fun-ASR-Nano checkpoint with ms-swift v4 and LoRA."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from nano_data import check_splits, checkpoint, demo_split, read_split

HERE = Path(__file__).resolve().parent
# q_proj and v_proj also exist in the audio encoder and projector.
TARGET = r"^model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)$"


def final_adapter(out):
    # A run can also keep an earlier checkpoint with the best validation loss.
    summary = {}
    with (out / "logging.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                summary = json.loads(line)
    if not summary.get("global_step"):
        raise RuntimeError(f"Missing final training step in {out / 'logging.jsonl'}")
    adapter = out / f"checkpoint-{summary['global_step']}"
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (adapter / name).is_file():
            raise RuntimeError(f"Missing {name} from the final training step at {adapter}")
    return adapter


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for manifests and adapter")
    parser.add_argument("--model", type=Path, help="Local -hf model directory. Default: download from Hugging Face")
    parser.add_argument("--train", type=Path, help="Local JSONL. Omit both splits to download four demo clips")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    if (args.train is None) != (args.validation is None):
        parser.error("Provide --train and --validation together")
    if min(args.epochs, args.batch_size) < 1 or not 0 < args.learning_rate < math.inf:
        parser.error("Use positive epochs, batch size and a finite positive learning rate")
    out = args.output.expanduser().resolve()
    if out.exists():
        parser.error(f"{out} already exists. Use a new output directory")
    cpu = args.device == "cpu"
    if not cpu:
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("--device cuda requires a CUDA GPU with BF16 support")
    if args.train:
        train, validation = read_split(args.train), read_split(args.validation)
        check_splits(train, validation)
        out.mkdir(parents=True)
    else:
        out.mkdir(parents=True)
        train, validation = [demo_split(split, out / "audio") for split in ("train", "val")]
        check_splits(train, validation)
    for name, rows in [("train", train), ("validation", validation)]:
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    model = checkpoint(args.model)
    cmd = [
        sys.executable, "-m", "swift.cli.main", "sft",
        "--external_plugins", HERE / "plugin.py", "--model", model, "--model_type", "fun_asr_nano",
        "--task_type", "causal_lm", "--dataset", out / "train.jsonl", "--val_dataset", out / "validation.jsonl",
        "--tuner_type", "lora", "--target_regex", TARGET, "--lora_rank", "4", "--lora_alpha", "8",
        "--use_cpu", str(cpu).lower(), "--device_map", "cpu" if cpu else "cuda:0",
        "--torch_dtype", "float32" if cpu else "bfloat16", "--bf16", str(not cpu).lower(),
        "--fp16", "false", "--gradient_checkpointing", "false", "--strict", "true",
        "--max_length", "2048", "--lazy_tokenize", "true",
        "--dataloader_num_workers", "0", "--dataset_num_proc", "1",
        "--per_device_train_batch_size", args.batch_size, "--per_device_eval_batch_size", args.batch_size,
        "--gradient_accumulation_steps", "1", "--seed", "42", "--num_train_epochs", args.epochs,
        "--lr_scheduler_type", "constant", "--learning_rate", args.learning_rate, "--warmup_ratio", "0",
        "--logging_steps", "1", "--eval_strategy", "epoch", "--save_strategy", "epoch",
        "--save_only_model", "true", "--save_total_limit", "2", "--report_to", "none",
        "--add_version", "false", "--output_dir", out,
    ]
    env = dict(os.environ, USE_SWIFT_V5="0", ACCELERATE_USE_CPU=str(cpu).lower())
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    env.setdefault("OMP_NUM_THREADS", "4")
    subprocess.run(list(map(str, cmd)), env=env, check=True)
    adapter = final_adapter(out)
    print(f"Adapter: {adapter}", flush=True)
    subprocess.run([
        sys.executable, HERE / "transcribe.py", "--model", model, "--adapter", adapter,
        "--device", args.device, validation[0]["audios"][0],
    ], env=env, check=True)


if __name__ == "__main__":
    main()
