"""Transcribe one 16 kHz recording with Nano, optionally using a saved LoRA adapter."""
import argparse
from pathlib import Path

from nano_data import checkpoint, read_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    samples = read_audio(args.audio)
    if args.adapter and not (args.adapter / "adapter_model.safetensors").is_file():
        parser.error("Pass a checkpoint directory containing adapter_model.safetensors")

    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    base = checkpoint(args.model)
    processor = AutoProcessor.from_pretrained(base, trust_remote_code=False)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        base, trust_remote_code=False, dtype=torch.float32 if args.device == "cpu" else torch.bfloat16,
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.to(args.device).eval()
    inputs = processor.apply_transcription_request(samples, return_tensors="pt").to(args.device)
    with torch.inference_mode():
        result = model.generate(**inputs, do_sample=False, max_new_tokens=512)
    tokens = result[0, inputs.input_ids.shape[1]:]
    text = processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
    if not text or processor.tokenizer.eos_token_id not in tokens:
        raise RuntimeError("No complete transcript. Check the audio and token limit")
    print(text)


if __name__ == "__main__":
    main()
