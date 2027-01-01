#!/usr/bin/env python3
"""Export the optional Fun-ASR-Nano CTC head and its own tokenizer to one GGUF."""

import argparse
import base64
import hashlib
from pathlib import Path


def tokenizer(path):
    # The CTC labels use the Nano multilingual ranks, not the Qwen tokenizer.
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "747979631e813193436aabcff7c1c235d37de8097b71c563ec8b63b7a515c718":
        raise ValueError("Expected Fun-ASR-Nano-2512 multilingual.tiktoken")
    ranks = {base64.b64decode(k): int(v) for k, v in map(bytes.split, raw.splitlines())}
    # Encode arbitrary byte pieces using the printable GPT-2 byte alphabet.
    alphabet = {}
    next_code = 256
    for b in range(256):
        if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255:
            alphabet[b] = chr(b)
        else:
            alphabet[b] = chr(next_code)
            next_code += 1
    pieces = {b: "".join(alphabet[c] for c in b) for b in ranks}
    # Rank 48474 is an empty, unused entry. Keep every subsequent ID unchanged.
    pieces[b""] = "<|endoftext|>"
    merges = []
    tokens = []
    for piece, rank in sorted(ranks.items(), key=lambda t: t[1]):
        if rank != len(tokens):
            raise ValueError("Non-contiguous token ranks")
        tokens.append(pieces[piece])
        # llama.cpp ranks pairs. tiktoken ranks their concatenation.
        for split in range(1, len(piece)):
            a, b = piece[:split], piece[split:]
            if ranks.get(a, rank) < rank and ranks.get(b, rank) < rank:
                merges.append(pieces[a] + " " + pieces[b])
    return tokens, merges


def shapes():
    layers = {"ctc_decoder.linear1": (2048, 512), "ctc_decoder.linear2": (512, 2048),
              "ctc.ctc_lo": (60515, 512)}
    for i in range(5):
        prefix = f"ctc_decoder.blocks.{i}."
        for name in ("q", "k", "v", "out"):
            layers[prefix + "self_attn.linear_" + name] = (512, 512)
        layers[prefix + "feed_forward.w_1"] = (128, 512)
        layers[prefix + "feed_forward.w_2"] = (512, 128)
        for name in ("norm1", "norm2"):
            layers[prefix + name] = (512,)
    for name, size in layers.items():
        yield name + ".weight", size
        yield name + ".bias", size[:1]


def validate(state):
    for key, shape in shapes():
        if key not in state or tuple(state[key].shape) != shape:
            raise ValueError(f"Missing or incompatible {key}. Use a current Nano checkpoint with trained CTC weights.")


def export(model, output):
    import gguf
    import torch

    state = torch.load(model / "model.pt", map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    validate(state)
    tokens, merges = tokenizer(model / "multilingual.tiktoken")
    # llama.cpp reads this GGUF in vocabulary-only mode. The CTC graph below
    # uses its own tensor names and is evaluated by the Fun-ASR runtime.
    w = gguf.GGUFWriter(output, "gpt2")
    w.add_name("Fun-ASR-Nano-2512 CTC")
    w.add_uint32("funasr.ctc.version", 1)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-2")
    w.add_token_list(tokens)
    w.add_token_merges(merges)
    w.add_bos_token_id(48474)
    w.add_eos_token_id(48474)
    w.add_add_bos_token(False)
    for name, size in shapes():
        dtype = torch.float16 if len(size) == 2 else torch.float32
        w.add_tensor(name, state[name].detach().to(dtype).contiguous().numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Nano directory with model.pt and multilingual.tiktoken")
    parser.add_argument("--out", type=Path, default=Path("funasr-ctc-f16.gguf"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    export(args.model, args.out)

