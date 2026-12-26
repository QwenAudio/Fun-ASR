import math

import soundfile as sf
import torch

from model import FunASRNano
from tools.utils import load_audio


def main():
    model_dir = "FunAudioLLM/Fun-ASR-Nano-2512"
    device = (
        "cuda:0"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    m, kwargs = FunASRNano.from_pretrained(model=model_dir, device=device)
    tokenizer = kwargs.get("tokenizer", None)
    m.eval()

    wav_path = f"{kwargs['model_path']}/example/zh.mp3"
    res = m.inference(data_in=[wav_path], **kwargs)
    text = res[0][0]
    print(text)

    chunk_ms = 720
    info = sf.info(wav_path)
    # Count prefixes from the source frames so an exact boundary is decoded only once.
    num_chunks = math.ceil(info.frames * 1000 / (info.samplerate * chunk_ms))
    prev_text = ""
    for idx in range(1, num_chunks + 1):
        duration = None if idx == num_chunks else idx * chunk_ms / 1000
        audio, _ = load_audio(wav_path, 16000, duration=duration)
        prev_text = m.inference([audio], prev_text=prev_text, **kwargs)[0][0]["text"]
        if idx < num_chunks:
            prev_text = tokenizer.decode(tokenizer.encode(prev_text)[:-5]).replace("�", "")
        if prev_text:
            print(prev_text)


if __name__ == "__main__":
    main()
