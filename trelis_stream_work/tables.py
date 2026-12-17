"""Generate constant frontend, rotary and ByteLevel tokenizer tables."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from host import END, EOS, START
from transformers import Qwen2Tokenizer, WhisperFeatureExtractor

LANGUAGES = ("Arabic Chinese Dutch English French German Greek Hindi Indonesian Italian Japanese "
             "Korean Polish Portuguese Russian Spanish Swedish Thai Turkish Vietnamese auto").split()


def write(snapshot, dest):
    tokenizer = Qwen2Tokenizer.from_pretrained(snapshot, local_files_only=True)
    controls = ["<|audio_start|>", "<|audio_end|>", "<|endoftext|>", "<|im_end|>"]
    if tokenizer.convert_tokens_to_ids(controls) != [START, END, *EOS]:
        raise ValueError("unexpected streaming tokens")
    prompts = {}
    for mode in ("clean", "verbatim"):
        prefix = (f"<|im_start|>system\nmode={mode}<|im_end|>\n"
                  "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n")
        prompts[mode] = {}
        for language in LANGUAGES:
            text = prefix if language == "auto" else prefix + f"language {language}<asr_text>"
            ids = tokenizer.encode(text, add_special_tokens=False)
            if tokenizer.decode(ids) != text:
                raise ValueError(f"prompt round trip failed for {language}")
            prompts[mode][language] = ids
    (dest / "prompts.json").write_text(json.dumps(prompts) + "\n")
    prompt = ",".join(map(str, prompts["clean"]["English"]))
    (dest / "phone/prompt.h").write_text("constexpr int32_t prompt[] = {" + prompt + "};\n")

    # Undo the ByteLevel alphabet. A UTF-8 character may span several pieces.
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(b): b for b in plain}
    table.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in plain)})
    pieces = [b""] * 151936
    for piece, i in tokenizer.get_vocab().items():
        pieces[i] = bytes(table[c] for c in piece)
    with (dest / "tokens.bin").open("wb") as out:
        for piece in pieces:
            out.write(struct.pack("<H", len(piece)) + piece)

    extract = WhisperFeatureExtractor.from_pretrained(snapshot, local_files_only=True)
    freq = 1 / (1000000. ** (np.arange(0, 128, 2, dtype=np.float32) / 128))
    angle = np.outer(np.arange(4096, dtype=np.float32), freq)
    with (dest / "tables.bin").open("wb") as out:
        for a in [torch.hann_window(400).numpy(), extract.mel_filters.T, freq, np.cos(angle), np.sin(angle)]:
            a.astype("<f4").tofile(out)


if __name__ == "__main__":
    write(Path(sys.argv[1]), Path(sys.argv[2]))
