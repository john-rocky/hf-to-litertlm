"""Regenerate the independent Mirage CPU baseline. Requires the pinned Oasis sources."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch


def fixtures():
    here = Path(__file__).resolve().parent
    return sorted([*here.glob("fixtures/*.png"), *here.parent.glob("docling_v2_work/fixtures/*.png")],
                  key=lambda p: p.name)


@torch.inference_mode()
def page(r, model, vocab, alphabet, image):
    start = perf_counter()
    enc = model.encode(image)
    det = model.detect(enc, conf=.5, text_conf=.35, nms_iou=.5)
    objects, texts = det["object"], det["text"]
    lines = []
    for proposal in texts:
        box = model.to_1000(proposal["box"], enc["meta"])
        pixels = [x / 1000 * d for x, d in zip(box, image.size * 2)]
        labels, _ = model.read(image, pixels)
        lines.append(dict(box=box, string=r.ctc_text(labels, alphabet)))
    ocr_ms = 1000 * (perf_counter() - start)
    memory, valid, refs = model.memory(enc, objects, texts, vocab)
    decoder = r.Decoder(model, memory, valid)
    banned = torch.zeros(vocab.size, dtype=torch.bool)
    banned[list(vocab.lang_ids.values())] = True
    banned[vocab.ref_base:] = True
    banned[refs] = False
    decoder.step(vocab.bos)
    token = vocab.lang_ids["en"]
    ids = []
    for _ in range(511):  # 512 input positions including BOS
        token = int(decoder.step(token).masked_fill(banned, -torch.inf).argmax())
        if token == vocab.eos:
            break
        ids.append(token)
    return dict(lines=lines, ids=ids, eos=token == vocab.eos, description=vocab.decode(ids),
                ocr_ms=round(ocr_ms, 2), total_ms=round(1000 * (perf_counter() - start), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("oasis", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for name, digest in {
        "reference.py": "ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62",
        "oasis.py": "1cf1c35e82425c5968c9eebc07115bc2d7c2ab3366b80f3ed1c25517c6e54afb",
    }.items():
        if hashlib.sha256((args.oasis / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected reference code in {name}")
    from scripts.mirage_route import HASHES

    for name in ("mirage.safetensors", "labels.bin"):
        with (args.source / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != HASHES[name]:
                raise ValueError(f"Unexpected Mirage data in {name}")
    sys.path.insert(0, str(args.oasis.resolve()))
    import reference as r

    torch.set_num_threads(4)
    model = r.Mirage(str(args.source / "mirage.safetensors"))
    data = (args.source / "labels.bin").read_bytes()
    vocab = r.Vocab(data[1280:], model.T.shape[0])
    alphabet = "".join(map(chr, np.frombuffer(data[:1224], "<f4").astype(int)))
    results = {}
    for path in fixtures():
        with Image.open(path) as image:
            record = page(r, model, vocab, alphabet, image.convert("RGB"))
        record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        results[path.stem] = record
        print(path.stem, len(record["lines"]), len(record["ids"]), record["eos"], record["total_ms"], flush=True)
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
