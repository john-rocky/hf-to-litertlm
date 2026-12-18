"""Greedy float32 inference with the checkpoint's own model and ring cache."""
import json
from pathlib import Path
import sys
import time

from PIL import Image
from tokenizers import Tokenizer
import torch
from transformers import DynamicCache

from score import near_tie
from ocr_check import log_reply


def load(src):
    # src contains only allowlisted modules. As in uocr_oracle.py, move the
    # image mask to the embeddings' device instead of assuming CUDA.
    path = src / "modeling_unlimitedocr.py"
    code = path.read_text(encoding="utf-8")
    move = ".unsqueeze(-1).cuda()"
    if code.count(move) != 1:
        raise ValueError("unexpected image mask device move")
    path.write_text(code.replace(move, ".unsqueeze(-1).to(inputs_embeds.device)"), encoding="utf-8")
    sys.path.insert(0, str(src.parent))
    from source import modeling_unlimitedocr as author
    cfg = author.UnlimitedOCRConfig.from_pretrained(src, local_files_only=True)
    cfg._attn_implementation = "eager"
    cfg._ring_window, cfg.sliding_window = cfg.sliding_window_size, None
    model, info = author.UnlimitedOCRForCausalLM.from_pretrained(
        src, config=cfg, dtype=torch.float32, local_files_only=True, use_safetensors=True, output_loading_info=True)
    pos = "model.vision_model.embeddings.position_ids"
    if set(info["missing_keys"] + info["unexpected_keys"]) - {pos} or info["mismatched_keys"]:
        raise ValueError(f"unexpected source weights {info}")
    if pos in info["missing_keys"]:
        model.model.vision_model.embeddings.position_ids.copy_(torch.arange(257)[None])
    return model.eval(), author, Tokenizer.from_file(str(src / "tokenizer.json"))


@torch.inference_mode()
def generate(model, author, tok, image, prompt, limit, ngram):
    instruction = tok.encode(prompt, add_special_tokens=False).ids
    ids = torch.tensor([[0] + [128815] * 273 + instruction])
    pixels = author.BasicImageTransform()(Image.open(image).convert("RGB")).unsqueeze(0)
    inputs = dict(images=[(torch.zeros_like(pixels), pixels)], images_seq_mask=ids == 128815,
                  images_spatial_crop=torch.tensor([[1, 1]]))
    pos = torch.arange(ids.size(1))[None]
    cache = DynamicCache()
    ban = author.SlidingWindowNoRepeatNgramProcessor(*ngram) if ngram else None
    gen, top2 = [], []
    for step in range(limit + 1):
        out = model(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True,
                    return_dict=True, **inputs)
        logits = out.logits[:, -1]
        values, indices = logits[0].topk(2)
        top2.append([indices.tolist(), values.tolist()])
        if ban is not None:
            logits = ban(torch.tensor([gen], dtype=torch.long), logits)
        token = int(logits.argmax())
        if token == 1 or step == limit:
            break
        gen.append(token)
        ids = torch.tensor([[token]])
        pos = torch.tensor([[277 + step]])
        inputs = {}
    return dict(original_raw=tok.decode(gen, skip_special_tokens=False), original_ids=gen, top2=top2,
                original_finish="stop" if token == 1 and step < limit else "length",
                original_sampled_tokens=step + 1, original_tokens=min(step + 1, limit))


def main(src, jobs):
    torch.set_num_threads(6)
    loaded = load(src)
    for row in json.loads(jobs.read_text(encoding="utf-8")):
        if not (jobs.parent / row["file"]).exists():
            continue
        start = time.monotonic()
        try:
            image = jobs.parent / row["file"]
            result = generate(*loaded, image, row["prompt"], row["limit"], row["ngram"])
            result["original_seconds"] = time.monotonic() - start
            # Check stability whenever any first difference could qualify.
            tie = near_tie({**row, **result})
            if tie["second"] and tie["margin"] < .1:
                torch.set_num_threads(4)
                rerun = generate(*loaded, image, row["prompt"], row["limit"], row["ngram"])
                result.update(repeat_ids=rerun["original_ids"], repeat_threads=torch.get_num_threads(),
                              repeat_finish=rerun["original_finish"])
        except Exception as e:
            import traceback
            traceback.print_exc()
            result = dict(error=f"original: {e}")
        else:
            log_reply(row["file"], "original", result["original_raw"])
        finally:
            torch.set_num_threads(6)
        (jobs.parent / (row["file"] + ".original.json")).write_text(
            json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
