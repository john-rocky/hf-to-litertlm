"""Generate the CPU float32 reference using the released processor and model."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def prepare_inputs(processor, messages):
    return processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        processor_kwargs={"fine_route": False},
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    torch.set_num_interop_threads(1)
    processor = AutoProcessor.from_pretrained(args.snapshot, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.snapshot, local_files_only=True, dtype=torch.float32, attn_implementation="eager").eval()
    results = {"revision": args.revision, "transformers": transformers.__version__, "torch": torch.__version__,
               "device": "cpu", "dtype": "float32", "vocab_size": len(processor.tokenizer),
               "max_new_tokens": 128, "do_sample": False, "images": {}}
    for name, prompt in json.loads((args.fixtures / "prompts.json").read_text()).items():
        path = args.fixtures / name
        with Image.open(path) as image:
            photo = image.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": photo}, {"type": "text", "text": prompt}]}]
        inputs = prepare_inputs(processor, messages)
        prompt_ids = inputs["input_ids"][0].tolist()
        tiles = int(inputs["pixel_attention_mask"].sum())
        image_tokens = prompt_ids.count(model.config.image_token_id)
        if tiles != 1 or image_tokens != model.model.image_seq_len or inputs.get("tile_fine_mask") is not None:
            raise ValueError(f"{name}: expected one coarse tile and {model.model.image_seq_len} image tokens, "
                             f"got {tiles} tiles, {image_tokens} image tokens, "
                             f"fine mask present={inputs.get('tile_fine_mask') is not None}")
        ids = model.generate(**inputs, do_sample=False, max_new_tokens=128)[0, len(prompt_ids):].tolist()
        text = processor.decode(ids, skip_special_tokens=False).removesuffix(processor.tokenizer.eos_token)
        results["images"][name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "prompt": prompt,
                                   "fine_route": False, "tiles": tiles, "image_tokens": image_tokens,
                                   "prompt_ids": prompt_ids, "token_ids": ids, "text": text}
        print(name, tiles, image_tokens, len(ids), text, flush=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
