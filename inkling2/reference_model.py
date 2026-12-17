"""Greedy CPU reference using Transformers' native loop cache and checkpoint transforms."""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration

HERE = Path(__file__).resolve().parent


def inputs(source, template):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    for prompt in json.loads((HERE / "prompts.json").read_text()):
        text = prompt
        if template:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                chat_template=template,
                tokenize=False,
                add_generation_prompt=True,
            )
        ids = tokenizer.encode(text, add_special_tokens=False)
        yield dict(prompt=prompt, text=text, input_ids=ids)


def load(source, eos):
    cfg = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    # Native transforms handle both packed expert formats, including interleaved gate/up.
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    cfg.text_config.eos_token_id = eos[0] if len(eos) == 1 else eos
    model, info = Inkling2LoopForConditionalGeneration.from_pretrained(
        source,
        config=cfg,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError(f"incomplete checkpoint load: {info}")
    return model.eval()


@torch.inference_mode()
def generate(model, row):
    ids = torch.tensor([row["input_ids"]])
    args = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
    steps = []
    for _ in range(32):
        out = model(**args, use_cache=True, logits_to_keep=1)
        logits = out.logits[0, -1]
        top = logits.topk(5)
        if not torch.isfinite(top.values).all():
            raise ValueError("nonfinite reference logits")
        token = int(logits.argmax())
        # topk does not guarantee a stable order for tied bf16 logits.
        ids = [token] + [x for x in top.indices.tolist() if x != token]
        steps.append(dict(reference=token, top5=ids[:5], margin=float(top.values[0] - top.values[1])))
        args = dict(input_ids=torch.tensor([[token]]), cache=out.cache)
    row["positions"] = steps


def main(work):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    source = work / "source"
    plan = json.loads((work / "plan.json").read_text())
    prompts = list(inputs(source, plan["template"]))
    model = load(source, plan["eos"])
    if (work / "adapter").exists():
        from merge import merge

        try:
            model = merge(model, work, prompts[0]["input_ids"])
        except (ValueError, KeyError, IndexError) as exc:
            (work / "merge_error.txt").write_text(str(exc))
            raise
    if not plan.get("build_only"):
        for prompt in prompts:
            generate(model, prompt)
        (work / "reference.json").write_text(json.dumps(prompts, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
