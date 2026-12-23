#!/usr/bin/env python3
r"""make_litertlm.py: writes the .litertlm of nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (revision a9904d24)
from the Tensor API writer's prefill/decode .tflite. It is ../nemotron_cascade3_30b_a3b_work/make_litertlm.py with four
changes for this checkpoint: TOK_SHA is this revision's tokenizer.json (Hub LFS sha256 623c3456..., 17,077,484 B),
the "thought" channel starts at "<think>\n" (this checkpoint's template writes the newline, as the Nano's does) and ends at
"</think>" (the template joins reasoning_content and "</think>" with nothing between them), the default template is
template/lightning_guard.jinja (make_template.py), and the metadata says how a tool call is read and that the model thinks
and calls functions.

make_litertlm.py --tflite MODEL.tflite --out OUT.litertlm --tokenizer tokenizer.json [--jinja T.jinja | --pbtext M.pbtext]
                 [--act fp32|fp16|none] [--max-tokens N]

Sections written: LlmMetadata (generic_model type, no start token: the template opens with <|im_start|>; stop tokens = ids 2
and 11 and the string "<|im_end|>\n"; the "thought" channel; how a tool call is read; max_num_tokens = the graph's cache
length; the template), the HF tokenizer (the repo's tokenizer.json bytes), ExecutorMetadata (every kv_cache_* state of the
graph) and TFLiteModel with prefer_activation_type fp32 (relu² written as the moe op's GELU overflows fp16).
Writes OUT.build.json. Run with a python that has litert_lm_builder and ai_edge_litert (builder 0.19.0 here).
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bundle_types import build_bundle

TOK_SHA = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"  # Hub LFS sha256, Lightning at a9904d24


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(64 << 20), b""):
            h.update(c)
    return h.hexdigest()


def state_buffers(tflite):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=tflite)
    sigs = it.get_signature_list()
    r = it.get_signature_runner("decode")
    shapes = {n: [int(x) for x in i["shape"]] for n, i in r.get_input_details().items()}
    names = sorted(n for n in sigs["decode"]["inputs"] if n.startswith("kv_cache_"))
    return [(n, shapes[n]) for n in names], sorted(sigs)


def executor_pbtext(buffers):
    blocks = []
    for name, shape in buffers:
        kind = name.split("_")[2]
        if kind in ("mc", "mr"):
            typ, extra = "TYPE_LINEAR_ATTENTION", ""
        elif kind in ("k", "v"):
            typ = "TYPE_GLOBAL_KEY_CACHE" if kind == "k" else "TYPE_GLOBAL_VALUE_CACHE"
            axis = 2 if kind == "k" else 3
            extra = f"\n    sequence_axis: {axis}\n    maximum_sequence_length: {shape[axis]}"
        else:
            raise SystemExit(f"unknown state kind {name}")
        blocks.append("  state_buffers {\n"
                      f'    prefill_input_name: "{name}"\n    prefill_output_name: "{name}"\n'
                      f'    decode_input_name: "{name}"\n    decode_output_name: "{name}"\n'
                      f"    type: {typ}{extra}\n  }}")
    return "llm_executor_metadata {\n  max_history_size: 0\n" + "\n".join(blocks) + "\n}\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--jinja", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "template", "lightning_guard.jinja"))
    ap.add_argument("--pbtext")
    ap.add_argument("--act", default="fp32")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--no-tok-check", action="store_true")
    a = ap.parse_args()
    import litert_lm_builder as lb
    from google.protobuf import text_format
    from litert_lm_builder.runtime.proto import llm_metadata_pb2

    tok_sha = sha256(os.path.realpath(a.tokenizer))
    if not a.no_tok_check:
        assert tok_sha == TOK_SHA, (tok_sha, TOK_SHA)
    buffers, sigs = state_buffers(a.tflite)
    cache = max([s[2] for n, s in buffers if n.startswith("kv_cache_k_")] or [0])
    md = llm_metadata_pb2.LlmMetadata()
    if a.pbtext:
        text_format.Parse(open(a.pbtext).read(), md)
    else:
        md.stop_tokens.add().token_ids.ids.append(2)
        md.stop_tokens.add().token_ids.ids.append(11)
        md.stop_tokens.add().token_str = "<|im_end|>\n"
        md.max_num_tokens = cache
        md.llm_model_type.generic_model.SetInParent()
        ch = md.channels.add()
        ch.channel_name, ch.start, ch.end = "thought", "<think>\n", "</think>"
        if a.jinja and a.jinja != "none":
            jt = open(a.jinja).read()
            md.jinja_prompt_template = jt
        # what the file can do, for programs that ask before they load it (nothing in the runtime switches on these two)
        md.supports_thinking = True
        md.supports_function_calling = True
        # the author's call form, <tool_call><function=NAME><parameter=KEY>value</parameter></function></tool_call>, read by
        # LiteRT-LM's regex parser (0.19.0 and later); the two expressions are those of LiteRT-LM's own models/qwen4,
        # whose call form is the same: one newline on each side of a value belongs to the form, every other space is the value's
        tc = md.tool_call_config
        tc.fence_start, tc.fence_end = "<tool_call>", "</tool_call>"
        tc.regex_syntax.tool_call_regex = r"(?s)<function=([^>\n]+)>(.*?)</function>"
        tc.regex_syntax.argument_regex = r"(?s)<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>"
    if a.max_tokens:
        md.max_num_tokens = a.max_tokens
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    md_path = out + ".llm_metadata.pb"
    open(md_path, "wb").write(md.SerializeToString())
    ex_path = out + ".executor_metadata.pbtext"
    open(ex_path, "w").write(executor_pbtext(buffers))
    shown = llm_metadata_pb2.LlmMetadata()
    shown.CopyFrom(md)
    shown.ClearField("jinja_prompt_template")
    md_text = text_format.MessageToString(shown) + f"jinja_prompt_template: <{len(md.jinja_prompt_template)} chars>\n"

    b = lb.LitertLmFileBuilder()
    b.add_system_metadata(lb.Metadata(key="Authors", value="", dtype=lb.DType.STRING))
    b.add_llm_metadata(md_path)
    b.add_executor_metadata(ex_path)
    b.add_hf_tokenizer(a.tokenizer)
    b.add_tflite_model(a.tflite, "prefill_decode", prefer_activation_type=(None if a.act == "none" else a.act))
    if os.path.exists(out):
        os.remove(out)
    with open(out, "wb") as f:
        build_bundle(b, f)
    rec = {"litertlm": out, "bytes": os.path.getsize(out), "tflite": os.path.abspath(a.tflite),
           "tflite_sha256": sha256(a.tflite), "tokenizer": a.tokenizer, "tokenizer_sha256": tok_sha,
           "signatures": sigs, "states": buffers, "cache": cache, "prefer_activation_type": a.act,
           "llm_metadata_text": md_text,
           "jinja_sha256": hashlib.sha256(md.jinja_prompt_template.encode()).hexdigest(),
           "litertlm_sha256": sha256(out)}
    json.dump(rec, open(out + ".build.json", "w"), indent=1)
    print("LITERTLM_DONE", out, rec["bytes"], "B", rec["litertlm_sha256"][:16], "states", len(buffers), "cache", cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
