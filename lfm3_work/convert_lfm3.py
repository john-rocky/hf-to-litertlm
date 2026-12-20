#!/usr/bin/env python3
"""Convert a vetted local LFM3 snapshot to NAME_int8.litertlm and build.json.

litert-torch 0.11.1 registers its own Lfm3Config and Lfm3ForCausalLM for
model_type lfm3. Use that static safetensors loader, including for finetunes.
The older lfm3_ext loader in this directory executes checkpoint Python.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bundle_types import export_bundle
from install_bundle import install_bundle
from remote_code import Refused, author_template, lfm3_recipe, verify_snapshot

PREFILL = 128
CACHE = 4096
QUANTIZATION = "dynamic_wi8_afp32"


def graph_options():
    # The cpu_gpu target defaults to GPU composites. Standalone RoPE
    # also defaults on independently of that switch in 0.11.1.
    return dict(trust_remote_code=False, model_dtype="float32", use_v2=False,
                prefill_lengths=[PREFILL], cache_length=CACHE, prefill_logits=False,
                apply_gpu_composites=False, enable_gpu_dynamic_cache=False,
                use_short_conv_composite=False, use_rope_composite=False,
                externalize_embedder=False, single_token_embedder=False)


def read_snapshot(snapshot, source):
    rc = lfm3_recipe(source)
    cfg = json.loads((snapshot / "config.json").read_text())
    for key, expected in rc.requires.items():
        if cfg.get(key) != expected:
            raise ValueError(f"unsupported LFM3 config.json field {key}")
    names = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
    template = author_template(names, lambda name: (snapshot / name).read_text())
    if template is None or hashlib.sha256(template.encode()).hexdigest() != rc.template_sha256:
        raise ValueError(f"expected LFM3 chat template sha256 {rc.template_sha256} for this source")
    if not ({"model.safetensors", "model.safetensors.index.json"} & names):
        raise ValueError("expected model.safetensors or its shard index")
    if "tokenizer.json" not in names:
        raise ValueError("missing tokenizer.json")
    gen = json.loads((snapshot / "generation_config.json").read_text()) if "generation_config.json" in names else {}
    # Lfm3Extension uses the model config's EOS exclusively.
    eos = gen.get("eos_token_id", cfg["eos_token_id"])
    if eos != cfg["eos_token_id"] and eos != [cfg["eos_token_id"]]:
        raise ValueError("generation_config.json and config.json must agree on the LFM3 stop token")
    return template, gen


def check_pack(bundle, snapshot, template):
    """Check the actual template after the builder and extension's Jinja edits."""
    from chat_template_dual import cases, messages, render_native
    from chat_turns import packed_llm_metadata
    from transformers import AutoTokenizer

    sys.path.insert(0, str(ROOT / "nanbeige_work"))
    from convert_nanbeige import verify_tokenizer

    digest = verify_tokenizer(bundle, snapshot / "tokenizer.json")
    meta = packed_llm_metadata(bundle)
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    start = meta.start_token.token_str or tok.decode(list(meta.start_token.token_ids.ids))
    packed = meta.jinja_prompt_template
    for label, turns, extra in cases(template):
        want = tok.apply_chat_template(messages(turns, "string"), chat_template=template,
                                       add_generation_prompt=True, tokenize=False, **extra)
        got = render_native(packed, messages(turns, "parts"), True, extra)
        if start + got != want:
            raise ValueError(f"LFM3 packed prompt differs from the source in {label}")
    return {"tokenizer_sha256": digest, "template_sha256": hashlib.sha256(packed.encode()).hexdigest()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--recipe", choices=["int8"], default="int8")
    ap.add_argument("--name", default="LFM3-1.7B")
    ap.add_argument("--source-id", required=True, help="repo@full_commit_sha to verify against the Hub")
    args = ap.parse_args(argv)
    if not args.name or Path(args.name).name != args.name:
        ap.error("--name must be a filename without directories")
    snapshot = args.snapshot.resolve()
    try:
        template, gen = read_snapshot(snapshot, args.source_id)
    except (OSError, ValueError, Refused) as exc:
        ap.error(str(exc))
    names = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
    try:
        verify_snapshot(snapshot, names, args.source_id)
    except Exception as exc:  # every failure to match the pinned tree stops the run, as for the other families
        ap.error(f"cannot verify snapshot against {args.source_id}: {exc}")

    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        stage = Path(tmp)
        # The source can also carry its template inside tokenizer_config.json.
        jinja = stage / "chat_template.jinja"
        jinja.write_text(template)
        options = graph_options()
        if gen.get("do_sample"):
            # TOP_P with p=1 implements top-k alone. The builder maps k=0
            # to the vocabulary size for Minico's uncapped top-p sampler.
            options["sampler_top_p"] = gen.get("top_p") or 1.0
        export_bundle(model=str(snapshot), output_dir=str(stage), task="text_generation",
                      quantization_recipe=QUANTIZATION, bundle_litert_lm=True,
                      externalize_weights=False, use_jinja_template=True,
                      jinja_chat_template_override=str(jinja),
                      tokenizer_path_override=str(snapshot / "tokenizer.json"), **options)
        jinja.unlink()
        bundle = (stage / "model.litertlm").rename(stage / f"{args.name}_{args.recipe}.litertlm")
        info = check_pack(bundle, snapshot, template)
        record = {"snapshot": str(snapshot), "bundle": str(bundle), "bytes": bundle.stat().st_size,
                  "recipe": args.recipe, "quantization": QUANTIZATION, "prefill": [PREFILL], "cache": CACHE,
                  "author_template_sha256": hashlib.sha256(template.encode()).hexdigest(), **info}
        (stage / "build.json").write_text(json.dumps(record, indent=2) + "\n")
        print(install_bundle(bundle, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
