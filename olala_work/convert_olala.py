"""Convert a vetted local Olala snapshot into a LiteRT-LM int8 bundle."""
import argparse
import hashlib
import json
import multiprocessing
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from chat_template_dual import prove
from remote_code import RECIPES, author_template


def graph(model, prefill, cache, output):
    import torch
    from litert_torch._convert.interface import Converter
    from litert_torch.generative.export_hf.core.mu import mu_pass_lib
    from olala_model import Signature, inputs

    conv = Converter()
    if prefill is not None:
        conv.add_signature(f"prefill_{prefill}", Signature(model, False).eval(),
                           sample_kwargs=inputs(model, prefill, cache))
    conv.add_signature("decode", Signature(model, True).eval(), sample_kwargs=inputs(model, 1, cache))
    with torch.no_grad():
        exported = conv.convert(strict_export=False, lightweight_conversion=True)
        mu_pass_lib.update_model(exported).export(str(output))


def export_int8_experts(snapshot, prefill, cache, output):
    from olala_model import load

    model = load(snapshot, quantize_experts=True)
    graph(model, prefill, cache, output)
    return model.state_shapes(cache)


def pack(snapshot, graph_path, shapes, cache, template, tmp, output):
    from litert_lm_builder import LitertLmFileBuilder, TfLiteModelType
    from litert_lm_builder.runtime.proto import executor_metadata_pb2 as em, llm_metadata_pb2

    gen = json.loads((snapshot / "generation_config.json").read_text())
    md = llm_metadata_pb2.LlmMetadata(max_num_tokens=cache, jinja_prompt_template=template)
    md.llm_model_type.generic_model.SetInParent()
    md.pad_token.token_ids.ids.append(gen["pad_token_id"])
    eos = gen["eos_token_id"]
    for token in eos if isinstance(eos, list) else [eos]:
        md.stop_tokens.add().token_ids.ids.append(token)
    md.channels.add(channel_name="thought", start="<|channel_start|>analysis<|content|>",
                    end="<|channel_end|>", is_reasoning_channel=True)
    md.channels.add(channel_name="final_header", start="<|channel_start|>final", end="<|content|>")
    # The final channel ends just before EOS. Consume its trailing delimiter
    # after the visible answer, as the thought channel consumes its own.
    md.channels.add(channel_name="turn_end", start="<|channel_end|>", end="<|im_end|>")
    md.supports_thinking = True
    ex = em.ExecutorMetadata()
    for name in shapes:
        kind = name.rsplit("_", 1)[0]
        b = ex.llm_executor_metadata.state_buffers.add()
        b.prefill_input_name = b.prefill_output_name = b.decode_input_name = b.decode_output_name = f"kv_cache_{name}"
        b.policy = em.StateBuffer.POLICY_DEFAULT
        b.type = {"k": em.StateBuffer.TYPE_GLOBAL_KEY_CACHE, "v": em.StateBuffer.TYPE_GLOBAL_VALUE_CACHE}.get(
            kind, em.StateBuffer.TYPE_LINEAR_ATTENTION)
        if kind in ("k", "v"):
            b.sequence_axis, b.maximum_sequence_length = 2, cache
    (tmp / "llm.pb").write_bytes(md.SerializeToString())
    (tmp / "executor.pb").write_bytes(ex.SerializeToString())
    builder = LitertLmFileBuilder()
    builder.add_llm_metadata(str(tmp / "llm.pb"))
    builder.add_executor_metadata(str(tmp / "executor.pb"))
    builder.add_hf_tokenizer(str(snapshot / "tokenizer.json"))
    builder.add_tflite_model(str(graph_path), TfLiteModelType.PREFILL_DECODE, prefer_activation_type="fp32")
    with output.open("wb") as f:
        builder.build(f)


def main():
    from ai_edge_quantizer import quantizer, recipe
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--name", default="Olala-v1.0-mini-7A1B")
    p.add_argument("--recipe", choices=["int8"], default="int8")
    p.add_argument("--cache", type=int, default=2048)
    p.add_argument("--prefill", type=int, default=4)
    a = p.parse_args()
    rc = RECIPES["olala"]
    cfg = json.loads((a.snapshot / "config.json").read_text())
    for key, want in rc.requires.items():
        if cfg.get(key) != want:
            p.error(f"unsupported config value for {key}: {cfg.get(key)!r}")
    if not 1 <= a.prefill <= a.cache <= min(cfg["max_position_embeddings"], cfg["slw_wsize"]):
        p.error("prefill and cache must fit the source attention window")
    names = {p.relative_to(a.snapshot).as_posix() for p in a.snapshot.rglob("*") if p.is_file()}
    author = author_template(names, lambda name: (a.snapshot / name).read_text())
    if not author or hashlib.sha256(author.encode()).hexdigest() != rc.template_sha256:
        p.error("unsupported source chat template")
    proof, template = prove(author, tokenizer=AutoTokenizer.from_pretrained(a.snapshot, trust_remote_code=False))
    if not proof["pass"]:
        p.error(f"template render differs from the source: {proof}")
    a.out.mkdir(parents=True, exist_ok=True)
    bundle = a.out / f"{a.name}_int8.litertlm"
    with tempfile.TemporaryDirectory(dir=a.out) as work:
        tmp = Path(work)
        print("Exporting Olala prefill and decode", flush=True)
        # Release the exporter's native allocations before mapping the graph
        # and creating a second weight buffer for quantization.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as worker:
            shapes = worker.submit(export_int8_experts, a.snapshot, a.prefill, a.cache, tmp / "model.tflite").result()
        qt = quantizer.Quantizer(tmp / "model.tflite", recipe.dynamic_wi8_afp32())
        qt.quantize(serialize_to_path=str(tmp / "int8.tflite"))
        del qt
        (tmp / "model.tflite").unlink()
        pack(a.snapshot, tmp / "int8.tflite", shapes, a.cache, template, tmp, tmp / bundle.name)
        (tmp / "int8.tflite").unlink()
        (tmp / bundle.name).replace(bundle)
    build = dict(prefill=[a.prefill], cache=a.cache, quantization="int8 per-row experts + dynamic_wi8_afp32",
                 template=proof, state_buffers=len(shapes))
    (a.out / "build.json").write_text(json.dumps(build, indent=2) + "\n")
    print(f"{bundle.name} {bundle.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()
