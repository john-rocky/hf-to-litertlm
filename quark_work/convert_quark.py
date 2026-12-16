"""Convert a vetted Quark snapshot into NAME_{int8,gpu}.litertlm."""
import argparse
import hashlib
import json
import mmap
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
# Quark implements the same tokens, input_pos, mask, kv_cache signature.
sys.path.insert(0, str(ROOT / "nanbeige_work"))
from convert_nanbeige import export_graph, verify_tokenizer
from chat_template_dual import prove
from remote_code import author_template, quark_recipe
from quark_model import load


QUANTIZATION = "channelwise int8 projection weights, float32 arithmetic and tied embedding/output"
GPU_QUANTIZATION = "dynamic-range int8 projection weights, tied float32 embedding/output"


# Quark-150M-1M-RL@09fc28cd: layer 7's mixer.mgvr.w_z, after the
# exporter folds 1/sqrt(hidden_size) into the float32 FC constant.
RL_VALUE_GATE_SHA256 = "a99f6eb11b1e3d1471b7bf0037793b70a8b18dc8b1aa9d1e7585b208763c02cb"


def rl_value_gate_scopes(graph):
    """Find the FC output names in both signatures by their shared constant."""
    from ai_edge_litert import schema_py_generated as fb

    scopes = set()
    with graph.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        model = fb.Model.GetRootAsModel(data, 0)
        weights = set()
        for i in range(model.BuffersLength()):
            buf = model.Buffers(i)
            if buf.DataLength() == 52 * 768 * 4:
                if hashlib.sha256(buf.DataAsNumpy()).hexdigest() == RL_VALUE_GATE_SHA256:
                    weights.add(i)
        if not weights:
            return scopes
        for i in range(model.SubgraphsLength()):
            subgraph = model.Subgraphs(i)
            for j in range(subgraph.OperatorsLength()):
                op = subgraph.Operators(j)
                if model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() != fb.BuiltinOperator.FULLY_CONNECTED:
                    continue
                if subgraph.Tensors(op.Inputs(1)).Buffer() in weights:
                    scopes.add(subgraph.Tensors(op.Outputs(0)).Name().decode())
    return scopes


def quantize(graph, output, recipe):
    from litert_quantizer import quantizer, recipe_manager
    from litert_quantizer.qtyping import TFLOperationName

    # Exclude the output head: it shares the token lookup's float32 table.
    recipes = recipe_manager.RecipeManager()
    configure = recipes.add_dynamic_config if recipe == "gpu" else recipes.add_weight_only_config
    configure(r"quark_model\.(Attention|MLP|ShortConv)", TFLOperationName.FULLY_CONNECTED, num_bits=8)
    scopes = rl_value_gate_scopes(graph) if recipe == "gpu" else ()
    for scope in sorted(scopes):
        # The quantizer terminates its list of output tensor names with a semicolon.
        recipes.add_quantization_config(f"^{re.escape(scope)};$", TFLOperationName.FULLY_CONNECTED,
                                        algorithm_key=recipe_manager.AlgorithmName.NO_QUANTIZE)
    qt = quantizer.Quantizer(graph, recipes.get_quantization_recipe())
    qt.quantize(serialize_to_path=str(output))
    if scopes:
        return GPU_QUANTIZATION + ", except layer 7 mixer.mgvr.w_z in float32"
    return GPU_QUANTIZATION if recipe == "gpu" else QUANTIZATION


def pack(snapshot, graph, shapes, cache, template, tmp, bundle):
    from bundle_types import build_bundle, model_type
    import litert_lm_builder as lb
    from litert_lm_builder.runtime.proto import executor_metadata_pb2 as em, llm_metadata_pb2

    cfg = json.loads((snapshot / "config.json").read_text())
    gen = json.loads((snapshot / "generation_config.json").read_text())
    md = llm_metadata_pb2.LlmMetadata(max_num_tokens=cache, jinja_prompt_template=template)
    md.start_token.token_ids.ids.append(gen.get("bos_token_id", cfg["bos_token_id"]))
    md.pad_token.token_ids.ids.append(gen.get("pad_token_id", cfg["pad_token_id"]))
    stops = gen.get("eos_token_id", cfg["eos_token_id"])
    for token in stops if isinstance(stops, list) else [stops]:
        md.stop_tokens.add().token_ids.ids.append(token)
    md.llm_model_type.generic_model.SetInParent()
    md.channels.add(channel_name="thought", start="[MONOLOGUE]", end="[/MONOLOGUE]", is_reasoning_channel=True)
    ex = em.ExecutorMetadata()
    for name in shapes:
        state = ex.llm_executor_metadata.state_buffers.add()
        io = f"kv_cache_{name}"
        state.prefill_input_name = state.prefill_output_name = state.decode_input_name = state.decode_output_name = io
        state.policy = em.StateBuffer.POLICY_DEFAULT
        kind = name.split("_")[0]
        if kind == "conv":
            state.type = em.StateBuffer.TYPE_LINEAR_ATTENTION
        else:
            state.type = em.StateBuffer.TYPE_GLOBAL_KEY_CACHE if kind == "k" else em.StateBuffer.TYPE_GLOBAL_VALUE_CACHE
            state.sequence_axis, state.maximum_sequence_length = 2, cache
    (tmp / "llm.pb").write_bytes(md.SerializeToString())
    (tmp / "executor.pb").write_bytes(ex.SerializeToString())
    builder = lb.LitertLmFileBuilder()
    builder.add_llm_metadata(str(tmp / "llm.pb"))
    builder.add_executor_metadata(str(tmp / "executor.pb"))
    builder.add_hf_tokenizer(str(snapshot / "tokenizer.json"))
    builder.add_tflite_model(str(graph), model_type("prefill_decode"), prefer_activation_type="fp32")
    with bundle.open("wb") as f:
        build_bundle(builder, f)


def main():
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--recipe", choices=["int8", "gpu"], default="int8")
    p.add_argument("--name", default="Quark-150M-1M-RL")
    p.add_argument("--prefill", type=int, default=16)
    p.add_argument("--cache", type=int, default=1024)
    a = p.parse_args()
    cfg = json.loads((a.snapshot / "config.json").read_text())
    entry = quark_recipe(cfg)
    for k, want in entry.requires.items():
        if cfg.get(k) != want:
            p.error(f"unsupported config value for {k}: {cfg.get(k)!r}")
    if not 1 <= a.prefill <= a.cache <= cfg["max_position_embeddings"]:
        p.error("require 1 <= prefill <= cache <= max_position_embeddings")
    names = {f.relative_to(a.snapshot).as_posix() for f in a.snapshot.rglob("*") if f.is_file()}
    author = author_template(names, lambda n: (a.snapshot / n).read_text())
    if author is None or hashlib.sha256(author.encode()).hexdigest() != entry.template_sha256:
        p.error("unsupported source chat template")
    tokenizer = AutoTokenizer.from_pretrained(a.snapshot, trust_remote_code=False)
    proof, template = prove(author, tokenizer=tokenizer, start_token=tokenizer.bos_token)
    if not proof["pass"]:
        p.error(proof["reason"])
    a.out.mkdir(parents=True, exist_ok=True)
    bundle = a.out / f"{a.name}_{a.recipe}.litertlm"
    with tempfile.TemporaryDirectory(dir=a.out) as work:
        tmp = Path(work)
        model = load(a.snapshot, a.cache)
        shapes = model.state_shapes(a.cache)
        export_graph(model, a.prefill, a.cache, tmp / "float.tflite")
        del model
        quantized = tmp / "quantized.tflite"
        quantization = quantize(tmp / "float.tflite", quantized, a.recipe)
        (tmp / "float.tflite").unlink()
        pack(a.snapshot, quantized, shapes, a.cache, template, tmp, tmp / bundle.name)
        digest = verify_tokenizer(tmp / bundle.name, a.snapshot / "tokenizer.json")
        (tmp / bundle.name).replace(bundle)
    build = dict(cache=a.cache, prefill=[a.prefill], quantization=quantization,
                 template=proof, tokenizer_sha256=digest)
    (a.out / "build.json").write_text(json.dumps(build, indent=2) + "\n")
    print(f"{bundle.name} {bundle.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()
