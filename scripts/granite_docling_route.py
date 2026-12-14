"""The single-tile Granite Docling v2 fast_vlm recipe."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

from vlm_route import ADAPTER, ENCODER, PREFILL, ROOT

WORK = ROOT / "docling_v2_work"
FIXTURES = WORK / "fixtures"
SOURCE_TRANSFORMERS = "5.23.0"
IMAGE_SLOT = "<fake_token_around_image><row_1_col_1><image_soft_token>\\n"


def check_shapes(cfg):
    """Accept the two released tower/decoder pairs, including their connector geometry."""
    vision = cfg.get("vision_config") or {}
    if vision.get("hidden_size") == 1152:
        tower = dict(hidden_size=1152, num_hidden_layers=27, num_attention_heads=16,
                     intermediate_size=4304, scale_factor=2, deepstack_visual_indexes=[8, 16, 24],
                     out_hidden_size=2048, use_fine_route=False)
        decoder = dict(hidden_size=2048, intermediate_size=8192, num_hidden_layers=24)
        if cfg.get("density_router_hidden_size") is not None:
            raise ValueError("density_router_hidden_size must be null for the 2B tower")
    else:
        tower = dict(hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                     scale_factor=4, deepstack_visual_indexes=[3, 7, 10], out_hidden_size=1024)
        decoder = dict(hidden_size=1024, intermediate_size=2048, num_hidden_layers=28)
    expected = {
        "vision_config": {"model_type": "granite_docling_vision", "image_size": 512, "patch_size": 16,
                          "num_channels": 3, **tower},
        "text_config": {"model_type": "granite_docling_text", "num_attention_heads": 16,
                        "num_key_value_heads": 4, **decoder},
    }
    for section, required in expected.items():
        for key, value in required.items():
            actual = (cfg.get(section) or {}).get(key)
            if actual != value:
                raise ValueError(f"{section}.{key}: expected {value}, got {actual!r}")
    if not 0 <= cfg["image_token_id"] < cfg["text_config"]["vocab_size"]:
        raise ValueError("image_token_id outside the decoder vocabulary")


def decoder_group_width(hidden_size):
    return {1024: 128, 2048: 256}[hidden_size]


def tokens_per_tile(vision):
    return (vision["image_size"] // vision["patch_size"] // vision["scale_factor"]) ** 2


def check_vision_shapes(encoder_input, encoder_output, adapter_input, adapter_output, vision):
    side = vision["image_size"]
    patches = (side // vision["patch_size"]) ** 2
    streams = 1 + len(vision["deepstack_visual_indexes"])
    shapes = {
        "encoder input": (encoder_input, (1, side, side, vision["num_channels"])),
        "encoder output": (encoder_output, (1, patches, streams * vision["hidden_size"])),
        "connector input": (adapter_input, encoder_output),
        "connector output": (adapter_output, (1, tokens_per_tile(vision), streams * vision["out_hidden_size"])),
    }
    for name, (actual, expected) in shapes.items():
        if tuple(actual) != tuple(expected):
            raise ValueError(f"{name}: expected {tuple(expected)}, got {tuple(actual)}")


def check_decoder_shapes(embedder_output, inputs, text, num_taps=3):
    width = (1 + num_taps) * text["hidden_size"]
    kv_heads = text["num_key_value_heads"]
    head_dim = text["hidden_size"] // text["num_attention_heads"]
    lengths = {"decode": 1, **{f"prefill_{n}": int(n) for n in PREFILL.split(",")}}
    if tuple(embedder_output) != (1, 1, width):
        raise ValueError(f"external embedder must return (1, 1, {width})")
    if set(inputs) != set(lengths):
        raise ValueError(f"unexpected decoder signatures: {sorted(inputs)}")
    for name, length in lengths.items():
        tensors = inputs[name]
        if tuple(tensors["embeddings"]) != (1, length, width):
            raise ValueError(f"{name}: wrong DeepStack input shape")
        for layer in range(text["num_hidden_layers"]):
            if (tuple(tensors[f"kv_cache_k_{layer}"]) != (1, kv_heads, 4096, head_dim)
                    or tuple(tensors[f"kv_cache_v_{layer}"]) != (1, kv_heads, head_dim, 4096)):
                raise ValueError(f"{name}: wrong KV cache shape at layer {layer}")


def prepare_template(snapshot, cfg):
    from chat_template_dual import render_native
    from tokenizers import Tokenizer

    processor = json.loads((snapshot / "processor_config.json").read_text())
    vision = cfg["vision_config"]
    side = vision["image_size"]
    if (processor["image_seq_len"] != tokens_per_tile(vision)
            or processor["image_processor"]["size"] != {"width": side, "height": side}):
        raise ValueError("the processor image size or tokens per tile differ from the connector")
    tok = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    if tok.token_to_id("<image>") != cfg["image_token_id"]:
        raise ValueError("the tokenizer and model disagree on the image token id")
    source = (snapshot / "chat_template.jinja").read_text()
    if source.count("'<image>'") != 1:
        raise ValueError("expected a single image placeholder in the source template")
    template = source.replace("'<image>'", f"'{IMAGE_SLOT}'")
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "<doclang>"}]}]
    rendered = render_native(template, chat, True)
    if rendered.replace(IMAGE_SLOT.replace("\\n", "\n"), "<image>") != render_native(source, chat, True):
        raise ValueError("runtime mapping changed the rendered prompt outside the image slot")
    return template


def pack(cv, snapshot, work, template, bundle, header, cfg):
    from ai_edge_litert.interpreter import Interpreter
    from add_executor_metadata import build_pbtext, read_state_buffers
    from build_smolvlm_bundle import pack_fast_vlm
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

    shapes = []
    for name in (ENCODER, ADAPTER):
        graph = Interpreter(model_path=str(work / "vision" / name))
        (input_tensor,) = graph.get_input_details()
        (output_tensor,) = graph.get_output_details()
        shapes.extend((input_tensor["shape"], output_tensor["shape"]))
    check_vision_shapes(*shapes, cfg["vision_config"])
    decoder = work / "decoder/prefill_decode_wi8.tflite"
    embedder = work / "decoder/embedder_wi8.tflite"
    embed = Interpreter(model_path=str(embedder))
    dec = Interpreter(model_path=str(decoder))
    inputs = {sig: {k: v["shape"] for k, v in dec.get_signature_runner(sig).get_input_details().items()}
              for sig in dec.get_signature_list()}
    check_decoder_shapes(embed.get_output_details()[0]["shape"], inputs, cfg["text_config"],
                         len(cfg["vision_config"]["deepstack_visual_indexes"]))
    del embed, dec
    md = LlmMetadata(max_num_tokens=4096, jinja_prompt_template=template)
    for role, speaker in (("user", "user"), ("model", "assistant"), ("system", "system")):
        turn = getattr(md.prompt_templates, role)
        turn.prefix = f"<|start_of_role|>{speaker}<|end_of_role|>"
        turn.suffix = "<|end_of_text|>\n"
    vision_md = md.llm_model_type.fast_vlm
    vision_md.image_tensor_width = vision_md.image_tensor_height = cfg["vision_config"]["image_size"]
    generation = json.loads((snapshot / "generation_config.json").read_text())
    eos = generation.get("eos_token_id", cfg["text_config"]["eos_token_id"])
    for token in eos if isinstance(eos, list) else [eos]:
        md.stop_tokens.add().token_ids.ids.append(token)
    metadata = work / "llm_metadata.pb"
    metadata.write_bytes(md.SerializeToString())
    executor = work / "executor.pbtext"
    executor.write_text(build_pbtext(read_state_buffers(sys.executable, str(decoder))))
    cv.pin_system_metadata(*header)
    pack_fast_vlm(bundle, metadata, embedder, decoder,
                  work / "vision" / ENCODER, work / "vision" / ADAPTER, snapshot / "tokenizer.json",
                  executor=executor, decoder_activation="fp32")


def run(cv, args, report, api, out_dir, cfg, names):
    def stage(name):
        report["stage"] = name
        cv.write_report(report)

    try:
        check_shapes(cfg)
    except (ValueError, KeyError, TypeError) as exc:
        cv.refuse(report, "vlm_shape", str(exc), "use the Granite Docling v2 500M or 2B architecture")
    sha = report["revision"]
    stage("fetch")
    needed = [n for n in names if n.endswith(cv.SOURCE_SUFFIXES)] if args.check else names
    snapshot, cached = cv.download_source(report, args.model, sha, needed)
    files = cv.verify_source(report, api, args.model, sha, snapshot, needed, cached)
    stage("template")
    try:
        template = prepare_template(snapshot, cfg)
    except (ValueError, KeyError, TypeError) as exc:
        cv.refuse(report, "vlm_template", str(exc), "check the source chat template and image processor")
    decisions = report["decisions"]
    group_width = decoder_group_width(cfg["text_config"]["hidden_size"])
    decisions.update(route="fast_vlm", prefill=PREFILL, cache=4096, image_size=cfg["vision_config"]["image_size"], tiles=1,
                     image_tokens=tokens_per_tile(cfg["vision_config"]), decoder_int8_group_width=group_width, decoder_activation="fp32",
                     vision_backend="cpu", vision_encoder=ENCODER, vision_adapter=ADAPTER, source_transformers=SOURCE_TRANSFORMERS, gate_backend="cpu")
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    toolchain = cv.toolchain_info()
    bundle = out_dir / f"{args.model.split('/')[-1]}-VL_int8.litertlm"
    check = out_dir / "check"
    check.mkdir(exist_ok=True)
    header = (str(uuid.uuid5(uuid.NAMESPACE_URL, f"{args.model}@{sha}#vlm-int8#{toolchain['id']}")),
              decisions["commit_date"])
    env = {k: v for k, v in os.environ.items() if k not in {"QWEN35_FLOAT_FC_REGEX", "PYTHONPATH"}}
    env.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"):
        env[key] = str(min(int(env.get(key, "8")), 8))
    source_py = ["uv", "run", "--project", str(ROOT), "--no-sync", "--with", f"transformers=={SOURCE_TRANSFORMERS}",
                 "--with", "tokenizers==0.23.3", "python"]

    def command(argv):
        print("+", *argv, flush=True)
        subprocess.run(argv, check=True, env=env)

    with tempfile.TemporaryDirectory(prefix="granite-docling-", dir=out_dir) as temp:
        work = Path(temp)
        if not args.no_gate:
            stage("source")
            command([*source_py, WORK / "source.py", snapshot, FIXTURES, work / "source.json", "--revision", sha])
        stage("convert")
        command([*source_py, WORK / "vision.py", snapshot, work / "vision", work / "orders.pt"])
        command([sys.executable, ROOT / "tools/vlm_text_ckpt/make_text_ckpt.py", snapshot, work / "text",
                 "--prefix", "model.text_model.", "--model-type", "granite", "--architectures", "GraniteForCausalLM",
                 "--drop", "model.vision_model.", "model.density_router.", "mtp."])
        command([sys.executable, WORK / "decoder.py", work / "text", work / "decoder", work / "orders.pt",
                 str(len(cfg["vision_config"]["deepstack_visual_indexes"]))])
        stage("bundle")
        built = work / bundle.name
        pack(cv, snapshot, work, template, built, header, cfg)
        built.replace(bundle)
        if cfg["text_config"]["hidden_size"] == 2048:
            # The CPU check builds its own weight cache from the packed model.
            for parts in ("text", "decoder", "vision"):
                shutil.rmtree(work / parts)
        if args.model == "ibm-granite/granite-docling-v2-2b":
            for name in ("ATTRIBUTION.md", "LICENSE"):
                shutil.copyfile(WORK / name, out_dir / name)
        (check / "compare.json").unlink(missing_ok=True)
        if args.no_gate:
            (check / "source.json").unlink(missing_ok=True)
        else:
            (work / "source.json").replace(check / "source.json")
        ident = cv.bundle_identity(bundle)
        lock_path = out_dir / f"{args.model.split('/')[-1]}.lock.json"
        lock = {"lock_version": cv.LOCK_VERSION, "task": "vlm", "command": cv.lock_command(args.model, sha, "vlm", "int8"),
                "source": {"repo": args.model, "revision": sha, "commit_date": header[1], "files": files},
                "toolchain": toolchain, "converter": cv.converter_info(), "bundle": ident, "recipe": {
                    "id": "int8", "export_kwargs": {"cache_length": 4096, "prefill_lengths": PREFILL,
                    "externalize_embedder": True, "single_token_embedder": True}, "source_transformers": SOURCE_TRANSFORMERS,
                    "vision_backend": "cpu", "encoder": ENCODER, "adapter": ADAPTER, "decoder_int8_group_width": group_width}, "check": None}
        report.update(bundle=str(bundle), bundle_bytes=ident["size"], lock=str(lock_path), status="built")
        cv.write_lock(lock_path, lock)
        if not args.no_gate:
            stage("generate")
            command([sys.executable, WORK / "compare.py", bundle, FIXTURES, check / "source.json", work / "compare.json"])
            scores = json.loads((work / "compare.json").read_text())
            (work / "compare.json").replace(check / "compare.json")
            report["image_gate"] = lock["check"] = scores
            cv.write_lock(lock_path, lock)
            report["status"] = "converted_pass" if scores["passed"] else "converted_gate_failed"
            if not scores["passed"]:
                failed = [name for name, row in scores["images"].items() if not row["passed"]]
                print(f"FAIL generate: document check failed for {', '.join(failed)} -> see {check / 'compare.json'}")
    print(f"{report['status']}: {bundle} ({ident['size']:,} B)")
    stage(None)
    return int(report["status"] == "converted_gate_failed")
