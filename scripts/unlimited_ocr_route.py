"""One-page Unlimited-OCR checkpoint inspection, build and CPU comparison."""
import hashlib
import json
from math import prod
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request

import hub_retry
import ocr_check
from paddleocr_vl_route import generation_eos

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "unlimitedocr1_work"
SHARED = ROOT / "unlimitedocr2_work"
PAGES = ROOT / "ocr_pages"
ROUTE = "unlimited-ocr"
PROMPT = "document parsing."
INDEX = "model.safetensors.index.json"
POS = "model.vision_model.embeddings.position_ids"
# Largest measured selected payload (including the position buffer), scaled
# by the tighter of 80 GiB RAM / 55.40 GiB peak and 75 GiB disk / 61.72 GiB
# peak. Use the actual bytes and round down once: 8,843,604,873 bytes.
MEASURED_BYTES = 7_277_992_456
MAX_WEIGHT_BYTES = min(MEASURED_BYTES * 80 * 2**30 // 59_489_140_736,
                       MEASURED_BYTES * 75 * 2**30 // 66_274_033_664)
# baidu/Unlimited-OCR @ 17613a82366d5139300f00cf8984aef90dbfe57f.
# The measured finetune uses the hash-pinned plain conversation below.
CHAT_TEMPLATES = {"690dcec206a691b4876d70db7092b6b0ae14cb8b51396e4c89a25b777f5a6830"}
ORIGINAL_REPO = "baidu/Unlimited-OCR"
ORIGINAL_REVISION = "17613a82366d5139300f00cf8984aef90dbfe57f"
ORIGINAL = {
    "configuration_deepseek_v2.py": "b8470dd616ba8745fce6e27b093aef73a098863cc891b2477dcf9326a36000f7",
    "conversation.py": "ec7b6ce89bcda643de1f43269ffa66a7b2e65dc3ed30e427958f776546b4ba03",
    "deepencoder.py": "0ae2fb6d1e5ae8cf100fc32f854830acd08c821a0a1f23a94a76588c222ddcf2",
    "modeling_deepseekv2.py": "74e36e6bd0ba7bc565ef76464a99baa8e6bccb710ae9c1007b54ac30b855fa4c",
    "modeling_unlimitedocr.py": "3894696d68197ad00e89f0963880645dfce49b1933a9f27e78fbc05983547a78",
}
AUTHOR = {name: {digest} for name, digest in ORIGINAL.items()}
AUTHOR["modeling_deepseekv2.py"].add("321478937a2202ea2fd78f697224448b8452fce9fe01169510783dbbd9da3399")
AUTHOR["modeling_unlimitedocr.py"].add("5abeb2f1095da8266e1e7642074feb65770c06c551e315dd2829a39be8518639")
ENTRY_POINTS = {
    "AutoConfig": "modeling_unlimitedocr.UnlimitedOCRConfig",
    "AutoModel": "modeling_unlimitedocr.UnlimitedOCRForCausalLM",
    "AutoModelForCausalLM": "modeling_unlimitedocr.UnlimitedOCRForCausalLM",
}
METADATA = set(AUTHOR) | {"tokenizer.json", "config.json", "generation_config.json",
                          "tokenizer_config.json", "chat_template.jinja", INDEX, "README.md", "LICENSE"}


def supports(cfg):
    return cfg.get("model_type") in ("unlimited_ocr", "unlimited-ocr")


def validate_config(cfg, files):
    if cfg.get("sparse_attention_config"):
        raise ValueError("second generation has DASH decoder attention and its own Unlimited-OCR-2 recipe")
    configs = (cfg, cfg.get("language_config") or {}, cfg.get("text_config") or {})
    if "quantization_config.json" in files or any(
            "quantization_config" in section or "quantization" in section for section in configs):
        raise ValueError("pre-quantized checkpoint (quantization_config)")
    for name in sorted(files):
        if name.lower().endswith((".onnx", ".gguf", ".mlpackage", ".mlmodel", ".npz", ".xml")):
            raise ValueError(f"converted layout (ONNX, GGUF, MLX or OpenVINO): {name}")
    if ".mic-repo.json" in files or cfg.get("hidden_size", 1280) < 128:
        raise ValueError("tiny test checkpoint (hidden_size)")
    if cfg.get("model_type") not in ("unlimited_ocr", "unlimited-ocr"):
        raise ValueError("model_type must be unlimited_ocr or unlimited-ocr")
    if "UnlimitedOCRForCausalLM" not in (cfg.get("architectures") or []):
        raise ValueError("architectures must include UnlimitedOCRForCausalLM")
    # Only the root mapping declares entry points. The inner language
    # dictionary is never passed to an automatic class loader.
    entries = cfg.get("auto_map", {})
    if not isinstance(entries, dict):
        raise ValueError("invalid auto_map")
    for key, target in entries.items():
        if key not in ENTRY_POINTS or target != ENTRY_POINTS[key]:
            raise ValueError(f"unsupported auto_map.{key}: {target!r}")
    # The exporter merges language_config. The pinned constructor sees
    # only root arguments and its own defaults for these graph settings.
    root_defaults = dict(vocab_size=102400, hidden_size=4096, intermediate_size=11008,
                         moe_intermediate_size=1407, num_hidden_layers=30, num_attention_heads=32,
                         num_key_value_heads=32, n_shared_experts=None, n_routed_experts=None,
                         num_experts_per_tok=None, first_k_dense_replace=0, topk_method="gready",
                         use_mla=True, sliding_window_size=None, bos_token_id=100000, eos_token_id=100001,
                         rope_theta=10000., rms_norm_eps=1e-6, max_position_embeddings=2048)
    c = dict(cfg)
    for k, v in cfg.get("language_config", {}).items():
        if k in ("auto_map", "architectures", "model_type", "torch_dtype", "dtype"):
            continue
        if k not in cfg and k in root_defaults and v != root_defaults[k]:
            raise ValueError(f"language_config.{k} differs from the root configuration")
        if k in cfg and cfg[k] != v:
            raise ValueError(f"language_config.{k} conflicts with {k}")
        c[k] = v
    for k in ("num_hidden_layers", "hidden_size", "num_attention_heads", "vocab_size", "intermediate_size",
              "moe_intermediate_size", "n_routed_experts", "n_shared_experts", "num_experts_per_tok"):
        if type(c.get(k)) is not int or c[k] <= 0:
            raise ValueError(f"{k} must be a positive integer")
    if not 0 <= c.get("first_k_dense_replace", -1) < c["num_hidden_layers"]:
        raise ValueError("first_k_dense_replace must leave MoE layers")
    if c["num_experts_per_tok"] > c["n_routed_experts"]:
        raise ValueError("num_experts_per_tok exceeds n_routed_experts")
    heads = c["num_attention_heads"]
    if c["hidden_size"] % (2 * heads) or max(heads, c["hidden_size"] // heads) >= 405:
        raise ValueError("num_attention_heads must give even RoPE width and unambiguous cache axes")
    required = dict(hidden_size=1280, num_key_value_heads=heads, sliding_window_size=128,
                    topk_method="greedy", use_mla=False, bos_token_id=0, eos_token_id=1)
    defaults = dict(head_dim=c["hidden_size"] // heads, partial_rotary_factor=1.,
                    hidden_act="silu", scoring_func="softmax", norm_topk_prob=False, attention_bias=False,
                    moe_layer_freq=1, routed_scaling_factor=1., rope_scaling=None, tie_word_embeddings=False,
                    ep_size=1, pretraining_tp=1, sliding_window=128, tile_tag="2D", global_view_pos="head")
    for key, expected in (required | defaults).items():
        if c.get(key, defaults.get(key)) != expected:
            raise ValueError(f"{key} must be {expected} for this graph")
    if c.get("rope_theta", 10000.) <= 0 or c.get("rms_norm_eps", 1e-6) <= 0:
        raise ValueError("rope_theta and rms_norm_eps must be positive")
    if c.get("max_position_embeddings", 4096) < 4096:
        raise ValueError("max_position_embeddings below 4096")
    for section, expected in [
        ("projector_config", dict(input_dim=2048, n_embed=1280, projector_type="linear")),
        ("vision_config", dict(image_size=1024, model_name="deeplip_b_l"))]:
        for key, value in expected.items():
            if cfg.get(section, {}).get(key) != value:
                raise ValueError(f"{section}.{key} must be {value}")
    width = cfg["vision_config"].get("width", {})
    for name, specs in [("sam_vit_b", dict(width=768, heads=12, layers=12, global_attn_indexes=[2, 5, 8, 11],
                                         downsample_channels=[512, 1024])),
                        ("clip-l-14-224", dict(width=1024, heads=16, layers=24, patch_size=14))]:
        for k, v in specs.items():
            if width.get(name, {}).get(k) != v:
                raise ValueError(f"vision_config.width.{name}.{k} must be {v}")
    # Even at two bytes per parameter a config can be too large. Stop
    # generating expected shapes as soon as that lower bound exceeds budget.
    minimum = 0
    for _, shape in shapes(c):
        minimum += 2 * prod(shape)
        check_budget(minimum)
    return c


def check_budget(size):
    if size > MAX_WEIGHT_BYTES:
        raise ValueError(f"weight budget exceeded: {size} bytes exceeds {MAX_WEIGHT_BYTES}")


def shapes(c):
    h = c["hidden_size"]
    yield "lm_head.weight", [c["vocab_size"], h]
    yield "model.embed_tokens.weight", [c["vocab_size"], h]
    yield "model.norm.weight", [h]

    def mlp(prefix, size):
        for kind in ("gate", "up", "down"):
            yield prefix + kind + "_proj.weight", [h, size] if kind == "down" else [size, h]

    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        for norm in ("input", "post_attention"):
            yield p + norm + "_layernorm.weight", [h]
        for kind in "qkvo":
            yield p + f"self_attn.{kind}_proj.weight", [h, h]
        if i < c["first_k_dense_replace"]:
            yield from mlp(p + "mlp.", c["intermediate_size"])
        else:
            yield p + "mlp.gate.weight", [c["n_routed_experts"], h]
            size = c["moe_intermediate_size"]
            yield from mlp(p + "mlp.shared_experts.", size * c["n_shared_experts"])
            for e in range(c["n_routed_experts"]):
                yield from mlp(p + f"mlp.experts.{e}.", size)
    vision = json.loads((WORK / "vision_shapes.json").read_text(encoding="utf-8"))
    for key, shape in vision.items():
        count = 12 if "blocks." in key else 24 if "layers.{}." in key else 1
        for i in range(count):
            if ".rel_pos_" in key:
                shape = [127 if i in (2, 5, 8, 11) else 27, 64]
            yield key.format(i), shape


def tensor_bytes(name, tensor):
    if name.startswith("language_model."):
        raise ValueError(f"MLX layout at {name}")
    if not isinstance(tensor, dict):
        raise ValueError(f"invalid tensor descriptor for {name}")
    shape, dtype = tensor.get("shape"), tensor.get("dtype")
    if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError(f"invalid shape for {name}")
    if name == POS:
        if dtype != "I64" or shape != [1, 257]:
            raise ValueError(f"{name} must be an int64 position buffer [1,257]")
        return 8 * prod(shape)
    if dtype not in ("BF16", "F16", "F32"):
        raise ValueError(f"integer or quantized tensor {name} ({dtype})")
    return (4 if dtype == "F32" else 2) * prod(shape)


def header(repo, sha, name):
    url = f"https://huggingface.co/{repo}/resolve/{sha}/{name}"

    def part(start, size):
        end = start + size - 1
        req = Request(url, headers={"Range": f"bytes={start}-{end}"})
        with hub_retry.urlopen(req, timeout=90) as response:
            span = getattr(response, "headers", {}).get("Content-Range", "")
            match = re.fullmatch(rf"bytes {start}-{end}/([0-9]+)", span)
            if response.status != 206 or not match or int(match[1]) <= end:
                raise ValueError(f"{name} requires a valid HTTP Content-Range with file size")
            data = response.read(size)
            if len(data) != size:
                raise ValueError(f"short safetensors header in {name}")
            return data, int(match[1])

    prefix, total = part(0, 8)
    size, = struct.unpack("<Q", prefix)
    if not 1 < size <= min(100_000_000, total - 8):
        raise ValueError(f"invalid safetensors header size in {name}")
    data, length = part(8, size)
    if length != total:
        raise ValueError(f"inconsistent file size in {name}")

    def unique_fields(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f"duplicate safetensors field in {name}")
        return obj

    tensors = json.loads(data, object_pairs_hook=unique_fields)
    if not isinstance(tensors, dict):
        raise ValueError(f"invalid safetensors header in {name}")
    tensors.pop("__metadata__", None)
    spans = []
    for key, tensor in tensors.items():
        nbytes = tensor_bytes(key, tensor)
        offsets = tensor.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(x) is not int or x < 0 for x in offsets)
                or offsets[1] - offsets[0] != nbytes or offsets[1] > total - 8 - size):
            raise ValueError(f"invalid data_offsets for {key} in {name}")
        spans.append(offsets)
    # Safetensors describes the entire payload, with no holes or overlaps.
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError(f"overlapping or discontinuous data_offsets in {name}")
        cursor = end
    if cursor != total - 8 - size:
        raise ValueError(f"data_offsets do not cover file size in {name}")
    return tensors


def inspect_weights(c, files, index, read):
    shards = {n for n in files if n.lower().endswith(".safetensors")}
    selected = set(index.values()) if index is not None else {n for n in shards if "/" not in n}
    if not selected:
        raise ValueError("missing safetensors weights")
    if not selected <= shards:
        raise ValueError(f"missing shard {min(selected - shards)}")
    mapping = {}
    expected = dict(shapes(c))
    total = 0
    for shard in sorted(shards):
        if (not re.fullmatch(r"[\w./-]+", shard) or any(p in ("", ".", "..") for p in shard.split("/"))
                or (shard in selected and "/" in shard)):
            raise ValueError(f"invalid shard {shard}")
        for name, tensor in read(shard).items():
            size = tensor_bytes(name, tensor)
            # A repository can also publish a redundant float copy. Inspect
            # every copy but charge only shards that will actually be fetched.
            if name != POS and name not in expected:
                raise ValueError(f"unexpected or converted tensor {name} in {shard}")
            if name != POS and tensor["shape"] != expected[name]:
                raise ValueError(f"{name} expected {expected[name]}, got {tensor['shape']}")
            if shard not in selected:
                continue
            total += size
            check_budget(total)
            if name in mapping:
                raise ValueError(f"duplicate tensor {name}")
            mapping[name] = shard
    if index is not None and mapping != index:
        raise ValueError("model.safetensors.index.json differs from shard headers")
    missing = expected.keys() - mapping.keys()
    if missing:
        raise ValueError(f"missing tensor {min(missing)}")
    return mapping


def generation_settings(cfg, generation):
    """Separate the single-page processor from ordinary generation defaults."""
    if generation is not None and not isinstance(generation, dict):
        raise ValueError("invalid generation_config.json")
    gen = generation.copy() if generation is not None else None
    ngram = None
    ceiling = 32768
    if gen is not None:
        # The author's single-page default ceiling is above the scored prefix.
        ceiling = gen.pop("max_new_tokens", ceiling)
        if type(ceiling) is not int or ceiling != 32768:
            raise ValueError("unsupported generation_config.json.max_new_tokens")
        size = gen.pop("no_repeat_ngram_size", 0)
        window = gen.pop("no_repeat_ngram_window_size", 0)
        if type(size) is not int or type(window) is not int or (size, window) not in ((0, 0), (35, 128)):
            raise ValueError("unsupported no_repeat_ngram_size or no_repeat_ngram_window_size")
        if size:
            ngram = [size, window]

    def validate(section):
        for key, value in section.items():
            if isinstance(value, dict):
                validate(value)
            if key in ("no_repeat_ngram_window_size", "ngram_window"):
                raise ValueError(f"unsupported {key}")
            if key == "eos_token_id" and value not in (1, [1]):
                raise ValueError("expected eos_token_id 1")
    validate(cfg)
    validate(gen or {})
    stops = generation_eos(cfg, gen, cfg["vocab_size"], 0)
    if stops != [1]:
        raise ValueError("expected eos_token_id 1")
    budget = min(1024 + 1, ceiling)
    return dict(stops=stops, ngram=ngram, max_new_tokens=budget - 1, generation_budget=budget,
                context_margin=ocr_check.CONTEXT_MARGIN)


def author_modules(src, files, stage=None):
    """Select by content twice, at inspection and when writing the private source tree."""
    from huggingface_hub import hf_hub_download

    modules = {}
    for name, allowed in AUTHOR.items():
        data = (src / name).read_bytes() if name in files else None
        digest = hashlib.sha256(data).hexdigest() if data is not None else None
        if digest in allowed:
            copy, selected = "checkpoint", digest
        else:
            path = hf_hub_download(ORIGINAL_REPO, name, revision=ORIGINAL_REVISION)
            data = Path(path).read_bytes()
            selected = hashlib.sha256(data).hexdigest()
            if selected != ORIGINAL[name]:
                raise ValueError(f"pinned original SHA-256 mismatch for {name}")
            copy = "pinned original"
        modules[name] = dict(checkpoint_sha256=digest, copy=copy, selected_sha256=selected)
        if stage is not None:
            # Write the very bytes checked above. Never import from a snapshot.
            (stage / name).write_bytes(data)
    return modules


def inspect_metadata(src, files, c, stage=None):
    from tokenizers import Tokenizer
    modules = author_modules(src, files, stage)
    try:
        tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    except Exception as exc:
        raise ValueError(f"invalid tokenizer.json: {exc}") from exc
    if (tok.id_to_token(0) != "<｜begin▁of▁sentence｜>" or tok.id_to_token(1) != "<｜end▁of▁sentence｜>"
            or tok.token_to_id("<image>") != 128815):
        raise ValueError("tokenizer.json start, end or image token differs")
    ids = tok.encode(PROMPT, add_special_tokens=False).ids
    if len(ids) != 3 or max(ids + [128815]) >= c["vocab_size"]:
        raise ValueError("tokenizer.json cannot encode the 277-token page prompt")
    tc = json.loads((src / "tokenizer_config.json").read_text(encoding="utf-8")) if "tokenizer_config.json" in files else {}
    # Check both sources even when the standalone file takes precedence.
    templates = {}
    if "chat_template" in tc:
        text = tc["chat_template"]
        if not isinstance(text, str):
            raise ValueError("invalid chat template in tokenizer_config.json")
        templates["tokenizer_config.json"] = text.encode("utf-8")
    if "chat_template.jinja" in files:
        templates["chat_template.jinja"] = (src / "chat_template.jinja").read_bytes()
    for name, data in templates.items():
        digest = hashlib.sha256(data).hexdigest()
        if digest not in CHAT_TEMPLATES:
            raise ValueError(f"unknown chat template in {name} (SHA-256 {digest})")
    if templates:
        source = "chat_template.jinja" if "chat_template.jinja" in templates else "tokenizer_config.json"
    elif "conversation.py" in files:
        # infer() and its registered plain format are both hash-pinned above.
        source = "conversation.py:plain"
    else:
        raise ValueError("missing chat template")
    gen = json.loads((src / "generation_config.json").read_text(encoding="utf-8")) if "generation_config.json" in files else None
    try:
        settings = generation_settings(c, gen)
    except Exception as exc:
        raise ValueError(f"generation settings: {exc}") from exc
    return dict(author_modules=modules, template=source, instruction_ids=ids,
                prompt_tokens=277, prefill=278, **settings)


def run(cv, args, report, info, api, out, cfg, files):
    repo, sha = args.model, report["revision"]
    card = getattr(info, "card_data", None) or {}
    languages = card.get("language") or []
    if isinstance(languages, str):
        languages = [languages]
    d = report["decisions"]
    ignored = sorted(f for f in files if f not in METADATA and not f.lower().endswith(".safetensors"))
    d["ignored_files"] = dict(count=len(ignored), names=ignored[:20])
    d.update(task="document", route=ROUTE, model_type=cfg.get("model_type"), license=card.get("license"),
             languages=languages, lock=True)
    report["stage"] = "gate"
    if args.recipe != "int8" or args.smoke or args.gate_script or args.source_check or args.reference:
        cv.refuse(report, "unlimited_recipe", "this route has its own CPU comparison and int8 decoder",
                  "use the default command")
    try:
        c = validate_config(cfg, files)
        if "tokenizer.json" not in files:
            raise ValueError("missing tokenizer.json")
        if not files.intersection({"chat_template.jinja", "tokenizer_config.json", "conversation.py"}):
            raise ValueError("missing chat template")
        meta = sorted(files & METADATA)
        index = json.loads(cv.hub_text(repo, INDEX, sha))["weight_map"] if INDEX in files else None
        mapping = inspect_weights(c, files, index, lambda f: header(repo, sha, f))
        src, cached = cv.download_source(report, repo, sha, meta, max_workers=3)
        cv.verify_source(report, api, repo, sha, src, meta, cached)
        d.update(inspect_metadata(src, files, c), layers=c["num_hidden_layers"], experts=c["n_routed_experts"],
                 tensors=len(mapping), shards=sorted(set(mapping.values())))
    except (ValueError, TypeError, KeyError) as exc:
        cv.refuse(report, "unlimited_source", str(exc), "use the original first-generation float checkpoint")
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0
    return convert(cv, args, report, api, out.resolve(), c, mapping, meta)


def build(stage, folder, envs, repo, bundle, c, src, sha, date, out):
    import uuid
    tools = ROOT / "tools" / "externalize"
    export = envs / "export/bin/python"
    builder = envs / "bundle/bin"
    xr = envs / "externalize/bin"
    vision = folder / "vision"
    tpl = WORK / "uocr1_fixed.jinja"
    meta = folder / "executor.pbtext"
    inline = folder / "inline.litertlm"
    env = dict(os.environ, MODEL=str(src), FIXTURES=str(PAGES), FIXTURE_FILES="paragraph.png",
               PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               PATH=str(xr) + os.pathsep + os.environ["PATH"], XR_PY=str(xr / "python"),
               XR_TOOLS_PATH=str(folder / "tools"), XR_BUILDER=str(WORK / "pack.py"),
               UUID=str(uuid.uuid5(uuid.NAMESPACE_URL, repo + "@" + sha)), CREATION_TIMESTAMP=date)

    def call(*argv):
        print("Running", *argv, flush=True)
        subprocess.run(list(map(str, argv)), env=env, stdin=subprocess.DEVNULL, check=True)

    stage("vision")
    call(export, WORK / "vision_pair.py", vision)
    stage("decoder")
    call(export, WORK / "export_ring1.py", folder, "--prefill", 278, "--ctx", 4096, "--embedder", "--split-expert-down")
    stage("quantize")
    for name, form in (("decoder", "int8"), ("embedder", "emb8")):
        f32 = folder / f"{name}_fp32.tflite"
        census = out / f"quant_{form}.json"
        call(export, WORK / "quant_decoder.py", f32, folder / f"{name}_int8.tflite",
             "--ram", "--form", form, "--json", census)
        signatures = json.loads(census.read_text(encoding="utf-8"))["census"]["signatures"]
        if name == "decoder":
            if sorted(signatures) != ["decode", "prefill_278"]:
                raise ValueError("wrong prefill/decode signatures")
            for key, sig in signatures.items():
                fc = sig["fc_weights"]
                # Prefill only needs the last layer's K/V, so its MLP is pruned.
                routed = c["num_hidden_layers"] - c["first_k_dense_replace"] - int(key != "decode")
                expected = routed * c["n_routed_experts"]
                if fc.get("ExpertsDown", {}).get("INT8", 0) != expected:
                    raise ValueError(f"{key} expected {expected} int8 expert down projections")
                if "RopeTable" not in fc or any(set(row) != ({"FLOAT32"} if k == "RopeTable" else {"INT8"})
                                                for k, row in fc.items()):
                    raise ValueError(f"unexpected decoder weights {fc}")
        elif signatures.get("embedder", {}).get("ops", {}).get("EMBEDDING_LOOKUP") != 1:
            raise ValueError("missing embedding lookup")
        f32.unlink()
    stage("pack")
    call(export, SHARED / "executor_pbtext.py", out / "quant_int8.json", meta, "--kv-type", "local")
    call(builder / "python", SHARED / "build_bundle.py", inline, "--embedder", folder / "embedder_int8.tflite",
         "--decoder", folder / "decoder_int8.tflite", "--tokenizer", src / "tokenizer.json", "--jinja", tpl,
         "--type", "fast_vlm", "--image-size", 1024, "--vision-encoder", vision / "vision_encoder_fp16.tflite",
         "--vision-adapter", vision / "vision_adapter_fp16.tflite", "--cache", 4096, "--executor", meta)
    heads = c["num_attention_heads"]
    dim = c["hidden_size"] // heads
    call(builder / "python", SHARED / "readback.py", inline, "--unpack-dir", folder / "readback",
         "--tok-sha", hashlib.sha256((src / "tokenizer.json").read_bytes()).hexdigest(), "--template", tpl,
         "--kv", c["num_hidden_layers"], "--kv-type", "local", "--kv-shapes",
         f"1,{heads},405,{dim};1,{heads},{dim},405", "--mask-ctx", 4096, "--image", 1024,
         "--litert-lm", builder / "litert-lm", "--tflite-python", export, "--out", out / "readback.json")
    stage("externalize")
    call("bash", tools / "fetch_tools.sh", folder / "tools")
    call("bash", tools / "externalize_repo.sh", repo, bundle.name, "--source", inline, "--no-hub",
         "--keep-float-inline", "--no-smoke", "--workdir", folder / "externalize", "--staging", folder / "stage")
    (folder / "stage" / bundle.name).replace(bundle)


def convert(cv, args, report, api, out, c, mapping, meta):
    repo, sha = args.model, report["revision"]
    name = repo.split("/")[-1]
    bundle = out / f"{name}_int8.litertlm"
    lock_path = out / f"{name}.lock.json"
    envs = Path(sys.prefix) / "uocr"

    def stage(label):
        report.update(stage=label)
        cv.write_report(report)

    stage("fetch")
    names = sorted(set(mapping.values()).union(meta))
    snap, cached = cv.download_source(report, repo, sha, names, max_workers=2)
    rows = cv.verify_source(report, api, repo, sha, snap, names, cached)
    stage("toolchain")
    subprocess.run(["bash", WORK / "environments.sh", envs], check=True)
    tc = cv.toolchain_info()
    report["toolchain"] = {k: tc[k] for k in ("id", "python", "uv_lock_sha256", "pinned_env")}
    with TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        src = folder / "source"
        src.mkdir()
        for f in names:
            if f not in AUTHOR:
                (src / f).symlink_to((snap / f).resolve())
        metadata = inspect_metadata(snap, set(meta), c, stage=src)
        if any(report["decisions"][k] != v for k, v in metadata.items()):
            raise ValueError("metadata changed after preflight")
        if INDEX not in meta:
            (src / INDEX).write_text(json.dumps({"weight_map": mapping}), encoding="utf-8")
        build(stage, folder, envs, repo, bundle, c, src, sha, report["decisions"]["commit_date"], out)
        ident = cv.bundle_identity(bundle)
        paths = [*WORK.glob("*.py"), *WORK.glob("requirements-*.txt"), WORK / "environments.sh",
                 WORK / "vision_shapes.json", WORK / "uocr1_fixed.jinja", Path(__file__),
                 ROOT / "scripts/ocr_check.py", ROOT / "scripts/paddleocr_vl_route.py", PAGES / "pages.json",
                 *[SHARED / file for file in ("build_bundle.py", "executor_pbtext.py", "readback.py", "uocr_decoder.py")],
                 *(ROOT / "tools/externalize").glob("*.sh"), *(ROOT / "tools/externalize/lib").glob("*.py")]
        recipe = dict(id="int8", route=ROUTE, prefill=278, context=4096, ngram=report["decisions"]["ngram"],
                      expert_down="per-expert-channelwise-int8",
                      page_limit=.02, pool_limit=.02, layout_limit=20, near_tie_limit=2,
                      scripts={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(paths)},
                      environments={p.stem: p.read_text(encoding="utf-8").splitlines() for p in sorted(envs.glob("*.txt"))})
        lock = dict(lock_version=cv.LOCK_VERSION, kind=ROUTE,
                    command=shlex.join([*cv.COMMAND.split(), repo, "--revision", sha, "--recipe", "int8"]),
                    task="document", source=dict(repo=repo, revision=sha, files=rows), recipe=recipe,
                    converter=cv.converter_info(), toolchain=tc, bundle=ident)
        cv.write_lock(lock_path, lock)
        report.update(status="built", bundle=str(bundle), bundle_bytes=ident["size"], bundle_sha256=ident["sha256"],
                      lock=str(lock_path), stage=None)
        cv.write_report(report)
        if not args.build_only:
            stage("check")
            result = out / "check/ocr_check.json"
            result.unlink(missing_ok=True)
            proc = subprocess.run([sys.executable, WORK / "compare.py", src, bundle, envs / "reference/bin/python",
                                   json.dumps(report["decisions"])])
            if not result.exists():
                cv.fail(f"OCR comparison exited {proc.returncode} without results", stage="check", code=1)
            score = json.loads(result.read_text(encoding="utf-8"))
            report["ocr_check"] = dict(file=str(result), verdict=score["verdict"], passed=score["passed"],
                                       edits=score["edits"], characters=score["characters"],
                                       near_tie=score["near_tie"], rules=score["rules"])
            if proc.returncode or not score["passed"]:
                report.update(status="converted_check_failed")
                report["failure"] = cv.failure("check", f"OCR {score['verdict']}", hint=f"see {result}")
                cv.write_report(report)
                print(report["failure"]["line"], file=sys.stderr)
                return 1
            if cv.sha256_file(bundle) != ident["sha256"]:
                cv.fail("bundle changed during CPU check", stage="check", code=1)
            report.update(status="converted_pass", stage=None)
            cv.write_report(report)
    print(report["status"], bundle)
    return 0
