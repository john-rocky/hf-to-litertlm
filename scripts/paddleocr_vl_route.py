"""Structural PaddleOCR-VL dispatch, fixed-grid export and CPU check."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import uuid
from urllib.request import Request

from hub_retry import urlopen
import ocr_check

ROOT = Path(__file__).resolve().parents[1]
ROUTE = "paddleocr_vl"
ARCH = "PaddleOCRVLForConditionalGeneration"
TEXT = dict(hidden_size=1024, intermediate_size=3072, num_hidden_layers=18,
            num_attention_heads=16, num_key_value_heads=2, head_dim=128,
            hidden_act="silu", rms_norm_eps=1e-5)
VISION = dict(hidden_size=1152, intermediate_size=4304, num_hidden_layers=27,
              num_attention_heads=16, patch_size=14, image_size=384, spatial_merge_size=2,
              num_channels=3, hidden_act="gelu_pytorch_tanh", layer_norm_eps=1e-6)
PREFILLS = [128, 512, 1024]
CACHE = ocr_check.DEFAULT_CONTEXT
LIMIT = 512
INDEX = "model.safetensors.index.json"
START = "<|begin_of_sentence|>"
IMAGE = "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"
# LF-normalized checkpoint text -> exact generation prefix for one image then text.
VARIABLE_IMAGE = "344fea8b69546526a00996468f86f583fd65441582a36f2fa4abc794aa94094c"
TEMPLATE_HASHES = {
    "2f27812dab7f333e471884e0c803d807f11953d5453140dfb1aaba234f872bc8": "Assistant:\n",
    "ab4f984a185809daf6d36ebb6efa7a27c5fe7772ed7b0f0cabd3a1b30a2069cd": "Assistant: ",
    VARIABLE_IMAGE: "Assistant: ",
}


def bundle_template(prefix):
    # One image-first user turn. The runtime inserts BOS from metadata.
    return (
        '{% for message in messages %}{% if message["role"] == "user" %}'
        'User: <|IMAGE_START|><image_soft_token><|IMAGE_END|>'
        '{% for part in message["content"] %}'
        '{% if part["type"] == "text" %}{{ part["text"] }}{% endif %}'
        r'{% endfor %}{{ "\n" }}{% endif %}{% endfor %}'
        '{% if add_generation_prompt %}{{ ' + json.dumps(prefix) + ' }}{% endif %}'
    )


def supported_generation(key, value, defaults, vocab, start=None):
    # Compare JSON numbers without accepting True for 1 or False for 0.
    number = type(value) in (int, float)
    if key in defaults:
        default = defaults[key]
        if value is None or (value == default and
                             (number if type(default) is float else type(value) is type(default))):
            return True
    if key == "min_new_tokens":
        return type(value) is int and value == 0  # Neither decoder suppresses EOS.
    if key == "transformers_version":
        return isinstance(value, str)
    if key in ("_from_model_config", "use_cache"):
        return type(value) is bool
    if key == "eos_token_id":
        ids = value if isinstance(value, list) else [value]
        return bool(ids) and all(type(i) is int and 0 <= i < vocab for i in ids)
    if start is not None:
        # Unlimited-OCR supplies a fixed start ID and requires the stricter
        # generation settings used by its reference decoder.
        if key == "temperature":
            return number and 0 <= value < math.inf
        if key == "top_p":
            return number and 0 <= value <= 1
        if key == "top_k":
            return type(value) is int and value >= 0
        if key in ("bos_token_id", "pad_token_id"):
            return type(value) is int and 0 <= value < vocab and (key != "bos_token_id" or value == start)
        return False
    # Paddle supplies full input IDs and an explicit mask for one row.
    if key in ("bos_token_id", "pad_token_id", "decoder_start_token_id", "max_length"):
        return type(value) is int
    if key == "max_new_tokens":
        return type(value) is int and value > 0  # Validated before the explicit override.
    if key in ("return_dict_in_generate", "output_scores",
               "output_logits", "output_hidden_states", "disable_compile", "low_memory"):
        return type(value) is bool
    # Neither sampling warpers nor beam scoring run in single-beam greedy search.
    if key in ("temperature", "top_p", "min_p", "top_h", "typical_p", "epsilon_cutoff",
               "eta_cutoff", "length_penalty", "diversity_penalty"):
        return number and math.isfinite(value)
    if key == "top_k":
        return type(value) is int
    if key == "early_stopping":
        return type(value) is bool or value == "never"
    if key == "guidance_scale":
        return number and value == 1
    # Assisted mode and static cache selection remain disabled.
    if key in ("is_assistant", "use_mtp", "renormalize_logits", "token_healing", "output_attentions"):
        return value is False
    if key in ("num_assistant_tokens", "assistant_lookbehind", "target_lookbehind",
               "max_matching_ngram_size", "max_cache_len"):
        return type(value) is int
    if key == "num_assistant_tokens_schedule":
        return isinstance(value, str)
    if key == "assistant_confidence_threshold":
        return number and math.isfinite(value)
    if key == "assistant_ensemble_weight":
        return number and 0 < value < 1
    return False


def require(actual, expected, prefix=""):
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"{prefix}{key} expected {value}, got {actual.get(key)}")


def active_quantization(block):
    """Distinguish format selectors from unused calibration parameters."""
    if not isinstance(block, dict):
        return True
    for key, value in block.items():
        if isinstance(value, dict) and active_quantization(value):
            return True
        if isinstance(value, list) and any(active_quantization(v) for v in value if isinstance(v, dict)):
            return True
        if not value:
            continue
        # The vision defaults include both estimators with no selected quantizer.
        if (key, value) in (("act_quant_method", "abs_max"), ("weight_quant_method", "abs_max_channel_wise")):
            continue
        if (key in ("method", "type", "mode", "quantization", "weight_quantize_algo",
                    "load_in_4bit", "load_in_8bit", "_load_in_4bit", "_load_in_8bit", "qtype", "quant_algo")
                or key.endswith(("quant_method", "quant_type", "quantization_method", "quantization_type", "bits"))):
            return True
    return False


def configuration(cfg, files):
    require(cfg, dict(model_type=ROUTE, architectures=[ARCH]))
    text = cfg.get("text_config", cfg)
    vision = cfg.get("vision_config") or {}
    for section in (cfg, text, vision):
        for key in ("quantization_config", "quantization", "compression_config"):
            block = section.get(key)
            if block is not None and (key != "quantization_config" or active_quantization(block)):
                raise ValueError(f"pre-quantized checkpoint ({key})")
    if isinstance(text.get("hidden_size"), int) and text["hidden_size"] < 128:
        raise ValueError(f"hidden_size={text.get('hidden_size')}, tiny test architecture")
    require(text, TEXT, "text_config." if text is not cfg else "")
    require(vision, VISION, "vision_config.")
    for section, values in [(text, dict(use_bias=False, attention_bias=False, mlp_bias=False, sliding_window=None)),
                            (cfg, dict(rope_is_neox_style=True, use_3d_rope=True))]:
        require({**values, **section}, values)
    rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
    require({"rope_theta": text.get("rope_theta"), **rope},
            dict(mrope_section=[16, 24, 24], rope_theta=500000, rope_type="default"), "rope.")
    if "rope_parameters" in vision:
        require(vision["rope_parameters"], dict(rope_type="axial", rope_theta=10000), "vision_config.rope_parameters.")
    vocab = text.get("vocab_size")
    if type(vocab) is not int or vocab <= 0:
        raise ValueError("invalid vocab_size")
    for key in ("image_token_id", "vision_start_token_id", "vision_end_token_id"):
        if not 0 <= cfg.get(key, 101306 if key == "vision_end_token_id" else -1) < vocab:
            raise ValueError(f"{key} outside vocab_size")
    if "tokenizer.json" not in files:
        raise ValueError("missing tokenizer.json")
    if not files.intersection({"chat_template.jinja", "tokenizer_config.json"}):
        raise ValueError("missing chat template")
    return vocab


def shapes(vocab):
    """The common inference weights in the Hub serialization."""
    result = {"model.embed_tokens.weight": [vocab, 1024], "model.norm.weight": [1024]}
    for i in range(18):
        prefix = f"model.layers.{i}."
        for name, shape in {
            "input_layernorm": [1024], "post_attention_layernorm": [1024],
            "self_attn.q_proj": [2048, 1024], "self_attn.k_proj": [256, 1024],
            "self_attn.v_proj": [256, 1024], "self_attn.o_proj": [1024, 2048],
            "mlp.up_proj": [3072, 1024], "mlp.gate_proj": [3072, 1024], "mlp.down_proj": [1024, 3072],
        }.items():
            result[prefix + name + ".weight"] = shape

    def linear(name, *dims):
        result[name + ".weight"] = list(dims)
        result[name + ".bias"] = [dims[0]]

    linear("mlp_AR.pre_norm", 1152)
    linear("mlp_AR.linear_1", 4608, 4608)
    linear("mlp_AR.linear_2", 1024, 4608)
    vt = "visual.vision_model."
    result[vt + "embeddings.position_embedding.weight"] = [729, 1152]
    linear(vt + "embeddings.patch_embedding", 1152, 3, 14, 14)
    linear(vt + "post_layernorm", 1152)
    for i in range(27):
        prefix = vt + f"encoder.layers.{i}."
        for kind in ("q", "k", "v", "out"):
            linear(prefix + "self_attn." + kind + "_proj", 1152, 1152)
        linear(prefix + "layer_norm1", 1152)
        linear(prefix + "layer_norm2", 1152)
        linear(prefix + "mlp.fc1", 4304, 1152)
        linear(prefix + "mlp.fc2", 1152, 4304)
    return result


def canonical(key):
    for prefix, stored in (("model.language_model.", "model."), ("model.projector.", "mlp_AR."),
                           ("model.visual.", "visual.")):
        if key.startswith(prefix):
            return stored + key[len(prefix):]
    return key


def tensor_span(name, entry):
    if not isinstance(entry, dict):
        raise ValueError(f"invalid tensor header for {name}")
    dtype, shape, offsets = (entry.get(k) for k in ("dtype", "shape", "data_offsets"))
    width = {"F16": 2, "BF16": 2, "F32": 4}.get(dtype)
    if width is None:
        raise ValueError(f"{name} has {dtype}, expected floating weights")
    if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
        raise ValueError(f"{name} invalid shape {shape}")
    if (not isinstance(offsets, list) or len(offsets) != 2 or any(type(i) is not int for i in offsets)
            or offsets[0] < 0 or offsets[1] - offsets[0] != width * math.prod(shape)):
        raise ValueError(f"{name} invalid data_offsets {offsets} for {dtype} {shape}")
    return offsets


def validate(cfg, vocab, tensors):
    found = {}
    for name, entry in tensors.items():
        tensor_span(name, entry)
        key = canonical(name)
        if key in found:
            raise ValueError(f"duplicate tensor {key}")
        found[key] = entry["shape"]
    required = shapes(vocab)
    # Both flat and nested configs sometimes claim a tie despite storing two
    # matrices. Always preserve a stored output projection.
    separate = "lm_head.weight" in found
    if separate or not cfg.get("tie_word_embeddings", cfg.get("text_config", {}).get("tie_word_embeddings")):
        required["lm_head.weight"] = [vocab, 1024]
    # Original SigLIP pooling head and packing positions are unused for pages.
    vt = "visual.vision_model."
    optional = {"embeddings.packing_position_embedding.weight": [32768, 1152],
                "head.probe": [1, 1, 1152], "head.attention.in_proj_weight": [3456, 1152],
                "head.attention.in_proj_bias": [3456]}
    for key, shape in {"attention.out_proj": [1152, 1152], "layernorm": [1152],
                       "mlp.fc1": [4304, 1152], "mlp.fc2": [1152, 4304]}.items():
        optional[f"head.{key}.weight"] = shape
        optional[f"head.{key}.bias"] = shape[:1]
    required.update({vt+k: v for k, v in optional.items() if vt+k in found})
    require(found, required)
    extra = sorted(found.keys() - required.keys())
    if extra:
        raise ValueError(f"unexpected tensor {extra[0]}")
    return "separate" if separate else "tied"


def header(repo, sha, name):
    url = f"https://huggingface.co/{repo}/resolve/{sha}/{name}"

    def read(first, last):
        region = f"bytes={first}-{last}"
        with urlopen(Request(url, headers={"Range": region}), timeout=60) as response:
            match = re.fullmatch(rf"bytes {first}-{last}/(\d+)", response.headers.get("Content-Range", ""))
            if response.status != 206 or not match:
                raise OSError(f"missing range {region} for {name}")
            data = response.read(last - first + 1)
            if len(data) != last - first + 1:
                raise OSError(f"short header in {name}")
            return data, int(match[1])

    prefix, total = read(0, 7)
    size = int.from_bytes(prefix, "little")
    if not 0 < size <= 100_000_000:
        raise ValueError(f"invalid safetensors header length in {name}")
    raw, extent = read(8, 7 + size)
    entries = json.loads(raw)
    if not isinstance(entries, dict):
        raise ValueError(f"invalid safetensors header in {name}")
    metadata = entries.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise ValueError(f"invalid __metadata__ in {name}, expected a string-to-string map")
    # Offsets restart at zero in each shard. Header key order is arbitrary.
    cursor = 0
    for (start, end), key in sorted((tensor_span(k, v), k) for k, v in entries.items()):
        if start != cursor:
            raise ValueError(f"{key} invalid data_offsets in {name}, expected start {cursor}, got {start}")
        cursor = end
    if total != extent or 8 + size + cursor != total:
        raise ValueError(f"data_offsets do not cover the payload of {name}")
    return entries


METADATA = {"config.json", INDEX, "tokenizer.json", "tokenizer_config.json",
            "generation_config.json", "chat_template.jinja"}


def root_weights(files):
    return {name for name in files if "/" not in name and name.endswith(".safetensors")}


def inspect_weights(cv, repo, sha, files):
    if "adapter_config.json" in files:
        raise ValueError("root adapter_config.json indicates an adapter checkpoint")
    candidates = root_weights(files)
    mapping = None
    if INDEX in files:
        mapping = json.loads(cv.hub_text(repo, INDEX, sha) or "{}")["weight_map"]
        if not isinstance(mapping, dict) or not mapping or not all(isinstance(v, str) for v in mapping.values()):
            raise ValueError(f"invalid weight_map in {INDEX}")
        names = sorted(set(mapping.values()))
        extra = sorted(candidates.difference(names))
        if extra:
            raise ValueError(f"root weights outside {INDEX}: {extra}")
    else:
        names = sorted(candidates)
        if len(names) != 1:
            raise ValueError(f"expected one safetensors file or a sharded index, found {names}")
    for name in names:
        if name not in files or not re.fullmatch(r"[\w.-]+\.safetensors", name):
            raise ValueError(f"missing or invalid shard {name}")

    tensors = {}
    for name in names:
        shard = header(repo, sha, name)
        if mapping is not None and set(shard) != {k for k, v in mapping.items() if v == name}:
            raise ValueError(f"weight_map differs from {name}")
        tensors.update(shard)
    return tensors, names


def check_template(cv, snap):
    # Never pass checkpoint text to a renderer. Bound the raw file before normalization.
    config = {}
    sources = []
    path = snap / "chat_template.jinja"
    if path.exists():
        with path.open("rb") as f:
            sources.append(f.read(65537))
    path = snap / "tokenizer_config.json"
    if path.exists():
        config = json.loads(path.read_text(encoding="utf-8"))
        if config.get("chat_template") is not None:
            text, _ = cv.single_template(config["chat_template"])
            if text is None:
                raise ValueError("missing default chat template")
            sources.append(text.encode())
    if not sources:
        raise ValueError("missing chat template")

    def token(name, default):
        value = config.get(name, default)
        return value.get("content") if isinstance(value, dict) else value

    prefix = None
    for source in sources:
        if len(source) > 65536:
            raise ValueError("chat template exceeds 64 KiB")
        digest = hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest()
        if digest not in TEMPLATE_HASHES:
            raise ValueError(f"unrecognized chat template SHA-256 {digest}")
        if prefix is not None and prefix != TEMPLATE_HASHES[digest]:
            raise ValueError(f"conflicting chat template SHA-256 {digest}")
        prefix = TEMPLATE_HASHES[digest]
        if token("cls_token", START) != START or (digest == VARIABLE_IMAGE and token("image_token", IMAGE) != IMAGE):
            raise ValueError(f"unexpected chat template token for SHA-256 {digest}")
    return digest, prefix


def generation_eos(cfg, generation, vocab=math.inf, start=None, *, snapshot=None):
    """Load checkpoint generation settings without weights or remote code."""
    from transformers import GenerationConfig, GenerationMixin

    class Loader(GenerationMixin):
        def can_generate(self):
            return True

        def resolved(self):
            # Use the same defaults-only merge as generate(), with no overrides.
            return self._prepare_generation_config(GenerationConfig())[0].to_dict()

    loader = Loader()
    loader.generation_config = GenerationConfig()
    defaults = loader.resolved()
    fields = set(vars(loader.generation_config)) | {
        "stopping_criteria", "logits_processor", "force_bos_token_to_be_generated",
    }

    def check(section, path, standalone=False, *, explicit=True):
        for key, value in section.items():
            if standalone or key in fields:
                # Fixed-start callers also reject explicit length budgets.
                if ((start is not None and key == "max_length" and value is not None and explicit)
                        or not supported_generation(key, value, defaults, vocab, start)):
                    raise ValueError(f"unsupported {path}.{key} for greedy EOS-only generation")
            elif isinstance(value, dict):
                check(value, f"{path}.{key}", key == "generation_config")

    # Check even shadowed entries and keys the loader could silently drop.
    if generation is not None:
        check(generation, "generation_config.json", standalone=True)
    check(cfg, "config.json")
    if snapshot is None:
        loader.generation_config = (GenerationConfig.from_dict(generation) if generation is not None
                                    else GenerationConfig.from_model_config(cfg.copy()))
    else:
        # Transformers owns file selection, fallback and nested config precedence.
        loader.adjust_generation_fn(
            generation_config=None, from_auto_class=False, from_pipeline=None,
            pretrained_model_name_or_path=str(snapshot), cache_dir=None, force_download=False,
            proxies=None, local_files_only=True, token=False, revision=None, subfolder="",
            trust_remote_code=False,
        )
    resolved = loader.resolved()
    check(resolved, "resolved", standalone=True, explicit=False)
    eos = resolved["eos_token_id"]
    if eos is None:
        # Rendering a template without checkpoint files supplies no stops.
        # Conversion requires a nonempty list even for an in-memory input.
        if snapshot is None and generation is None:
            return []
        raise ValueError("missing or disabled eos_token_id")
    return eos if isinstance(eos, list) else [eos]


def prompts(cv, snap, cfg, vocab):
    from chat_template_dual import render_native
    from tokenizers import Tokenizer

    digest, prefix = check_template(cv, snap)
    template = bundle_template(prefix)
    path = snap / "generation_config.json"
    generation = None
    if path.exists():
        generation = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(generation, dict):
            raise ValueError("invalid generation_config.json")
    tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
    snapshot = snap if generation is not None or (snap / "config.json").exists() else None
    stops = generation_eos(cfg, generation, vocab, snapshot=snapshot)
    data = {}
    for prompt in ("OCR:", ocr_check.TABLE):
        chat = [dict(role="user", content=[dict(type="image"), dict(type="text", text=prompt)])]
        rendered = render_native(template, chat, True)
        text = START + "User: " + IMAGE + prompt + "\n" + prefix
        if text != START + rendered.replace("<image_soft_token>", "<|IMAGE_PLACEHOLDER|>"):
            raise ValueError("native prompt differs from the one-image first turn")
        seq = tok.encode(text, add_special_tokens=False).ids
        if seq[4:7] != [cfg["vision_start_token_id"], cfg["image_token_id"], cfg.get("vision_end_token_id", 101306)]:
            raise ValueError("tokenizer image IDs or image start position differ")
        if seq[0] != tok.token_to_id(START) or max(seq) >= vocab:
            raise ValueError("invalid prompt token IDs")
        data[prompt] = seq[:5] + [seq[5]] * 400 + seq[6:]
    return dict(template=template, template_sha256=digest, assistant_prefix=prefix,
                ids=data, stops=stops, start=tok.token_to_id(START))


def structure(path, angle_hash, tokenizer_hash):
    """Check entry graphs in the delivered file, excluding composite decompositions."""
    from collections import Counter
    import mmap
    import zlib
    from litert_lm_builder import litertlm_core
    from ai_edge_litert import schema_py_generated as s
    from litert_lm_builder.litertlm_peek import get_model_type, read_litertlm_header

    sections = read_litertlm_header(str(path), sys.stderr).SectionMetadata()
    parts = {get_model_type(sections.Objects(i)): sections.Objects(i) for i in range(sections.ObjectsLength())}
    names = {v: k for k, v in vars(s.BuiltinOperator).items() if isinstance(v, int)}
    result = {}
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        # Builder 0.20 stores the original JSON behind a length and a zlib stream.
        tokenizers = [sections.Objects(i) for i in range(sections.ObjectsLength())
                      if litertlm_core.any_section_data_type_to_string(sections.Objects(i).DataType())
                      == "HF_Tokenizer_Zlib"]
        (section,) = tokenizers
        begin = section.BeginOffset()
        unpacked = zlib.decompress(data[begin + 8:section.EndOffset()])
        if (len(unpacked) != int.from_bytes(data[begin:begin+8], "little")
                or hashlib.sha256(unpacked).hexdigest() != tokenizer_hash):
            raise ValueError("packed tokenizer differs from tokenizer.json")
        base = parts["tf_lite_prefill_decode"].BeginOffset()
        model = s.Model.GetRootAsModel(data, base)
        for i in range(model.SignatureDefsLength()):
            sig = model.SignatureDefs(i)
            name = sig.SignatureKey().decode()
            graph = model.Subgraphs(sig.SubgraphIndex())
            inputs = {sig.Inputs(j).TensorIndex(): sig.Inputs(j).Name().decode() for j in range(sig.InputsLength())}
            counts, cache, angles = Counter(), [], []
            positions = {i for i, key in inputs.items() if key == "input_pos"}
            angle_outputs = set()
            for j in range(graph.OperatorsLength()):
                op = graph.Operators(j)
                kind = names[model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()]
                if kind == "STABLEHLO_COMPOSITE":
                    co = s.StableHLOCompositeOptions()
                    obj = op.BuiltinOptions2()
                    co.Init(obj.Bytes, obj.Pos)
                    kind = co.Name().decode()
                    if not model.Subgraphs(co.DecompositionSubgraphIndex()).OperatorsLength():
                        raise ValueError(f"{name} empty decomposition for {kind}")
                    if kind == "odml.cache_update":
                        layer = int(inputs[op.Inputs(3)].removeprefix("kv_cache_k_"))
                        if inputs[op.Inputs(4)] != f"kv_cache_v_{layer}":
                            raise ValueError(f"{name} unmatched cache pair")
                        cache.append(layer)
                if kind in ("RESHAPE", "CAST", "EXPAND_DIMS") and op.Inputs(0) in positions:
                    positions.add(op.Outputs(0))
                if kind in ("GATHER", "GATHER_ND") and op.Inputs(1) in positions:
                    table = graph.Tensors(op.Inputs(0))
                    buf = model.Buffers(table.Buffer())
                    begin = base + buf.Offset()
                    raw = data[begin:begin+buf.Size()] if buf.Size() else buf.DataAsNumpy()
                    angles.append(hashlib.sha256(raw).hexdigest())
                    angle_outputs.add(op.Outputs(0))
                elif kind in ("RESHAPE", "CONCATENATION", "EXPAND_DIMS") and op.Inputs(0) in angle_outputs:
                    angle_outputs.add(op.Outputs(0))
                if kind in ("COS", "SIN") and op.Inputs(0) not in angle_outputs:
                    raise ValueError(f"{name} rotary argument does not come from table")
                counts[kind] += 1
            if (angles != [angle_hash] or counts["COS"] != 1 or counts["SIN"] != 1
                    or sorted(cache) != list(range(18)) or counts["odml.runtime_bmm"] != (36 if name == "decode" else 34)
                    or counts["BATCH_MATMUL"] or counts["DYNAMIC_UPDATE_SLICE"]):
                raise ValueError(f"{name} unexpected rotary lookup or GPU composites: {counts}, {angles}")
            result[name] = dict(ops=counts, angles_sha256=angles[0], cache_layers=sorted(cache))
        if set(result) != {"decode", *(f"prefill_{n}" for n in PREFILLS)}:
            raise ValueError(f"unexpected decoder signatures: {list(result)}")
    return result


def pack(cv, snapshot, work, settings, target, identity, date):
    from build_smolvlm_bundle import pack_fast_vlm
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata
    md = LlmMetadata(max_num_tokens=CACHE, jinja_prompt_template=settings["template"])
    md.start_token.token_ids.ids.append(settings["start"])
    for token in settings["stops"]:
        md.stop_tokens.add().token_ids.ids.append(token)
    md.prompt_templates.user.prefix = "User: "
    md.prompt_templates.user.suffix = "\n"
    md.prompt_templates.model.prefix = settings["assistant_prefix"]
    md.prompt_templates.model.suffix = "</s>"
    vision = md.llm_model_type.fast_vlm
    vision.image_tensor_width = vision.image_tensor_height = 560
    metadata = work / "metadata.pb"
    metadata.write_bytes(md.SerializeToString())
    cv.pin_system_metadata(str(uuid.uuid5(uuid.NAMESPACE_URL, identity)), date)
    pack_fast_vlm(target, metadata, work / "embedder_quantized.tflite", work / "model_quantized.tflite",
                  work / "encoder_int8.tflite", work / "adapter_int8.tflite", snapshot / "tokenizer.json")
    angles = (work / "angles.sha256").read_text(encoding="utf-8")
    return structure(target, angles, cv.sha256_file(snapshot / "tokenizer.json"))


def run(cv, args, report, info, api, out, cfg, files, page_limit=0.01, pool_limit=0.005):
    # Keep an exclusive claim through publication, even while our report
    # still matches the base report. Never take over another writer's claim.
    claim = out / ".paddleocr-vl"
    out.mkdir(parents=True, exist_ok=True)
    try:
        claim.mkdir()
    except FileExistsError:
        print(f"FAIL publish: output in use {out} -> next: choose an empty --out", file=sys.stderr)
        return 2
    try:
        if not fresh_output(out, report, claim):
            print(f"FAIL publish: non-empty or changed output {out} -> next: choose an empty --out", file=sys.stderr)
            return 2
        return convert(cv, args, report, info, api, out, cfg, files, page_limit, pool_limit)
    finally:
        claim.rmdir()


def fresh_output(out, report, claim):
    """Only the initial report for this request may precede auto-dispatch."""
    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate report key")
        return obj

    entries = set(out.iterdir()) - {claim}
    if "output_dir" not in report:  # Direct callers start in an empty folder.
        return not entries
    path = out / "convert_report.json"
    if entries != {path}:
        return False
    # Revision and decisions were populated in memory after the first write.
    initial = dict(report, revision=None, decisions={})
    try:
        meta = path.lstat()
        if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
            return False
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys) == initial
    except (OSError, ValueError, RecursionError):
        return False


def convert(cv, args, report, info, api, out, cfg, files, page_limit, pool_limit):
    def stage(value):
        report["stage"] = value
        cv.write_report(report)

    repo, sha = args.model, report["revision"]
    decisions = report["decisions"]
    ignored = sorted(files.difference(METADATA, root_weights(files), {"adapter_config.json"}))
    decisions["ignored_files"] = dict(count=len(ignored), names=ignored[:20])
    card = info.card_data or {}
    languages = card.get("language") or []
    if isinstance(languages, str):
        languages = [languages]
    decisions.update(route=ROUTE, task="document", model_type=ROUTE, license=card.get("license"),
                     languages=languages, remote_code=False, page_limit=page_limit, pool_limit=pool_limit,
                     vision="int8", vision_quantization="weight_only", decoder="fp16", embedder="fp16",
                     cache=CACHE, prefill=PREFILLS, image_size=560, image_tokens=400, max_new_tokens=LIMIT,
                     generation_budget=LIMIT + 1, backend="cpu")
    if (args.recipe_given and args.recipe != "fp16") or args.smoke or args.reference or args.source_check or args.gate_script:
        cv.refuse(report, ROUTE, "fixed fp16 decoder, int8 vision and page check", "omit recipe and gate overrides")
    report["recipe"] = "fp16"
    stage("fetch")
    try:
        vocab = configuration(cfg, files)
        tensors, names = inspect_weights(cv, repo, sha, files)
        decisions.update(vocab_size=vocab, head=validate(cfg, vocab, tensors), tensors=len(tensors))
        meta = sorted(files & METADATA)
        snapshot, cached = cv.download_source(report, repo, sha, meta)
        cv.verify_source(report, api, repo, sha, snapshot, meta, cached)
        stage("template")
        try:
            settings = prompts(cv, snapshot, cfg, vocab)
            if not settings["stops"]:
                raise ValueError("missing eos_token_id")
        except Exception as e:
            raise ValueError(f"tokenizer or chat template: {e}") from e
    except (ValueError, KeyError, TypeError) as e:
        cv.refuse(report, ROUTE, str(e), "use a full floating-point PaddleOCR-VL checkpoint with its chat template")
    decisions.update(checkpoint_template_sha256=settings.get("template_sha256"),
                     bundle_template_sha256=hashlib.sha256(settings.get("template", "").encode()).hexdigest(),
                     context_margin=ocr_check.CONTEXT_MARGIN)
    decisions.update(stops=settings["stops"], prompt_lengths={k: len(v) for k, v in settings["ids"].items()})
    if args.check:
        report.update(status="accepted")
        stage(None)
        print(json.dumps(report, indent=2))
        return 0

    stage("fetch")
    snapshot, cached = cv.download_source(report, repo, sha, meta + names, max_workers=2)
    rows = cv.verify_source(report, api, repo, sha, snapshot, meta + names, cached)
    settings.update(weights=names, languages=languages, cache=CACHE)
    out = out.resolve()
    name = repo.split("/")[-1]
    bundle = out / f"{name}.litertlm"
    lock_path = out / f"{name}.lock.json"
    check = out / "check/ocr_check.json"
    toolchain = cv.toolchain_info()
    worker = Path(__file__).with_name("paddleocr_vl_export.py")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        (work / "settings.json").write_text(json.dumps(settings), encoding="utf-8", newline="\n")

        def execute(step):
            stage(step)
            env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
            subprocess.run([sys.executable, "-u", worker, step, snapshot, work], env=env, check=True)

        execute("decoder")
        execute("vision")
        stage("bundle")
        # A lock replay needs the build digest but never publishes a checked file.
        staging = out / "unscored" if args.no_gate else work
        staging.mkdir(exist_ok=True)
        built = staging / bundle.name
        key = f"{repo}@{sha}#{ROUTE}#{toolchain['id']}"
        decisions["signatures"] = pack(cv, snapshot, work, settings, built, key, decisions["commit_date"])
        ident = cv.bundle_identity(built)
        for path in work.glob("*.tflite"):
            path.unlink()
        recipe = dict(id="fp16", route=ROUTE, prefill=PREFILLS, cache=CACHE, image_size=560,
                      apply_gpu_composites=True, externalize_embedder=True, single_token_embedder=True,
                      mrope=[16, 24, 24], vision="int8", vision_quantization="weight_only", scripts={
                          p.name: cv.sha256_file(p) for p in (Path(__file__), worker, Path(ocr_check.__file__),
                                                             ocr_check.ROOT / "pages.json")})
        lock = dict(lock_version=cv.LOCK_VERSION, kind=ROUTE, task="document",
                    command=shlex.join([*cv.COMMAND.split(), repo, "--revision", sha, "--recipe", "fp16"]),
                    source=dict(repo=repo, revision=sha, files=rows), toolchain=toolchain,
                    converter=cv.converter_info(), recipe=recipe, bundle=ident)
        if args.no_gate:
            cv.write_lock(lock_path, lock)
            report.update(status="built", bundle=str(built), lock=str(lock_path), bundle_bytes=ident["size"],
                          bundle_sha256=ident["sha256"])
            stage(None)
            return 0
        check.parent.mkdir()
        pages = list(ocr_check.fixtures(languages))
        try:
            execute("reference")
            stage("check")
            pages = json.loads((work / "pages.json").read_text(encoding="utf-8"))
            scores = ocr_check.compare(built, pages, settings, work, page_limit, pool_limit, LIMIT)
        except Exception as exc:
            for page in pages:
                if not page.get("bundle"):
                    page["error"] = f"{report['stage']}: {exc}"
            scores = ocr_check.decide(pages, page_limit, pool_limit, languages)
            scores.update(passed=False, error=repr(exc))
            if scores["verdict"] == "pass":
                scores.update(verdict="fail", failed_rules=["check"])
        if scores["passed"]:
            if cv.bundle_identity(built)["sha256"] != ident["sha256"]:
                raise ValueError("bundle changed during OCR check")
            ocr_check.write_phone(check.parent / "phone", scores, bundle.name, ident["sha256"])
        check.write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        lock["check"] = {k: v for k, v in scores.items() if k != "pages"}
        report.update(comparison=str(check), ocr=lock["check"],
                      status="converted_pass" if scores["passed"] else "converted_check_failed")
        if not scores["passed"]:
            what = f"OCR {scores['verdict']} {scores['failed_rules']}"
            report["failure"] = cv.failure("check", what, hint=f"see {check}", **cv.failure_fields())
            stage("check")
            print(report["failure"]["line"], file=sys.stderr)
            return 1
        built.replace(bundle)
        cv.write_lock(lock_path, lock)
        report.update(bundle=str(bundle), lock=str(lock_path), bundle_bytes=ident["size"],
                      bundle_sha256=ident["sha256"])
        stage(None)
        print(f"converted_pass {bundle} ({ident['size']:,} B)")
        return 0
