"""Validate untrusted metadata before acquiring any parameter data."""
import math
import re

POS = "wav2vec2.encoder.pos_conv_embed.conv."
OLD = {POS + "weight_g": POS + "parametrizations.weight.original0",
       POS + "weight_v": POS + "parametrizations.weight.original1"}
INDEX = "model.safetensors.index.json"
META = {"config.json", "vocab.json", "tokenizer_config.json", "preprocessor_config.json"}
DEFAULTS = dict(conv_dim=[512] * 7, conv_stride=[5, 2, 2, 2, 2, 2, 2], conv_kernel=[10, 3, 3, 3, 3, 2, 2],
                hidden_size=768, intermediate_size=3072, num_attention_heads=12, num_hidden_layers=12,
                num_conv_pos_embedding_groups=16, num_conv_pos_embeddings=128, vocab_size=32,
                feat_extract_norm="group", do_stable_layer_norm=False, conv_bias=False, pad_token_id=0,
                hidden_act="gelu", feat_extract_activation="gelu", layer_norm_eps=1e-5,
                mask_time_prob=0.05, mask_feature_prob=0.0)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def safe_fields(data):
    """No model class, path or code is ever taken from the snapshot."""
    if isinstance(data, list):
        for item in data:
            safe_fields(item)
    elif isinstance(data, dict):
        for k, v in data.items():
            if v is not None:
                require(k not in ("auto_map", "custom_pipelines", "trust_remote_code") or not v,
                        "remote code is unsupported")
                require(k not in ("quantization_config", "compression_config"), "quantized checkpoint")
                if k.endswith(("_file", "_files", "_path", "_dir", "_url")) and k not in ("_name_or_path", "name_or_path"):
                    require(k == "vocab_file" and v == "vocab.json", f"unsafe file reference in {k}")
                require(not k.startswith("__"), "invalid configuration field")
                safe_fields(v)


def config(raw, files):
    safe_fields(raw)
    require(raw.get("model_type") == "wav2vec2" and raw.get("architectures") == ["Wav2Vec2ForCTC"],
            "only Wav2Vec2ForCTC is supported, Conformer and other relatives have different encoders")
    require(not raw.get("add_adapter") and raw.get("adapter_attn_dim") is None and
            "adapter_config.json" not in files, "adapters are unsupported")
    require(not files.intersection({"quantize_config.json", "quant_config.json"}), "quantized checkpoint")
    require("model.safetensors" in files or INDEX in files,
            "need native safetensors, cannot convert ONNX, TFLite or pickle weights")
    require(not META - files, f"missing tokenizer or processor files {sorted(META - files)}")
    c = {k: raw.get(k, v) for k, v in DEFAULTS.items()}
    for k, default in DEFAULTS.items():
        v = c[k]
        if type(default) is int:
            require(type(v) is int and v >= (0 if k in ("pad_token_id", "num_hidden_layers") else 1),
                    f"invalid {k}")
        elif isinstance(default, list):
            require(isinstance(v, list) and v and all(type(i) is int and i > 0 for i in v), f"invalid {k}")
        elif isinstance(default, float):
            require(type(v) in (float, int) and math.isfinite(v) and v >= 0, f"invalid {k}")
        else:
            require(type(v) is type(default), f"invalid {k}")
    require(c["hidden_size"] % c["num_attention_heads"] == 0 and
            c["hidden_size"] % c["num_conv_pos_embedding_groups"] == 0, "invalid attention or convolution groups")
    require(len(c["conv_dim"]) == len(c["conv_kernel"]) == len(c["conv_stride"]), "invalid convolution layout")
    require(c["feat_extract_norm"] in ("group", "layer"), "unsupported feature normalization")
    for k in ("hidden_act", "feat_extract_activation"):
        require(c[k] in ("gelu", "gelu_new", "gelu_pytorch_tanh", "relu", "silu", "swish", "tanh"),
                f"unsupported {k}")
    return c


def shards(files, index):
    if index is None:
        require("model.safetensors" in files, "missing weights")
        return ["model.safetensors"]
    mapping = index["weight_map"]
    require("model.safetensors" not in files and isinstance(mapping, dict) and mapping, "ambiguous weight index")
    for f in mapping.values():
        require(isinstance(f, str) and re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*\.safetensors", f)
                and f in files, "unsafe or missing shard")
    return sorted(set(mapping.values()))


def parameters(c, vocab, tok, pre):
    safe_fields([tok, pre])
    require(isinstance(vocab, dict) and len(vocab) == c["vocab_size"] and
            all(type(i) is int for i in vocab.values()) and sorted(vocab.values()) == list(range(len(vocab))),
            "vocab.json does not match output layer")
    require(tok.get("tokenizer_class", "Wav2Vec2CTCTokenizer") == "Wav2Vec2CTCTokenizer",
            "expected a plain CTC tokenizer")
    blank = c["pad_token_id"]
    require(blank in vocab.values(), "invalid CTC blank")
    sep = tok.get("word_delimiter_token", "|")
    if isinstance(sep, dict):
        sep = sep["content"]
    if sep in (None, "None", "") or ("word_delimiter_token" not in tok and sep not in vocab):
        sep = None
    require(sep is None or (sep in vocab and vocab[sep] != blank), "invalid word delimiter")
    rate = pre.get("sampling_rate", 16000)
    require(rate == 16000 and pre.get("feature_size", 1) == 1 and
            type(pre.get("do_normalize", True)) is bool, "expected 16 kHz mono preprocessing")
    field, stride = 1, 1
    for k, s in zip(c["conv_kernel"], c["conv_stride"], strict=True):
        field += stride * (k - 1)
        stride *= s
    require(field <= rate * 16 and stride <= rate, "invalid frame grid")
    return dict(sample_rate=rate, window=rate * 16, overlap_frames=2 * rate // stride, stride=stride,
                frame_step=stride / rate, receptive_field=field, do_normalize=pre.get("do_normalize", True),
                blank_id=blank, word_separator=sep, word_separator_id=vocab.get(sep), vocab_size=len(vocab),
                group=c["feat_extract_norm"] == "group", first_conv=[c["conv_kernel"][0], c["conv_stride"][0]])


def validate(c, header):
    shapes = {}
    for name, item in header.items():
        require(item["dtype"] in ("F16", "F32", "BF16"), f"quantized or nonfloating tensor {name}")
        key = OLD.get(name, name)
        require(key not in shapes, "duplicate weight")
        shapes[key] = item["shape"]

    def check(name, *dims):
        require(shapes.pop(name, None) == list(dims), f"missing or wrong shape for {name}, expected {dims}")

    def affine(name, rows, *cols):
        check(name + ".weight", rows, *cols)
        check(name + ".bias", rows)

    d, ff = c["hidden_size"], c["intermediate_size"]
    affine("lm_head", c["vocab_size"], d)
    prev = 1
    for i, (width, k) in enumerate(zip(c["conv_dim"], c["conv_kernel"], strict=True)):
        base = f"wav2vec2.feature_extractor.conv_layers.{i}."
        check(base + "conv.weight", width, prev, k)
        if c["conv_bias"]:
            check(base + "conv.bias", width)
        if i == 0 or c["feat_extract_norm"] == "layer":
            affine(base + "layer_norm", width)
        prev = width
    affine("wav2vec2.feature_projection.layer_norm", prev)
    affine("wav2vec2.feature_projection.projection", d, prev)
    k = c["num_conv_pos_embeddings"]
    check(POS + "bias", d)
    check(POS + "parametrizations.weight.original0", 1, 1, k)
    check(POS + "parametrizations.weight.original1", d, d // c["num_conv_pos_embedding_groups"], k)
    affine("wav2vec2.encoder.layer_norm", d)
    for i in range(c["num_hidden_layers"]):
        base = f"wav2vec2.encoder.layers.{i}."
        for name in ("q", "k", "v", "out"):
            affine(base + f"attention.{name}_proj", d, d)
        affine(base + "layer_norm", d)
        affine(base + "final_layer_norm", d)
        affine(base + "feed_forward.intermediate_dense", ff, d)
        affine(base + "feed_forward.output_dense", d, ff)
    if "wav2vec2.masked_spec_embed" in shapes:
        check("wav2vec2.masked_spec_embed", d)
    require(not shapes, f"unexpected tensors {list(shapes)[:3]}")
