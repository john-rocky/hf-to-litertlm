"""NeMo data reader shared by export and the isolated reference worker."""

import io
import json
from pathlib import Path
import re
import tarfile

import yaml

HERE = Path(__file__).parent
KDA = "haas_asr.prednet.KDATransducerDecoder"
MODULE = "nemo.collections.asr.modules."
MODELS = {
    "nemo.collections.asr.models.EncDecRNNTBPEModel",
    "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
    "haas_asr.unified.UnifiedTransducerModel",
    "haas_asr.modes.ModeTransducerModel",
}
TARGETS = MODELS | {KDA, *(MODULE + name for name in (
    "AudioToMelSpectrogramPreprocessor", "ConformerEncoder", "RNNTJoint", "SpectrogramAugmentation"))}


class Unsupported(ValueError):
    pass


def converted(files):
    """Check the remaining repository files after removing the selected archive."""
    metadata = {".gitattributes", ".gitignore", "license", "notice", "readme", "config.yaml", "config.yml"}
    for name in sorted(files):
        path = Path(name.lower())
        if len(path.parts) == 1 and path.name in metadata:
            continue
        if path.suffix not in {".md", ".txt", ".rst", ".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif"}:
            return name
    return None


def members(tar):
    files = {}
    for entry in tar:
        name = entry.name.removeprefix("./")
        if entry.isdir() and name in (".", ""):
            continue
        if not entry.isfile() or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name):
            raise Unsupported(f"unsafe tar path, link or special file: {entry.name!r}")
        if name in files or len(files) >= 64:
            raise Unsupported(f"duplicate or excessive tar members: {name}")
        if entry.size > (3 << 30 if name.endswith(".ckpt") else 16 << 20):
            raise Unsupported(f"oversized archive member: {name}")
        files[name] = entry
    return files


def read_config(tar, files):
    if "model_config.yaml" not in files:
        raise Unsupported("missing model_config.yaml")
    data = tar.extractfile(files["model_config.yaml"]).read()
    try:
        # Never pass aliases, constructors or duplicate keys through to a second parser.
        if any(isinstance(t, (yaml.AliasToken, yaml.AnchorToken, yaml.TagToken)) for t in yaml.scan(data)):
            raise Unsupported("YAML tags and references are unsupported")
        tree = yaml.compose(data, Loader=yaml.SafeLoader)
        def unique(node):
            if isinstance(node, yaml.MappingNode):
                keys = [k.value for k, _ in node.value]
                if not all(isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
                    raise Unsupported("invalid or duplicate YAML key")
                for _, v in node.value:
                    unique(v)
            elif isinstance(node, yaml.SequenceNode):
                for v in node.value:
                    unique(v)
        unique(tree)
        cfg = yaml.safe_load(data)
        if not isinstance(cfg, dict):
            raise Unsupported("expected a model_config.yaml mapping")
        return cfg
    except (yaml.YAMLError, RecursionError, TypeError) as exc:
        raise Unsupported("invalid or unsafe model_config.yaml") from exc


def guard(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str) or "${" in key:
                raise Unsupported("invalid YAML key")
            if key in ("target", "_target_", "cls", "class_path") and (
                not isinstance(child, str) or child not in TARGETS
            ):
                raise Unsupported(f"class outside the allow-list: {child!r}")
            if "quantiz" in key.lower() or key in ("_args_", "_convert_", "_recursive_", "_partial_"):
                raise Unsupported(f"unsupported configuration option: {key}")
            guard(child)
    elif isinstance(value, list):
        for child in value:
            guard(child)
    elif isinstance(value, str) and "${" in value:
        raise Unsupported("configuration interpolation is disabled")


def require(cfg, **expected):
    if not isinstance(cfg, dict):
        raise Unsupported(f"expected settings for {', '.join(expected)}")
    for key, value in expected.items():
        if key not in cfg or cfg[key] != value:
            raise Unsupported(f"expected {key}={value!r}, found {cfg.get(key)!r}")


def validate(cfg):
    decoder = cfg.get("decoder") or {}
    if isinstance(decoder, dict) and decoder.get("_target_", "").endswith("RNNTDecoder"):
        raise Unsupported("LSTM prediction network belongs to the Parakeet TDT path in asr/nemo_to_hf.py")
    guard(cfg)
    if cfg.get("target") not in MODELS:
        raise Unsupported("unsupported transducer target")
    require(cfg, sample_rate=16000)
    require(cfg.get("preprocessor"), _target_=MODULE+"AudioToMelSpectrogramPreprocessor",
            features=128, sample_rate=16000, window_size=.025, window_stride=.01,
            window="hann", n_fft=512, normalize="per_feature", log=True)
    require(cfg.get("encoder"), _target_=MODULE+"ConformerEncoder", feat_in=128, n_layers=24,
            d_model=1024, subsampling="dw_striding", subsampling_factor=8,
            subsampling_conv_channels=256, causal_downsampling=False, ff_expansion_factor=4,
            self_attention_model="rel_pos", n_heads=8, att_context_size=[-1, -1],
            xscaling=True, conv_kernel_size=9, conv_norm_type="batch_norm", use_bias=False)
    require(decoder, _target_=KDA, vocab_size=3072, blank_as_pad=True)
    if decoder.get("normalization_mode") or decoder.get("random_state_sampling"):
        raise Unsupported("unsupported KDA normalization or random initial state")
    require(decoder.get("prednet"), pred_hidden=640, pred_rnn_layers=2,
            kda_num_heads=5, kda_head_dim=64, kda_expand_v=1, kda_conv_size=4, kda_final_norm=True)
    hidden = decoder["prednet"].get("rnn_hidden_size", -1)
    if hidden > 0 and hidden != 640:
        raise Unsupported("KDA cannot project rnn_hidden_size to pred_hidden")
    require(cfg.get("joint"), _target_=MODULE+"RNNTJoint", num_classes=3072, num_extra_outputs=5)
    require(cfg["joint"].get("jointnet"), joint_hidden=640, activation="relu",
            encoder_hidden=1024, pred_hidden=640)
    require(cfg.get("decoding"), strategy="greedy_batch", model_type="tdt", durations=list(range(5)))
    require(cfg["decoding"].get("greedy"), max_symbols=10)
    require(cfg.get("loss"), loss_name="tdt")
    require(cfg["loss"].get("tdt_kwargs"), durations=list(range(5)))
    require(cfg.get("tokenizer"), type="bpe")
    speaker = cfg.get("speaker_condition") is not None
    if speaker and cfg["speaker_condition"] != json.loads((HERE / "speaker.json").read_text()):
        raise Unsupported("expected layer 0 FiLM and the 192-dimensional B6 speaker network")
    modes = ["default"]
    if cfg.get("mode_tags") is not None:
        require(cfg["mode_tags"], default="verbatim", tags=["intended"])
        modes = ["verbatim", "intended"]
    return dict(modes=modes, speaker=speaker)


def shapes(modes, speaker):
    # The static graph contract includes training-only BatchNorm counters.
    result = {}
    for line in (HERE / "shapes.txt").read_text().splitlines():
        key, *dims = line.split()
        if key.startswith("speaker_") and not speaker or key.startswith("mode_tags.") and len(modes) == 1:
            continue
        for layer in range(24 if "{}" in key else 1):
            result[key.format(layer)] = tuple(map(int, dims))
    return result


def load_weights(stream, expected):
    import torch

    try:
        weights = torch.load(stream, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise Unsupported(f"invalid weights-only checkpoint ({type(exc).__name__})") from exc
    if not isinstance(weights, dict):
        raise Unsupported("expected a state dictionary")
    if missing := expected.keys() - weights.keys():
        raise Unsupported(f"missing tensor: {min(missing)}")
    if extra := weights.keys() - expected.keys():
        raise Unsupported(f"left over tensor: {next(iter(extra))}")
    for key, shape in expected.items():
        t = weights[key]
        types = (torch.int64,) if key.endswith(".num_batches_tracked") else (
            torch.float16, torch.float32, torch.bfloat16)
        if type(t) is not torch.Tensor or t.layout != torch.strided or t.dtype not in types:
            raise Unsupported(f"quantized or unsupported tensor: {key}")
        if tuple(t.shape) != shape:
            raise Unsupported(f"wrong shape for {key}: {tuple(t.shape)}, expected {shape}")
    return weights


def read(path, sanitized=None):
    """Only explicitly named data files can reach NeMo. Re-serialize the checked state."""
    import torch
    import sentencepiece

    with tarfile.open(path) as tar:
        files = members(tar)
        cfg = read_config(tar, files)
        options = validate(cfg)
        ckpt = [name for name in files if name.endswith(".ckpt")]
        if len(ckpt) != 1:
            raise Unsupported("expected one unconverted .ckpt")
        assets = {}
        for field in ("model_path", "vocab_path", "spe_tokenizer_vocab"):
            name = cfg["tokenizer"].get(field)
            if field != "model_path" and not name:
                continue
            if not isinstance(name, str) or not name.startswith("nemo:") or name[5:] not in files:
                raise Unsupported(f"missing embedded tokenizer {field}")
            name = name[5:]
            if not name.endswith((".model", ".vocab", ".txt")):
                raise Unsupported(f"unexpected tokenizer file {name}")
            assets[name] = tar.extractfile(files[name]).read()
        extra = files.keys() - assets.keys() - {"model_config.yaml", ckpt[0]}
        if extra:
            raise Unsupported(f"converted or additional archive file: {min(extra)}")
        tokenizer = assets[cfg["tokenizer"]["model_path"][5:]]
        sp = sentencepiece.SentencePieceProcessor(model_proto=tokenizer)
        if sp.get_piece_size() != 3072:
            raise Unsupported("tokenizer does not have 3072 pieces")
        weights = load_weights(tar.extractfile(files[ckpt[0]]), shapes(**options))
    if sanitized:
        # Drop unrelated training fields and local tokenizer directories.
        keep = ("target", "labels", "sample_rate", "tokenizer", "preprocessor", "encoder",
                "decoder", "joint", "loss", "decoding", "spec_augment", "model_defaults",
                "rnnt_reduction", "mode_tags", "unified", "speaker_condition", "nemo_version")
        clean = {k: cfg[k] for k in keep if k in cfg}
        clean["tokenizer"] = {k: v for k, v in cfg["tokenizer"].items()
                              if k in ("type", "model_path", "vocab_path", "spe_tokenizer_vocab")}
        clean["tokenizer"]["dir"] = "tokenizer"
        clean["validation_ds"] = {"use_start_end_token": False}
        assets["model_config.yaml"] = json.dumps(clean, ensure_ascii=False, allow_nan=False).encode()
        with tarfile.open(sanitized, "w") as tar:
            for name, data in assets.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))
            buf = io.BytesIO()
            torch.save(dict(weights), buf)
            entry = tarfile.TarInfo("model_weights.ckpt")
            entry.size = buf.tell()
            buf.seek(0)
            tar.addfile(entry, buf)
    return options, tokenizer, weights
