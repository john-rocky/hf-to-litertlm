"""Recognize local pyannote layouts without resolving any classes from YAML."""

from pathlib import PurePosixPath
import re
import zipfile

SEG = "pyannote.audio.models.segmentation.PyanNet"
PIPE = "pyannote.audio.pipelines.SpeakerDiarization"
PARTS = ("segmentation", "embedding", "plda")
PIPE_FILES = [
    "segmentation/pytorch_model.bin",
    "embedding/pytorch_model.bin",
    "plda/xvec_transform.npz",
    "plda/plda.npz",
]


def has_metadata(path):
    """Check the nested declaration without loading tensor data or importing pyannote."""
    import torch

    # The task descriptor and its enums are irrelevant to dispatch.
    class TaskMetadata:
        def __init__(self, *args):
            pass

    allowed = [(TaskMetadata, "pyannote.audio.core.task." + name)
               for name in ("Specifications", "Problem", "Resolution")]
    try:
        with zipfile.ZipFile(path) as archive:
            headers = [f for f in archive.infolist() if f.filename.endswith("/data.pkl")]
            if len(headers) != 1 or headers[0].file_size > 8 << 20:
                return False
        with torch.serialization.safe_globals([*allowed, torch.torch_version.TorchVersion]):
            checkpoint = torch.load(path, weights_only=True, map_location="meta")
        arch = checkpoint["pyannote.audio"]["architecture"]
        return isinstance(arch, dict) and arch == {"module": SEG, "class": "PyanNet"}
    except Exception:
        # An unreadable or unrelated archive does not select this route.
        return False


# Accept only original weights and non-model sidecars. A new compiled format
# must not silently disappear from the source description.
AUXILIARY = {
    ".md", ".txt", ".rst", ".yaml", ".yml", ".json", ".csv", ".py", ".ipynb",
    ".jpg", ".jpeg", ".png", ".svg", ".gif", ".pdf", ".wav", ".flac", ".rttm",
}
QUANTIZED = re.compile(
    r"quanti[zs]|(?:^|[^a-z0-9])(?:[iu]?q[1-8]|u?int[1-8]|qint[1-8]|"
    r"[1-8][_-]?bits?|fp[48]|float[48]|nf4|gptq|awq|bnb|ggml|w[1-8]a[0-9]+)(?![a-z0-9])",
    re.I,
)


def check_files(files, weights):
    for name in files:
        path = PurePosixPath(name)
        if not path.parts or path.parts[0] == ".git":
            continue
        if QUANTIZED.search(name):
            raise ValueError("quantized weights are unsupported: " + name)
        if re.search(
            r"\.(?:mlmodelc?|mlpackage|onnx|tflite|litertlm|gguf|engine|ort|pte|torchscript)(?:[./]|$)", name, re.I
        ):
            raise ValueError("converted file: " + name)
        if name in weights:
            continue
        if path.name.lower() in {"license", "notice", "readme", ".gitattributes", ".gitignore"}:
            continue
        if path.suffix.lower() not in AUXILIARY:
            raise ValueError("converted or unknown model file: " + name)


def parse(files, text, library=None):
    import yaml

    marked = library in ("pyannote-audio", "pyannote.audio") or set(PIPE_FILES) <= files
    try:
        if len(text) > 200000 or any(
            isinstance(t, (yaml.tokens.AliasToken, yaml.tokens.TagToken)) for t in yaml.scan(text)
        ):
            raise ValueError("YAML tags, aliases or oversized config refused")
        obj = yaml.safe_load(text) or {}
    except (ValueError, yaml.YAMLError, RecursionError):
        if not marked:
            return None
        raise ValueError("YAML tags, aliases or invalid config refused") from None
    if "config.yaml" in files or not marked:
        if not isinstance(obj, dict):
            return None
        model = obj.get("model")
        model = model.get("name") if isinstance(model, dict) else model
        pipe = obj.get("pipeline")
        name = pipe.get("name") if isinstance(pipe, dict) else None
        # An unmarked repo is claimed only by the one supported pipeline class.
        known = isinstance(name, str) and (name.startswith("pyannote.audio.pipelines.") if marked else name == PIPE)
        if model not in (SEG, SEG + ".PyanNet") and not known:
            return None
    if isinstance(obj, dict) and any(isinstance(obj.get(k), (dict, list)) for k in ("version",)):
        raise ValueError("invalid version")
    if isinstance(obj, dict) and "dependencies" in obj:
        deps = obj["dependencies"]
        if not isinstance(deps, dict) or any(type(v) not in (str, int, float) for v in deps.values()):
            raise ValueError("invalid dependencies")
    if not isinstance(obj, dict):
        raise ValueError("expected a mapping in config.yaml")
    if QUANTIZED.search(str(obj)):
        raise ValueError("quantized weights are unsupported")
    if re.search("sseriou|wavlm", str(obj), re.I):
        raise ValueError("SSeRiouSS / WavLM segmentation is unsupported")

    def allowed(mapping, keys):
        if not isinstance(mapping, dict) or not set(mapping) <= set(keys.split()):
            raise ValueError(f"unsupported config keys or classes in {mapping!r}")

    if "pipeline" in obj:
        pipe = obj["pipeline"]
        allowed(pipe, "name params")
        if pipe.get("name") != PIPE:
            raise ValueError(f"pipeline class outside allow-list: {pipe.get('name')}")
        p = pipe.get("params", {})
        allowed(
            p,
            "clustering segmentation embedding plda segmentation_step segmentation_batch_size "
            "embedding_batch_size embedding_exclude_overlap",
        )
        external = [str(p[k]) for k in PARTS if k in p and p[k] not in ("$model/" + k, k, "./" + k)]
        if external:
            raise ValueError("external model references: " + ", ".join(external))
        if p.get("clustering", "VBxClustering") != "VBxClustering":
            raise ValueError("only VBxClustering is supported")
        allowed(obj, "pipeline params dependencies version")
        allowed(obj.get("dependencies", {}), "pyannote.audio")
        params = obj.get("params", {})
        allowed(params, "clustering segmentation")
        allowed(params.get("clustering"), "threshold Fa Fb")
        allowed(params.get("segmentation"), "min_duration_off threshold")
        if any(type(n) not in (int, float) for group in params.values() for n in group.values()):
            raise ValueError("expected numeric pipeline parameters")
        if not all(k in p for k in PARTS) or not set(PIPE_FILES) <= files:
            raise ValueError("missing bundled segmentation, WeSpeakerResNet34 or PLDA files")
        if any(type(v) not in (bool, float, int) for k, v in p.items() if k not in (*PARTS, "clustering")):
            raise ValueError("invalid pipeline options")
        check_files(files, PIPE_FILES)
        return dict(
            files=PIPE_FILES,
            pipeline=True,
            options={k: v for k, v in p.items() if k not in PARTS},
            params=params,
        )

    allowed(obj, "model dependencies version")
    allowed(obj.get("dependencies", {}), "pyannote.audio")
    if "model" not in obj and "pytorch_model.bin" in files and "config.yaml" in files:
        raise ValueError("expected a PyanNet model declaration")
    if "model" in obj:
        model = obj["model"]
        if isinstance(model, dict):
            allowed(model, "name params")
            if model.get("params"):
                raise ValueError("model overrides are unsupported")
            model = model.get("name")
        if model not in (SEG, SEG + ".PyanNet"):
            raise ValueError(f"model class outside allow-list: {model}")
    names = [f for f in files if f.endswith(".ckpt") or f == "pytorch_model.bin"]
    if len(names) != 1 or len(PurePosixPath(names[0]).parts) != 1 or "\\" in names[0]:
        raise ValueError("expected one top-level PyanNet checkpoint")
    check_files(files, names)
    return dict(files=names, pipeline=False, options={}, params={})
