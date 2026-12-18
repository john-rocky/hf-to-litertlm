"""Dispatch Waraqa line readers by metadata and the entire tensor inventory."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import hub_retry
from irodori_route import read_header

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "waraqa_work"
TASK = "ocr-line-reader"
ROUTE = "waraqa_reader"
FIELDS = ("n_classes", "d", "layers", "heads", "line_height")
KINDS = ("f32", "int8")


def classify(header):
    import torch
    from waraqa_work.reader import Reader

    meta = header.get("__metadata__")
    if not isinstance(meta, dict) or not {"alphabet", "config"} <= meta.keys():
        raise ValueError("missing alphabet or config metadata")
    alphabet = json.loads(meta["alphabet"])
    config = json.loads(meta["config"])
    if not isinstance(alphabet, list) or not alphabet or not all(isinstance(c, str) and c for c in alphabet):
        raise ValueError("expected a nonempty alphabet of strings")
    if not isinstance(config, dict):
        raise ValueError("expected a reader config object")
    for k in FIELDS:
        if type(config.get(k)) is not int or config[k] <= 0:
            raise ValueError(f"invalid or missing {k}")
    dropout = config.get("dropout", 0.1)
    if type(dropout) not in (int, float) or not 0 <= dropout <= 1:
        raise ValueError("dropout must be between zero and one")
    if config["n_classes"] != len(alphabet) + 1:
        raise ValueError("n_classes must equal alphabet size plus one CTC blank")
    if config["d"] % config["heads"]:
        raise ValueError("d must be divisible by heads")
    h = config["line_height"]
    if int(meta.get("line_height", h)) != h or h % 8:
        raise ValueError("line_height must agree and be a multiple of 8")
    width = int(meta.get("max_width", 32 * h))
    if width < 8:
        raise ValueError("max_width must be at least 8")
    if config["layers"] > len(header):
        raise ValueError("more layers than tensors")
    with torch.device("meta"):
        state = Reader(**config).state_dict()
    for name in sorted((header.keys() - {"__metadata__"}) | state.keys()):
        if name not in header or name not in state:
            raise ValueError(f"{name}: {'missing' if name not in header else 'unexpected'} tensor")
        item, expected = header[name], state[name]
        types = ("F32", "F16", "BF16") if expected.is_floating_point() else ("I64",)
        if not isinstance(item, dict) or item.get("dtype") not in types or item.get("shape") != list(expected.shape):
            raise ValueError(f"{name}: expected {types} shape {list(expected.shape)}, got {item}")
    return dict(config=config, alphabet=alphabet, line_height=h, max_width=width,
                version=meta.get("version"), max_width_defaulted="max_width" not in meta,
                signatures=dict(line=[1, 1, h, 16 * h], long_line=[1, 1, h, (width + 3) // 4 * 4]))


def detect(files, read, required=False):
    """Leave unrelated repositories alone. Never choose between ambiguous headers."""
    if not required and not any(f.endswith(".onnx") for f in files):
        return None
    matches, errors, unreadable = [], [], []
    for name in sorted(f for f in files if f.endswith(".safetensors")):
        try:
            header = read(name)
        except (OSError, ValueError, KeyError, hub_retry.HubRateLimit) as exc:
            if required and isinstance(exc, hub_retry.HubRateLimit):
                raise
            unreadable.append(f"{name}: {exc}")
            continue
        if not isinstance(header, dict):
            continue
        if not required:
            meta = header.get("__metadata__")
            try:
                alphabet = json.loads(meta["alphabet"])
                cfg = json.loads(meta["config"])
            except (KeyError, TypeError, ValueError):
                continue
            if not isinstance(alphabet, list) or not isinstance(cfg, dict) or not all(k in cfg for k in FIELDS):
                continue
        try:
            matches.append((name, classify(header)))
        except (TypeError, ValueError, RuntimeError) as exc:
            errors.append(f"{name}: {exc}")
    if len(matches) > 1:
        raise ValueError(f"several reader checkpoints found: {[name for name, _ in matches]}")
    if unreadable and (required or matches or errors):
        raise ValueError("cannot establish a unique reader: " + "; ".join(unreadable))
    if matches:
        return matches[0]
    if required or errors:
        detail = ": " + "; ".join(errors) if errors else ""
        raise ValueError(f"no matching reader checkpoint found{detail}")
    return None


def retire(out):
    """Remove the reader and phone results that go with an earlier lock of this route, then the lock."""
    locks = []
    for path in out.glob("*.lock.json"):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and record.get("task") == TASK:
            locks.append(path)
    if locks:
        names = [f"check/phone_{kind}_{backend}.json" for kind in KINDS for backend in ("cpu", "gpu")]
        names += [f"reader-{kind}.tflite" for kind in KINDS] + ["reader.json"]
        for path in [*(out / name for name in names), *locks]:
            path.unlink(missing_ok=True)


def publish(cv, kit, out):
    """Move a finished kit into place. A reader this run did not produce must not stay beside it."""
    for kind in KINDS:
        if not (kit / f"reader-{kind}.tflite").exists():
            (out / f"reader-{kind}.tflite").unlink(missing_ok=True)
    artifacts = {}
    for path in sorted(kit.rglob("*")):
        if path.is_file():
            name = str(path.relative_to(kit))
            (out / name).parent.mkdir(exist_ok=True)
            artifacts[name] = dict(size=path.stat().st_size, sha256=cv.sha256_file(path))
            path.replace(out / name)
    return artifacts


def candidates(files, cfg):
    # Skip explicitly listed page models and quantized variants. Inspect unlisted graphs too.
    if not isinstance(cfg, dict):
        cfg = {}
    pages, versions = cfg.get("book_models"), cfg.get("versions")
    skip = [v for v in pages.values() if isinstance(v, str)] if isinstance(pages, dict) else []
    if isinstance(versions, dict):
        skip.extend(v.get("file") for v in versions.values()
                    if isinstance(v, dict) and v.get("precision") == "int8-dynamic")
    return sorted(f for f in files if f.endswith(".onnx") and f not in skip)


def run(cv, args, report, api, out, files, cfg):
    from httpx import HTTPError
    from safetensors import SafetensorError

    def refuse(reason):
        cv.refuse(report, ROUTE, reason, "see docs/waraqa.md", print_details=False)

    def limited():
        # A speculative read must not print retry messages or delay another route.
        raise OSError("Hub rate limit")

    def read(name):
        try:
            if required:
                return read_header(args.model, sha, name)
            with hub_retry.on_first_limit(limited):
                return read_header(args.model, sha, name)
        except HTTPError as exc:
            raise OSError(str(exc)) from exc

    sha = report["revision"]
    required = args.task == TASK
    sys.path.insert(0, str(ROOT))
    try:
        found = detect(files, read, required)
        if not found:
            return None
        from waraqa_work.export import build, export
    except ValueError as exc:
        if not args.check:
            retire(out)
        refuse(str(exc))
    finally:
        sys.path.pop(0)

    if not args.check:
        retire(out)

    checkpoint, spec = found
    alphabet = spec.pop("alphabet")
    spec.update(stride_x=4, stride_y=8, ink=1, paper=0, blank_id=0, width_shape=[1],
                inputs=dict(image="float32", width="int32"), output="float32 log probabilities",
                sources=dict(repo=args.model, revision=sha, checkpoint=checkpoint))
    decisions = report["decisions"]
    decisions.update(task=TASK, route=ROUTE, line_height=spec["line_height"], max_width=spec["max_width"],
                     alphabet_size=len(alphabet), checkpoint=checkpoint, requested_revision=args.revision)
    onnx = candidates(files, cfg)
    if not onnx:
        refuse("no usable floating-point ONNX reader found")
    if args.recipe != "int8" or args.gate_script or args.source_check or args.reference or args.smoke:
        refuse("use the default float32 and dynamic int8 export with the built-in line checks")
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        return 0

    def stage(name):
        report["stage"] = name
        cv.write_report(report)
        print(f"line reader: {name}", flush=True)

    stage("fetch")
    names = [checkpoint, *onnx] + (["config.json"] if "config.json" in files else [])
    snap, cached = cv.download_source(report, args.model, sha, names, max_workers=2)
    rows = cv.verify_source(report, api, args.model, sha, snap, names, cached)
    report["source_files"] = rows
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
    env.update(HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    out = out.resolve()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        kit = Path(tmp)
        cv.write_json(kit / "alphabet.json", alphabet)
        cv.write_json(kit / "reader.json", spec)

        def reference(mode):
            subprocess.run(["uv", "run", "--frozen", "--project", str(WORK), "python",
                            str(WORK / "reference.py"), mode, str(kit), str(snap), *onnx],
                           env=env, check=True)

        stage("reference")
        reference("select")
        selected = json.loads((kit / "selection.json").read_text())
        (kit / "selection.json").unlink()
        if "error" in selected:
            refuse(selected["error"])
        spec["sources"].update(onnx=selected["onnx"], precision=selected["precision"])
        decisions.update(spec["sources"])
        stage("export")
        try:
            model = build(snap / checkpoint, spec["config"])
        except (RuntimeError, ValueError, SafetensorError) as exc:
            refuse(str(exc))
        decisions.update(export(model, kit, spec["signatures"]))
        spec["output_shapes"] = {key: [1, shape[-1] // 4, len(alphabet) + 1]
                                 for key, shape in spec["signatures"].items()}
        cv.write_json(kit / "reader.json", spec)
        stage("check")
        reference("compare")
        metrics = json.loads((kit / "check/compare.json").read_text())
        decisions.update(signatures=metrics["signatures"], results=metrics["results"])
        passed = metrics["passed"]
        for kind in KINDS:
            if not passed or not metrics["results"].get(kind, {}).get("passed"):
                (kit / f"reader-{kind}.tflite").unlink()
        if passed and not metrics["results"]["int8"]["passed"]:
            print("Dynamic int8 missed the check. Shipping float32 only.", flush=True)
        for name in ("read_lines.py", "bidi.py", "preprocess.py", "NOTICE", "LICENSE",
                     "pyproject.toml", "uv.lock"):
            shutil.copy(WORK / name, kit / name)
        if not passed:
            (kit / "reader.json").unlink()
        artifacts = publish(cv, kit, out)

    report.update(stage=None, status="converted_pass" if passed else "converted_check_failed",
                  comparison=str(out / "check/compare.json"))
    if passed:
        scripts = [Path(__file__), ROOT / "scripts/irodori_route.py", *WORK.glob("*.py"),
                   ROOT / "irodori_tts_work/phone/dit.cc", ROOT / "irodori_tts_work/phone/build.sh",
                   WORK / "lines.json", WORK / "pyproject.toml", WORK / "uv.lock", WORK / "phone_check.sh"]
        lock = out / f"{args.model.split('/')[-1]}.lock.json"
        cv.write_lock(lock, dict(
            lock_version=cv.LOCK_VERSION, task=TASK,
            command=cv.lock_command(args.model, sha, TASK, args.recipe),
            source=dict(repo=args.model, revision=sha, files=rows),
            recipe=dict(id=args.recipe, quantization="dynamic_wi8_afp32",
                        quantization_sha256=cv.recipe_sha256("dynamic_wi8_afp32"),
                        scripts={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(scripts)}),
            toolchain=cv.toolchain_info(), reference=selected["toolchain"],
            converter=cv.converter_info(), artifacts=artifacts))
        report["lock"] = str(lock)
    else:
        report["failure"] = cv.failure("check", metrics["reason"], hint="inspect check/compare.json")
        print(report["failure"]["line"], file=sys.stderr)
    cv.write_report(report)
    print(report["status"], out, decisions["results"], flush=True)
    return int(not passed)
