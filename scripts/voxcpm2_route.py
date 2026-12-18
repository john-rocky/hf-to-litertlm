"""VoxCPM2 default-voice synthesis and CPU comparison."""

import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

from irodori_route import compare, read_header, shapes
from tts_route import GATE_TEXTS, WER_MARGIN

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "tts" / "voxcpm2"
MODEL = "openbmb/VoxCPM2"
REVISION = "7936080b41163874f38610f46f438e2c0757f9fd"


def selected(model, task):
    """Identify the offline default only. All exports dispatch by configuration."""
    return model == MODEL and task in (None, "tts")


def candidate(config):
    return isinstance(config, dict) and config.get("architecture") == "voxcpm2"


def required_files(files):
    required = ["config.json", "model.safetensors", "audiovae.pth", "tokenizer.json",
                "tokenizer_config.json", "special_tokens_map.json", "README.md"]
    if "model.safetensors" not in files and any("lora" in p.lower() or p.startswith("adapter") for p in files):
        raise ValueError("LoRA-only checkpoint: missing full model.safetensors")
    for name in required:
        if name not in files:
            raise ValueError(f"missing {name}")
    return required + [name for name in ("LICENSE", "LICENSE.md", "LICENSE.txt") if name in files]


def check_config(config, expected, key="config.json"):
    # Compare only the fields used by the graphs, allowing unrelated HF metadata.
    for field, value in expected.items():
        path = f"{key}.{field}"
        if field not in config:
            raise ValueError(f"{path}: missing")
        actual = config[field]
        if isinstance(value, dict) and isinstance(actual, dict):
            check_config(actual, value, path)
        else:
            compare(path, actual, value)


def check_tensors(filename, header, expected, *, weights=False):
    if not isinstance(header, dict):
        raise ValueError(f"{filename}: invalid tensor inventory")
    for name in sorted(header.keys() | expected.keys()):
        if name == "__metadata__" and not weights:
            continue
        key = f"{filename}: {name}"
        if name not in header or name not in expected:
            raise ValueError(f"{key}: {'missing' if name not in header else 'unexpected'} tensor")
        tensor = header[name]
        if weights:
            shape = list(tensor.shape) if hasattr(tensor, "shape") else None
        else:
            if not isinstance(tensor, dict) or tensor.get("dtype") not in ("BF16", "F32"):
                dtype = tensor.get("dtype") if isinstance(tensor, dict) else None
                raise ValueError(f"{key}.dtype: expected BF16 or F32, got {dtype!r}")
            shape = tensor.get("shape")
        compare(key + ".shape", shape, expected[name])


def classify(config, header):
    if not isinstance(config, dict):
        raise ValueError("config.json: expected a mapping")
    spec = json.loads((WORK / "structure.json").read_text())
    check_config(config, spec["config"])
    if any(config.get(key) is not None for key in ("quantization_config", "quantization")):
        raise ValueError("config.json.quantization_config: quantized checkpoints are unsupported")
    for field in ("short_factor", "long_factor"):
        values = config["lm_config"]["rope_scaling"].get(field)
        if not isinstance(values, list) or len(values) != 64 or not all(
            type(x) in (float, int) and math.isfinite(x) and x > 0 for x in values
        ):
            raise ValueError(f"config.json.lm_config.rope_scaling.{field}: expected 64 positive factors")
    check_tensors("model.safetensors", header() if callable(header) else header, dict(shapes(spec)))
    return "voxcpm2"


def check_card(card, has_license):
    import yaml

    parts = re.split(r"^---[ \t]*\r?$", card.lstrip("\ufeff"), maxsplit=2, flags=re.M)
    metadata, body = {}, card
    if len(parts) == 3 and not parts[0].strip():
        try:
            metadata = yaml.safe_load(parts[1]) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"README.md: invalid metadata: {exc}") from exc
        body = parts[2]
    if not isinstance(metadata, dict):
        raise ValueError("README.md: expected metadata mapping")
    languages = metadata.get("language", metadata.get("languages"))
    if languages:
        if not isinstance(languages, list):
            languages = [languages]
        if not any(re.fullmatch(r"(en(?:[-_]\w+)?|eng|english)", str(x), re.I) for x in languages):
            raise ValueError("README.md: declared languages exclude English, required by the speech gate")
    if has_license:
        return "file"
    license_id = str(metadata.get("license", "")).lower()
    patterns = {"apache-2.0": r"\bApache[- ](?:License[, ]+)?(?:Version )?2\.0\b", "mit": r"\bMIT\b"}
    if license_id not in patterns or not re.search(patterns[license_id], body, re.I):
        raise ValueError("missing LICENSE: README.md must state Apache-2.0 or MIT in both metadata and body")
    return license_id


def check_tokenizer(folder):
    from tokenizers import Tokenizer

    spec = json.loads((WORK / "structure.json").read_text())
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    size = spec["config"]["lm_config"]["vocab_size"]
    compare("tokenizer.json vocabulary size", tokenizer.get_vocab_size(), size)
    if set(tokenizer.get_vocab().values()) != set(range(size)):
        raise ValueError("tokenizer.json: non-contiguous vocabulary IDs")
    for token, index in spec["special_ids"].items():
        compare(f"tokenizer.json {token}", tokenizer.token_to_id(token), index)

    def content(obj):
        return obj.get("content") if isinstance(obj, dict) else obj

    for filename, eos in (("special_tokens_map.json", "</s>"), ("tokenizer_config.json", "<|im_end|>")):
        data = json.loads((folder / filename).read_text())
        for field, token in (("bos_token", "<s>"), ("eos_token", eos), ("unk_token", "<unk>"), ("pad_token", None)):
            compare(f"{filename}.{field}", content(data.get(field)), token)
            if field + "_id" in data:
                compare(f"{filename}.{field}_id", data[field + "_id"], spec["special_ids"].get(token))
        if filename == "special_tokens_map.json":
            extra = [content(t) for t in data.get("additional_special_tokens", [])]
            expected = [t for t, i in spec["special_ids"].items() if i >= 73440]
            compare(f"{filename}.additional_special_tokens", sorted(extra), sorted(expected))
    decoder = {k: content(v) for k, v in data.get("added_tokens_decoder", {}).items()}
    compare("tokenizer_config.json.added_tokens_decoder", decoder, spec["added_tokens_decoder"])


def check_vae(path):
    import torch

    expected = json.loads((WORK / "structure.json").read_text())["audiovae.pth"]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    check_tensors("audiovae.pth", state, expected, weights=True)


def reference_failure(scores):
    count = sum(s["words"] for s in scores)
    errors = sum(s["reference_errors"] for s in scores)
    if errors * 5 > count:
        return f"inconclusive: reference word error rate {errors}/{count} exceeds 20%"


def passed(recipe, comparison, asr, texts):
    rows, scores = comparison["rows"], asr["rows"]
    if not texts or any([r["text"] for r in group] != texts for group in (rows, scores)):
        return False
    for row in rows:
        if min(row["patches"], row["ref_patches"]) < 4:
            return False
        if not all(math.isfinite(x) for x in (row["snr_db"], row["codec_snr_db"], row["rtf"])):
            return False
        if row["codec_snr_db"] < 60 or row["forced"]["overlap"] != row["ref_patches"]:
            return False
        for mode in ("free", "forced"):
            cosines = row[mode]["step_cosine"]
            if len(cosines) != 10 or not all(math.isfinite(c) for c in cosines):
                return False
            if recipe == "float32" and mode == "forced" and min(cosines) < 0.99:
                return False
    count = sum(s["words"] for s in scores)
    delta = sum(s["litert_errors"] - s["reference_errors"] for s in scores)
    return count > 0 and not reference_failure(scores) and delta <= WER_MARGIN * count


def run(cv, args, report, out, api=None, files=None, config=None):
    def refuse(message):
        cv.refuse(report, "voxcpm2", message, "see docs/voxcpm2.md")

    if not args.revision or not re.fullmatch("[0-9a-f]{40}", args.revision):
        refuse("VoxCPM2 requires --revision with a full commit SHA")
    revision = args.revision
    if report["revision"] and report["revision"] != revision:
        refuse(f"requested revision {revision} differs from Hub commit {report['revision']}")
    if not args.recipe_given:
        report["recipe"] = args.recipe = "float32"
    if args.recipe not in ("float32", "int8", "int4"):
        refuse("unsupported VoxCPM2 recipe, use float32, int8 or int4")
    if args.voice or args.reference or args.gate_script or args.source_check or args.curated:
        refuse("VoxCPM2 uses its default voice and speech gate")
    report.update(revision=revision)
    decisions = report["decisions"]
    decisions.update(route="voxcpm2", task="voxcpm2-tts", voice="default", seed=42, steps=10)
    pins = json.loads((WORK / "sources.json").read_text())
    base = pins["model"]
    pinned = (args.model, revision) == (MODEL, REVISION)
    if (base["repo"], base["revision"]) != (MODEL, REVISION):
        cv.fail("inconsistent VoxCPM2 source pin", stage="fetch")
    # Keep the pinned argument-only check usable offline.
    if args.check and pinned:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        return 0
    if config is None:
        refuse("missing config.json")
    try:
        names = required_files(files)
        classify(config, lambda: read_header(args.model, revision))
    except (ValueError, OSError) as exc:
        refuse(str(exc))

    out = out.resolve()
    sources = {}
    report["downloads"] = {}

    def fetch(key, repo, sha, names, expected=None):
        snap, cached = cv.download_source(report, repo, sha, names, max_workers=3)
        rows = cv.verify_source(report, api, repo, sha, snap, names, cached)
        for row in rows:
            name = row["path"]
            if expected and row["sha256"] != expected[name]:
                cv.fail(f"{key}/{name} differs from tts/voxcpm2/sources.json", stage="fetch")
        report["downloads"][key] = report["download"]
        sources[key] = dict(repo=repo, revision=sha, files=rows)
        return snap

    def model_files(key, subset):
        return fetch(key, args.model, revision, subset, base["files"] if pinned else None)

    model = model_files("metadata", [n for n in names if n not in ("audiovae.pth", "model.safetensors")])
    try:
        licenses = [n for n in names if n.startswith("LICENSE")]
        decisions["license"] = check_card((model / "README.md").read_text(), bool(licenses))
        check_tokenizer(model)
    except Exception as exc:
        refuse(f"checkpoint metadata: {exc}")
    model_files("vae", ["audiovae.pth"])
    digest = sources["vae"]["files"][0]["sha256"]
    decisions["audiovae_matches_base"] = digest == base["files"]["audiovae.pth"]
    if not decisions["audiovae_matches_base"]:
        try:
            check_vae(model / "audiovae.pth")
        except Exception as exc:
            refuse(f"audiovae.pth: {exc}")
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        return 0

    model_files("model", ["model.safetensors"])
    for key in ("metadata", "vae"):
        sources["model"]["files"].extend(sources[key]["files"])
    report["source_files"] = sources["model"]["files"]
    whisper = None
    if not args.no_gate:
        pin = pins["whisper"]
        whisper = fetch("whisper", pin["repo"], pin["revision"], list(pin["files"]), pin["files"])
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
    }
    env.update(
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )

    def run_script(stage, script, *params):
        report["stage"] = stage
        cv.write_report(report)
        subprocess.run(
            [
                "uv",
                "run",
                "--frozen",
                "--project",
                str(WORK),
                "python",
                str(WORK / script),
                *map(str, params),
            ],
            check=True,
            env=env,
        )

    status = "built"
    with tempfile.TemporaryDirectory(dir=out) as temp:
        kit = Path(temp) / args.recipe
        run_script("convert", "export.py", model, kit, "--recipe", args.recipe,
                   "--license", licenses[0] if licenses else decisions["license"])
        artifacts = {
            f"{args.recipe}/{p.name}": {"size": p.stat().st_size, "sha256": cv.sha256_file(p)}
            for p in sorted(kit.iterdir())
        }
        if whisper is not None:
            evidence = Path(tempfile.mkdtemp(prefix=f"{args.recipe}-gate-", dir=out))
            texts = GATE_TEXTS[:1] if args.smoke else GATE_TEXTS
            text_path = evidence / "texts.json"
            text_path.write_text(json.dumps(texts))
            ref, candidate = evidence / "reference", evidence / "candidate"
            report["gate"] = {"evidence": str(evidence), "texts": len(texts)}
            run_script("reference", "reference.py", model, text_path, ref)
            run_script("gate", "compare.py", kit, ref, candidate, "--check", out / "check")
            run_script("asr", "score.py", whisper, ref, candidate)
            comparison = json.loads((candidate / "comparison.json").read_text())
            asr = json.loads((candidate / "asr.json").read_text())
            ok = passed(args.recipe, comparison, asr, texts)
            report["gate"].update(passed=ok, rtf=comparison["rtf"], **{
                k: sum(row[k] for row in asr["rows"]) for k in ("words", "reference_errors", "litert_errors")
            })
            status = "smoke_pass" if args.smoke else "converted_pass"
            if not ok:
                status = "converted_gate_failed"
                report["failure"] = cv.failure(
                    "gate",
                    reference_failure(asr["rows"]) or "VoxCPM2 comparison failed",
                    hint=f"inspect comparison.json and asr.json in {candidate}",
                )
        destination = out / args.recipe
        destination.mkdir(exist_ok=True)
        for name in ("embedding.bf16", "embedding.f32"):
            if not (kit / name).exists():
                (destination / name).unlink(missing_ok=True)
        lock_path = out / f"{args.model.split('/')[-1]}.lock.json"
        lock_path.unlink(missing_ok=True)
        for p in kit.iterdir():
            p.replace(destination / p.name)

    scripts = list(WORK.glob("*.py")) + [
        WORK / "phone_check.sh",
        WORK / "check.cc",
        WORK / "build.sh",
        ROOT / "phonon_tts_work/phone/graph.h",
        ROOT / "phonon_tts_work/phone/runtime.json",
        WORK / "sources.json",
        WORK / "structure.json",
        ROOT / "scripts/irodori_route.py",
        WORK / "pyproject.toml",
        WORK / "uv.lock",
        Path(__file__),
        ROOT / "scripts/tts_route.py",
        ROOT / "tts/asr_score.py",
    ]
    lock = {
        "lock_version": cv.LOCK_VERSION,
        "task": "voxcpm2-tts",
        "command": cv.lock_command(args.model, revision, "tts", args.recipe),
        "source": sources["model"],
        "recipe": {
            "id": args.recipe,
            "scripts": {str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(scripts)},
        },
        "artifacts": artifacts,
        "toolchain": cv.toolchain_info(),
        "converter": cv.converter_info(),
    }
    if whisper is not None:
        lock["evaluation"] = sources["whisper"]
    cv.write_lock(lock_path, lock)
    report.update(status=status, stage=None, lock=str(lock_path))
    cv.write_report(report)
    print(status, destination, flush=True)
    return int(status == "converted_gate_failed")
