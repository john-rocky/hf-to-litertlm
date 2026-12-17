"""Caramel-2 English speech. Validate the config and all three headers before download."""

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from irodori_route import compare, read_header, shapes

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "caramel_tts_work"
HEADERS = ("model.safetensors", "voices.safetensors", "vocoder.safetensors")
GRAPHS = ("base_lm_0", "base_lm_4", "base_lm_8", "base_lm_12", "residual_lm_0",
          "bridge", "encoder", "flow", "vae")
COPIES = ("tokenizer.json", "LICENSE", "NOTICE")
ARTIFACTS = (*(name + ".tflite" for name in GRAPHS), *COPIES,
             "caramel_litert.py", "embedding.bf16", "voices.npz", "rope.npy")
SETTINGS = dict(seed=697, steps=4, style="normal", schedule="cosine125_180", best_of=1)


def candidate(config):
    return isinstance(config, dict) and config.get("model") == "caramel-2"


def classify(config, headers):
    """Accept a synthetic header map or read real headers lazily after the config."""
    spec = json.loads((WORK / "structure.json").read_text())
    compare("config.json", config, spec["config"])
    for file in HEADERS:
        header = headers(file) if callable(headers) else headers.get(file)
        if not isinstance(header, dict):
            raise ValueError(f"{file}: missing or invalid header")
        expected = dict(shapes({"shapes": spec[file]}))
        for name in sorted((header.keys() - {"__metadata__"}) | expected.keys()):
            key = f"{file}: {name}"
            if name not in header or name not in expected:
                raise ValueError(f"{key}: {'missing' if name not in header else 'unexpected'} tensor")
            tensor = header[name]
            if not isinstance(tensor, dict):
                raise ValueError(f"{key}: invalid tensor")
            dtype, *shape = expected[name]
            compare(key + ".dtype", tensor.get("dtype"), dtype)
            compare(key + ".shape", tensor.get("shape"), shape)
    return "caramel_2"


def missing_files(folder):
    return [name for name in ARTIFACTS if not (folder / name).is_file() or not (folder / name).stat().st_size]


def verdict(rows):
    if len(rows) != 8 or any(r["words"] <= 0 for r in rows):
        return "expected eight scored sentences"
    n = sum(r["words"] for r in rows)
    ref = sum(r["reference_errors"] for r in rows)
    if 5 * ref > n:
        return f"inconclusive: reference word error rate {ref}/{n} exceeds 20%"
    for i, row in enumerate(rows, 1):
        for key in ("reference_transcript", "litert_transcript"):
            if not any(c.isalnum() for c in row.get(key) or ""):
                return f"sentence {i}: empty or punctuation-only {key}"
        counts = [row[k + "_frames"] for k in ("reference", "float32", "litert")]
        if counts[0] <= 0 or len(set(counts)) != 1:
            return f"sentence {i}: frame counts {counts} differ or are empty"
        for key, floor in (("float32_cosine", .9999), ("litert_cosine", .99)):
            value = row[key]
            if value is None or not math.isfinite(value) or value < floor:
                return f"sentence {i}: {key} {value} below {floor} or nonfinite"
    delta = sum(r["litert_errors"] for r in rows) - ref
    if 20 * delta > n:
        return f"LiteRT has {delta} extra word errors, exceeding 5% of {n} words"
    return None


def run(cv, args, report, api, out, files, config):
    def refuse(why):
        cv.refuse(report, "caramel_2", why, "see docs/caramel-tts.md")

    if not args.revision:
        refuse("Caramel-2 requires --revision")
    recipe = args.recipe if args.recipe_given else "fp16"
    if recipe not in ("float32", "fp16"):
        refuse("Caramel-2 supports --recipe fp16 or float32")
    if args.voice or args.gate_script or args.source_check or args.reference or args.smoke:
        refuse("Caramel-2 uses the fixed eight-sentence, two-voice gate")
    revision = report["revision"]
    pins = json.loads((WORK / "sources.json").read_text())
    for name in pins["model"]["files"]:
        if name not in files:
            refuse(f"missing {name}")
    try:
        route = classify(config, lambda name: read_header(args.model, revision, name))
    except (ValueError, OSError) as exc:
        refuse(str(exc))

    voices = ["caramel-2-female", "caramel-2-male"]
    report["recipe"] = recipe
    report["decisions"].update(task="caramel-tts", route=route, recipe=recipe, voices=voices,
                               requested_revision=args.revision, mlx="0.32.5", gate_backend="cpu", **SETTINGS)
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        return 0

    sources = {}

    def fetch(key, repo, sha):
        digests = pins[key]["files"]
        names = list(digests)
        snap, cached = cv.download_source(report, repo, sha, names, max_workers=3)
        rows = cv.verify_source(report, api, repo, sha, snap, names, cached)
        for row in rows:
            name = row["path"]
            if row["sha256"] != digests[name]:
                cv.fail(f"{name}: digest differs from caramel_tts_work/sources.json", stage="fetch")
        report.setdefault("downloads", {})[key] = report["download"]
        sources[key] = dict(repo=repo, revision=sha, files=rows)
        return snap

    model = fetch("model", args.model, revision)
    report["source_files"] = sources["model"]["files"]
    if not args.no_gate:
        pin = pins["whisper"]
        whisper = fetch("whisper", pin["repo"], pin["revision"])
    env = {k: v for k, v in os.environ.items()
           if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env.update(HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_WAIT_POLICY="PASSIVE", TOKENIZERS_PARALLELISM="false")

    def execute(stage, script, *params):
        report["stage"] = stage
        cv.write_report(report)
        print(stage, script, *params, flush=True)
        subprocess.run(["uv", "run", "--frozen", "--project", str(WORK), "python",
                        str(WORK / script), *map(str, params)], env=env, check=True)

    reason = None
    out = out.resolve()
    with tempfile.TemporaryDirectory(dir=out) as temp:
        root = Path(temp)
        kit = root / recipe
        forms = [recipe] if args.no_gate or recipe == "float32" else ["float32", recipe]
        for form in forms:
            (root / form).mkdir()
            for name in COPIES:
                shutil.copyfile(model / name, root / form / name)
            shutil.copyfile(WORK / "caramel_litert.py", root / form / "caramel_litert.py")
            execute("convert", "export.py", model, root / form, form)
            if missing := missing_files(root / form):
                cv.fail(f"the converted folder lacks {', '.join(missing)}", stage="convert")

        if not args.no_gate:
            evidence = Path(tempfile.mkdtemp(prefix="gate-", dir=out))
            texts = json.loads((WORK / "sentences.json").read_text())
            requests = [dict(text=text, voice=voices[i % 2], **SETTINGS) for i, text in enumerate(texts)]
            cv.write_json(evidence / "requests.json", requests)
            report["gate"] = dict(evidence=str(evidence), passed=False, asr=dict(
                repo=pin["repo"], revision=pin["revision"], language="en", decoding="greedy", device="cpu"))
            execute("reference", "reference.py", model, evidence)
            for form in forms:
                execute("gate", "compare_latents.py", root / form, evidence, form)
            execute("asr", "score.py", whisper, evidence, recipe)
            rows = json.loads((evidence / "scores.json").read_text())
            reason = verdict(rows)
            report["gate"].update(passed=reason is None, reason=reason, rows=rows,
                                  **{k: sum(r[k] for r in rows) for k in ("words", "reference_errors", "litert_errors")})
            (out / "check").mkdir(exist_ok=True)
            for name in ("flow.input.npz", "flow.reference.npy"):
                (evidence / "check" / name).replace(out / "check" / name)
            (evidence / "check").rmdir()

        report["stage"] = "convert"
        cv.write_report(report)
        artifacts = {}
        for name in ARTIFACTS:
            dest = (kit / name).replace(out / name)
            artifacts[name] = dict(size=dest.stat().st_size, sha256=cv.sha256_file(dest))
        if missing := missing_files(out):
            cv.fail(f"the converted folder lacks {', '.join(missing)}", stage="convert")

    scripts = [p for p in WORK.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".toml", ".lock", ".sh")]
    scripts += [Path(__file__), ROOT / "scripts/irodori_route.py", ROOT / "tts/asr_score.py",
                ROOT / "irodori_tts_work/phone/fixtures.py", ROOT / "irodori_tts_work/phone/dit.cc"]
    scripts += [ROOT / "tts/voxcpm2" / name for name in ("export.py", "graph.py", "vae.py")]
    lock = dict(lock_version=cv.LOCK_VERSION, task="caramel-tts", source=sources["model"],
                command=cv.lock_command(args.model, revision, "tts", recipe),
                recipe=dict(id=recipe, **SETTINGS,
                            scripts={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(scripts)}),
                artifacts=artifacts, toolchain=cv.toolchain_info(), converter=cv.converter_info())
    if not args.no_gate:
        lock["evaluation"] = sources["whisper"]
    lock_path = out / f"{args.model.split('/')[-1]}.lock.json"
    cv.write_lock(lock_path, lock)
    report.update(stage=None, lock=str(lock_path), status="built" if args.no_gate else "converted_pass")
    if reason:
        report.update(status="converted_gate_failed",
                      failure=cv.failure("gate", reason, hint=f"inspect {evidence / 'scores.json'}"))
    cv.write_report(report)
    print(report["status"], out, reason or "", flush=True)
    return int(reason is not None)
