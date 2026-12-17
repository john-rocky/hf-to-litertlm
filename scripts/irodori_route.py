"""Irodori v5 Small. Inspect the safetensors header before fetching any weights."""

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "irodori_tts_work"
MODEL = "model.safetensors"
TOKENIZER = ["tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"]
DIT = {"rf": "dit_velocity.tflite", "meanflow": "dit_meanflow.tflite", "pdd": "dit_pdd.tflite"}


def read_header(repo, revision, filename=MODEL):
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import get_session

    url = hf_hub_url(repo, filename, revision=revision)

    def read(start, size):
        end = start + size - 1
        with get_session().stream("GET", url, headers={"Range": f"bytes={start}-{end}"},
                                  follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            if response.status_code != 206 or not response.headers.get("content-range", "").startswith(
                f"bytes {start}-{end}/"
            ):
                raise ValueError(f"{filename}: server did not honor the header range request")
            data = response.read()
            if len(data) != size:
                raise ValueError(f"{filename}: short header read")
            return data

    size = int.from_bytes(read(0, 8), "little")
    if not 2 <= size <= 16 * 1024**2:
        raise ValueError(f"{filename}: invalid header length {size}")
    return json.loads(read(8, size))


def candidate(repo, revision):
    """Whether the header embeds both Irodori configs. Any other checkpoint keeps its usual route."""
    try:
        meta = read_header(repo, revision).get("__metadata__")
    except Exception as exc:  # noqa: BLE001 - an unreadable header must not stop the other routes
        print(f"{MODEL}: header not inspected ({type(exc).__name__}: {exc})", flush=True)
        return False
    return isinstance(meta, dict) and "config_json" in meta and "text_encoder_config_json" in meta


def shapes(spec):
    """Expand inclusive layer ranges in the v5 Small tensor inventory."""
    for key, shape in spec["shapes"].items():
        match = re.search(r"\[(\d+)-(\d+)\]", key)
        if match:
            for layer in range(int(match[1]), int(match[2]) + 1):
                yield key.replace(match[0], str(layer)), shape
        else:
            yield key, shape


def compare(key, actual, expected):
    if isinstance(actual, dict) and isinstance(expected, dict):
        for name in sorted(actual.keys() | expected.keys()):
            if name not in actual or name not in expected:
                raise ValueError(f"{key}.{name}: {'missing' if name not in actual else 'unexpected'} key")
            compare(f"{key}.{name}", actual[name], expected[name])
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{key}: expected {expected!r}, got {actual!r}")


def classify(header):
    spec = json.loads((WORK / "structure.json").read_text())
    if not isinstance(header, dict) or not isinstance(header.get("__metadata__"), dict):
        raise ValueError("__metadata__.config_json: missing checkpoint configuration")
    meta = header["__metadata__"]
    expected = dict(shapes(spec))
    for key in ("config_json", "text_encoder_config_json"):
        try:
            config = json.loads(meta[key])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{key}: missing or invalid JSON") from exc
        if key == "config_json":
            meanflow = isinstance(config, dict) and config.get("flow_parameterization") == "meanflow"
            if meanflow:
                spec[key]["flow_parameterization"] = "meanflow"
                expected.update({"delta_" + k: s for k, s in expected.items() if k.startswith("cond_module.")})
        compare(key, config, spec[key])

    # Both PDD cards retain rf_velocity. Only the wider projection identifies the heads.
    projection = header.get("out_proj.weight", {})
    shape = projection.get("shape") if isinstance(projection, dict) else None
    if not isinstance(shape, list) or len(shape) != 2 or type(shape[0]) is not int:
        raise ValueError("out_proj.weight: expected a matrix")
    heads, remainder = divmod(shape[0], 32)
    if remainder or heads < 1 or 128 % heads or (meanflow and heads != 1):
        raise ValueError(f"out_proj.weight: unsupported width {shape[0]}")
    if meanflow:
        sampler, steps = "meanflow", 4
    elif heads > 1:
        sampler, steps = "pdd", heads
    else:
        sampler, steps = "rf", 40
    if "sampler" in meta and meta["sampler"] != sampler:
        raise ValueError(f"sampler: {meta['sampler']!r} conflicts with {sampler}")
    expected["out_proj.weight"] = [32 * heads, 1280]
    expected["out_proj.bias"] = [32 * heads]
    for name in sorted((set(header) - {"__metadata__"}) | expected.keys()):
        if name not in header or name not in expected:
            raise ValueError(f"{name}: {'missing' if name not in header else 'unexpected'} tensor")
        tensor = header[name]
        if not isinstance(tensor, dict):
            raise ValueError(f"{name}: invalid tensor")
        compare(name + ".shape", tensor.get("shape"), expected[name])
        compare(name + ".dtype", tensor.get("dtype"), "I8" if name == "duration_predictor.bracket_codes" else "F32")
    return sampler, steps


def missing_files(kit, dit, sampler):
    """Names a converted folder must hold and does not."""
    names = [f"{n}.tflite" for n in ("text_encoder", "caption_encoder", "duration_predictor", "speaker_encoder",
                                     "dacvae_encoder", "dacvae_decoder_250")]
    names += [dit, "duration_layout.npz", "irodori_tts_litert.py", "LICENSE", *TOKENIZER]
    names += ["irodori_pdd.py"] if sampler == "pdd" else []
    return [n for n in names if not (kit / n).is_file()]


def verdict(rows):
    if len(rows) != 8 or any(r["characters"] <= 0 for r in rows):
        return "expected eight scored utterances"
    n = sum(r["characters"] for r in rows)
    ref = sum(r["reference_errors"] for r in rows)
    if 5 * ref > n:
        return "inconclusive: reference character error rate exceeds 20%"
    for i, row in enumerate(rows, 1):
        for key in ("reference_transcript", "litert_transcript"):
            if not any(c.isalnum() for c in row.get(key) or ""):
                return f"sentence {i}: {key} is empty"
        if not (row["reference_frames"] == row["float32_frames"] == row["litert_frames"] > 0):
            return f"sentence {i}: frame count differs"
        for key, floor in (("float32_cosine", 0.9999), ("litert_cosine", 0.99)):
            score = row[key]
            if score is None or not math.isfinite(score) or score < floor:
                return f"sentence {i}: {key} below {floor} or nonfinite"
    if 20 * (sum(r["litert_errors"] for r in rows) - ref) > n:
        return "LiteRT character errors exceed reference by more than 5% of characters"
    return None


def run(cv, args, report, api, out, files):
    def refuse(why):
        cv.refuse(report, "irodori_v5_small", why, "see docs/irodori-tts.md")

    if not args.revision:
        refuse("Irodori requires --revision")
    recipe = args.recipe if args.recipe_given else "fp16"
    if recipe not in ("fp16", "float32"):
        refuse("Irodori supports --recipe fp16 or float32")
    if args.voice or args.gate_script or args.source_check or args.reference or args.smoke:
        refuse("Irodori runs the fixed eight-sentence speech comparison")
    revision = report["revision"]
    try:
        sampler, steps = classify(read_header(args.model, revision))
    except ValueError as exc:
        refuse(str(exc))
    for name in TOKENIZER:
        if name not in files:
            refuse(f"missing {name}")
    dit = DIT[sampler]
    report["recipe"] = recipe
    report["decisions"].update(task="irodori-tts", route="irodori_v5_small", sampler=sampler,
                               steps=steps, recipe=recipe, dit_file=dit, requested_revision=args.revision)
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        return 0

    out = out.resolve()
    pins = json.loads((WORK / "sources.json").read_text())
    sources = {}

    def fetch(key, pin):
        names = list(pin["files"])
        repo, sha = pin["repo"], pin["revision"]
        path, cached = cv.download_source(report, repo, sha, names, max_workers=3)
        rows = cv.verify_source(report, api, repo, sha, path, names, cached)
        if key != "model" and {r["path"]: r["sha256"] for r in rows} != pin["files"]:
            cv.fail(f"{key}: digest differs from irodori_tts_work/sources.json", stage="fetch")
        sources[key] = dict(repo=repo, revision=sha, files=rows)
        report.setdefault("downloads", {})[key] = report["download"]
        return path

    model = fetch("model", dict(repo=args.model, revision=revision, files=[MODEL, *TOKENIZER]))
    report["source_files"] = sources["model"]["files"]
    codec = fetch("codec", pins["codec"])
    if not args.no_gate:
        whisper = fetch("whisper", pins["whisper"])
    env = {k: v for k, v in os.environ.items()
           if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "IRODORI_PDD_STEPS")}
    env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE",
               IRODORI_DIT=Path(dit).stem)
    if sampler == "pdd":
        env["IRODORI_PDD_STEPS"] = str(steps)

    def run_script(stage, script, *params):
        report["stage"] = stage
        cv.write_report(report)
        print(stage, script, *params, flush=True)
        subprocess.run(["uv", "run", "--frozen", "--project", str(WORK), "python",
                        str(WORK / script), *map(str, params)], check=True, env=env)

    with tempfile.TemporaryDirectory(dir=out) as temp:
        root = Path(temp)
        env["IRODORI_ROOT"] = temp
        (root / "model").symlink_to(model, target_is_directory=True)
        (root / "codec").symlink_to(codec, target_is_directory=True)
        src = root / "src"
        code = pins["upstream"]
        subprocess.run(["git", "clone", "-q", "--no-checkout", code["repo"], src], check=True)
        subprocess.run(["git", "-C", src, "checkout", "-q", code["revision"], "--", *code["files"]], check=True)
        for name, digest in code["files"].items():
            if cv.sha256_file(src / name) != digest:
                cv.fail(f"upstream digest mismatch: {name}", stage="fetch")

        build = root / "work/out"
        fp32 = build / "graphs"
        fp32.mkdir(parents=True)
        parts = ("text_encoder", "caption_encoder", "duration_predictor", "speaker_encoder",
                 "dacvae_encoder", "dacvae_decoder")
        for part in parts:
            run_script("convert", "export_shared_graphs.py", part)
        run_script("convert", "export_tokenizer.py")
        for bucket in (250, 750, 1500, "fp32"):
            run_script("convert", "export_dit.py", bucket)
        shutil.rmtree(build / "dit/single")
        kit = fp32
        if recipe == "fp16":
            kit = build / "fp16"
            for part in parts:
                name = part if part != "dacvae_decoder" else "dacvae_decoder_250"
                flags = ["--keep-text-factors"] if part == "text_encoder" else []
                run_script("convert", "graph_tools.py", name, *flags)
            run_script("convert", "export_dit.py", "fp16")
            shutil.copyfile(fp32 / "duration_layout.npz", kit / "duration_layout.npz")
            (build / "dit/fp16" / dit).replace(kit / dit)
            shutil.copytree(build / "tokenizer", kit / "tokenizer")
        (build / "dit/fp32" / dit).replace(fp32 / dit)
        (build / "tokenizer").replace(fp32 / "tokenizer")
        shutil.copyfile(src / "LICENSE", kit / "LICENSE")
        shutil.copyfile(WORK / "irodori_tts_litert.py", kit / "irodori_tts_litert.py")
        if sampler == "pdd":
            shutil.copyfile(WORK / "irodori_pdd.py", kit / "irodori_pdd.py")

        reason = None
        if not args.no_gate:
            evidence = root / "evidence"
            run_script("reference", "reference.py", evidence)
            run_script("gate", "compare_latents.py", fp32, evidence, "float32")
            if recipe == "fp16":
                run_script("gate", "compare_latents.py", kit, evidence, recipe)
            run_script("asr", "score_ja.py", whisper, evidence, recipe)
            rows = json.loads((evidence / "scores.json").read_text())
            reason = verdict(rows)
            (out / "check").mkdir(exist_ok=True)
            for fixture in (evidence / "check").iterdir():
                fixture.replace(out / "check" / fixture.name)
            (evidence / "check").rmdir()
            saved = Path(tempfile.mkdtemp(prefix="gate-", dir=out))
            evidence.replace(saved)
            report["gate"] = dict(passed=reason is None, reason=reason, evidence=str(saved),
                                  rows=rows, **{key: sum(r[key] for r in rows)
                                               for key in ("characters", "reference_errors", "litert_errors")})

        report["stage"] = "convert"
        cv.write_report(report)
        if missing := missing_files(kit, dit, sampler):
            cv.fail(f"the converted folder lacks {', '.join(missing)}", stage="convert")
        artifacts = {}
        for other in set(DIT.values()) - {dit}:
            (out / other).unlink(missing_ok=True)
        if sampler != "pdd":
            (out / "irodori_pdd.py").unlink(missing_ok=True)
        for path in sorted(kit.rglob("*")):
            if path.is_dir() or path.parent == kit and path.suffix == ".json":
                continue  # Export statistics are scratch files.
            dest = out / path.relative_to(kit)
            dest.parent.mkdir(exist_ok=True)
            path.replace(dest)
            artifacts[dest.name] = dict(size=dest.stat().st_size, sha256=cv.sha256_file(dest))
        scripts = [p for p in WORK.iterdir() if p.suffix in (".py", ".json", ".toml", ".lock")]
        scripts += [Path(__file__), ROOT / "tts/asr_score.py"]
        lock = dict(
            lock_version=cv.LOCK_VERSION, task="irodori-tts",
            command=cv.lock_command(args.model, revision, "tts", recipe),
            source=dict(sources["model"], codec=sources["codec"], upstream=code),
            recipe=dict(id=recipe, sampler=sampler, steps=steps,
                        scripts={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(scripts)}),
            toolchain=cv.toolchain_info(), converter=cv.converter_info(), artifacts=artifacts,
        )
        if not args.no_gate:
            lock["evaluation"] = sources["whisper"]
        lock_path = out / f"{args.model.split('/')[-1]}.lock.json"
        cv.write_json(lock_path, lock)
        report["lock"] = str(lock_path)
    report.update(stage=None, status="built" if args.no_gate else "converted_pass")
    if reason:
        report.update(status="converted_gate_failed",
                      failure=cv.failure("gate", reason, hint="inspect scores.json in the gate evidence"))
    cv.write_report(report)
    print(report["status"], out, reason or "", flush=True)
    return int(reason is not None)
