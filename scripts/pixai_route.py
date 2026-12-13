"""Pinned PixAI image tagger, with its own float32 pipeline as the CPU oracle."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MODEL = "pixai-labs/pixai-tagger-v1.0"
REVISION = "9fe10addf9326e292da8a85a98ea74cd91b41771"
PINNED_FILES = {
    "config.json": "f8a19b38661c37dc5fd519f2137be70f6f897972021b4ebc17b7d35a0e27b9dd",
    "preprocessor_config.json": "20451575e627950993de7b00641d5b263eceb3e7436e4ad518fea2411b60e49d",
    "tagger_pipeline.py": "3431279fdfff234f62664999fc1fe6bb20f1e8756f7435d0e165ebd4456f7fcd",
    "model.safetensors": "f29e475205cbcbc25b52a075840c7809d6215be15f45375113ba09c49bf90292",
}


def supports(cfg):
    if not isinstance(cfg, dict):
        return False
    pipelines = cfg.get("custom_pipelines")
    tagger = pipelines.get("tagger") if isinstance(pipelines, dict) else None
    return (cfg.get("model_type") == "cls_vitdet" and cfg.get("architectures") == ["ViTDetCls"]
            and isinstance(tagger, dict) and tagger.get("impl") == "tagger_pipeline.TaggerPipeline")


def pinned_local_source(folder):
    for name in ("config.json", "tagger_pipeline.py"):
        path = folder / name
        if not path.is_file():
            return False
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != PINNED_FILES[name]:
                return False
    return True


def validate_config(cfg):
    expected = {
        "img_size": 1008, "in_chans": 3, "patch_size": 14, "embed_dim": 1024,
        "depth": 32, "num_heads": 16, "global_att_blocks": [7, 15, 23, 31],
        "window_size": 24, "num_classes": 30877, "mlp_ratio": 4.625,
        "pretrain_img_size": 336, "tile_abs_pos": True, "rel_pos_blocks": [],
        "use_rope": True, "use_interp_rope": True, "retain_cls_token": False,
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"{key} must be {value}, got {cfg.get(key)!r}")
    counts = cfg["tags_split"]
    if (sum(n for _, n in counts) != cfg["num_classes"] or len(cfg["tags"]) != cfg["num_classes"]
            or any(k not in cfg["category_best_threshold"] for k, _ in counts)
            or cfg.get("tags_best_threshold") is not None):
        raise ValueError("tag vocabulary and category thresholds do not match the classifier")


def run(cv, args, report, api, out_dir, cfg, files, *, local_source=None):
    sha = report["revision"]
    report["decisions"].update(task="image-tagger", route="pixai_vitdet", check_backend="cpu")
    if sha != REVISION:
        cv.refuse(report, "tagger_source", "the source check executes the pinned PixAI pipeline",
                  f"use {MODEL} --revision {REVISION}")
    try:
        validate_config(cfg)
    except ValueError as e:
        cv.refuse(report, "tagger_config", str(e), "use the fixed 1008px ViTDetCls checkpoint")
    if args.recipe != "int8":
        cv.refuse(report, "tagger_recipe", "the tagger builds float32 and dynamic int8 together", "use --recipe int8")
    if args.check_script or args.reference:
        cv.refuse(report, "tagger_check", "the tagger checks its own pipeline references",
                  "use the built-in PixAI CPU check")
    if missing := set(PINNED_FILES).difference(files):
        cv.refuse(report, "tagger_source", f"missing {sorted(missing)}", "use the complete PixAI checkpoint")
    if args.check:
        report["status"] = "accepted"
        cv.write_report(report)
        return 0

    def stage(name):
        report["stage"] = name
        cv.write_report(report)
        print(f"image-tagger: {name}", flush=True)

    stage("fetch")
    out_dir = out_dir.resolve()
    # Keep source PyTorch, the FlatBuffer builder, quantizer and interpreter in
    # separate processes so their weight copies and native arenas do not overlap.
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    threads = min(6, available, max(1, int(os.environ.get("OMP_NUM_THREADS", 6))))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false")
    with TemporaryDirectory(dir=out_dir) as tmp:
        work = Path(tmp)
        if local_source is None:
            snapshot, cached = cv.download_source(report, MODEL, sha, PINNED_FILES)
            source_files = cv.verify_source(report, api, MODEL, sha, snapshot, PINNED_FILES, cached)
        else:
            # Execute only the four verified files, even if the local folder has extra Python modules.
            snapshot = work / "source"
            snapshot.mkdir()
            source_files = []
            for name, expected in PINNED_FILES.items():
                path = snapshot / name
                shutil.copyfile(local_source / name, path)
                digest = cv.sha256_file(path)
                if digest != expected:
                    cv.fail(f"{name} differs from the pinned PixAI source", stage="fetch")
                source_files.append(dict(path=name, size=path.stat().st_size, sha256=digest,
                                         lfs=name.endswith(".safetensors")))
        report["source_files"] = source_files
        check = work / "check"
        check.mkdir()
        if not args.build_only:
            stage("reference")
            reference = ROOT / "pixai_work/fixtures/reference.py"
            subprocess.run(["uv", "run", "--script", str(reference), str(snapshot), str(check)],
                           check=True, env=env)
        stage("export")
        fp = work / "tagger-f32.tflite"
        quant = work / "tagger-int8.tflite"
        subprocess.run([sys.executable, str(ROOT / "pixai_work/export.py"), str(snapshot), str(fp)],
                       check=True, env=env)
        stage("quantize")
        subprocess.run([sys.executable, str(ROOT / "qwen35vl_work/vision_ops.py"), str(fp), str(quant)],
                       check=True, env=env)
        shutil.copyfile(snapshot / "config.json", work / "config.json")
        artifacts = {p.name: {"size": p.stat().st_size, "sha256": cv.sha256_file(p)}
                     for p in (fp, quant, work / "config.json")}
        lock = work / "pixai-tagger-v1.0.lock.json"
        cv.write_lock(lock, {
            "lock_version": cv.LOCK_VERSION, "task": "image-tagger",
            "command": cv.lock_command(MODEL, sha, "image-tagger", args.recipe),
            "source": {"repo": MODEL, "revision": sha, "files": source_files},
            "recipe": {"id": args.recipe, "quantization": "dynamic_wi8_afp32",
                       "quantization_sha256": cv.recipe_sha256("dynamic_wi8_afp32"),
                       "scripts": {name: cv.sha256_file(ROOT / name) for name in
                                   ("pixai_work/export.py", "qwen35vl_work/vision_ops.py",
                                    "tools/gpu_graph/gpu_graph_retrofit.py")}},
            "toolchain": cv.toolchain_info(), "converter": cv.converter_info(), "artifacts": artifacts,
        })
        passed = True
        if not args.build_only:
            stage("check")
            rows = {}
            for path in (fp, quant):
                result = subprocess.run([sys.executable, str(ROOT / "pixai_work/check.py"),
                                         str(snapshot), str(check), str(path), str(threads),
                                         "int8" if path == quant else "f32", str(lock)], env=env)
                metrics = path.with_suffix(".json")
                if not metrics.is_file():
                    cv.fail(f"{path.name} comparison exited {result.returncode} before writing metrics", stage="check")
                row = json.loads(metrics.read_text())
                rows[path.name] = row
                if result.returncode or not row["passed"]:
                    passed = False
            cv.write_json(check / "compare.json", {"model": args.model, "revision": sha, "files": rows})
        comparison = out_dir / "check/compare.json"
        comparison.unlink(missing_ok=True)
        for artifact in (fp, quant, work / "config.json", lock):
            artifact.replace(out_dir / artifact.name)
        if not args.build_only:
            comparison.parent.mkdir(exist_ok=True)
            for item in check.iterdir():
                if item.name != comparison.name:
                    item.replace(comparison.parent / item.name)
            (check / comparison.name).replace(comparison)
    report["lock"] = str(out_dir / lock.name)
    report["status"] = "built"
    if not args.build_only:
        report["status"] = "converted_pass" if passed else "converted_check_failed"
        report["comparison"] = str(out_dir / "check/compare.json")
    cv.write_report(report)
    print(f"{report['status']} {out_dir}")
    return 0 if passed else 1
