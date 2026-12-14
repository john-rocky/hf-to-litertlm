"""Convert the two pinned Chronos-3 numeric forecasters."""
import os
from pathlib import Path
import json
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "chronos3_work"
PINS = {
    "amazon/chronos-3-base": (
        "82143e8cca0640097599f53020829e66423e1f20",
        "1ddbfda3e4cdd21e7c00868d15e23a2d4ae7ec2c6afef832cd487518b246322b",
        "ff8ec0605f8fa6114fa8b9a379a016babb547c7dada91c007ac9bea7643a8ccc",
    ),
    "amazon/chronos-3-large": (
        "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6",
        "5fab5218412fe4c3bc729e439eac351f3d587a855cd0f614411a0b990f59a818",
        "a99ca9fd8fa07d3ad629a41cd4b462db98ba8142e3514820bb35621f3c1a580a",
    ),
}
# Byte-identical exports for the pinned snapshots. An existing output can be
# checked again without rebuilding a multi-gigabyte graph.
GRAPH_SHA256 = {
    "amazon/chronos-3-base": {
        "f32": "82f2c9fd6c71fd6fe9381892ccbec3b8921325bf4a8b21e4524638074b5d689e",
        "int8": "3601fcbcbcca3a940347f2cc94e5faf1ba63fdc34793c80f582009c623531489",
    },
    "amazon/chronos-3-large": {
        "f32": "ff4e8c6c0fb73edc3511e27f3d4d05d4b2aab7d1a1cf4687241c38323b99be5d",
        "int8-block": "6f3f99e79dd8e0b5528dd7b8f184316227c5d1f197fe6c15eb2ef05fd040060c",
    },
}
GRAPH_FILES = {"f32": "forecast-f32.tflite", "int8": "forecast-int8.tflite", "int8-block": "forecast-int8.tflite"}
FILES = ("config.json", "model.safetensors")
SCRIPTS = (
    "scripts/chronos3_route.py", "chronos3_work/export.py", "chronos3_work/forecast.py",
    "chronos3_work/check.py", "chronos3_work/fixtures/reference.py", "chronos3_work/fixtures/series.csv",
    "pixai_work/export.py", "pixai_work/check.py", "tools/gpu_graph/gpu_graph_retrofit.py",
    "tools/gpu_graph/fc_int8.py",
)


def pinned_command(model):
    name = model.rsplit("/", 1)[-1]
    repo = f"amazon/{name}"
    if repo not in PINS:
        repo = "amazon/chronos-3-base"
    return f"use uv run python scripts/convert.py {repo} --revision {PINS[repo][0]}"


def supports(cfg):
    return (isinstance(cfg, dict) and cfg.get("model_type") == "chronos3"
            and cfg.get("architectures") == ["Chronos3Model"])


def run(cv, args, report, api, out_dir, files):
    model, revision = args.model, report["revision"]
    report["decisions"].update(task="forecast", route="chronos3", check_backend="cpu")
    if model not in PINS or PINS[model][0] != revision:
        cv.refuse(report, "forecast_source", "the checkpoint has no pinned Chronos-3 reference",
                  pinned_command(model))
    variants = GRAPH_SHA256[model]
    if args.recipe != "int8":
        cv.refuse(report, "forecast_recipe", "Chronos-3 builds float32 and dynamic int8 together", "use --recipe int8")
    if args.reference or args.check_script or args.source_check or args.smoke:
        cv.refuse(report, "forecast_check", "Chronos-3 uses its six numeric references", "use the built-in CPU check")
    if set(FILES).difference(files):
        cv.refuse(report, "forecast_source", "missing configuration or checkpoint", "use the complete pinned snapshot")
    if args.check:
        report["status"] = "accepted"
        cv.write_report(report)
        return 0

    def stage(name):
        report["stage"] = name
        cv.write_report(report)
        print(f"forecast: {name}", flush=True)

    stage("fetch")
    snapshot, cached = cv.download_source(report, model, revision, FILES)
    rows = cv.verify_source(report, api, model, revision, snapshot, FILES, cached)
    if {r["path"]: r["sha256"] for r in rows} != dict(zip(FILES, PINS[model][1:], strict=True)):
        cv.fail("configuration or weights differ from the pinned Chronos-3 files", stage="fetch")
    report["source_files"] = rows
    out_dir = out_dir.resolve()
    name = model.split("/")[-1]
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    threads = min(8, ncpu, max(1, int(os.environ.get("OMP_NUM_THREADS", 8))))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    passed = True
    with TemporaryDirectory(dir=out_dir) as scratch:
        work = Path(scratch)
        check = work / "check"
        if not args.build_only:
            stage("reference")
            subprocess.run(["uv", "run", "--script", str(WORK / "fixtures/reference.py"), str(snapshot), str(check)],
                           env=env, check=True)
        artifacts = {}
        for variant, digest in variants.items():
            path = work / GRAPH_FILES[variant]
            existing = out_dir / path.name
            if existing.is_file() and cv.sha256_file(existing) == digest:
                stage(f"reuse {path.name}")
                try:
                    os.link(existing, path)
                except OSError:
                    shutil.copyfile(existing, path)
            else:
                stage("export" if variant == "f32" else "quantize")
                subprocess.run([sys.executable, str(WORK / "export.py"), str(snapshot), str(path), variant],
                               env=env, check=True)
                digest = cv.sha256_file(path)
            artifacts[path.name] = dict(size=path.stat().st_size, sha256=digest)
        lock = work / f"{name}.lock.json"
        manifest = {
            "lock_version": cv.LOCK_VERSION, "task": "forecast",
            "command": cv.lock_command(model, revision, "forecast", args.recipe),
            "source": dict(repo=model, revision=revision, files=rows),
            "recipe": dict(id=args.recipe, graphs={GRAPH_FILES[v]: v for v in variants},
                           quantization="dynamic per-output-channel int8",
                           reference_package="chronos-forecasting==3.0.0",
                           scripts={s: cv.sha256_file(ROOT / s) for s in SCRIPTS}),
            "toolchain": cv.toolchain_info(), "converter": cv.converter_info(), "artifacts": artifacts,
        }
        cv.write_lock(lock, manifest)
        if not args.build_only:
            stage("check")
            results = {}
            for variant in variants:
                result = subprocess.run([sys.executable, str(WORK / "check.py"), str(lock), variant, str(threads)],
                                        env=env)
                metrics = check / f"{variant}.json"
                if not metrics.is_file():
                    cv.fail(f"{variant} comparison exited {result.returncode} before writing metrics", stage="check")
                results[variant] = json.loads(metrics.read_text())
                passed = passed and result.returncode == 0 and results[variant]["passed"]
            comparison = check / "compare.json"
            cv.write_json(comparison, dict(model=model, revision=revision, files=results, passed=passed))
            manifest["check"] = dict(
                backend="CPU", source_threads=[1, 8], litert_threads=threads,
                criteria=results["f32"]["criteria"],
                fixtures={k: {"horizon": v["horizon"], "mase_period": v["period"]}
                          for k, v in results["f32"]["series"].items()},
                means={k: v["mean"] for k, v in results.items()},
                comparison="check/compare.json", sha256=cv.sha256_file(comparison), passed=passed,
            )
            cv.write_lock(lock, manifest)
        # Retire the previous check and lock before publishing the new graph pair.
        old_check = out_dir / "check"
        (out_dir / lock.name).unlink(missing_ok=True)
        if old_check.exists():
            old_check.replace(work / "old-check")
        for filename in artifacts:
            (work / filename).replace(out_dir / filename)
        if check.exists():
            check.replace(old_check)
        lock.replace(out_dir / lock.name)
    report["lock"] = str(out_dir / lock.name)
    report["status"] = "built"
    if not args.build_only:
        report["comparison"] = str(out_dir / "check/compare.json")
        report["status"] = "converted_pass" if passed else "converted_check_failed"
    cv.write_report(report)
    print(report["status"], out_dir)
    return 0 if passed else 1
