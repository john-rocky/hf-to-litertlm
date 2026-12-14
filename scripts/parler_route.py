"""Pinned Parler-TTS checkpoints with an isolated Transformers source comparison."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "parler_work"
sys.path.insert(0, str(ROOT))
from parler_work.contract import DESCRIPTION_MODEL, DESCRIPTION_REV, PINS, SOURCE_COMMIT

MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
               "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json")
DESCRIPTION_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model")


def supports(config):
    return (isinstance(config, dict) and config.get("model_type") == "parler_tts"
            and config.get("architectures") == ["ParlerTTSForConditionalGeneration"])


def check_precision(cv, report, recipe):
    if recipe == "float32":
        return
    detail = ("the int8 decoder does not hold the source's tokens" if recipe in ("int8", "int8-wo")
              else "Parler-TTS supports only float32")
    cv.refuse(report, "parler_precision", detail, "see README.md#parler-tts-mini",
              print_details=False)


def run(cv, args, report, api, out, cfg):
    repo, revision = args.model, report["revision"]
    report["decisions"].update(task="parler-tts", route="parler_tts", check_backend="cpu", precision="float32")
    if args.recipe_given:
        check_precision(cv, report, args.recipe)
    args.recipe = report["recipe"] = "float32"
    if repo not in PINS or PINS[repo] != revision or not supports(cfg):
        cv.refuse(report, "parler_source", "expected a pinned ParlerTTSForConditionalGeneration checkpoint",
                  "see docs/parler-tts.md for the supported revisions")
    if args.reference or args.check_script or args.source_check or args.smoke:
        cv.refuse(report, "parler_recipe", "Parler checks five float32 clips against the source",
                  "use the default recipe and built-in comparison")
    if args.check:
        report["status"] = "accepted"
        cv.write_report(report)
        return 0
    out = out.resolve()
    name = repo.split("/")[-1]
    threads = min(8, max(1, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1")
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    env.pop("VIRTUAL_ENV", None)

    def stage(label):
        report["stage"] = label
        cv.write_report(report)
        print(f"Parler-TTS {label}", flush=True)

    def fetch(model, sha, names):
        folder, cached = cv.download_source(report, model, sha, names, max_workers=threads)
        rows = cv.verify_source(report, api, model, sha, folder, names, cached)
        return folder, {"repo": model, "revision": sha, "files": rows}

    stage("fetch")
    snapshot, source = fetch(repo, revision, MODEL_FILES)
    model_download = report.get("download", {})
    desc, desc_source = fetch(DESCRIPTION_MODEL, DESCRIPTION_REV, DESCRIPTION_FILES)
    report["download"] = {repo: model_download, DESCRIPTION_MODEL: report.get("download", {})}
    with TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        check = work / "check"
        if not args.build_only:
            stage("reference")
            subprocess.run(["uv", "run", "--project", str(WORK / "source"), "--frozen", "python",
                            str(WORK / "reference.py"), str(snapshot), str(desc), str(check), repo],
                           check=True, env=env)
        stage("export")
        subprocess.run([sys.executable, str(WORK / "export.py"), str(snapshot), str(work)], check=True, env=env)
        for folder, label in ((desc, "description"), (snapshot, "prompt")):
            shutil.copyfile(folder / "tokenizer.json", work / (label + "-tokenizer.json"))
        artifacts = {p.name: {"size": p.stat().st_size, "sha256": cv.sha256_file(p)}
                     for p in sorted(work.iterdir()) if p.is_file()}
        lock = work / (name + ".lock.json")
        scripts = ["scripts/parler_route.py", "pixai_work/export.py",
                   "tools/gpu_graph/gpu_graph_retrofit.py", "pixai_work/check.py",
                   *("parler_work/" + f for f in ("export.py", "contract.py", "reference.py", "speak.py",
                                                  "check.py", "source/pyproject.toml", "source/uv.lock"))]
        cv.write_lock(lock, {"lock_version": cv.LOCK_VERSION, "task": "parler-tts",
                             "command": cv.lock_command(repo, revision, "parler-tts", args.recipe),
                             "source": dict(source, description_tokenizer=desc_source),
                             "recipe": {"id": args.recipe, "quantization": "none",
                                        "parler_commit": SOURCE_COMMIT, "transformers": "4.46.1",
                                        "scripts": {p: cv.sha256_file(ROOT / p) for p in scripts}},
                             "toolchain": cv.toolchain_info(), "converter": cv.converter_info(),
                             "artifacts": artifacts})
        # Publish a complete build even if the numerical comparison subsequently fails.
        previous = out / lock.name
        if previous.exists():
            try:
                old_lock = json.loads(previous.read_text())
            except ValueError:
                old_lock = {}
            previous.unlink()
            if isinstance(old_lock, dict) and old_lock.get("task") == "parler-tts":
                obsolete = {"encoder-int8.tflite", "step-int8.tflite", "prompt.npy", "position.npy", "codebooks.npy"}
                for old in obsolete.intersection(old_lock.get("artifacts", {})):
                    (out / old).unlink(missing_ok=True)
        if (out / "check").is_dir():
            shutil.rmtree(out / "check")
        for file in artifacts:
            (work / file).replace(out / file)
        lock.replace(out / lock.name)
        report["lock"] = str(out / lock.name)
        passed = True
        if not args.build_only:
            check.replace(out / "check")
            stage("check")
            result = subprocess.run([sys.executable, str(WORK / "check.py"), str(out), repo, str(threads)],
                                    env=env)
            measurements = out / "check/f32.json"
            if not measurements.is_file():
                cv.fail("Parler CPU comparison exited before writing its measurements", stage="check")
            scores = json.loads(measurements.read_text())
            passed = result.returncode == 0 and scores["passed"]
            cv.write_json(out / "check/compare.json", {"f32": scores})
            report["comparison"] = str(out / "check/compare.json")
            if not passed:
                report["failure"] = cv.failure("check", "Parler-TTS float32 comparison failed",
                                               hint="read the per-pair and static results in check/compare.json")
    report.update(status=("built" if args.build_only else "converted_pass" if passed else "converted_check_failed"),
                  stage=None)
    cv.write_report(report)
    if passed:
        print(f"{report['status']} {out}", flush=True)
    else:
        print(report["failure"]["line"], file=sys.stderr)
    return 0 if passed else 1
