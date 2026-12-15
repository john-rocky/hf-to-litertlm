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
from parler_work.contract import DESCRIPTION_MODEL, DESCRIPTION_REV, MAX_LENGTH, PINS, SHORT_LENGTH, SOURCE_COMMIT

MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
               "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json")
DESCRIPTION_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model")

INDIC = "ai4bharat/indic-parler-tts"
INDIC_SHA256 = {
    "config.json": "14b8b2352e854758fc2c6ad8bf72fb8330a8361cdcf79d7eb52a3f665e904cd2",
    "generation_config.json": "86d035c0fd9589d60fb763aad1feafeee2040fb9cf51515a0144816cec4d029d",
    "model.safetensors": "c68daecb60f80c8f1faf0a6d2e6ddd6de8e224fb19750f3e9a33bca43c552c90",
    "special_tokens_map.json": "4859e5dbde90e059988a0a2136d8df3f2773d4d2fc4c4543690028f0b2166e7f",
    "tokenizer.json": "8b5f3a5080f95e5333930b57181cd2a9bf387632bd7b277af5d4fea59acb58de",
    "tokenizer.model": "bc8fa773221597d09cfadb23a2b1bd717488a0481505469ea56d42cb044de9b5",
    "tokenizer_config.json": "47baa70cba964a32daa581a4af50b4f2c77edaa18bec2257660133ab204ca36f",
}
DESCRIPTION_SHA256 = {
    "special_tokens_map.json": "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f",
    "spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    "tokenizer.json": "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a",
    "tokenizer_config.json": "5d19985330a9123285cc583fc60616d083aa9df7435812b5d8bb3e749f435d56",
}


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


def verified_local_files(cv, report, folder, names, hashes):
    rows = []
    for name in names:
        path = folder / name
        if not path.is_file() or cv.sha256_file(path) != hashes[name]:
            cv.refuse(report, "parler_access", f"{name} missing or differs from the pinned source in {folder}",
                      "restore the pinned files listed in docs/parler-tts.md")
        rows.append(dict(path=name, size=path.stat().st_size, sha256=hashes[name],
                         lfs=name.endswith((".safetensors", ".model"))))
    return rows


def description_tokenizer(cv, report, work):
    # Pinned individual downloads also work with an offline cache, without a Hub tree lookup.
    from huggingface_hub import hf_hub_download

    folder = work / "description"
    folder.mkdir()
    for name in DESCRIPTION_FILES:
        path = hf_hub_download(DESCRIPTION_MODEL, name, revision=DESCRIPTION_REV, token=False)
        (folder / name).symlink_to(Path(path).resolve())
    rows = verified_local_files(cv, report, folder, DESCRIPTION_FILES, DESCRIPTION_SHA256)
    report["download"] = dict(verified=len(rows))
    return folder, dict(repo=DESCRIPTION_MODEL, revision=DESCRIPTION_REV, files=rows)


def run_local(cv, args, report, out):
    report["revision"] = args.revision
    if args.revision != PINS[INDIC]:
        cv.refuse(report, "parler_access", "local Parler input requires the pinned Indic revision",
                  f"use --revision {PINS[INDIC]}")
    folder = Path(args.model).resolve()
    rows = verified_local_files(cv, report, folder, MODEL_FILES, INDIC_SHA256)
    report["download"] = dict(local=True, bytes_fetched=0, verified=len(rows))
    cfg = json.loads((folder / "config.json").read_text())
    return run(cv, args, report, None, out, cfg, local_source=(folder, rows))


def run(cv, args, report, api, out, cfg, *, local_source=None):
    max_length = args.parler_max_length or MAX_LENGTH
    repo = INDIC if local_source else args.model
    revision = report["revision"]
    report["decisions"].update(task="parler-tts", route="parler_tts", max_length=max_length,
                               check_backend="cpu", precision="float32")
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
    with TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        if local_source:
            folder, rows = local_source
            source = dict(repo=repo, revision=revision, files=rows)
            model_download = report["download"]
            # Only expose verified files to from_pretrained, even with extra files in the directory.
            snapshot = work / "source"
            snapshot.mkdir()
            for filename in MODEL_FILES:
                (snapshot / filename).symlink_to(folder / filename)
            desc, desc_source = description_tokenizer(cv, report, work)
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        else:
            snapshot, source = fetch(repo, revision, MODEL_FILES)
            model_download = report.get("download", {})
            desc, desc_source = fetch(DESCRIPTION_MODEL, DESCRIPTION_REV, DESCRIPTION_FILES)
        report["download"] = {repo: model_download, DESCRIPTION_MODEL: report.get("download", {})}
        check = work / "check"
        if not args.build_only:
            stage("reference")
            subprocess.run(["uv", "run", "--project", str(WORK / "source"), "--frozen", "python",
                            str(WORK / "reference.py"), str(snapshot), str(desc), str(check), repo, str(max_length)],
                           check=True, env=env)
        stage("export")
        subprocess.run([sys.executable, str(WORK / "export.py"), str(snapshot), str(work), str(max_length)],
                       check=True, env=env)
        for tokenizer, label in ((desc, "description"), (snapshot, "prompt")):
            shutil.copyfile(tokenizer / "tokenizer.json", work / (label + "-tokenizer.json"))
        artifacts = {p.name: {"size": p.stat().st_size, "sha256": cv.sha256_file(p)}
                     for p in sorted(work.iterdir()) if p.is_file()}
        lock = work / (name + ".lock.json")
        scripts = ["scripts/parler_route.py", "pixai_work/export.py",
                   "tools/gpu_graph/gpu_graph_retrofit.py", "pixai_work/check.py",
                   *("parler_work/" + f for f in ("export.py", "contract.py", "reference.py", "speak.py",
                                                  "check.py", "source/pyproject.toml", "source/uv.lock"))]
        command = cv.lock_command(str(folder) if local_source else repo, revision, "parler-tts", args.recipe)
        cv.write_lock(lock, {"lock_version": cv.LOCK_VERSION, "task": "parler-tts",
                             "command": f"{command} --parler-max-length {max_length}",
                             "source": dict(source, description_tokenizer=desc_source),
                             "recipe": {"id": args.recipe, "quantization": "none", "max_length": max_length,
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
