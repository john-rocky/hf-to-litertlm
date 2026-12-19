"""NeMo FastConformer + KDA prediction + TDT. Load model code only in the locked worker."""
import json
import lzma
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
import zlib

import yaml

import asr_route

ROOT = asr_route.REPO_ROOT
WORK = ROOT / "haas_work"
ROUTE = "haas_kda_tdt"
PIN = "b4c7a4febb51c91ca8ec9d11e1851ae61022866c"

sys.path.insert(0, str(ROOT))
from haas_work import archive  # noqa: E402


def is_kda(path):
    """Inspect only the decoder in the verified archive. Leave NeMo errors to its reader."""
    # Read the target without constructing YAML values or expanding merges.
    def field(node, key):
        if isinstance(node, yaml.MappingNode):
            for k, value in reversed(node.value):
                if k.value == key:
                    return value
        return None

    try:
        with tarfile.open(path) as tar:
            configs = [m for m in tar if m.isfile() and Path(m.name).name == "model_config.yaml"]
            if len(configs) != 1:
                return False
            cfg = yaml.compose(tar.extractfile(configs[0]), Loader=yaml.SafeLoader)
    except (OSError, EOFError, tarfile.TarError, zlib.error, lzma.LZMAError,
            yaml.YAMLError, ValueError, RecursionError, OverflowError):
        return False
    target = field(field(cfg, "decoder"), "_target_")
    return isinstance(target, yaml.ScalarNode) and target.value == archive.KDA


def stage(cv, report, name):
    report["stage"] = name
    cv.write_report(report)


def original(cv, report, work, plan):
    from huggingface_hub import hf_hub_download

    stage(cv, report, "fetch")
    path = hf_hub_download(plan["repo"], plan["file"], repo_type="dataset", revision=plan["revision"], token=False)
    stage(cv, report, "reference")
    env = dict(asr_route.side_env_vars(), TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
               HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", WANDB_DISABLED="true")
    env.pop("PYTHONPATH", None)
    env.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
    project = WORK / "reference"
    cmd = [os.environ.get("UV", "uv"), "run", "--frozen", "--project", project,
           "python", "-u", project / "original.py", work, path, plan["sha256"]]
    if subprocess.call(cmd, cwd=ROOT, env=env):
        cv.fail("pinned Haas-ASR reference failed", stage="reference")
    (work / "reference.nemo").unlink()


def compare(cv, report, work, out, weights, options, variant, plan):
    import numpy as np
    from haas_work import build, check, gate

    original(cv, report, work, plan)
    clips = json.loads((work / "clips.json").read_text())
    if len(clips) != 68 + 2 * options["speaker"]:
        cv.fail("incomplete FLEURS or control plan", stage="gate")
    folder = out / "check"
    folder.mkdir(exist_ok=True)
    shutil.copyfile(WORK / "NOTICE.txt", folder / "NOTICE.txt")
    data = dict(limits=gate.LIMITS, dataset=plan, clips=clips, comparisons={}, passed=False)
    phone = [r["id"] for r in clips if r["window"] == 10 and r["sources"] and r["reference"]][:10]
    data["phone"] = phone
    test = ["f32", "fp16"] + (["int8"] if variant == "int8" else [])
    if len(set(phone)) != 10:
        cv.fail("missing fixed phone clips", stage="gate")
    for precision in test:
        stage(cv, report, "convert")
        build.decoder(work, weights, precision)
        buckets = []
        for seconds in (10, 30):
            stage(cv, report, "convert")
            path = build.encoder(work, weights, precision, seconds)
            stage(cv, report, "gate")
            cmd = [sys.executable, "-u", "-m", "haas_work.check", work, precision, str(seconds)]
            if subprocess.call(cmd, cwd=ROOT):
                cv.fail(f"LiteRT check failed for {precision} {seconds}s", stage="gate")
            buckets.append(json.loads((work / f"{precision}{seconds}.json").read_text()))
            if precision != variant:
                path.unlink()
        for mode in options["modes"]:
            rows = [r for bucket in buckets for r in bucket["rows"][mode]]
            result = check.score(rows, clips, options["speaker"], buckets[0]["neutral"])
            result.update(voiceprint_cosine=buckets[0]["voiceprint_cosine"])
            data["comparisons"][f"{precision}/{mode}"] = dict(summary=result, rows=rows)
            print(precision, mode, result, flush=True)
            if precision == variant and mode == options["modes"][0]:
                ids = {r["id"]: r["litert_ids"] for r in rows}
                for key in phone:
                    shutil.copyfile(work / (key + ".npy"), folder / f"{key}.input.npy")
                    np.save(folder / f"{key}.reference.npy", np.array(ids[key], dtype="i"))
        if precision != variant:
            (work / f"decoder_{precision}.tflite").unlink()
        summaries = {k: v["summary"] for k, v in data["comparisons"].items()}
        data["passed"] = precision == test[-1] and all(s["passed"] for s in summaries.values())
        (folder / "comparison.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return {"pass": data["passed"], "limits": gate.LIMITS, "results": summaries}


def run(cv, args, report, info, api, out, files, path, verified):
    from haas_work import build, gate
    from qwen3_asr_route import FLEURS, fleurs_config

    card = getattr(info, "card_data", None) or {}
    sha = report["revision"]
    variant = args.recipe if args.recipe_given else "fp16"
    report.update(recipe=variant)
    decisions = report["decisions"]
    decisions.update(task="asr", route=ROUTE, source_format="nemo", license=card.get("license"),
                     runtime="LiteRT CPU", limits=gate.LIMITS, reference_commit=PIN)
    if variant not in build.PRECISIONS or args.smoke or args.source_check or args.reference or args.gate_script:
        cv.refuse(report, "haas_options", "requires the complete paired gate and default fp16 or explicit int8",
                  "use the default command")
    if extra := archive.converted(files - {path.name}):
        cv.refuse(report, "haas_converted", f"converted or additional model file: {extra}",
                  "use an original NeMo checkpoint")
    lang = fleurs_config(card)
    if lang not in (None, "ja_jp") or (lang is None and card.get("language")):
        cv.refuse(report, "haas_language", "this gate needs Japanese FLEURS", "use a Japanese checkpoint")
    plan = dict(repo=FLEURS["repo"], revision=FLEURS["revision"], sha256=FLEURS["sha256"]["ja_jp"],
                file="parquet-data/ja_jp/test-00000-of-00001.parquet")
    decisions.update(fleurs=plan, phone_graphs=["mel10_f32.tflite", f"encoder10_{variant}.tflite",
                                               f"decoder_{variant}.tflite"])
    # An int8 artifact is never released without the full comparison, including on replay.
    skip = args.no_gate and variant != "int8"
    stage(cv, report, "convert")
    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        try:
            options, tokenizer, weights = archive.read(path, None if skip else work / "reference.nemo")
        except (ValueError, RuntimeError, TypeError, KeyError, tarfile.TarError) as exc:
            cv.refuse(report, "haas_layout", str(exc), "use a complete, unquantized KDA checkpoint")
        decisions.update(options)
        extras = sorted(files & {"LICENSE", "LICENSE.txt", "NOTICE", "NOTICE.txt", "README.md"})
        if extras:
            stage(cv, report, "fetch")
            previous = report["download"]
            snap, cached = cv.download_source(report, args.model, sha, extras)
            verified.extend(cv.verify_source(report, api, args.model, sha, snap, extras, cached))
            for key, value in previous.items():
                report["download"][key] += value
            for name in extras:
                shutil.copyfile(snap / name, work / ("SOURCE_" + name))
        stage(cv, report, "convert")
        start = time.monotonic()
        build.shared(work, options, weights, tokenizer, variant)
        summary = None
        if skip:
            build.decoder(work, weights, variant)
            for seconds in (10, 30):
                build.encoder(work, weights, variant, seconds)
        else:
            report["comparison"] = str(out / "check/comparison.json")
            summary = compare(cv, report, work, out, weights, options, variant, plan)
            summary["comparison_sha256"] = cv.sha256_file(report["comparison"])
            report["gate"] = summary
            if not summary["pass"] and variant == "int8":
                report["elapsed_seconds"] = round(time.monotonic()-start, 2)
                return failed(cv, report)
        report["elapsed_seconds"] = round(time.monotonic()-start, 2)
        artifacts = {}
        for file in sorted(work.iterdir()):
            if file.suffix in (".tflite", ".model", ".f32", ".txt") or file.name.startswith("SOURCE_") or file.name in (
                "runner.json", "transcribe.py"
            ):
                artifacts[file.name] = dict(size=file.stat().st_size, sha256=cv.sha256_file(file))
                file.replace(out / file.name)
        scripts = [Path(__file__), ROOT / "scripts/asr_route.py", ROOT / "scripts/paired_asr.py", ROOT / "asr/fleurs_test.json",
                   ROOT / "asr/smoke.py", *WORK.glob("*"), *(WORK / "reference").glob("*")]
        recipe = dict(id=variant, reference=PIN, fleurs=plan, scripts={
            p.relative_to(ROOT).as_posix(): cv.sha256_file(p) for p in sorted(scripts) if p.is_file()})
        command = [*cv.COMMAND.split(), args.model, "--revision", sha, "--task", "asr"]
        if variant != "fp16":
            command.extend(["--recipe", args.recipe])
        lock = out / (args.model.split("/")[-1] + ".lock.json")
        toolchain = cv.toolchain_info()
        report["toolchain"] = {k: toolchain[k] for k in ("id", "python", "pinned_env", "uv_lock_sha256")}
        cv.write_lock(lock, dict(lock_version=cv.LOCK_VERSION, kind=ROUTE, task="asr", command=shlex.join(command),
                                 source=dict(repo=args.model, revision=sha, files=verified), recipe=recipe,
                                 toolchain=toolchain, converter=cv.converter_info(),
                                 artifacts=artifacts, gate=summary))
        report.update(lock=str(lock), artifacts=artifacts)
        if summary:
            report["check"] = dict(engine="LiteRT", backend="cpu", **{"pass": summary["pass"]})
        if summary and not summary["pass"]:
            return failed(cv, report)
    report.update(stage=None, status="built" if skip else "converted_pass")
    cv.write_report(report)
    print(f"{report['status']} {out}")
    return 0


def failed(cv, report):
    report.update(status="converted_gate_failed", stage="gate",
                  failure=cv.failure("gate", "Haas paired comparison failed",
                                     hint="read check/comparison.json", **cv.failure_fields()))
    cv.write_report(report)
    print(report["failure"]["line"], file=sys.stderr)
    return 1
