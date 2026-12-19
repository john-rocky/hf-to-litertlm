"""Detect a nested OpenOCRv2 pair and authenticate the reference before conversion."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import hub_retry

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "openocr_work"
TASK = "ocr-detect-read"
FILES = tuple(
    f"{part}/{name}" for part in ("det", "rec_ctc") for name in ("config.json", "model.safetensors")
)
ARTIFACTS = (
    "det.tflite", "rec.tflite", "ocr.json", "characters.json", "basis.npy",
    *(f"check/{stem}.{suffix}" for stem in ("det_scene", "det_document", "rec_0", "rec_1", "rec_2")
      for suffix in ("input.npz", "reference.npy")),
)


def read_config(repo, name, revision):
    """Bound the optional read, including a recognizer's character table."""
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import get_session

    url = hf_hub_url(repo, name, revision=revision)
    with get_session().stream("GET", url, follow_redirects=True, timeout=15) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_bytes():
            data.extend(chunk)
            if len(data) > 4 * 1024**2:
                raise ValueError("oversized config")
        return data


def detect(files, read):
    if "config.json" in files or not set(FILES).issubset(files):
        return None

    def limited():
        # Stop before the first retry message for this optional read.
        raise OSError("Hub rate limit")

    try:
        with hub_retry.on_first_limit(limited):
            det = json.loads(read("det/config.json"))
            if not isinstance(det, dict) or det.get("model_type") != "openocrv2_det":
                return None
            rec = json.loads(read("rec_ctc/config.json"))
    except (Exception, hub_retry.HubRateLimit):  # An unreadable optional config keeps normal dispatch.
        return None
    if isinstance(rec, dict) and rec.get("model_type") == "openocrv2_rec" and rec.get("variant") == "ctc":
        return det, rec
    return None


def retire(out):
    """An earlier OCR lock owns only the fixed kit and its phone results."""
    locks = []
    for path in out.glob("*.lock.json"):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and (record.get("kind") == "openocrv2" or record.get("task") == TASK):
            locks.append(path)
    if locks:
        phones = [f"check/phone_{variant}_{backend}.json"
                  for variant in ("mixed", "float32") for backend in ("cpu", "gpu")]
        for path in [*(out / name for name in (*ARTIFACTS, *phones)), *locks]:
            path.unlink(missing_ok=True)


def publish(kit, out, lock):
    """Publish the staged lock last and undo partial moves on failure."""
    files = [*ARTIFACTS, lock.name]
    (out / "check").mkdir(exist_ok=True)
    for name in files:
        if (out / name).exists() or (out / name).is_symlink():
            raise FileExistsError(f"refusing to overwrite {name} without an OpenOCRv2 lock")
    moved = []
    try:
        for name in files:
            moved.append((kit / name).replace(out / name))
    except OSError:
        for path in moved:
            path.unlink(missing_ok=True)
        raise


def run(cv, args, report, api, out, configs, card=None):
    if not args.check:
        retire(out)
    sys.path.insert(0, str(ROOT))
    try:
        from openocr_work import contract
    finally:
        sys.path.pop(0)
    revision = report["revision"]
    decisions = report["decisions"]
    decisions.update(task=TASK, route="openocrv2", check_backend="cpu")
    if args.recipe != "int8" or args.no_gate or args.reference or args.check_script:
        cv.refuse(
            report,
            "openocr_options",
            "OpenOCRv2 selects precision and canvas by page comparison",
            "use the default recipe and built-in check",
        )
    report["recipe"] = "mixed"
    try:
        contract.validate(*configs)
        coverage = decisions["coverage"] = contract.coverage((card or {}).get("language"))
        blobs = {
            entry.path: entry.blob_id
            for entry in api.list_repo_tree(args.model, revision=revision)
            if entry.path in contract.CODE
        }
        contract.vet(blobs)
    except ValueError as exc:
        cv.refuse(report, "openocr_source", str(exc), "use a supported pair with reviewed modeling files")
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        return 0

    names = [*FILES, *contract.CODE]
    source, cached = cv.download_source(report, args.model, revision, names, max_workers=2)
    rows = cv.verify_source(report, api, args.model, revision, source, names, cached)
    report["source_files"] = rows
    from safetensors import SafetensorError

    try:
        for part, cfg, shapes in zip(
            ("det", "rec_ctc"), configs, (contract.detector_shapes, contract.recognizer_shapes), strict=True
        ):
            if json.loads((source / part / "config.json").read_text()) != cfg:
                raise ValueError(f"{part}/config.json changed after inspection")
            contract.check_weights(source / part, shapes(cfg))
    except (ValueError, SafetensorError) as exc:
        cv.refuse(report, "openocr_weights", str(exc), "use a complete compatible checkpoint")

    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "VIRTUAL_ENV",
            "UV_PROJECT_ENVIRONMENT",
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "PYTHONPATH",
            "PYTHONHOME",
        )
    }
    threads = str(min(6, max(1, int(env.get("OMP_NUM_THREADS", "4")))))
    env.update(
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS=threads,
        MKL_NUM_THREADS=threads,
        TOKENIZERS_PARALLELISM="false",
    )

    def execute(stage, script, *params):
        report.update(stage=stage)
        cv.write_report(report)
        print("OpenOCRv2", stage, flush=True)
        subprocess.run(
            [
                "uv",
                "run",
                "--frozen",
                "--project",
                str(WORK),
                "python",
                "-IB" if stage == "reference" else "-B",
                str(WORK / script),
                str(source),
                *map(str, params),
            ],
            check=True,
            env=env,
        )

    out = out.resolve()
    origin = dict(repo=args.model, revision=revision, files=rows)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        kit = work / "kit"
        kit.mkdir()
        contract.save(work / "source.json", origin)
        contract.save(work / "coverage.json", coverage)
        execute("reference", "reference.py", work / "reference.json")
        execute("convert", "check.py", work, kit)
        metrics = json.loads((work / "metrics.json").read_text())
        decisions.update(metrics)
        if not metrics["passed"]:
            reason = metrics["reason"]
            if metrics.get("missing_example"):
                cv.refuse(report, "openocr_examples", reason, "use a pair with nonempty examples")
            report.update(
                status="converted_check_failed",
                stage="check",
                failure=cv.failure("check", reason, hint="inspect the per-page results"),
            )
            cv.write_report(report)
            print(reason, flush=True)
            return 1
        report["recipe"] = "mixed" if metrics["precision"] == "fp16" else "float32"
        artifacts = {
            name: dict(size=(kit / name).stat().st_size, sha256=cv.sha256_file(kit / name))
            for name in ARTIFACTS
        }
        scripts = [p for p in WORK.iterdir() if p.suffix in (".py", ".toml", ".lock", ".sh")]
        scripts += [
            Path(__file__).resolve(),
            ROOT / "irodori_tts_work/phone/dit.cc",
            contract.PAGES / "pages.json",
        ]
        recipe = dict(
            id=report["recipe"],
            default=metrics["default"],
            divisors=metrics["divisors"],
            scripts={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(scripts)},
            environment=json.loads((work / "packages.json").read_text()),
            threads=int(threads),
            coverage=coverage,
            examples=metrics["examples"],
        )
        lock = out / f"{args.model.split('/')[-1]}.lock.json"
        cv.write_lock(
            kit / lock.name,
            dict(
                lock_version=cv.LOCK_VERSION,
                kind="openocrv2",
                task=TASK,
                command=shlex.join([*cv.COMMAND.split(), args.model, "--revision", revision]),
                source=origin,
                recipe=recipe,
                artifacts=artifacts,
                converter=cv.converter_info(),
                toolchain=cv.toolchain_info(),
            ),
        )
        publish(kit, out, lock)
    report.update(stage=None, artifacts=artifacts, lock=str(lock), status="converted_pass")
    cv.write_report(report)
    print(report["status"], out, flush=True)
    return 0
