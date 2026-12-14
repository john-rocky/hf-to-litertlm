"""Build and compare the pinned Magenta RealTime 3 codec, style and generator graphs."""

import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "mrt3_work"
MODEL = "google/magenta-realtime-3"
REVISION = "d432ee581d834114ee99e1b11cca1b1d91f5b61b"
SOURCE = "2adbefaa4d312f8f795deb201d239560e58370eb"
TASK = "mrt3-codec"
LOCK_NAME = "magenta-realtime-3.lock.json"


def selected(model, task):
    return model == MODEL and task in (None, TASK)


FAILED_COMPARISON = "mrt3-failed-comparison.json"


def previous_report(out):
    path = out / "convert_report.json"
    if out.is_symlink() or path.is_symlink():
        raise ValueError(f"Unexpected symbolic link at {out} or {path}")
    if not path.exists():
        return {}
    record = json.loads(path.read_text())
    if (
        not isinstance(record, dict)
        or record.get("model") != MODEL
        or record.get("status") not in ("started", "accepted", "refused", "failed", "built", "converted_pass")
        or not isinstance(record.get("decisions"), dict)
        or not {"recipe", "timestamp", "output_dir", "stage"} <= record.keys()
    ):
        raise ValueError(f"Existing {path} is not an MRT3 conversion report")
    return record


def verify_ownership(out):
    owned = set()
    if report := previous_report(out):
        owned.add("convert_report.json")
        if report.get("failed_comparison") == FAILED_COMPARISON:
            owned.add(FAILED_COMPARISON)
    prior = out / LOCK_NAME
    if prior.is_file() and not prior.is_symlink():
        record = json.loads(prior.read_text())
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("source"), dict)
            or record["source"].get("repo") != MODEL
            or record.get("task") != TASK
            or not isinstance(record.get("artifacts"), dict)
        ):
            raise ValueError(f"Invalid prior MRT3 lock at {prior}")
        comparisons = record.get("comparison_files", [])
        if not isinstance(comparisons, list) or not all(isinstance(name, str) for name in comparisons):
            raise ValueError(f"Invalid comparison paths in {prior}")
        owned.update(record["artifacts"])
        owned.update(comparisons)
        owned.add(LOCK_NAME)
    for path in out.rglob("*"):
        name = path.relative_to(out).as_posix()
        if path.is_symlink() or name not in owned:
            raise ValueError(f"Choose a dedicated MRT3 output directory. {out} also contains {name}")


def publish(directory, out):
    """Exchange complete generations on the Linux conversion host."""
    verify_ownership(out)
    # os.replace cannot replace a nonempty directory. Both generations reside
    # on the same filesystem; a failed exchange leaves the old one intact.
    exchange = ctypes.CDLL(None, use_errno=True).renameat2
    exchange.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    at_fdcwd, rename_exchange = -100, 2
    if exchange(at_fdcwd, os.fsencode(directory), at_fdcwd, os.fsencode(out), rename_exchange):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno), str(out))


def read_generator_result(path):
    # JSON objects normally discard earlier occurrences of duplicate keys.
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("Duplicate name in generator comparison")
        return result

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from mrt3_work.host import CLIPS, PROMPTS

    result = json.loads(path.read_text(), object_pairs_hook=unique)
    rows = result.get("generator")
    if not isinstance(rows, dict) or len(rows) != 4 or rows.keys() != set(CLIPS):
        raise ValueError("Expected the four distinct generator clips")
    for prompts in rows.values():
        if not isinstance(prompts, dict) or len(prompts) != 5 or prompts.keys() != {*PROMPTS, "vibeace.wav"}:
            raise ValueError("Expected all five distinct generator prompts per clip")
        if not all(isinstance(row, dict) and row.get("pass") is True for row in prompts.values()):
            raise ValueError("Failed generator pair")
    return result


def run(cv, args, report, out):
    command = f"{cv.COMMAND} {MODEL} --revision {REVISION}"

    def refuse(reason, detail):
        cv.refuse(report, reason, detail, command, print_report=args.check)

    if args.model != MODEL or args.revision not in (None, REVISION):
        refuse("mrt3_source", f"The codec route requires {MODEL} at {REVISION}")
    if args.recipe == "int8":
        refuse(
            "mrt3_precision",
            "Dynamic int8 missed 95% encoder-token agreement, including the mixed-precision retry. "
            "The generator-only trial reached 95% agreement on 0 of 20 clip and style pairs.",
        )
    if args.recipe not in ("float32", "float16"):
        refuse("mrt3_precision", f"Unsupported generator precision {args.recipe}")
    if args.reference or args.check_script or args.source_check or args.smoke or args.curated:
        refuse("mrt3_check", "The codec route has its own audio and style fixtures")
    report["revision"] = REVISION
    report["decisions"].update(task=TASK, route="mrt3", precision=args.recipe, check_backend="cpu")
    hashes = json.loads((WORK / "source-sha256.json").read_text())
    snapshot = os.environ.get("MRT3_SNAPSHOT")
    if args.check and not snapshot:
        from huggingface_hub.constants import HF_HUB_CACHE

        snapshot = Path(HF_HUB_CACHE) / "models--google--magenta-realtime-3" / "snapshots" / REVISION
    if not snapshot:
        from huggingface_hub import snapshot_download

        try:
            snapshot = snapshot_download(
                MODEL, revision=REVISION, allow_patterns=list(hashes), max_workers=1, token=False
            )
        except Exception as exc:
            cv.fail(f"Download of pinned MRT3 files failed: {exc}", stage="fetch")
    snapshot = Path(snapshot).expanduser().resolve()
    uncached = []
    for name, digest in hashes.items():
        path = snapshot / name
        if args.check and not os.environ.get("MRT3_SNAPSHOT") and not path.exists():
            uncached.append(name)
        elif not path.is_file() or cv.sha256_file(path) != digest:
            refuse("mrt3_source", f"Missing or different pinned file {name}")
    if args.check:
        report.update(status="accepted", stage=None)
        report["decisions"].update(verified_files=len(hashes) - len(uncached), uncached_files=uncached)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0
    try:
        verify_ownership(out)
    except (OSError, ValueError) as exc:
        report["stage"] = "publish"
        cv.fail(str(exc), stage="publish")
    ref = ["uv", "run", "--project", str(WORK / "source"), "--frozen", "python"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", HF_HUB_OFFLINE="1")
    # uv must resolve the reference stack independently of the converter environment.
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    if os.environ.get("MRT3_SOURCE_ENV"):
        env["UV_PROJECT_ENVIRONMENT"] = os.environ["MRT3_SOURCE_ENV"]

    def execute(stage, command):
        report["stage"] = stage
        cv.write_report(report)
        print(f"Magenta RealTime 3 {stage}", flush=True)
        rc = subprocess.run(command, env=env).returncode
        if rc:
            if stage in ("compare", "generator_compare") and rc == 1:
                if Path(command[-1]).is_file():
                    verify_ownership(out)
                    Path(command[-1]).replace(out / FAILED_COMPARISON)
                    report["failed_comparison"] = FAILED_COMPARISON
                cv.fail("Magenta RealTime 3 fixture comparison failed", stage=stage, code=1)
            cv.fail(f"Magenta RealTime 3 {stage} exited {rc}", stage=stage)

    out = out.resolve()
    fixtures = WORK / "fixtures"
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        work = Path(temp)
        dest, check, traces = work / "artifacts", work / "check", work / "traces"
        if not args.build_only:
            execute("source_inputs", [*ref, WORK / "source_inputs.py", snapshot, fixtures])
            execute("reference", [*ref, WORK / "reference.py", snapshot, fixtures, check])
        execute("trace", [*ref, WORK / "trace.py", snapshot, traces])
        execute("export", [sys.executable, WORK / "build.py", snapshot, traces, dest])
        if not args.build_only:
            execute(
                "inspect", [sys.executable, WORK / "inspect_graphs.py", dest, check / "gpu-inspection.json"]
            )
            comparison = check / "comparison.json"
            execute("compare", [*ref, WORK / "check.py", dest, fixtures, check, "float32", comparison])
        if traces.exists():
            shutil.rmtree(traces)
        generator_trace = work / "generator-trace"
        execute("generator_trace", [*ref, WORK / "generator_trace.py", snapshot, generator_trace])
        execute(
            "generator_export",
            [sys.executable, WORK / "generator_lower.py", generator_trace, dest, args.recipe],
        )
        if generator_trace.exists():
            shutil.rmtree(generator_trace)
        if not args.build_only:
            execute(
                "generator_inspect",
                [
                    sys.executable,
                    WORK / "inspect_graphs.py",
                    dest / "generator.tflite",
                    check / "generator-gpu-inspection.json",
                ],
            )
            execute("generator_reference", [*ref, WORK / "generator_reference.py", snapshot, check])
            generator_result = check / "generator-comparison.json"
            execute(
                "generator_compare",
                [*ref, WORK / "generator_check.py", dest, check, args.recipe, generator_result],
            )
            combined = json.loads(comparison.read_text())
            try:
                combined.update(read_generator_result(generator_result))
            except (ValueError, TypeError, AttributeError, OSError) as exc:
                cv.fail(str(exc), stage="generator_compare", code=1)
            comparison.write_text(json.dumps(combined, allow_nan=False, indent=2) + "\n")
        files = {
            p.name: dict(size=p.stat().st_size, sha256=cv.sha256_file(p)) for p in sorted(dest.iterdir())
        }
        scripts = [
            *WORK.glob("*.py"),
            WORK / "source/pyproject.toml",
            WORK / "source/uv.lock",
            WORK / "source-sha256.json",
            WORK / "generator-float16.json",
            WORK / "LICENSE",
            WORK / "ATTRIBUTION.md",
            fixtures / "sources.json",
            *(
                fixtures / (rec["name"] + ".wav")
                for rec in json.loads((fixtures / "sources.json").read_text())
            ),
        ]
        scripts.extend(
            ROOT / p
            for p in (
                "scripts/mrt3_route.py",
                "pixai_work/export.py",
                "pixai_work/check.py",
                "scripts/check_gpu_graph.py",
                "scripts/gpu_recipe.py",
                "tools/gpu_graph/gpu_graph_retrofit.py",
            )
        )
        lock = dest / LOCK_NAME
        cv.write_lock(
            lock,
            dict(
                lock_version=cv.LOCK_VERSION,
                task=TASK,
                mrt3_stage=2,
                comparison_files=sorted(
                    ["check", *("check/" + p.relative_to(check).as_posix() for p in check.rglob("*"))]
                )
                if check.exists()
                else [],
                command=cv.lock_command(MODEL, REVISION, TASK, args.recipe),
                source=dict(repo=MODEL, revision=REVISION, files=hashes, code_revision=SOURCE),
                recipe=dict(
                    id=args.recipe,
                    scripts={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(scripts)},
                ),
                toolchain=cv.toolchain_info(),
                converter=cv.converter_info(),
                artifacts=files,
            ),
        )
        if check.exists():
            check.rename(dest / "check")
        published = dict(
            report,
            lock=str(out / LOCK_NAME),
            status="built" if args.build_only else "converted_pass",
            stage=None,
        )
        if not args.build_only:
            published["comparison"] = str(out / "check/comparison.json")
            published["sampling"] = combined.get("sampling")
            published["conditioning"] = combined.get("conditioning")
            published["parity"] = combined.get("scope")
        published.pop("failed_comparison", None)
        (dest / "convert_report.json").write_text(json.dumps(published, indent=2) + "\n")
        try:
            publish(dest, out)
        except (OSError, ValueError) as exc:
            report["stage"] = "publish"
            cv.fail(str(exc), stage="publish")
    print(f"{published['status']} {out}", flush=True)
    return 0
