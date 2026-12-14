"""Build and compare the pinned Magenta RealTime 3 codec and style graphs."""

import ctypes
import json
import os
from pathlib import Path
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


def publish(directory, out):
    """Exchange complete generations on the Linux conversion host."""
    owned = {p.name for p in directory.iterdir()} | {"check", "mrt3-failed-comparison.json"}
    unrelated = sorted(p.name for p in out.iterdir() if p.name not in owned)
    if unrelated:
        raise ValueError(f"Choose a dedicated codec output directory. {out} also contains {unrelated[0]}")
    # os.replace cannot replace a nonempty directory. Both generations reside
    # on the same filesystem; a failed exchange leaves the old one intact.
    exchange = ctypes.CDLL(None, use_errno=True).renameat2
    exchange.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    at_fdcwd, rename_exchange = -100, 2
    if exchange(at_fdcwd, os.fsencode(directory), at_fdcwd, os.fsencode(out), rename_exchange):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno), str(out))


def run(cv, args, report, out):
    command = f"{cv.COMMAND} {MODEL} --revision {REVISION}"

    def refuse(reason, detail):
        cv.refuse(report, reason, detail, command, print_report=args.check)

    if args.model != MODEL or args.revision not in (None, REVISION):
        refuse("mrt3_source", f"The codec route requires {MODEL} at {REVISION}")
    if args.recipe == "int8":
        refuse(
            "mrt3_precision",
            "Dynamic int8 missed 95% encoder-token agreement, including the mixed-precision retry",
        )
    if args.recipe != "float32":
        refuse("mrt3_precision", f"Unsupported codec precision {args.recipe}")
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

        snapshot = snapshot_download(
            MODEL, revision=REVISION, allow_patterns=list(hashes), max_workers=1, token=False
        )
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
            if stage == "compare" and Path(command[-1]).is_file():
                Path(command[-1]).replace(out / "mrt3-failed-comparison.json")
                cv.fail("Magenta RealTime 3 fixture comparison failed", stage="compare", code=1)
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
            execute("compare", [*ref, WORK / "check.py", dest, fixtures, check, args.recipe, comparison])
        files = {
            p.name: dict(size=p.stat().st_size, sha256=cv.sha256_file(p)) for p in sorted(dest.iterdir())
        }
        scripts = [
            *WORK.glob("*.py"),
            WORK / "source/pyproject.toml",
            WORK / "source/uv.lock",
            WORK / "source-sha256.json",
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
        (dest / "convert_report.json").write_text(json.dumps(published, indent=2) + "\n")
        try:
            publish(dest, out)
        except (OSError, ValueError) as exc:
            cv.fail(str(exc), stage="publish")
    print(f"{published['status']} {out}", flush=True)
    return 0
