"""Build and compare the pinned Magenta RealTime codec, style and generator graphs."""

from dataclasses import dataclass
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


@dataclass(frozen=True)
class Release:
    model: str
    revision: str
    task: str
    family: str

    @property
    def lock_name(self):
        return self.model.split("/")[-1] + ".lock.json"

    @property
    def failure(self):
        return self.family + "-failed-comparison.json"


MRT3 = Release(MODEL, REVISION, TASK, "mrt3")
MRT2 = Release("google/magenta-realtime-2", "696c73aabc7e667da01503ed99fa93be70a3b97e", "mrt2-codec", "mrt2")
RELEASES = {r.model: r for r in (MRT2, MRT3)}
FAILED_COMPARISON = MRT3.failure


def selected(model, task):
    return model in RELEASES and task in (None, RELEASES[model].task)


def source_files(release, variant):
    hashes = json.loads((WORK / "source-sha256.json").read_text())
    if release == MRT2:
        hashes = {p: digest for p, digest in hashes.items() if p.startswith("resources/")}
        pins = json.loads((ROOT / "mrt2_work/source-sha256.json").read_text())
        checkpoint = f"checkpoints/{variant}.safetensors"
        hashes.update({"README.md": pins["README.md"], checkpoint: pins[checkpoint]})
    return hashes


def previous_report(out, release=MRT3):
    path = out / "convert_report.json"
    if out.is_symlink() or path.is_symlink():
        raise ValueError(f"Unexpected symbolic link at {out} or {path}")
    if not path.exists():
        return {}
    record = json.loads(path.read_text())
    if (
        not isinstance(record, dict)
        or record.get("model") != release.model
        or record.get("status") not in ("started", "accepted", "refused", "failed", "built", "converted_pass")
        or not isinstance(record.get("decisions"), dict)
        or not {"recipe", "timestamp", "output_dir", "stage"} <= record.keys()
    ):
        raise ValueError(f"Existing {path} is not a {release.family} conversion report")
    return record


def verify_ownership(out, release=MRT3):
    owned = set()
    if report := previous_report(out, release):
        owned.add("convert_report.json")
        if report.get("failed_comparison") == release.failure:
            owned.add(release.failure)
    prior = out / release.lock_name
    if prior.is_file() and not prior.is_symlink():
        record = json.loads(prior.read_text())
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("source"), dict)
            or record["source"].get("repo") != release.model
            or record.get("task") != release.task
            or not isinstance(record.get("artifacts"), dict)
        ):
            raise ValueError(f"Invalid prior {release.family} lock at {prior}")
        comparisons = record.get("comparison_files", [])
        if not isinstance(comparisons, list) or not all(isinstance(name, str) for name in comparisons):
            raise ValueError(f"Invalid comparison paths in {prior}")
        owned.update(record["artifacts"])
        owned.update(comparisons)
        owned.add(release.lock_name)
    for path in out.rglob("*"):
        name = path.relative_to(out).as_posix()
        if path.is_symlink() or name not in owned:
            raise ValueError(f"Choose a dedicated {release.family} output directory. {out} also contains {name}")


def publish(directory, out, release=MRT3):
    """Exchange complete generations on the Linux conversion host."""
    verify_ownership(out, release)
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
    release = RELEASES[args.model]
    midi = release == MRT2
    size = args.size or "small"
    variant = f"mrt2_{size}" if midi else "mrt3_base"
    variant_arg = [variant] if midi else []
    title = f"Magenta RealTime {release.family[-1]}"
    command = f"{cv.COMMAND} {release.model} --revision {release.revision}"

    if midi:
        command += f" --size {size}"

    def refuse(reason, detail):
        cv.refuse(report, f"{release.family}_{reason}", detail, command, print_report=args.check)

    if args.revision not in (None, release.revision):
        refuse("source", f"The codec route requires {release.model} at {release.revision}")
    if args.recipe == "int8":
        refuse(
            "precision",
            "The shared codec missed its int8 token limit." if midi else
            "Dynamic int8 missed 95% encoder-token agreement, including the mixed-precision retry. "
            "The generator-only trial reached 95% agreement on 0 of 20 clip and style pairs.",
        )
    if args.recipe not in ("float32", "float16"):
        refuse("precision", f"Unsupported generator precision {args.recipe}")
    if args.reference or args.check_script or args.source_check or args.smoke or args.curated:
        refuse("check", "The codec route has its own audio and style fixtures")
    report["revision"] = release.revision
    report["decisions"].update(task=release.task, route=release.family, precision=args.recipe, check_backend="cpu")
    retained_file = WORK / "generator-float16.json"
    if midi:
        report["decisions"]["size"] = size
        retained_file = ROOT / "mrt2_work" / f"{variant}-float16.json"
        if args.recipe == "float16" and not retained_file.is_file():
            refuse("precision", f"No checked float16 recipe for {variant}")
    hashes = source_files(release, variant)
    snapshot_env = release.family.upper() + "_SNAPSHOT"
    snapshot = os.environ.get(snapshot_env)
    if args.check and not snapshot:
        from huggingface_hub.constants import HF_HUB_CACHE

        snapshot = Path(HF_HUB_CACHE) / ("models--" + release.model.replace("/", "--")) / "snapshots" / release.revision
    if not snapshot:
        from huggingface_hub import snapshot_download

        try:
            snapshot = snapshot_download(
                release.model, revision=release.revision, allow_patterns=list(hashes), max_workers=1, token=False
            )
        except Exception as exc:
            cv.fail(f"Download of pinned {title} files failed: {exc}", stage="fetch")
    snapshot = Path(snapshot).expanduser().resolve()
    uncached = []
    for name, digest in hashes.items():
        path = snapshot / name
        if args.check and not os.environ.get(snapshot_env) and not path.exists():
            uncached.append(name)
        elif not path.is_file() or cv.sha256_file(path) != digest:
            refuse("source", f"Missing or different pinned file {name}")
    if args.check:
        report.update(status="accepted", stage=None)
        report["decisions"].update(verified_files=len(hashes) - len(uncached), uncached_files=uncached)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0
    try:
        verify_ownership(out, release)
    except (OSError, ValueError) as exc:
        report["stage"] = "publish"
        cv.fail(str(exc), stage="publish")
    ref = ["uv", "run", "--project", str(WORK / "source"), "--frozen", "python"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", HF_HUB_OFFLINE="1")
    # uv must resolve the reference stack independently of the converter environment.
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    if source_env := os.environ.get(release.family.upper() + "_SOURCE_ENV"):
        env["UV_PROJECT_ENVIRONMENT"] = source_env

    def execute(stage, command, result=None):
        report["stage"] = stage
        cv.write_report(report)
        print(f"{title} {stage}", flush=True)
        rc = subprocess.run(command, env=env).returncode
        if rc:
            if stage in ("compare", "generator_compare") and rc == 1:
                diagnostic = result or Path(command[-1])
                if diagnostic.is_file():
                    verify_ownership(out, release)
                    diagnostic.replace(out / release.failure)
                    report["failed_comparison"] = release.failure
                cv.fail(f"{title} fixture comparison failed", stage=stage, code=1)
            cv.fail(f"{title} {stage} exited {rc}", stage=stage)

    out = out.resolve()
    fixtures = WORK / "fixtures"
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        work = Path(temp)
        dest, check, traces = work / "artifacts", work / "check", work / "traces"
        if not args.build_only:
            execute("source_inputs", [*ref, WORK / "source_inputs.py", snapshot, fixtures])
            execute("reference", [*ref, WORK / "reference.py", snapshot, fixtures, check, *variant_arg])
        execute("trace", [*ref, WORK / "trace.py", snapshot, traces, *variant_arg])
        execute("export", [sys.executable, WORK / "build.py", snapshot, traces, dest, *variant_arg])
        if not args.build_only:
            execute(
                "inspect", [sys.executable, WORK / "inspect_graphs.py", dest, check / "gpu-inspection.json"]
            )
            comparison = check / "comparison.json"
            execute("compare", [*ref, WORK / "check.py", dest, fixtures, check, "float32", comparison])
        if traces.exists():
            shutil.rmtree(traces)
        generator_trace = work / "generator-trace"
        execute("generator_trace", [*ref, WORK / "generator_trace.py", snapshot, generator_trace, *variant_arg])
        execute(
            "generator_export",
            [sys.executable, WORK / "generator_lower.py", generator_trace, dest, args.recipe,
             *([retained_file] if midi and args.recipe == "float16" else []),
             *(["--variant", variant] if midi else [])],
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
            execute("generator_reference", [*ref, WORK / "generator_reference.py", snapshot, check, *variant_arg])
            generator_result = check / "generator-comparison.json"
            execute(
                "generator_compare",
                [*ref, WORK / "generator_check.py", dest, check, args.recipe, generator_result, *variant_arg],
                result=generator_result,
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
            *([retained_file] if not midi or args.recipe == "float16" else []),
            *([ROOT / "mrt2_work" / n for n in ("source-sha256.json", "ATTRIBUTION.md")] if midi else []),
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
        lock = dest / release.lock_name
        cv.write_lock(
            lock,
            dict(
                lock_version=cv.LOCK_VERSION,
                task=release.task,
                **({"mrt2_stage": 2, "size": size} if midi else {"mrt3_stage": 2}),
                comparison_files=sorted(
                    ["check", *("check/" + p.relative_to(check).as_posix() for p in check.rglob("*"))]
                )
                if check.exists()
                else [],
                command=cv.lock_command(release.model, release.revision, release.task, args.recipe)
                + (f" --size {size}" if midi else ""),
                source=dict(repo=release.model, revision=release.revision, files=hashes, code_revision=SOURCE),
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
            lock=str(out / release.lock_name),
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
            publish(dest, out, release)
        except (OSError, ValueError) as exc:
            report["stage"] = "publish"
            cv.fail(str(exc), stage="publish")
    print(f"{published['status']} {out}", flush=True)
    return 0
