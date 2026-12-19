"""One-command PyanNet and self-contained SpeakerDiarization conversion."""

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "diarization_work"
REFERENCE = WORK / "reference"
TASK = "diarization"


def dispatch(cv, args, report, out, files, info=None):
    if args.task is not None or "config.json" in files or "adapter_config.json" in files:
        return
    local = info is None
    library = getattr(info, "library_name", None)
    labels = {"pyannote-audio", "pyannote.audio"}
    if not library and labels.intersection(getattr(info, "tags", None) or ()):
        library = "pyannote-audio"
    checkpoints = [f for f in files if "/" not in f and f.endswith(".ckpt")]
    if "config.yaml" not in files and not checkpoints:
        return
    if not local and library not in labels and "plda/plda.npz" not in files:
        return
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from diarization_work import source
    from huggingface_hub import hf_hub_download, HfApi

    # A generic YAML/bin pair and Lightning filenames also occur outside
    # pyannote. Only the complete bundled tree is distinctive on its own.
    bundle = set(source.PIPE_FILES) <= files
    if not checkpoints and "pytorch_model.bin" not in files and not bundle:
        return
    if not local and library not in labels and not bundle:
        return
    repo = args.model
    revision = report["revision"] or args.revision or "local"

    def fetch(name):
        if local:
            return Path(repo) / name
        return Path(hf_hub_download(repo, name, revision=revision, token=False))

    def text(name):
        return fetch(name).read_text() if name in files else ""

    try:
        if local and checkpoints and not bundle and "pytorch_model.bin" not in files:
            if len(checkpoints) != 1 or not source.has_metadata(fetch(checkpoints[0])):
                return
            library = "pyannote-audio"
        plan = source.parse(files, text("config.yaml"), library)
        if plan is None:
            return
    except ValueError as exc:
        report["decisions"].update(task=TASK, route="pyannote_diarization")
        cv.refuse(report, "pyannote_layout", str(exc), "see docs/diarization.md")
    report["revision"] = revision
    decisions = report["decisions"]
    report["recipe"] = args.recipe if args.recipe_given else "auto"
    decisions.update(task=TASK, route="pyannote_diarization", pipeline=plan["pipeline"], check_backend="cpu")
    card = text("README.md")
    license_match = re.search(r"(?im)^license:[ \t]*(.+)$", card)
    decisions["license"] = license_match.group(1).strip() if license_match else None
    if args.recipe_given and args.recipe not in ("int8", "float32", "fp16"):
        cv.refuse(report, "pyannote_precision", args.recipe, "omit --recipe or choose float32 or int8")
    if args.reference or args.source_check or args.check_script:
        cv.refuse(report, "pyannote_options", "the route has its own CPU reference", "omit external checks")
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        sys.exit(0)
    with TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp).resolve()
        names = [f for f in ("README.md", "config.yaml") if f in files] + plan["files"]
        for name in names:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fetch(name), path)
        if local:
            rows = [
                dict(path=n, size=(root / n).stat().st_size, sha256=cv.sha256_file(root / n)) for n in names
            ]
        else:
            tree = {
                f.path: f
                for f in HfApi(token=False).list_repo_tree(repo, revision=revision, recursive=True)
                if hasattr(f, "size")
            }
            rows = cv.verified_tree_files(root, revision, tree, names)
        report["download"] = dict(files=rows, verified=len(rows))
        report["stage"] = "reference"
        cv.write_report(report)
        (root / "plan.json").write_text(json.dumps(plan))
        from diarization_work import audio

        gate = not args.build_only
        if gate:
            audio.prepare(root)
        cmd = [
            "uv",
            "run",
            "--frozen",
            "--project",
            str(REFERENCE),
            "python",
            str(REFERENCE / "original.py"),
            str(root),
            *(audio.NAMES if gate else ()),
        ]
        env = dict(os.environ, PYANNOTE_METRICS_ENABLED="0", HF_HUB_OFFLINE="1")
        env.pop("VIRTUAL_ENV", None)
        env.pop("UV_PROJECT_ENVIRONMENT", None)
        proc = subprocess.run(cmd, env=env, stderr=subprocess.PIPE, text=True)
        if proc.returncode:
            print(proc.stderr, file=sys.stderr)
            if "refused checkpoint:" in proc.stderr:
                reason = proc.stderr.split("refused checkpoint:")[-1].strip()
                cv.refuse(
                    report,
                    "pyannote_checkpoint",
                    reason[:1600],
                    "use plain matching PyanNet and WeSpeaker weights",
                )
            cv.fail("original CPU reference failed", stage="reference", context=proc.stderr)
        shutil.copyfile(WORK / "run.py", root / "run.py")
        (root / "ATTRIBUTION.md").write_text(
            f"Converted from {repo} at {revision}\n\nCard license {decisions['license']}\n\n" + card
        )
        sys.exit(convert(cv, args, report, root, out, rows))


def convert(cv, args, report, root, out, rows):
    from diarization_work import audio
    from diarization_work.check import evaluate
    from diarization_work.decision import LIMITS

    cfg = json.loads((root / "parameters.json").read_text())
    decisions = report["decisions"]
    decisions.update(limits=LIMITS, reference_metrics_enabled=False, measurements={})
    graphs = ["segmentation.tflite"] + (["embedding.tflite"] if cfg["pipeline"] else [])
    files = ["parameters.json", "ATTRIBUTION.md", "run.py"] + (["tables.npz"] if cfg["pipeline"] else [])
    recipes = [{"float32": "f32"}.get(args.recipe, args.recipe)] if args.recipe_given else ["f32", "fp16"]
    replay = None
    if args.build_only:
        precision, _, layout = os.environ.get("DIARIZATION_REPLAY", "").partition("/")
        recipes = [precision or recipes[0]]
        replay = layout or "batch_major"
        if replay not in ("batch_major", "time_major") or recipes[0] not in ("fp16", "f32", "int8"):
            cv.fail("invalid replay recipe", stage="export", code=2)
    if not replay:
        (out / "check").mkdir(exist_ok=True)
        shutil.copyfile(WORK / "ATTRIBUTION.md", out / "check/ATTRIBUTION.md")
    chosen = None
    for precision in recipes:
        folder = root / precision
        folder.mkdir()
        report.update(stage="export" if replay else "check")
        cv.write_report(report)
        result = evaluate(root, folder, cfg, precision, replay)
        decisions["measurements"][precision] = result
        if not replay:
            shutil.copyfile(folder / "check/diarization_check.json", out / "check" / (precision + ".json"))
        if replay or result["passed"]:
            chosen = precision
        else:
            shutil.copytree(folder / "check", out / "check" / precision, dirs_exist_ok=True)
        cv.write_report(report)
    if not chosen:
        shutil.copytree(folder / "check", out / "check", dirs_exist_ok=True)
        cv.fail(f"{precision} missed the gate: {result['reason']}", stage="check", code=1)
    folder = root / chosen
    layout = decisions["measurements"][chosen]["layout"]
    decisions.update(phone_graphs=graphs, precision=chosen, lstm_layout=layout)
    report["recipe"] = "float32" if chosen == "f32" else chosen
    for f in files:
        shutil.copyfile(root / f, folder / f)

    def manifest(names):
        return {
            n: dict(size=(folder / n).stat().st_size, sha256=cv.sha256_file(folder / n)) for n in names
        }

    artifacts = manifest(graphs + files)
    phone_inputs = {} if replay else manifest(audio.phone_files(cfg["pipeline"]))
    command = [*cv.COMMAND.split(), args.model, "--revision", report["revision"]]
    if args.recipe_given:
        command += ["--recipe", args.recipe]
    scripts = [
        Path(__file__),
        ROOT / "scripts/wemm_writer.py",
        ROOT / "kokoro_work/export.py",
        ROOT / "kokoro_work/inno_export.py",
        REFERENCE / "original.py",
        REFERENCE / "uv.lock",
        WORK / "audio/pins.json",
        *sorted(WORK.glob("*.py")),
    ]
    lock = out / (Path(args.model).name + ".lock.json")
    cv.write_lock(
        lock,
        dict(
            lock_version=cv.LOCK_VERSION,
            task=TASK,
            command=shlex.join(command),
            source=dict(repo=args.model, revision=report["revision"], files=rows),
            recipe=dict(
                id=chosen,
                layout=layout,
                scripts={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in scripts},
            ),
            converter=cv.converter_info(),
            toolchain=cv.toolchain_info(),
            artifacts=artifacts,
            phone_inputs=phone_inputs,
        ),
    )
    for f in artifacts:
        (folder / f).replace(out / f)
    if not replay:
        shutil.copytree(folder / "check", out / "check", dirs_exist_ok=True)
    report.update(status="built" if replay else "converted_pass", stage=None, lock=str(lock))
    cv.write_report(report)
    print(report["status"], out)
    return 0
