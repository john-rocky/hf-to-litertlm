"""Run an indexed reproduce_llm.sh case against verified, private input views."""
import errno
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

LAUNCHER = "scripts/reproduce_llm.sh"
# These exporter switches belong to the case. In particular Spark uses setdefault.
EXPORT_ENV = ("CACHE", "PREFILL", "EXTERNALIZE_EMBEDDER", "FORCE_SPM", "FIX_ADDED_TOKENS",
              "GPTQREC_GCD_FIX", "PHI3_STATIC_ROPE", "STRIP_SOFTMAX_COMPOSITE", "USE_JINJA",
              "MIXED", "NO_START_TOKEN")


def commit(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{40}", value):
        raise ValueError(f"expected a full Hub commit SHA, got {value!r}")
    return value


def peers(cv, model, key):
    models = json.loads(cv.CURATED_INDEX.read_text())["models"]
    if not key or models.get(model) != key:
        raise ValueError(f"{model} does not select curated case {key!r}")
    return sorted(repo for repo in models if models[repo] == key and repo != model)


def command_args(model, key, pins):
    args = [model, "--curated", "--curated-key", key, "--revision", commit(pins[model])]
    for repo in sorted(pins.keys() - {model}):
        args += ["--curated-input", f"{repo}@{commit(pins[repo])}"]
    return args


def replay(cv, lock):
    """Only the indexed case and its complete set of immutable inputs may be replayed."""
    if cv.PACKAGE:
        raise ValueError("replay a curated lock from a converter checkout")
    recipe, source = lock["recipe"], lock["source"]
    model = source["repo"]
    extra = source.get("additional", [])
    if recipe["launcher"] != LAUNCHER or sorted(p["repo"] for p in extra) != peers(cv, model, recipe["id"]):
        raise ValueError("curated launcher or additional inputs differ from the indexed case")
    args = command_args(model, recipe["id"], {p["repo"]: p["revision"] for p in [source, *extra]})
    if shlex.split(lock["command"]) != [*cv.REPO_COMMAND.split(), *args]:
        raise ValueError("curated command differs from the recorded source pins")
    path = Path(recipe["output"])
    if (path.is_absolute() or ".." in path.parts or path.suffix != ".litertlm"
            or path.name != lock["bundle"]["file"]):
        raise ValueError("invalid curated bundle path")
    return args, Path("curated") / path.with_suffix(".lock.json")


def stage_source(cv, report, api, work, repo, sha):
    tree = {entry.path: entry for entry in api.list_repo_tree(repo, revision=sha, recursive=True)
            if hasattr(entry, "size")}
    # The remote-code cases need the vendor modules. Transformers also reads named templates.
    names = sorted(set(cv.pick_source_files(tree)) | {n for n in tree if n.endswith((".py", ".jinja"))})
    snap, _ = cv.download_source(report, repo, sha, names)
    rows = cv.verified_tree_files(snap, sha, tree, names)
    dest = work / repo
    for name in names:
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith((".safetensors", ".bin")):
            path.symlink_to((snap / name).resolve())
        else:
            # Phi edits config.json in place. Never expose the Hub cache to that edit.
            shutil.copyfile(snap / name, path)
    return {"repo": repo, "revision": sha, "files": rows}


def header(namespace, timestamp, output):
    return {"uuid": str(uuid.uuid5(uuid.UUID(namespace), str(output))), "creation_timestamp": timestamp}


def pin_header(output):
    """Install the stock builder hook inside the exporter or the Granite repack process."""
    from convert import pin_system_metadata
    fields = header(os.environ["HF2L_CURATED_UUID"], os.environ["HF2L_CURATED_DATE"], output)
    pin_system_metadata(fields["uuid"], fields["creation_timestamp"])


def publish(output, out_dir):
    """Install the finished tree atomically, keeping earlier or concurrent builds intact."""
    for number in itertools.count(1):
        dest = out_dir / ("curated" if number == 1 else f"curated-{number}")
        if os.path.lexists(dest):
            continue
        try:
            output.rename(dest)
            return dest
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise


def run(cv, args, report, api, key, out_dir):
    model = args.model
    if args.curated_key is not None and args.curated_key != key:
        raise ValueError(f"recorded curated key {args.curated_key!r} differs from indexed case {key!r}")
    primary = commit(report["revision"])
    if args.revision and re.fullmatch("[0-9a-f]{40}", args.revision) and args.revision != primary:
        raise ValueError(f"{model} resolved to {primary}, requested {args.revision}")
    other_repos = peers(cv, model, key)
    pins = {model: primary}
    for spec in args.curated_input:
        repo, _, sha = spec.rpartition("@")
        if repo not in other_repos or repo in pins:
            raise ValueError(f"unexpected or duplicate --curated-input {spec!r} for {key}")
        pins[repo] = commit(sha)
    for repo in other_repos:
        if repo not in pins:
            pins[repo] = commit(api.model_info(repo).sha)

    command = shlex.join([*cv.REPO_COMMAND.split(), *command_args(model, key, pins)])
    report.update(recipe=key, command=command)
    if args.check:
        report.update(status="accepted")
        cv.write_report(report)
        return 0
    converter = cv.converter_info()
    if not converter["repo_commit"]:
        raise ValueError("cannot identify the converter commit for the curated lock")
    toolchain = cv.toolchain_info()
    launcher = cv.REPO_ROOT / LAUNCHER
    recipe = {"id": key, "launcher": LAUNCHER, "sha256": cv.sha256_file(launcher)}
    namespace = str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps([pins, recipe, toolchain["id"]], sort_keys=True)))
    date = report["decisions"]["commit_date"]
    with tempfile.TemporaryDirectory(prefix=".curated-", dir=out_dir) as tmp:
        work = Path(tmp).resolve()
        for name in ("scripts", "templates", "tools", "spark_work"):
            (work / name).symlink_to(cv.REPO_ROOT / name, target_is_directory=True)
        (work / "src_models").mkdir()
        output = work / "out"
        output.mkdir()
        source = stage_source(cv, report, api, work, model, primary)
        if other_repos:
            source["additional"] = [stage_source(cv, report, api, work, r, pins[r]) for r in other_repos]

        python = Path(sys.executable)
        env = {k: v for k, v in os.environ.items() if k not in EXPORT_ENV}
        python_paths = [str(cv.REPO_ROOT / "scripts")]
        if env.get("PYTHONPATH"):
            python_paths.append(env["PYTHONPATH"])
        env.update(HF2L_CURATED_WORK=str(work), HF2L_CURATED_UUID=namespace, HF2L_CURATED_DATE=date,
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_CACHE=str(work / "hub"),
                   HF_MODULES_CACHE=str(work / "modules"), PY=python.name,
                   PATH=os.pathsep.join([str(python.parent), os.environ.get("PATH", os.defpath)]),
                   PYTHONPATH=os.pathsep.join(python_paths))
        report.update(stage="export")
        cv.write_report(report)
        subprocess.run(["bash", str(launcher), key], cwd=work, env=env, check=True)
        report.update(stage="bundle")
        cv.write_report(report)
        bundles = sorted(output.rglob("*.litertlm"))
        if not bundles:
            raise ValueError(f"curated case {key} produced no .litertlm bundles")
        for bundle in bundles:
            rel = bundle.relative_to(output)
            identity = cv.bundle_identity(bundle)
            expected = header(namespace, date, Path("out") / rel)
            if any(identity["system_metadata"].get(k) != v for k, v in expected.items()):
                raise ValueError(f"{rel}: builder did not apply the pinned curated header")
            lock = {"lock_version": cv.LOCK_VERSION, "kind": "curated-build", "task": "text",
                    "command": command, "converter": converter, "toolchain": toolchain,
                    "source": source, "recipe": {**recipe, "output": str(rel)}, "bundle": identity}
            cv.write_lock(bundle.with_suffix(".lock.json"), lock)
        dest = publish(output, out_dir)
        locks = [str(dest / bundle.relative_to(output).with_suffix(".lock.json")) for bundle in bundles]
    report.update(status="built", locks=locks)
    cv.write_report(report)
    if getattr(args, "card_check", False):
        if len(locks) == 1:
            cv.record_card_check(report, out_dir, dest / bundles[0].relative_to(output))
        else:
            cv.record_card_check(report, out_dir, None, skip_reason="the curated recipe builds several bundles")
    for path in locks:
        print(f"lock: {path}")
    return 0
