"""Entry point called after the converter's Hub metadata and gated-repo checks."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import HTTPRedirectHandler, build_opener

from . import check, run as host
from .decision import FAMILY, HERE, PINS, COUNTS, identity

RECIPE = "fp32+fp16"
ROOT = HERE.parent
PACK = "checkpoints/float32/" + PINS["pack"]


def inspect(cv, args, info, report):
    if args.model != PINS["repo"]:
        raise ValueError(f"expected {PINS['repo']}")
    if args.revision != PINS["revision"] or info.sha != args.revision or report["revision"] != info.sha:
        raise ValueError(f"expected reviewed full revision {PINS['revision']}")
    if getattr(info, "gated", False):
        raise ValueError("gated repository")
    if not re.fullmatch("[a-z0-9]+(-[a-z0-9]+)*", args.pack or ""):
        raise ValueError("provide --pack with a plain pack id")
    if (
        args.task not in (None, "asr")
        or args.recipe_given
        or any(
            getattr(args, option, False)
            for option in ("no_gate", "gate_script", "smoke", "source_check", "reference", "curated", "voice")
        )
    ):
        raise ValueError("TinyASR requires its full FP32 and FP16 ASR comparison with no recipe override")
    files = {s.rfilename for s in info.siblings}
    prefix = f"checkpoints/float32/{args.pack}/"
    if prefix + "config.json" not in files:
        raise ValueError("missing float32 pack config.json")
    if prefix + "model.safetensors" not in files and prefix + "model.dequantized.safetensors" in files:
        raise ValueError("dequantized-only pack has no original FP32 weights")
    cfg = json.loads(cv.hub_text(args.model, prefix + "config.json", info.sha) or "null")
    if not isinstance(cfg, dict) or cfg.get("architecture") != "zipformer":
        raise ValueError("expected Zipformer architecture, Zapformer and other families are unsupported")
    if args.pack != PINS["pack"]:
        raise ValueError("only the en-es-it-pt TZF3 layout and language blocks are supported")
    expected = json.loads((HERE / "config.json").read_text())
    # JSON booleans and floating-point values must not pass as integer dimensions.
    if json.dumps(cfg, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("unsupported Zipformer config, expected TZF3 runtime and text fields")
    missing = sorted(PINS["files"].keys() - files)
    if missing:
        raise ValueError("missing original source files: " + ", ".join(missing))
    return dict(
        pack=args.pack,
        config=cfg,
        files=sorted(PINS["files"]),
        languages=list(COUNTS),
        window=host.WINDOW,
        phone_graphs={v: host.graphs(v) for v in host.VARIANTS},
        search=dict(context=2, blank=0, max_symbols_per_frame=3),
        license="GPL-3.0-or-later",
    )


def stage_source(snapshot, dest):
    # Import from a fresh private copy. A snapshot may contain unrelated Python files.
    for name, digest in PINS["files"].items():
        dst = dest / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(snapshot / name, dst)
        if identity(dst)["sha256"] != digest:
            raise ValueError(f"source differs from reviewed SHA-256 for {name}")


class _Drained:
    """Stands in for a redirect response so its body is never read."""

    def read(self, *args):
        return b""

    def close(self):
        pass


class _BodylessRedirect(HTTPRedirectHandler):
    """Follows at most max_redirections redirects without reading their bodies."""

    max_redirections = 5

    def http_error_302(self, req, fp, code, msg, headers):
        fp.close()
        return super().http_error_302(req, _Drained(), code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


_OPENER = build_opener(_BodylessRedirect)


def download_shard(url, dest, size, digest):
    remaining = size
    sha = hashlib.sha256()
    with _OPENER.open(url, timeout=60) as source, dest.open("xb") as target:
        length = source.headers.get("Content-Length")
        if length is not None and int(length) != size:
            raise ValueError(f"{dest.name} unexpected FLEURS content length")
        while remaining:
            chunk = source.read(min(1 << 20, remaining))
            if not chunk:
                raise ValueError(f"{dest.name} truncated FLEURS shard")
            target.write(chunk)
            sha.update(chunk)
            remaining -= len(chunk)
        if source.read(1):
            raise ValueError(f"{dest.name} exceeds FLEURS shard size")
    if sha.hexdigest() != digest:
        raise ValueError(f"{dest.name} FLEURS shard hash mismatch")


def fetch_shard(tmp, locale):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url, try_to_load_from_cache

    pins = PINS["fleurs"]
    file = f"parquet-data/{locale}/test-00000-of-00001.parquet"
    revision = pins["revision"]
    digest = pins["sha256"][locale]
    exact = pins["size"].get(locale)
    # Bound the pinned revision's LFS size by the uncompressed test split
    # byte count where the local snapshot lacks the Parquet file.
    limit = exact if exact is not None else pins["max_bytes"][locale]

    def check_size(size):
        if type(size) is not int or not 0 < size <= limit or (exact is not None and size != exact):
            raise ValueError(f"{locale} invalid FLEURS shard size")

    cached = try_to_load_from_cache(pins["repo"], file, revision=revision, repo_type="dataset")
    if isinstance(cached, str):
        path = Path(cached)
        check_size(path.stat().st_size)
        return path  # clips.extract verifies the hash before reading Parquet.

    url = hf_hub_url(pins["repo"], file, revision=revision, repo_type="dataset")
    meta = get_hf_file_metadata(url, token=False)
    if meta.commit_hash != revision or meta.etag != digest:
        raise ValueError(f"{locale} FLEURS revision or hash mismatch")
    check_size(meta.size)
    path = tmp / f"{locale}.parquet"
    download_shard(meta.location, path, meta.size, digest)
    return path


def fetch_clips(tmp):
    paths = {locale: str(fetch_shard(tmp, locale).absolute()) for locale in COUNTS}
    check.save(tmp / "shards.json", paths)


def worker(cv, report, tmp, module, *args):
    report["stage"] = "convert" if module == "export" else "gate"
    cv.write_report(report)
    py = sys.executable
    if module == "clips" and not importlib.util.find_spec("pyarrow"):
        py = ROOT / "asr/.venv/bin/python"
        if not py.is_file():
            cv.fail("missing pyarrow", stage="gate", hint="sync the converter's asr environment")
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    result = subprocess.run([py, "-m", f"tinyasr_work.{module}", tmp, *args], cwd=ROOT, env=env)
    if result.returncode:
        cv.fail(f"TinyASR {module} exited {result.returncode}", stage=report["stage"])


def publish(cv, report, plan, source, tmp, out, gate):
    product = tmp / "product"
    dest = out / "check"
    dest.mkdir(exist_ok=True)
    checks = {}
    for path in sorted((tmp / "check").iterdir(), key=lambda p: p.name != "NOTICE.txt"):
        checks[path.name] = identity(path)
        path.replace(dest / path.name)
    report.update(
        gate=gate,
        comparison="check/comparison.json",
        check={"engine": "ai-edge-litert", "backend": "cpu", "pass": gate["passed"]},
    )
    if not gate["passed"]:
        report.update(
            status="converted_gate_failed",
            stage="gate",
            failure=cv.failure(
                "gate", "TinyASR comparison failed", hint="see check/comparison.json", **cv.failure_fields()
            ),
        )
        cv.write_report(report)
        print(report["failure"]["line"], file=sys.stderr)
        return 1
    artifacts = {f.name: identity(f) for f in sorted(product.iterdir())}
    manifest = product / "artifacts.json"
    cv.write_json(manifest, artifacts)
    bundle = dict(
        file=manifest.name,
        **identity(manifest),
        sections=[dict(type=k, **v) for k, v in artifacts.items()],
        system_metadata=dict(uuid=None, creation_timestamp=None),
    )
    scripts = {
        f"tinyasr_work/{f.name}": identity(f)["sha256"]
        for f in sorted(HERE.iterdir())
        if f.is_file()
        and f.suffix in {".py", ".cc", ".sh", ".json", ".txt"}
        and not f.name.startswith("test_")
        and f.name != "fixture.json"
    }
    tools = cv.toolchain_info()
    command = (
        f"{cv.COMMAND} {report['model']} --revision {report['revision']} --task asr --pack {plan['pack']}"
    )
    record = dict(
        lock_version=cv.LOCK_VERSION,
        task="asr",
        kind=FAMILY,
        command=command,
        source=dict(repo=report["model"], revision=report["revision"], files=source),
        recipe=dict(id=RECIPE, export=plan, scripts=scripts),
        toolchain=tools,
        converter=cv.converter_info(),
        artifacts=artifacts,
        bundle=bundle,
        checks=checks,
        gate=gate,
    )
    for f in product.iterdir():
        f.replace(out / f.name)
    lock = out / "TinyASR.lock.json"
    cv.write_lock(lock, record)
    report.update(
        status="converted_pass",
        stage=None,
        lock=lock.name,
        artifacts=artifacts,
        toolchain={k: v for k, v in tools.items() if k != "packages"},
    )
    cv.write_report(report)
    print(f"converted_pass {out}")
    return 0


def run(cv, args, report, info, api, out):
    report.update(stage="gate", recipe=RECIPE)
    report["decisions"].update(route=FAMILY, task="asr", model_type="zipformer", pack=args.pack)
    try:
        plan = inspect(cv, args, info, report)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        cv.refuse(
            report,
            "tinyasr_layout",
            str(exc),
            f"use {PINS['repo']} --revision {PINS['revision']} --pack {PINS['pack']}",
        )
    report["decisions"].update(
        source_files=plan["files"],
        languages=plan["languages"],
        phone_graphs=plan["phone_graphs"],
        license=plan["license"],
    )
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        return 0
    report["stage"] = "fetch"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "TinyASR.lock.json").unlink(missing_ok=True)
    cv.write_report(report)
    snap, cached = cv.download_source(report, args.model, info.sha, plan["files"])

    # Older converter versions request only the top-level tree.
    class RecursiveTree:
        def list_repo_tree(self, *a, **kw):
            return api.list_repo_tree(*a, **dict(kw, recursive=True))

    source = cv.verify_source(report, RecursiveTree(), args.model, info.sha, snap, plan["files"], cached)
    with TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder)
        stage_source(snap, tmp / "source")
        product = tmp / "product"
        product.mkdir()
        (tmp / "check").mkdir()
        for dst in (tmp / "check", product):
            shutil.copyfile(HERE / "NOTICE.txt", dst / "NOTICE.txt")
        shutil.copyfile(tmp / "source/LICENSE", product / "LICENSE")
        shutil.copyfile(tmp / "source" / PACK / "tokens.json", product / "tokens.json")
        shutil.copyfile(HERE / "run.py", product / "run.py")
        cv.write_json(product / "params.json", plan)
        fetch_clips(tmp)
        worker(cv, report, tmp, "clips")
        start = time.monotonic()
        gate = check.compare(tmp, lambda *a: worker(cv, report, tmp, *a))
        report["export_and_gate_seconds"] = round(time.monotonic() - start, 2)
        return publish(cv, report, plan, source, tmp, out, gate)
