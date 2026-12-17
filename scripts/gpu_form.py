"""Make and check a composite GPU form of a plain LiteRT-LM bundle."""
import argparse
from contextlib import suppress
import errno
import hashlib
import json
import mmap
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from .verify_quality import QUESTIONS, SUFFIX, run_verifier
else:
    from verify_quality import QUESTIONS, SUFFIX, run_verifier

ROOT = Path(__file__).resolve().parents[1]
RETROFIT = "tools/gpu_graph/gpu_graph_retrofit.py"
VERIFIER = ROOT / "scripts/litert_lm_cli_verifier.py"
GPU_FORM_DIR = "gpu_form"
MAX_NEW_TOKENS = 256
RUNTIME_FLOOR = "LiteRT-LM 0.19.0 for the GPU path (not checked here)"
COMPOSITES = ("odml.cache_update", "odml.runtime_bmm")
PLAIN_OPS = ("DYNAMIC_UPDATE_SLICE", "BATCH_MATMUL")
NOT_APPLICABLE = re.compile(
    r"refused, the ExecutorMetadata declares \d+ linear-attention state buffer"
    r"|: (?:already has param_tensor|no attention layer found|mask has no consumer)$"
    r"|: mask (?:ADD .* not a \[bk, g, T, C\] view|consumer op .* is not CONCATENATION.*"
    r"|CONCATENATIONs disagree on the group count)$"
    r"|: consumer .* of mask CONCATENATION .* is not ADD"
)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def graph_counts(bundle, offset, *, require_param=False):
    """Count operators in the callable prefill/decode graphs, excluding their decompositions."""
    from ai_edge_litert import schema_py_generated as fb

    counts = dict.fromkeys((*COMPOSITES, *PLAIN_OPS), 0)
    seen = set()
    plain = {getattr(fb.BuiltinOperator, name): name for name in PLAIN_OPS}
    with bundle.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        model = fb.Model.GetRootAsModel(data, offset)
        for i in range(model.SignatureDefsLength()):
            sig = model.SignatureDefs(i)
            key = sig.SignatureKey()
            if not key or not key.startswith((b"prefill", b"decode")):
                continue
            index = sig.SubgraphIndex()
            graph = model.Subgraphs(index)
            if require_param:
                inputs = {graph.Inputs(j) for j in range(graph.InputsLength())}
                if not any(tm.Name() == b"param_tensor" and tm.TensorIndex() in inputs
                           for j in range(sig.InputsLength()) if (tm := sig.Inputs(j))):
                    raise ValueError(f"{key.decode()}: missing param_tensor input")
            if index in seen:
                continue
            seen.add(index)
            for j in range(graph.OperatorsLength()):
                op = graph.Operators(j)
                code = model.OperatorCodes(op.OpcodeIndex())
                builtin = max(code.DeprecatedBuiltinCode(), code.BuiltinCode())
                if builtin in plain:
                    counts[plain[builtin]] += 1
                elif builtin == fb.BuiltinOperator.STABLEHLO_COMPOSITE:
                    table = op.BuiltinOptions2()
                    options = fb.StableHLOCompositeOptions()
                    options.Init(table.Bytes, table.Pos)
                    name = options.Name().decode()
                    if name in COMPOSITES:
                        counts[name] += 1
    return counts


def cached_answers(report, base_sha256, version):
    """Reuse only full text from a gate that recorded the same generation settings."""
    gate = (report or {}).get("gate") or {}
    settings = {"backend": "cpu", "top_k": 1, "max_new_tokens": MAX_NEW_TOKENS,
                "litert_lm": version}
    if (not isinstance(gate, dict) or (report or {}).get("bundle_sha256") != base_sha256
            or any(gate.get(k) != v for k, v in settings.items())):
        return None
    rows = gate.get("questions") or []
    if not isinstance(rows, list) or len(rows) != len(QUESTIONS):
        return None
    answers = []
    for row, (label, question, _) in zip(rows, QUESTIONS):
        if (not isinstance(row, dict) or row.get("label") != label or row.get("question") != question
                or row.get("retried")
                or not isinstance(row.get("raw"), str)):
            return None
        answers.append(row["raw"])
    return answers


def cpu_answers(bundle):
    return [run_verifier(VERIFIER, bundle, question + SUFFIX, MAX_NEW_TOKENS, backend="cpu",
                         max_output_tokens=MAX_NEW_TOKENS)[0] for _, question, _ in QUESTIONS]


def check_retrofit(result, bundle, candidate, retrofit):
    expected = (str(bundle), str(candidate))
    paths = retrofit["bundle"]
    if (paths["src"], paths["dst"]) != expected:
        raise ValueError("retrofit report belongs to another run")
    weights = retrofit["buffer_identity"]
    buffers = weights["src_buffers"]
    compared = weights["inline_same"] + weights["external_same_size"] + weights["empty"]
    ok = weights["ok"] is True and buffers == compared and weights["dst_buffers"] >= buffers > 0
    result["weights_identical"] = {"buffers": compared, "ok": ok}
    if not ok:
        raise ValueError("retrofit did not confirm identity of all original buffers")
    section, = (row for row in retrofit["bundle_sections"] if row["replaced"])
    original = graph_counts(bundle, section["begin_src"])
    # The tool normally refuses existing composites because they already have
    # param_tensor. Also reject a mixed graph if it reached a successful report.
    if any(original[name] for name in COMPOSITES):
        result.update(status="not_applicable", reason="original prefill/decode graph already has GPU composites")
        return
    counts = graph_counts(candidate, section["begin_dst"], require_param=True)
    result["composites"] = counts
    if not counts["odml.cache_update"]:
        raise ValueError("prefill/decode graph has no odml.cache_update")


def clear_gpu_form(out_dir, bundle_stem):
    form_dir = out_dir / GPU_FORM_DIR
    if form_dir.is_symlink():
        raise ValueError(f"GPU form output directory is a symlink: {form_dir}")
    names = ["gpu_form.json", "gpu_form_retrofit.json"]
    if bundle_stem is not None:
        names.insert(0, f"{bundle_stem}_composites.litertlm")
    error = None
    # Also remove artifacts written at the top level by the earlier layout.
    for directory in (form_dir, out_dir):
        for name in names:
            try:
                (directory / name).unlink(missing_ok=True)
            except OSError as exc:
                error = exc
    if error is not None:
        raise error
    try:
        form_dir.rmdir()
    except OSError as exc:
        if exc.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
            raise


def make_gpu_form(bundle: Path, out_dir: Path, report: dict | None) -> dict:
    start = time.monotonic()
    bundle, out_dir = bundle.absolute(), out_dir.absolute()
    form_dir = out_dir / GPU_FORM_DIR
    destination = form_dir / f"{bundle.stem}_composites.litertlm"
    retrofit_report = form_dir / "gpu_form_retrofit.json"
    if bundle.resolve() in (directory.resolve() / name for directory in (form_dir, out_dir)
                            for name in (destination.name, retrofit_report.name, "gpu_form.json")):
        raise ValueError("bundle resolves to a GPU form output path")
    clear_gpu_form(out_dir, bundle.stem)
    args = ["--decomp", "exporter", "--mask", "add_bcast", "--report", str(retrofit_report)]
    result = {
        "schema": 1, "status": "failed", "reason": None, "file": None, "dir": GPU_FORM_DIR,
        "bytes": None, "sha256": None,
        "base_file": bundle.name, "base_sha256": None,
        "tool": {"path": RETROFIT, "sha256": None, "args": args},
        "weights_identical": {"buffers": 0, "ok": False},
        "cpu_answers": {"prompts": len(QUESTIONS), "equal": 0, "max_new_tokens": MAX_NEW_TOKENS,
                        "backend": "cpu", "litert_lm": None},
        "composites": dict.fromkeys((*COMPOSITES, *PLAIN_OPS), 0),
        "runtime_floor": RUNTIME_FLOOR,
    }
    form_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gpu-form-", dir=form_dir) as work:
        candidate = Path(work) / "candidate.litertlm"
        try:
            if bundle.suffix != ".litertlm":
                raise ValueError("expected a .litertlm bundle")
            result["base_sha256"] = sha256(bundle)
            result["tool"]["sha256"] = sha256(ROOT / RETROFIT)
            sibling = Path(sys.executable).parent / "litert-lm"
            cli = (str(sibling) if sibling.is_file() else os.environ.get("LITERT_LM_CLI")
                   or shutil.which("litert-lm"))
            if not cli:
                raise FileNotFoundError("litert-lm CLI not found")
            proc = subprocess.run([sys.executable, str(ROOT / RETROFIT), str(bundle), str(candidate), *args],
                                  env=dict(os.environ, LITERT_LM_CLI=cli), stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=1800)
            if proc.returncode:
                message = (proc.stderr.strip() or proc.stdout.strip()).splitlines()
                reason = message[-1].removeprefix("RuntimeError: ") if message else f"retrofit exited {proc.returncode}"
                status = "not_applicable" if NOT_APPLICABLE.search(reason) else "failed"
                if reason == "StopIteration" and any(
                    "gpu_graph_retrofit.py" in line and line.endswith(", in rewrite_mask") for line in message
                ):
                    status, reason = "not_applicable", "a prefill/decode signature is missing the mask input"
                result.update(status=status, reason=reason)
            else:
                check_retrofit(result, bundle, candidate, json.loads(retrofit_report.read_text()))
                if result["status"] != "not_applicable":
                    version = subprocess.run([cli, "--version"], capture_output=True, text=True,
                                             check=True, timeout=30).stdout.strip().split("version")[-1].strip()
                    if not version:
                        raise ValueError("litert-lm did not report its version")
                    result["cpu_answers"]["litert_lm"] = version
                    base = cached_answers(report, result["base_sha256"], version)
                    if base is None and report is not None:
                        with suppress(OSError, ValueError):
                            saved = json.loads((out_dir / "gate.json").read_text())
                            if isinstance(saved, dict) and saved.get("bundle_sha256") == result["base_sha256"]:
                                base = cached_answers(dict(report, gate=saved), result["base_sha256"], version)
                    if base is None:
                        base = cpu_answers(bundle)
                    equal = sum(a == b and bool(a.strip())
                                for a, b in zip(base, cpu_answers(candidate), strict=True))
                    result["cpu_answers"]["equal"] = equal
                    if equal != len(QUESTIONS):
                        raise ValueError(f"CPU answers matched on {equal}/{len(QUESTIONS)} prompts")
                    result.update(status="made", file=destination.name, bytes=candidate.stat().st_size,
                                  sha256=sha256(candidate))
        except Exception as exc:
            result.update(status="failed", reason=str(exc) or type(exc).__name__, file=None, bytes=None, sha256=None)

        result["seconds"] = round(time.monotonic() - start, 3)
        manifest = Path(work) / "gpu_form.json"
        manifest.write_text(json.dumps(result, indent=2) + "\n")
        if result["status"] == "made":
            try:
                candidate.replace(destination)
                manifest.replace(form_dir / manifest.name)
            except OSError as exc:
                if not candidate.exists():
                    destination.unlink(missing_ok=True)
                result.update(status="failed", reason=str(exc), file=None, bytes=None, sha256=None)
                manifest.write_text(json.dumps(result, indent=2) + "\n")
                manifest.replace(form_dir / manifest.name)
        else:
            manifest.replace(form_dir / manifest.name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = make_gpu_form(args.bundle, args.out, None)
    except (OSError, ValueError) as exc:
        result = {"status": "failed", "reason": str(exc)}
    detail = result.get("file") or result["reason"] or ""
    print(f"gpu_form: {result['status']} {' '.join(detail.splitlines())}")
    return {"made": 0, "not_applicable": 3, "failed": 1}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
