"""Make and check a composite GPU form of a plain LiteRT-LM bundle."""
import argparse
from contextlib import suppress
import errno
import hashlib
from importlib import metadata as package_metadata
import io
import json
import mmap
import os
import re
import shutil
import signal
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
FUSED_DIR = "gpu_form_fused"
FUSED_PY_ENV = "GPU_FORM_FUSED_PY"
FUSED_TIMEOUT = 15 * 60
MAX_NEW_TOKENS = 256
RUNTIME_FLOOR = "LiteRT-LM 0.19.0 for the GPU path (not checked here)"
COMPOSITES = ("odml.cache_update", "odml.runtime_bmm")
FUSED_COMPOSITES = ("odml.sdpa_transposed", "odml.qkv_norm_rope", "odml.swiglu", "odml.cache_update")
FUSED_PREFILLS = (128, 1024)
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


def graph_counts(bundle, offset, *, require_param=False, per_signature=False):
    """Count operators in the callable prefill/decode graphs, excluding their decompositions."""
    from ai_edge_litert import schema_py_generated as fb

    counts = dict.fromkeys((*COMPOSITES, *PLAIN_OPS), 0)
    by_graph = {}
    signatures = {}
    composites = (*COMPOSITES, *FUSED_COMPOSITES[:-1]) if per_signature else COMPOSITES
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
            if index not in by_graph:
                tally = dict.fromkeys(composites, 0) if per_signature else counts
                by_graph[index] = tally
                for j in range(graph.OperatorsLength()):
                    op = graph.Operators(j)
                    code = model.OperatorCodes(op.OpcodeIndex())
                    builtin = max(code.DeprecatedBuiltinCode(), code.BuiltinCode())
                    if not per_signature and builtin in plain:
                        tally[plain[builtin]] += 1
                    elif builtin == fb.BuiltinOperator.STABLEHLO_COMPOSITE:
                        table = op.BuiltinOptions2()
                        options = fb.StableHLOCompositeOptions()
                        options.Init(table.Bytes, table.Pos)
                        name = options.Name().decode()
                        if name in composites:
                            tally[name] += 1
            if per_signature:
                key = key.decode()
                if key in signatures:
                    raise ValueError(f"duplicate signature {key}")
                signatures[key] = by_graph[index]
    return signatures if per_signature else counts


def cached_answers(report, base_sha256, version, *, require_prompt=False):
    """Reuse only full text from a gate that recorded the same generation settings."""
    gate = (report or {}).get("gate") or {}
    settings = {"backend": "cpu", "top_k": 1, "max_new_tokens": MAX_NEW_TOKENS,
                "litert_lm": version}
    if (not isinstance(gate, dict) or (report or {}).get("bundle_sha256") != base_sha256
            or (require_prompt and gate.get("bundle_sha256") != base_sha256)
            or any(gate.get(k) != v for k, v in settings.items())):
        return None
    rows = gate.get("questions") or []
    if not isinstance(rows, list) or len(rows) != len(QUESTIONS):
        return None
    answers = []
    for row, (label, question, _) in zip(rows, QUESTIONS):
        if (not isinstance(row, dict) or row.get("label") != label or row.get("question") != question
                or (require_prompt and row.get("prompt") != question + SUFFIX)
                or row.get("retried")
                or not isinstance(row.get("raw"), str)):
            return None
        answers.append(row["raw"])
    return answers


def cpu_answers(bundle):
    return [run_verifier(VERIFIER, bundle, question + SUFFIX, MAX_NEW_TOKENS, backend="cpu",
                         max_output_tokens=MAX_NEW_TOKENS)[0] for _, question, _ in QUESTIONS]


def check_cpu_answers(result, bundle, candidate, out_dir, report, version, *, require_prompt=False):
    result["cpu_answers"]["litert_lm"] = version
    base = cached_answers(report, result["base_sha256"], version, require_prompt=require_prompt)
    if base is None and report is not None:
        with suppress(OSError, ValueError):
            saved = json.loads((out_dir / "gate.json").read_text())
            if isinstance(saved, dict) and saved.get("bundle_sha256") == result["base_sha256"]:
                base = cached_answers(dict(report, gate=saved), result["base_sha256"], version,
                                      require_prompt=require_prompt)
    if base is None:
        base = cpu_answers(bundle)
    equal = sum(a == b and bool(a.strip()) for a, b in zip(base, cpu_answers(candidate), strict=True))
    result["cpu_answers"]["equal"] = equal
    if equal != len(QUESTIONS):
        raise ValueError(f"CPU answers matched on {equal}/{len(QUESTIONS)} prompts")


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


def clear_fused_gpu_form(out_dir):
    """Retire the entire fused output, regardless of the previous bundle name."""
    form_dir = out_dir / FUSED_DIR
    errors = []
    try:
        if form_dir.is_symlink() or form_dir.is_file():
            form_dir.unlink(missing_ok=True)
        elif form_dir.exists():
            shutil.rmtree(form_dir)
    except Exception as exc:
        remaining = [str(form_dir)]
        # A failed directory removal can leave multiple old bundles. Name the
        # ones still visible, even when the OS error names only the directory.
        with suppress(Exception):
            if not form_dir.is_symlink():
                remaining.extend(str(path) for path in sorted(form_dir.rglob("*.litertlm")))
        errors.append(f"{', '.join(remaining)}: {exc}")
    try:
        for legacy in out_dir.iterdir():
            if legacy.name.endswith(("_int8_fused.litertlm", "_int4_fused.litertlm")):
                try:
                    legacy.unlink(missing_ok=True)
                except Exception as exc:
                    errors.append(f"{legacy}: {exc}")
    except FileNotFoundError:
        pass
    except Exception as exc:
        errors.append(f"{out_dir}: could not list legacy fused files: {exc}")
    if errors:
        raise OSError(". ".join(errors))


def publish_gpu_form(result, form_dir, destination, candidate):
    manifest = candidate.with_name("gpu_form.json")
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
                    check_cpu_answers(result, bundle, candidate, out_dir, report, version)
                    result.update(status="made", file=destination.name, bytes=candidate.stat().st_size,
                                  sha256=sha256(candidate))
        except Exception as exc:
            result.update(status="failed", reason=str(exc) or type(exc).__name__, file=None, bytes=None, sha256=None)

        result["seconds"] = round(time.monotonic() - start, 3)
        publish_gpu_form(result, form_dir, destination, candidate)
    return result


def check_fused_graph(result, candidate, layers):
    from litert_lm_builder.litertlm_peek import read_litertlm_header
    if __package__:
        from .gpu_recipe import is_decoder_section
    else:
        from gpu_recipe import is_decoder_section

    sections = read_litertlm_header(str(candidate), io.StringIO()).SectionMetadata()
    offsets = [section.BeginOffset() for i in range(sections.ObjectsLength())
               if is_decoder_section(section := sections.Objects(i))]
    if len(offsets) != 1:
        raise ValueError("expected one tf_lite_prefill_decode section")
    counts = result["composites"] = graph_counts(candidate, offsets[0], per_signature=True)
    required = {"decode", *(f"prefill_{n}" for n in FUSED_PREFILLS)}
    if missing := required - counts.keys():
        raise ValueError(f"missing signatures: {', '.join(sorted(missing))}")
    for key, tally in counts.items():
        for name in FUSED_COMPOSITES:
            if tally[name] != layers:
                raise ValueError(f"{key}: found {tally[name]} {name}, expected {layers}")
        if tally["odml.runtime_bmm"]:
            raise ValueError(f"{key}: found {tally['odml.runtime_bmm']} odml.runtime_bmm, expected 0")


def run_fused_export(python, options, work, *, int4):
    request = work / "export.json"
    request.write_text(json.dumps({"options": options, "int4": int4}))
    log = work / "export.log"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="",
               TMPDIR=str(work))
    cmd = [python, str(Path(__file__).resolve()), "--export-fused", str(request)]
    with log.open("w") as output:
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=FUSED_TIMEOUT)
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
    if code:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 8192))
            lines = stream.read().decode(errors="replace").strip().splitlines()
        detail = lines[-1] if lines else "no exporter output"
        raise ValueError(f"fused export exited {code}: {detail}")
    return json.loads((work / "exporter.json").read_text())


def install_int4_scale_floor(report):
    """int4 only: floor every blockwise 4-bit symmetric scale at 2^-14 before the weights are
    quantized with it. litert-quantizer can return a zero or subnormal fp16 block scale for a
    block of near-zero weights; XNNPACK prepares a blockwise int4 FULLY_CONNECTED layer only when
    every scale is a normal float (std::isnormal), so one such block stops the CPU engine
    ("scale 0.000000 at channel N"), and a zero scale also hides a w/0 payload. Which model gets
    them cannot be told before the export. The floor is a no-op where every scale is normal.
    Every caller (octav, naive_min_max, gptq) looks the function up as a module attribute at
    call time, so replacing the attribute is enough. Channelwise and int8 requests pass through.
    The counts go to convert_report.json decisions.int4_scale_floor."""
    import numpy as np
    from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor as uq

    floor = np.float32(2.0 ** -14)
    stats = {"floor": "2^-14", "tensors": 0, "scales": 0}
    report["decisions"]["int4_scale_floor"] = stats
    orig = uq.tensor_zp_scale_from_min_max

    def floored(min_value, max_value, num_bits, symmetric, granularity, clipping_values=None, signed=True):
        zp, scale = orig(min_value, max_value, num_bits, symmetric, granularity, clipping_values, signed=signed)
        if uq.is_blockwise(granularity) and num_bits == 4:
            if not symmetric:
                raise ValueError("int4 scale floor: asymmetric blockwise int4 is not covered")
            low = scale < floor
            n = int(np.count_nonzero(low))
            if n:
                scale = np.where(low, floor, scale).astype(scale.dtype)
                stats["tensors"] += 1
                stats["scales"] += n
                print(f"int4 scale floor 2^-14: {n} of {scale.size} block scales", flush=True)
        return zp, scale

    uq.tensor_zp_scale_from_min_max = floored


def export_fused_child(request):
    from urllib.parse import unquote, urlparse
    from litert_torch.generative.export_hf.export import export

    dist = package_metadata.distribution("litert-torch")
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    commit = origin.get("vcs_info", {}).get("commit_id")
    if not commit and origin.get("dir_info", {}).get("editable"):
        source = Path(unquote(urlparse(origin["url"]).path))
        if (source / ".git").exists():
            env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE")}
            commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"],
                                             text=True, env=env).strip()
    if not commit:
        raise ValueError("the fused exporter needs a LiteRT-Torch installation with a recorded Git commit")
    payload = json.loads(request.read_text())
    if __package__:
        from .quant_recipes import legacy_quantization, named_recipe_sha256
    else:
        from quant_recipes import legacy_quantization, named_recipe_sha256
    provenance = {"commit": commit, "version": dist.version}
    recipe = payload["options"]["quantization_recipe"]
    if not recipe.endswith(".json"):
        provenance["quantization_recipe_sha256"] = named_recipe_sha256(recipe)
    (request.parent / "exporter.json").write_text(json.dumps(provenance))
    if payload["int4"]:
        install_int4_scale_floor({"decisions": {}})
    with legacy_quantization():
        export(**payload["options"])


def runtime_api_version():
    for package in ("litert-lm-api", "litert-lm-api-nightly"):
        with suppress(package_metadata.PackageNotFoundError):
            return package_metadata.version(package)
    raise ValueError("the LiteRT-LM Python runtime is required for the fused CPU reply check")


def make_fused_gpu_form(bundle, out_dir, report, handoff, python):
    if __package__:
        from .chat_turns import packed_llm_metadata
    else:
        from chat_turns import packed_llm_metadata

    start = time.monotonic()
    bundle, out_dir = bundle.absolute(), out_dir.absolute()
    form_dir = out_dir / FUSED_DIR
    destination = form_dir / f"{bundle.stem}_fused.litertlm"
    if bundle.resolve().is_relative_to(form_dir.resolve()):
        raise ValueError("bundle resolves inside the fused GPU output directory")
    clear_fused_gpu_form(out_dir)
    recipe = handoff["recipe"]
    result = {
        "schema": 1, "status": "failed", "reason": None, "file": None, "dir": FUSED_DIR,
        "bytes": None, "sha256": None, "base_file": bundle.name, "base_sha256": report["bundle_sha256"],
        "tool": {}, "recipe": {**recipe, "value": Path(recipe["value"]).name},
        "composites": {}, "runtime_floor": None, "metadata_matches": False,
        "cpu_answers": {"prompts": len(QUESTIONS), "equal": 0, "max_new_tokens": MAX_NEW_TOKENS,
                        "backend": "cpu", "litert_lm": None},
    }
    form_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gpu-form-", dir=form_dir, ignore_cleanup_errors=True) as temp:
        work = Path(temp)
        candidate = work / "model.litertlm"
        try:
            if sha256(bundle) != result["base_sha256"] or handoff["plain_sha256"] != result["base_sha256"]:
                raise ValueError("plain bundle SHA-256 differs from the fused export handoff")
            checkpoint = Path(handoff["checkpoint"])
            layers = handoff["layers"]
            if type(layers) is not int or layers < 1 or not (checkpoint / "config.json").is_file():
                raise ValueError("missing verified checkpoint or a valid pinned layer count")
            if recipe["value"].endswith(".json") and sha256(Path(recipe["value"])) != recipe.get("sha256"):
                raise ValueError("quantization recipe SHA-256 differs from the fused export handoff")
            metadata = packed_llm_metadata(bundle)
            if metadata is None or metadata.max_num_tokens <= 0:
                raise ValueError("plain bundle has no packed metadata with a positive context limit")
            override = work / "plain.pb"
            override.write_bytes(metadata.SerializeToString())
            options = dict(model=str(checkpoint), output_dir=str(work), quantization_recipe=recipe["value"],
                           prefill_lengths=list(FUSED_PREFILLS), cache_length=32768, bundle_litert_lm=True,
                           externalize_weights=True,
                           enable_gpu_dynamic_cache=True, apply_gpu_composites=True, use_bool_mask=True,
                           fuse_qkv=True, fuse_gate_up=True, use_swiglu_composite=True, use_rope_composite=True,
                           use_sdpa_composite=True, use_qkv_norm_rope_composite=True,
                           litert_lm_llm_metadata_override=str(override),
                           llm_metadata_max_num_tokens_override=metadata.max_num_tokens)
            result["tool"]["args"] = dict(options, model="<pinned checkpoint>", output_dir="<temporary directory>",
                                          quantization_recipe=result["recipe"]["value"],
                                          litert_lm_llm_metadata_override=override.name)
            result["tool"].update(run_fused_export(python, options, work, int4=recipe["id"] == "int4"))
            if (not recipe["value"].endswith(".json") and (
                    not recipe.get("sha256")
                    or result["tool"].get("quantization_recipe_sha256") != recipe["sha256"])):
                raise ValueError("named quantization recipe SHA-256 differs in the fused exporter environment")
            check_fused_graph(result, candidate, layers)
            packed = packed_llm_metadata(candidate)
            if packed is None:
                raise ValueError("fused bundle has no packed LLM metadata")
            # The fused exporter and builder choose the runtime floor for their own graph.
            result["runtime_floor"] = packed.min_runtime_version or None
            packed.ClearField("min_runtime_version")
            metadata.ClearField("min_runtime_version")
            if packed != metadata:
                raise ValueError("fused bundle packed chat metadata differs from plain")
            result["metadata_matches"] = True
            check_cpu_answers(result, bundle, candidate, out_dir, report, runtime_api_version(), require_prompt=True)
            if sha256(bundle) != result["base_sha256"]:
                raise ValueError("plain bundle changed during fused export")
            result.update(status="made", file=destination.name, bytes=candidate.stat().st_size,
                          sha256=sha256(candidate))
        except Exception as exc:
            with suppress(OSError, ValueError):
                result["tool"].update(json.loads((work / "exporter.json").read_text()))
            result.update(status="failed", reason=str(exc) or type(exc).__name__, file=None, bytes=None, sha256=None)
        result["seconds"] = round(time.monotonic() - start, 3)
        publish_gpu_form(result, form_dir, destination, candidate)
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
    if sys.argv[1:2] == ["--export-fused"]:
        export_fused_child(Path(sys.argv[2]))
        sys.exit(0)
    sys.exit(main())
