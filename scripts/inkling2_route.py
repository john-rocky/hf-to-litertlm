"""Entry, isolated conversion stages and replay gate for Inkling 2 Mini."""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "inkling2"
TYPE = "inkling2_loop"
# The frozen reference project registers this class. The launcher's older
# Transformers does not know the loop model.
NATIVE_CLASS = "Inkling2LoopForConditionalGeneration"
BASES = {"thinkingmachines/Inkling-2-Mini", "thinkingmachines/Inkling-2-Mini-Base"}
INDEX = "model.safetensors.index.json"
TEXT_FILES = {
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
}
GIB = 1 << 30


def refuse(cv, report, reason, message):
    cv.refuse(
        report,
        "inkling2_" + reason,
        message,
        "use a native Inkling2Loop safetensors checkpoint or a PEFT LoRA on Mini or Mini-Base",
    )


def reject_container(cv, report, files):
    if any(n.lower().endswith(".gguf") for n in files):
        refuse(cv, report, "gguf", "GGUF is a converted file format")
    if "adapter_config.json" not in files and any(
        "adapter" in n.lower() and n.endswith(".safetensors") for n in files
    ):
        refuse(cv, report, "adapter", "adapter weights without a PEFT adapter_config.json")


def read_json(cv, report, repo, sha, files, name):
    if name not in files:
        return {}
    raw = cv.hub_text(repo, name, sha)
    if not raw:
        if name == INDEX:
            refuse(cv, report, "layout", "cannot read checkpoint index")
        cv.fail(f"cannot read {repo} {name} at {sha}", stage="fetch", code=2)
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        refuse(cv, report, "layout", f"invalid {name}")
    return data


def record_declarations(report, source, config):
    if not config.get("auto_map"):
        return
    report["decisions"].setdefault("auto_map", {})[source] = config["auto_map"]


def check_config(cv, report, cfg, files, info):
    reject_container(cv, report, files)
    text = cfg.get("text_config") or {}
    record_declarations(report, "config.json", cfg)
    if cfg.get("model_type") != TYPE and cfg.get("auto_map"):
        refuse(cv, report, "auto_map", "no native Inkling2Loop implementation for this model type")
    if cfg.get("model_type") != TYPE or cfg.get("architectures") != [NATIVE_CLASS]:
        refuse(cv, report, "architecture", "expected Inkling2LoopForConditionalGeneration")
    for key in ("text_config", "vision_config"):
        record_declarations(report, f"config.json.{key}", cfg.get(key) or {})
    for part in (cfg, text, cfg.get("vision_config") or {}):
        if part.get("quantization") or getattr(info, "library_name", "") == "mlx":
            refuse(cv, report, "mlx", "MLX quantization layout is unsupported")
        quant = part.get("quantization_config")
        if quant and (
            not isinstance(quant, dict)
            or quant.get("quant_method") != "modelopt"
            or quant.get("quant_algo") not in ("NVFP4", "MXFP8")
        ):
            refuse(cv, report, "quantization", f"unsupported quantization_config {str(quant)[:160]}")
        if part.get("load_in_4bit") or part.get("load_in_8bit"):
            refuse(cv, report, "quantization", "bitsandbytes checkpoint flags")
    dtype = text.get("dtype") or text.get("torch_dtype") or cfg.get("dtype") or cfg.get("torch_dtype")
    if dtype and dtype not in ("bfloat16", "float16", "bf16", "fp16"):
        refuse(cv, report, "dtype", f"expected bf16 or fp16, got {dtype}")
    report["decisions"]["weights"] = cfg.get("quantization_config") or dtype or "plain"


def check_expert_index(weights, cfg):
    """Validate every physical layer. ModelOpt indexes can mix NVFP4 and MXFP8."""
    text = cfg["text_config"]
    count = text.get("num_hidden_layers")
    if type(count) is not int or count < 1:
        raise ValueError("missing physical layer count for indexed experts")
    quant = cfg.get("quantization_config") or text.get("quantization_config")
    prefixes = ("model.llm.", "model.language_model.", "model.", "")
    for layer in range(count):
        stems = [f"{prefix}layers.{layer}.mlp.experts." for prefix in prefixes]
        candidates = [
            (stem, names)
            for stem in stems
            for names in (("w13_weight", "w2_weight"), ("gate_up_proj", "down_proj"))
            if any(stem + name in weights for name in names)
        ]
        if len(candidates) != 1:
            raise ValueError(f"missing or ambiguous expert weights at layer {layer}")
        stem, names = candidates[0]
        layouts = []
        for name in names:
            key = stem + name
            if key not in weights:
                raise ValueError(f"missing {key}")
            scale, amax, denom = (
                key + suffix in weights for suffix in ("_scale", "_amax", "_outer_scale_denominator")
            )
            if amax != denom or (amax and not scale) or (quant and not scale):
                raise ValueError(f"incomplete expert scales for {key}")
            if scale and name in ("gate_up_proj", "down_proj"):
                raise ValueError(f"expected dense native expert tensor {key}")
            layouts.append((scale, amax))
        if layouts[0] != layouts[1]:
            raise ValueError(f"inconsistent expert scales at layer {layer}")


def select_files(cv, report, repo, sha, files, cfg):
    names = {"config.json"} | (TEXT_FILES & files)
    if any(n.startswith("packed/") and n.endswith(".safetensors") for n in files):
        refuse(cv, report, "layout", "packed/ weights require a separate decoder")
    if INDEX in files:
        weights = read_json(cv, report, repo, sha, files, INDEX).get("weight_map")
        if (
            not isinstance(weights, dict)
            or not weights
            or not all(
                isinstance(n, str) and re.fullmatch(r"[\w.-]+\.safetensors", n) and n in files
                for n in weights.values()
            )
        ):
            refuse(cv, report, "layout", "checkpoint index must name existing top-level safetensors")
        try:
            check_expert_index(weights, cfg)
        except (KeyError, ValueError) as exc:
            refuse(cv, report, "layout", str(exc))
        names.update(weights.values())
        names.add(INDEX)
    elif "model.safetensors" in files:
        names.add("model.safetensors")
    else:
        refuse(cv, report, "layout", "missing model.safetensors or indexed top-level model shards")
    if "tokenizer.json" not in names:
        refuse(cv, report, "tokenizer", "missing tokenizer.json")
    return sorted(names)


def metadata(cv, report, cfg, read):
    gen = read("generation_config.json")
    tok = read("tokenizer_config.json")
    text = cfg.get("text_config") or {}
    eos = next(
        (part["eos_token_id"] for part in (gen, cfg, text) if part.get("eos_token_id") is not None), None
    )
    vocab = text.get("unpadded_vocab_size") or text.get("vocab_size") or cfg.get("vocab_size")
    eos = eos if isinstance(eos, list) else [eos]
    if type(vocab) is not int or not eos or not all(type(i) is int and 0 <= i < vocab for i in eos):
        refuse(cv, report, "eos", f"expected eos_token_id within the output vocabulary of {vocab} tokens")
    context = next(
        (c[k] for c in (text, cfg, tok) for k in ("max_position_embeddings", "model_max_length") if c.get(k)),
        None,
    )
    if type(context) is not int or not 32 < context < 2**31:
        refuse(cv, report, "context", "no valid source context length")
    return eos, context


def source_template(cv, source, adapter=None):
    # Resolve each repo before overlaying any adapter files on the base.
    for folder in (adapter, source):
        if folder is None:
            continue
        standalone = folder / "chat_template.jinja"
        if standalone.is_file():
            return standalone.read_text()
        inline = cv.get_chat_template(folder)
        if inline:
            return inline
    return ""


def score(rows, reference=None, merge=None):
    """Validate the evidence, including input identity, before assigning a verdict."""
    errors, misses, runs = [], [], []
    replay = free = 0
    if merge is not None:
        check = merge["forward"]
        layout = check.get("layout", {})
        if "merged_peft_exact" in check:
            if check["merged_peft_exact"] is not True:
                errors.append("merged logits differ from PEFT safe merge")
        elif not (
            check.get("skipped")
            and layout.get("checked_factors")
            and layout["checked_factors"] == merge["tensor_count"]
        ):
            errors.append("missing PEFT comparison or adapter layout check")
    if len(rows) != 4 or (reference is not None and len(reference) != len(rows)):
        errors.append("expected four prompts")
    for i, row in enumerate(rows):
        steps = row.get("positions", [])
        if reference is not None and i < len(reference):
            original = reference[i]
            if (
                any(row.get(key) != original.get(key) for key in ("prompt", "text", "input_ids"))
                or len(steps) != len(original["positions"])
                or any(
                    step.get(key) != saved[key]
                    for step, saved in zip(steps, original["positions"])
                    for key in ("reference", "top5", "margin")
                )
            ):
                errors.append(f"prompt {i}: evaluator evidence differs from the saved reference")
                continue
        prefix = list(row.get("input_ids", []))
        answer = row.get("free", {})
        tokens = answer.get("tokens", [])
        text = answer.get("text", "").strip()
        if not prefix or answer.get("input_ids") != prefix or len(steps) != 32 or len(tokens) != 32:
            errors.append(f"prompt {i}: incomplete or different input, free run or replay")
        if (
            len(set(tokens)) <= 1
            or not text.replace("!", "").strip()
            or len({step.get("reference") for step in steps}) <= 1
            or len({step.get("litert") for step in steps}) <= 1
        ):
            errors.append(f"prompt {i}: empty or repeated answer")
        run = 0
        for k, step in enumerate(steps):
            ref = step.get("reference")
            got = step.get("litert")
            top = step.get("top5", [])
            if (
                step.get("position") != k
                or step.get("input_ids") != prefix
                or type(got) is not int
                or type(ref) is not int
                or len(top) != 5
                or len(set(top)) != 5
                or top[0] != ref
                or step.get("margin") is None
            ):
                errors.append(f"prompt {i} position {k}: invalid or missing replay evidence")
            if got == ref:
                replay += 1
            else:
                misses.append(
                    dict(prompt=i, position=k, reference=ref, litert=got, top5=top, margin=step.get("margin"))
                )
                if got not in top:
                    errors.append(f"prompt {i} position {k}: outside top five")
            if k < len(tokens) and tokens[k] == ref:
                free += 1
                if k == run:
                    run += 1
            prefix.append(ref)
        runs.append(run)
    if replay < 120:
        errors.append(f"{replay}/128 replay matches, need 120")
    return {
        "pass": not errors,
        "replay": replay,
        "free": free,
        "first_equal_run": runs,
        "misses": misses,
        "errors": errors,
        "positions": 128,
        "threshold": 120,
    }


def stage(cv, report, work, name, script, *args):
    report["stage"] = name
    cv.write_report(report)
    project = PROJECT if name == "export" else PROJECT / "reference"
    cmd = [
        "uv",
        "run",
        "--frozen",
        "--project",
        str(project),
        "python",
        "-u",
        str(PROJECT / script),
        str(work),
        *map(str, args),
    ]
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
    env.update(
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        RAYON_NUM_THREADS="4",
        TF_NUM_INTRAOP_THREADS="4",
        TF_NUM_INTEROP_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        HF_DEACTIVATE_ASYNC_LOAD="1",
        MALLOC_ARENA_MAX="2",
        TMPDIR=str(work),
    )
    limit = min(76, int(os.environ.get("INKLING_RSS_GIB", "76"))) * GIB
    start = time.monotonic()
    peak = 0
    print(f"Inkling 2 {name}")
    # Share the outer time-cap process group when convert.py is supervising us.
    capped = bool(os.environ.get(cv.CAPPED_CHILD_ENV)) and os.getpgrp() == os.getpid()
    proc = subprocess.Popen(cmd, cwd=work, env=env, start_new_session=not capped)
    group = os.getpgrp() if capped else proc.pid
    try:
        while proc.poll() is None:
            total = 0
            for path in Path("/proc").glob("[0-9]*/statm"):
                try:
                    if os.getpgid(int(path.parent.name)) == group:
                        total += int(path.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
                except (OSError, ValueError, IndexError):
                    continue
            peak = max(peak, total)
            if total > limit or shutil.disk_usage(work).free < 62 * GIB:
                cv.fail(f"stopped {name} at {total / GIB:.2f} GiB RSS or low disk space", stage=name)
            time.sleep(0.2)
    finally:
        if proc.poll() is None:
            if capped:
                for path in Path("/proc").glob("[0-9]*/statm"):
                    pid = int(path.parent.name)
                    try:
                        if pid != os.getpid() and os.getpgid(pid) == group:
                            os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            else:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        report.setdefault("stages", {})[name] = dict(
            peak_rss_bytes=peak, seconds=round(time.monotonic() - start, 2)
        )
        cv.write_report(report)
    if proc.returncode:
        if name == "reference" and (work / "merge_error.txt").exists():
            refuse(cv, report, "adapter", (work / "merge_error.txt").read_text())
        cv.fail(f"{script} exited {proc.returncode}", stage=name, hint="inspect the stage log above")


def snapshot(cv, report, api, repo, sha, files, folder):
    snap, cached = cv.download_source(report, repo, sha, files, max_workers=4)
    rows = cv.verify_source(report, api, repo, sha, snap, files, cached)
    folder.mkdir()
    for name in files:
        (folder / name).symlink_to((snap / name).resolve())
    return dict(repo=repo, revision=sha, files=rows)


def adapter_header(cv, report, api, repo, sha, config, text):
    from httpx import HTTPError
    from huggingface_hub.errors import SafetensorsParsingError

    # convert.py is launched from scripts/. Import the same validation code
    # used by the isolated reference worker without loading its torch stack.
    sys.path.insert(0, str(ROOT))
    try:
        from inkling2.lora_layout import validate_header
    finally:
        sys.path.pop(0)

    try:
        header = api.parse_safetensors_file_metadata(
            repo, "adapter_model.safetensors", revision=sha, token=False
        )
        return validate_header(header.tensors, config, text)
    except (SafetensorsParsingError, HTTPError, ValueError, KeyError, TypeError, IndexError, re.error) as exc:
        refuse(cv, report, "adapter", f"invalid adapter header or config: {exc}")


def run(cv, args, report, info, api, out, cfg, files, *, base=None):
    report["stage"] = "gate"
    decisions = report["decisions"]
    decisions.update(task="text", model_type=TYPE, route=TYPE, text_only=True, images=False)
    decisions["comparison"] = f"The comparison is against the native Transformers class {NATIVE_CLASS}."
    repo, sha = args.model, report["revision"]
    model_repo, model_sha, model_files = repo, sha, files
    adapter_files = []
    if base:
        model_repo, info = base
        model_sha = info.sha
        model_files = {s.rfilename for s in info.siblings}
        ac = read_json(cv, report, repo, sha, files, "adapter_config.json")
        if (
            model_repo not in BASES
            or ac.get("peft_type") != "LORA"
            or "adapter_model.safetensors" not in files
        ):
            refuse(cv, report, "adapter", "expected PEFT LoRA safetensors on Mini or Mini-Base")
        reject_container(cv, report, files)
        record_declarations(report, "adapter_config.json", ac)
        record_declarations(
            report, "adapter/config.json", read_json(cv, report, repo, sha, files, "config.json")
        )
        adapter_files = sorted({"adapter_model.safetensors", "adapter_config.json"} | (files & TEXT_FILES))
        decisions["adapter_files"] = adapter_files
    check_config(cv, report, cfg, model_files, info)
    names = select_files(cv, report, model_repo, model_sha, model_files, cfg)
    decisions["source_files"] = names
    if base:
        decisions["adapter_header"] = adapter_header(cv, report, api, repo, sha, ac, cfg["text_config"])

    def read(name):
        data = read_json(cv, report, model_repo, model_sha, model_files, name)
        record_declarations(report, name, data)
        if name in adapter_files:
            override = read_json(cv, report, repo, sha, files, name)
            record_declarations(report, "adapter/" + name, override)
            data.update({k: v for k, v in override.items() if v is not None})
        return data

    eos, context = metadata(cv, report, cfg, read)
    cache = min(2048, context)
    decisions.update(eos_token_id=eos, context=context, cache_length=cache)
    if args.recipe not in ("int4", "int8") or args.task not in (None, "text"):
        refuse(cv, report, "recipe", "text only, with --recipe int8 or int4")
    if args.smoke or args.gate_script or args.source_check or args.reference:
        refuse(cv, report, "check", "this route uses all four prompts and 128 replay positions")
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0
    if sys.platform != "linux" or os.uname().machine != "x86_64" or not (PROJECT / "uv.lock").is_file():
        cv.fail("Inkling 2 requires the Linux x86-64 checkout and uv", stage="route", code=2)
    # Reserve space before a Hub download as well as during graph construction.
    from huggingface_hub import try_to_load_from_cache

    pending = [(model_repo, model_sha, names)]
    if base:
        pending.append((repo, sha, adapter_files))
    remaining = 0
    for rid, rev, paths in pending:
        for item in api.list_repo_tree(rid, revision=rev):
            if item.path in paths and not isinstance(
                try_to_load_from_cache(rid, item.path, revision=rev), str
            ):
                remaining += item.size
    from huggingface_hub.constants import HF_HUB_CACHE

    cache_root = Path(HF_HUB_CACHE)
    cache_root.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(out).free < 62 * GIB or shutil.disk_usage(cache_root).free < remaining + 62 * GIB:
        cv.fail("insufficient disk space to leave 62 GiB free after download", stage="fetch")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    report.update(stage="fetch", toolchain=cv.toolchain_info())
    cv.write_report(report)
    name = repo.split("/")[-1]
    bundle = (out / f"{name}_{args.recipe}.litertlm").resolve()
    with tempfile.TemporaryDirectory(prefix=".inkling2-", dir=out) as tmp:
        work = Path(tmp).resolve()
        folder = work / "source"
        source = snapshot(cv, report, api, model_repo, model_sha, names, folder)
        command = cv.lock_command(repo, sha, "text", args.recipe)
        if base:
            adapter = work / "adapter"
            report["base_download"] = report["download"]
            source = dict(snapshot(cv, report, api, repo, sha, adapter_files, adapter), base=source)
            command += f" --inkling-base-revision {model_sha}"
        template = source_template(cv, folder, adapter if base else None)
        if base:
            for n in TEXT_FILES.intersection(adapter_files):
                (folder / n).unlink(missing_ok=True)
                (folder / n).symlink_to(adapter / n)
        header = dict(
            uuid=str(uuid.uuid5(uuid.NAMESPACE_URL, command)), creation_timestamp=decisions["commit_date"]
        )
        options = dict(
            target="cpu_gpu",
            task="text_generation",
            use_v2=True,
            trust_remote_code=False,
            delete_in_memory_params=True,
            prefill_lengths=[32, min(1024, cache // 2)] if cache >= 128 else [32],
            cache_length=cache,
            llm_metadata_max_num_tokens_override=context,
            keep_temporary_files=False,
            externalize_weights=True,
            externalize_embedder=True,
            single_token_embedder=True,
            bundle_litert_lm=True,
            use_jinja_template=False,
            jinja_chat_template_override="",
            sampler_top_k=1,
            sampler_temperature=0.0,
        )
        plan = dict(
            eos=eos,
            template=template,
            header=header,
            options=options,
            recipe=args.recipe,
            build_only=args.no_gate,
        )
        (work / "plan.json").write_text(json.dumps(plan))
        if not args.no_gate or base:
            stage(cv, report, work, "reference", "reference_model.py")
            if base:
                report["merge"] = json.loads((work / "merge.json").read_text())
            if not args.no_gate:
                shutil.copyfile(work / "reference.json", out / "inkling2_reference.json")
        stage(cv, report, work, "export", "export_model.py")
        report["metadata"] = json.loads((work / "metadata.json").read_text())
        (work / "checked.litertlm").replace(bundle)
        identity = cv.bundle_identity(bundle)
        if any(identity["system_metadata"].get(k) != v for k, v in header.items()):
            cv.fail("system metadata changed during packaging", stage="bundle")
        report["bundle"] = dict(path=str(bundle), sha256=identity["sha256"], size=identity["size"])
        inputs = [
            Path(__file__).resolve(),
            *PROJECT.glob("*.py"),
            PROJECT / "trim_mapping.c",
            PROJECT / "pyproject.toml",
            PROJECT / "reference/pyproject.toml",
            PROJECT / "recipes" / f"{args.recipe}.json",
            PROJECT / "prompts.json",
            PROJECT / "uv.lock",
            PROJECT / "reference/uv.lock",
        ]
        packages = {}
        for side in (PROJECT, PROJECT / "reference"):
            packages[side.name] = {
                p["name"]: p["version"]
                for p in tomllib.loads((side / "uv.lock").read_text())["package"]
                if "virtual" not in p["source"]
            }
        recipe = dict(
            id=args.recipe,
            export=options,
            system_metadata=header,
            packages=packages,
            sha256={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(inputs)},
        )
        lock = dict(
            lock_version=cv.LOCK_VERSION,
            command=command,
            task="text",
            kind=TYPE,
            source=source,
            recipe=recipe,
            toolchain=report["toolchain"],
            converter=cv.converter_info(),
            host=cv.host_info(),
            bundle=identity,
            gate=None,
        )
        path = out / f"{name}.lock.json"
        cv.write_lock(path, lock)
        report["lock"] = str(path)
        if not args.no_gate:
            stage(cv, report, work, "gate", "evaluate.py", bundle)
            rows = json.loads((work / "check.json").read_text())
            if [row["prompt"] for row in rows] != json.loads((PROJECT / "prompts.json").read_text()):
                cv.fail("expected the four original prompts in order", stage="gate")
            reference = json.loads((out / "inkling2_reference.json").read_text())
            gate = score(rows, reference, report.get("merge"))
            cv.write_json(out / "inkling2_gate.json", dict(prompts=rows, **gate))
            lock["gate"] = report["gate"] = gate
            cv.write_lock(path, lock)
            if not gate["pass"]:
                report["status"] = "converted_gate_failed"
                report["failure"] = cv.failure(
                    "gate",
                    ", ".join(gate["errors"][:5]),
                    hint="read inkling2_gate.json",
                    **cv.failure_fields(),
                )
                cv.write_report(report)
                if getattr(args, "card_check", False):
                    cv.record_card_check(report, out, bundle)
                print(report["failure"]["line"], file=sys.stderr)
                return 1
    report.update(status="built" if args.no_gate else "converted_pass", stage=None)
    cv.write_report(report)
    if getattr(args, "card_check", False):
        cv.record_card_check(report, out, bundle)
    print(f"DONE: {bundle}")
    return 0
