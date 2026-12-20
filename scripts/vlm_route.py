"""fast_vlm image routes for scripts/convert.py."""
import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import suppress
from pathlib import Path

from chat_turns import check_conversation, failure_message, packed_llm_metadata
from hub_retry import check_child, run_child

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "qwen35vl_work"
TORCH_REPO = "https://github.com/john-rocky/litert-torch"
TORCH_REV = "115a13607c730c81018bb9789138a3e5e5119e3d"
PATCH = ROOT / "qwen35_work/qwen35_hybrid_litert_torch.patch"
ENCODER = "vision_encoder_fp16.tflite"
ADAPTER = "vision_adapter_int8.tflite"
TEXT_RESERVE = 1024
PREFILL = "1024,256,64,16,4,1"
CACHE_DEFAULT = 4096  # KV-cache length in tokens unless convert.py --cache says otherwise
FLOAT_FC = "Linear_in_proj_(a|b);"
# --recipe -> (build_recipe form, int4 algorithm, decisions.quantization) of the language decoder. Both keep the token
# table, the output head and the vision files in the same form.
DECODER_RECIPES = {"int8": ("wi8fc", "minmax", "decoder int8; fp16 vision encoder, int8 vision adapter"),
                   "int4": ("wi4b32_wi8", "octav", "decoder linears int4 block 32 (OCTAV) but in_proj_a/b float, token table and "
                                                   "output head int8; "
                                                   "fp16 vision encoder, int8 vision adapter")}


def image_size(value):
    match = re.fullmatch(r"([1-9][0-9]*)x([1-9][0-9]*)", value)
    if not match or any(int(n) % 32 for n in match.groups()):
        raise argparse.ArgumentTypeError("expected WxH with both dimensions positive multiples of 32")
    return value


def supports(cfg):
    cfg = cfg or {}
    vision = cfg.get("vision_config")
    family = cfg.get("model_type")
    return (isinstance(vision, dict) and bool(vision) and isinstance(family, str)
            and family in {"qwen3_5", "granite_docling"})


SOURCE_IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
RUNTIME_IMAGE = "<|vision_start|><image_soft_token><|vision_end|>"


def template_cases(image_path=None):
    from chat_template_dual import ANS, Q, Q2, SYS, messages

    user = messages([("user", "What do you see?")], "parts")
    photo = {"type": "image"}
    if image_path:
        photo["path"] = str(image_path)
    image = [{"role": "user", "content": [photo, *user[0]["content"]]}]
    system = messages([("system", SYS)], "parts")
    history = image + messages([("assistant", ANS)], "parts")
    inline_history = image + messages([("assistant", "<think>\nCount the colors.\n</think>\n\n" + ANS)], "parts")
    followup = messages([("user", Q2)], "parts")
    text_history = messages([("user", Q), ("assistant", ANS)], "parts")
    return {"text_assistant_history": (text_history, False), "text_multi_turn": (text_history + followup, True),
            "text_two_turn_history": (text_history + followup + messages([("assistant", "Paris is in France.")], "parts"),
                                      False),
            "inline_history_before_followup": (inline_history, False),
            "system_history_before_followup": (system + history, False),
            "text": (user, True), "image_text": (image, True),
            "system_text": (system + user, True), "system_image_text": (system + image, True),
            "no_generation_prompt": (user, False), "assistant_history": (history, False),
            "multi_turn": (history + followup, True), "system_multi_turn": (system + history + followup, True),
            "inline_assistant_history": (inline_history + followup, True)}


# Match the two complete outputs as well as the condition. Only their think
# block may depend on the position of a later query. Leave other branches alone.
_HISTORY_OUTPUT = r"""
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}"""


def keep_history_thinking(template):
    # Keep any further conditions on the block (for example, requiring
    # nonempty reasoning). Only the last-query comparison becomes true.
    guard = r"({%- if )loop\.index0 > ns\.last_query_index"
    tail = r"(?=(?: and [^%{}\n]+)? %}" + re.escape(_HISTORY_OUTPUT) + ")"
    edited, count = re.subn(guard + tail, r"\g<1>true", template)
    if count > 1:
        raise ValueError("ambiguous assistant history: multiple matching think-block branches")
    if count:
        # The same characters can also occur in comments or quoted text.
        # Require the edit to hit exactly one executable condition.
        from chat_template_dual import edit_expressions
        checked, edits = edit_expressions(template, r"\bif loop\.index0 > ns\.last_query_index\b",
                                          lambda _: "if true")
        if edits != 1 or checked != edited:
            raise ValueError("could not isolate the assistant think-block condition")
        return edited
    # A source may already preserve history. The prefix checks decide whether
    # it can ship without an edit.
    return template


def compare_conversation(processor, template, chat, generate):
    from chat_template_dual import render_native

    source = processor.apply_chat_template(chat, tokenize=False, enable_thinking=False,
                                           add_generation_prompt=generate)
    bundle = render_native(template, chat, generate)
    mapped = bundle.replace(RUNTIME_IMAGE, SOURCE_IMAGE)
    images = sum(part["type"] == "image" for msg in chat for part in msg["content"])
    prefixes, kept = [], []
    for i, msg in enumerate(chat[:-1]):
        if msg["role"] != "assistant":
            continue
        history = render_native(template, chat[:i + 1], False)
        prefixes.append({"through_message": i, "bundle": history, "is_prefix": bundle.startswith(history)})
        # Only erase a block at the start of this particular assistant's body.
        # Get its contents from the test message, independently of the template.
        before = render_native(template, chat[:i], False).replace(RUNTIME_IMAGE, SOURCE_IMAGE)
        header = "<|im_start|>assistant\n"
        body = msg["content"][0]["text"]
        block = "<think>\n\n</think>\n\n"
        if body.startswith("<think>\n"):
            block, _, body = body.partition("</think>\n\n")
            block += "</think>\n\n"
        pos = len(before + header) - sum(len(item["block"]) for item in kept)
        if (history.replace(RUNTIME_IMAGE, SOURCE_IMAGE) == before + header + block + body + "<|im_end|>\n"
                and mapped[pos:].startswith(block + body) and source[pos:].startswith(body)):
            kept.append({"message": i, "block": block})
            mapped = mapped[:pos] + mapped[pos + len(block):]
    return {"source": source, "bundle": bundle,
            "equal_after_image_mapping": bundle.replace(RUNTIME_IMAGE, SOURCE_IMAGE) == source,
            "kept_think_blocks": kept, "bundle_after_mapping_and_removal": mapped, "prefixes": prefixes,
            "passed": bundle.count(RUNTIME_IMAGE) == images and mapped == source
                      and all(row["is_prefix"] for row in prefixes)}


def prepare_vlm_template(snapshot):
    from chat_template_dual import prove
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    if processor.chat_template is None:
        # Some checkpoints (for example Qwen/Qwen3.5-0.8B-Base) ship the template only in tokenizer_config.json.
        processor.chat_template = processor.tokenizer.chat_template
    source = processor.chat_template
    if isinstance(source, dict):
        source = source.get("default")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("neither the image processor nor the tokenizer has a default chat template")
    if processor.tokenizer.get_chat_template() != source:
        raise ValueError("the tokenizer and processor have different default chat templates")
    proof, template = prove(source, history=False)
    if not proof["pass"]:
        raise ValueError(proof["reason"])
    template = template.replace(SOURCE_IMAGE, RUNTIME_IMAGE)
    if "enable_thinking" in template:
        template = "{% set enable_thinking = enable_thinking | default(false) %}" + template

    template = keep_history_thinking(template)
    cases = {name: compare_conversation(processor, template, chat, generate)
             for name, (chat, generate) in template_cases().items()}
    return template, cases


def bundle_tokenizer(snapshot, work):
    # tokenizer_config.json can add tokens (including <think>) to the raw BPE.
    # Pack the complete encoding and decoding pipeline used by hf_oracle_gen.py.
    from transformers import AutoProcessor

    tokenizer = AutoProcessor.from_pretrained(snapshot, local_files_only=True).tokenizer
    path = work / "tokenizer.json"
    tokenizer.backend_tokenizer.save(str(path))
    return path


def packed_renders(bundle, image):
    import litert_lm

    cpu = litert_lm.Backend.CPU()
    rendered = {}
    with litert_lm.Engine(str(bundle), backend=cpu, vision_backend=cpu, cache_dir=":nocache") as engine:
        for name, (chat, generate) in template_cases(image).items():
            if generate:
                with engine.create_conversation(messages=chat[:-1] or None) as conv:
                    rendered[name] = conv.render_message_to_string(chat[-1])

        metadata = packed_llm_metadata(Path(bundle))
        live = check_conversation(engine, metadata.max_num_tokens if metadata else None)
    return {**rendered, "live_three_turn": live}


def runtime_version(cli, toolchain):
    if Path(cli).resolve() == (Path(sys.executable).parent / "litert-lm").resolve():
        return toolchain["packages"].get("litert-lm", "unknown")
    try:
        version = subprocess.run([cli, "--version"], capture_output=True, text=True, timeout=15, check=True)
        return version.stdout.strip() or "unknown"
    except (OSError, ValueError, subprocess.SubprocessError):
        return "unknown"


RAW_DEADLINE_ENV = "HF_TO_LITERTLM_RAW_DEADLINE"
RAW_SECONDS = 1800


def run_raw_suite(argv, env, deadline):
    preexec = None
    if sys.platform == "linux":
        import ctypes
        prctl = ctypes.CDLL(None).prctl
        parent = os.getpid()

        def preexec():
            # PR_SET_PDEATHSIG misses a parent that died before prctl.
            if prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
                os._exit(2)

    # The suite starts CLI processes of its own. Stop the entire group at the bound.
    with subprocess.Popen(argv, env=env, start_new_session=True, preexec_fn=preexec) as proc:
        try:
            return proc.wait(timeout=max(0, deadline - time.monotonic()))
        finally:
            if proc.returncode is None or proc.returncode < 0:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)


def raw_scores(argv, env, start, limited):
    deadline = start + RAW_SECONDS
    if limited:
        try:
            limit = float(env[RAW_DEADLINE_ENV])
            if not math.isfinite(limit):
                raise ValueError
        except (KeyError, ValueError):
            return {"error": "raw suite skipped: unknown --max-minutes deadline"}
        if limit - start < 90:
            return {"error": "raw suite skipped: less than 90 seconds left before --max-minutes"}
        deadline = min(deadline, limit - 60)
    rc = run_raw_suite(argv, env, deadline)
    if time.monotonic() > deadline:
        return {"error": "raw suite timed out"}
    if rc < 0:
        return {"error": f"raw suite killed by signal {-rc}"}
    if rc not in (0, 1):
        return {"error": f"raw suite exited {rc}"}
    scores = json.loads(argv[-1].read_text())
    from suite_gate_vl import IMAGES, PROMPTS, image_result
    try:
        rows = scores["cases"]
        if (not isinstance(rows, list) or len(rows) != len(IMAGES) * len(PROMPTS)
                or any("blank" not in r or "text" not in r or len(r["other_photos"]) != len(IMAGES) - 1 for r in rows)):
            raise ValueError
        result = image_result(rows, "full")
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError):
        return {"error": "malformed raw suite scores"}
    return dict(scores, **result, would_pass=result["passed"])


def raw_diagnostic(cv, report, argv, env, limited):
    """Only append information to the already complete conversion report."""
    start = time.monotonic()
    try:
        raw = raw_scores(argv, env, start, limited)
    except subprocess.TimeoutExpired:
        raw = {"error": "raw suite timed out"}
    except (Exception, SystemExit) as exc:
        raw = {"error": f"{type(exc).__name__}: {exc}"}
    raw.update(information_only=True, seconds=round(time.monotonic() - start, 3))
    report["image_raw"] = raw
    with suppress(Exception, SystemExit):
        cv.write_report(report)


def run(cv, args, report, info, api, out_dir, cfg):
    out_dir = out_dir.resolve()
    sha = report["revision"]
    report["stage"] = "gate"
    decisions = report["decisions"]
    decisions.update(task="vlm", model_type=cfg.get("model_type"), lock=True)
    if not supports(cfg):
        cv.refuse(report, "vlm_architecture",
                  f"--task vlm needs qwen3_5 or granite_docling with vision_config (got {cfg.get('model_type')!r})",
                  "use a supported image-text checkpoint or select --task text")
    if cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config"):
        cv.refuse(report, "pre_quantized", "the decoder needs float weights", "use the full-precision source repo")
    # Granite Docling has its own grouped int8 decoder.
    recipes = DECODER_RECIPES if cfg["model_type"] == "qwen3_5" else ("int8",)
    if args.recipe not in recipes:
        cv.refuse(report, "vlm_recipe", f"the image route exports an {' or '.join(recipes)} decoder for "
                                        f"{cfg['model_type']}", "use --recipe " + " or ".join(recipes))
    size = getattr(args, "image_size", None)
    if size is not None and cfg["model_type"] != "qwen3_5":
        cv.refuse(report, "image_size", f"--image-size is for the Qwen3.5 image route, not {cfg['model_type']}",
                  "leave out --image-size")
    cache = getattr(args, "cache", None)
    if cache is not None and cfg["model_type"] != "qwen3_5":
        cv.refuse(report, "cache_arg", f"--cache is for the Qwen3.5 image route, not {cfg['model_type']}",
                  "leave out --cache")
    cache = CACHE_DEFAULT if cache is None else cache
    names = cv.pick_source_files({s.rfilename for s in info.siblings or []})
    if "tokenizer.json" not in names or not any(n.endswith(".safetensors") for n in names):
        cv.refuse(report, "vlm_source", "missing tokenizer.json or safetensors", "use a full image-text checkpoint")
    if cfg["model_type"] == "granite_docling":
        from granite_docling_route import run as run_granite_docling
        return run_granite_docling(cv, args, report, api, out_dir, cfg, names)
    try:
        size = image_size("512x512" if size is None else size)
    except argparse.ArgumentTypeError as exc:
        cv.refuse(report, "image_size", f"--image-size: {exc}", "use --image-size 512x512 or another supported size")
    width, height = size.split("x")
    soft_tokens = (int(width) // 32) * (int(height) // 32)
    if soft_tokens + TEXT_RESERVE > cache:
        cv.refuse(report, "image_size", f"{soft_tokens} image tokens plus {TEXT_RESERVE} text tokens exceed "
                  f"the {cache}-token cache", "use a smaller --image-size or a larger --cache")
    text = cfg.get("text_config", {})
    layers = text.get("layer_types")
    # Match Qwen3_5TextConfig when the checkpoint specifies only an interval.
    if layers is None:
        has_linear = text.get("num_hidden_layers", 32) > 0 and text.get("full_attention_interval", 4) > 1
    else:
        # Transformers loads legacy "mamba" entries as linear attention.
        has_linear = any(layer in ("linear_attention", "mamba") for layer in layers)
    if not has_linear:
        cv.refuse(report, "vlm_position_state", "three-axis positions need a linear_attention layer to carry "
                  "the position offset in its convolution state", "use a hybrid Qwen3.5 checkpoint")
    gates = ["8 text answers scored by each question's expected-answer rule, "
             "bar = min(--min-correct, source model float32 score)",
             "9 image/prompt pairs vs source float32 reference with three-axis positions, other photos and black image"]
    if args.smoke:
        gates = ["text smoke"]
    decoder_form, decoder_algo, quantization = DECODER_RECIPES[args.recipe]
    decisions.update(route="fast_vlm", quantization=quantization, source_files=names, image_size=size,
                     vision_encoder=ENCODER, vision_adapter=ADAPTER, decoder_activation="fp32", prefill=PREFILL, cache=cache,
                     float_fc_regex=FLOAT_FC, decoder_exporter=f"{TORCH_REPO}@{TORCH_REV}",
                     decoder_patch=str(PATCH.relative_to(ROOT)), gate_backend="cpu",
                     template_check="compare source prompts with MiniJinja under runtime settings and check assistant history prefixes",
                     gates=[] if args.no_gate else gates)
    def stage(name):
        report["stage"] = name
        cv.write_report(report)

    # Validate the prompts from pinned metadata before fetching weights, including in --check.
    stage("fetch")
    metadata = [n for n in names if n.endswith(cv.SOURCE_SUFFIXES)]
    snap, cached = cv.download_source(report, args.model, sha, metadata)
    cv.verify_source(report, api, args.model, sha, snap, metadata, cached)
    stage("template")
    sys.path.insert(0, str(SCRIPTS))
    from fixtures import ARCHIVE, IMAGES, comparison_fixtures
    from vision_ops import op_hist

    try:
        template, cases = prepare_vlm_template(snap)
    except Exception as e:
        cv.refuse(report, "vlm_template", f"could not render source and bundle prompts: {e}",
                  "check the source chat template and image processor")
    decisions["template"] = cases
    for turn, case in cases.items():
        if not case["passed"]:
            lost = [row["through_message"] for row in case["prefixes"] if not row["is_prefix"]]
            reason = (f"unsupported history template: assistant prefix lost after message {lost[0]}"
                      if lost else "prompt differs beyond the allowed image mapping and retained think block")
            cv.refuse(report, "vlm_template", f"{turn}: {reason}", "see the renders in decisions.template")
    from build_qwen35vl_bundle import session_templates
    try:
        decisions["session_prompt_templates"] = session_templates(template)
    except ValueError as e:
        cv.refuse(report, "vlm_template", str(e), "check the single-turn ChatML prefixes and suffixes")
    if args.check:
        report["status"] = "accepted"
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    # These script overrides change the graph, its calibration, or the oracle.
    # Use the recipe defaults regardless of the calling shell.
    overrides = ("IMG IMG_H IMG_W IMAGE_SIZE IMAGE_H IMAGE_W IMG_RENDER BARRIER FP16SAFE NBLOCKS CALIB_FILES "
                 "LN_SCALES SKIP_EXPORT EMB DECODE VENC_ACT N_NEW FIXTURE_FILES PROMPTS_FILE ORACLE_DEVICE "
                 "TEXT_REFERENCE POS1D QWEN35_MROPE QWEN35_DECODER_RECIPE QWEN35_INT4_ALGO "
                 "PYTHONPATH").split()  # only the decoder export gets PYTHONPATH
    base_env = {k: v for k, v in os.environ.items() if k not in overrides}
    base_env["QWEN35_MROPE"] = "1"

    def command(argv, *, check=True, raise_error=False, hub_read=False, **env):
        line = " ".join(map(str, argv))
        print("+", line, flush=True)
        run = run_child if hub_read else subprocess.run
        proc = run(argv, env={**base_env, **env})
        if hub_read:
            check_child(proc)
        rc = proc.returncode
        if rc and check:
            if raise_error:
                raise subprocess.CalledProcessError(rc, line)
            cv.fail(f"{line[:300]} exited {rc}", stage=report["stage"])
        return rc

    cli = cv.resolve_litert_lm_cli()
    if not cli:
        cv.fail("litert-lm is required to run the bundle checks", stage="gate", hint="run uv sync")
    stage("fetch")
    snap, cached = cv.download_source(report, args.model, sha, names)
    files = cv.verify_source(report, api, args.model, sha, snap, names, cached)
    tc = cv.toolchain_info()
    report["toolchain"] = {k: tc[k] for k in ("id", "python", "pinned_env", "uv_lock_sha256")}
    bundle = out_dir / f"{args.model.split('/')[-1]}-VL_{args.recipe}.litertlm"
    commit_date = decisions["commit_date"]
    header_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{args.model}@{sha}#vlm-{args.recipe}#{tc['id']}"))
    with tempfile.TemporaryDirectory(dir=out_dir, prefix="vlm-") as temp:
        work = Path(temp)
        fixtures = work / "fixtures"
        checkout = work / "litert-torch"
        vis, dec = work / "vision", work / "decoder"
        env = dict(MODEL=str(snap), IMG_H=height, IMG_W=width, CACHE=str(cache), FIXTURES=str(fixtures))
        command(["git", "init", "-q", checkout])
        git = ["git", "-C", checkout]
        fetch = [*git, "fetch", "--depth", "1", TORCH_REPO, TORCH_REV]
        if command(fetch, check=False):
            print("retrying the pinned Git fetch once", flush=True)
            command(fetch)
        command([*git, "checkout", "--detach", TORCH_REV])
        command([*git, "apply", PATCH])
        command([sys.executable, SCRIPTS / "fixtures.py", fixtures], hub_read=True)

        fixture_hashes = {name: cv.sha256_file(fixtures / name) for name in IMAGES}
        stage("convert")
        start = time.monotonic()
        command([sys.executable, SCRIPTS / "convert_qwen35_vision.py", vis], **env)
        vision = json.loads((vis / "result.json").read_text())
        report["vision"] = vision
        if not vision["ok"]:
            cv.fail(f"vision export at {vision['stage']}: {vision.get('error_head')}", stage="convert")
        if not vision["end2end_corr"] >= 0.9999:
            cv.fail(f"float32 vision correlation {vision['end2end_corr']} is below 0.9999", stage="convert")
        command([sys.executable, SCRIPTS / "vision_quant_ab.py", vis], **env)
        vision["quant_ab"] = json.loads((vis / "quant_ab.json").read_text())
        for photo in IMAGES:
            corr = vision["quant_ab"]["fp16/int8"][photo]
            if not corr >= 0.999:
                cv.fail(f"fp16/int8 vision correlation {corr} for {photo} is below 0.999", stage="convert")
        vision["shipped_ops"] = {name: op_hist(vis / name) for name in (ENCODER, ADAPTER)}
        tables = {"encoder fp32": vision["enc_ops"], "adapter fp32": vision["adp_ops"], **vision["shipped_ops"]}
        for part, ops in tables.items():
            if any(ops[key] for key in ("gather", "custom", "flex")):
                cv.fail(f"unsupported vision ops in {part}: {ops}", stage="convert",
                        hint="use the pinned litert-converter from uv.lock")
        vision["sha256"] = {p.name: cv.sha256_file(p) for p in sorted(vis.glob("*.tflite"))}
        cv.write_report(report)
        command([sys.executable, SCRIPTS / "export_qwen35vl_decoder.py", snap, dec],
                IMG_H=height, IMG_W=width, PREFILL=PREFILL, CACHE=str(cache), QWEN35_FLOAT_FC_REGEX=FLOAT_FC,
                QWEN35_DECODER_RECIPE=decoder_form, QWEN35_INT4_ALGO=decoder_algo, PYTHONPATH=str(checkout))
        report["export_seconds"] = round(time.monotonic() - start)
        stage("bundle")
        template_path = work / "chat_template.bundle.jinja"
        template_path.write_text(template)
        command([sys.executable, SCRIPTS / "build_qwen35vl_bundle.py", "--chat-template", template_path,
                 "--locked-header", header_uuid, commit_date],
                DEC=str(dec), VIS=str(vis), IMAGE_H=height, IMAGE_W=width,
                TOK=str(bundle_tokenizer(snap, work)), VENC=ENCODER, VADP=ADAPTER, DEC_ACT="fp32",
                CACHE=str(cache), OUT_DIR=temp, OUT_NAME=bundle.name)
        for directory in (dec, vis, checkout):
            shutil.rmtree(directory)
        packed = work / bundle.name
        ident = cv.bundle_identity(packed)
        ident["system_metadata_pinned"] = (ident["system_metadata"]["uuid"] == header_uuid and
                                           ident["system_metadata"]["creation_timestamp"] == commit_date)
        if not ident["system_metadata_pinned"]:
            cv.fail("packed header differs from the pinned recipe", stage="bundle")
        packed.replace(bundle)
        decisions["executor_metadata"] = "packed from decoder state inputs"
        stem = args.model.split('/')[-1]
        lock_path = out_dir / (f"{stem}.lock.json" if args.recipe == "int8" else f"{stem}-VL_{args.recipe}.lock.json")
        lock_command = cv.lock_command(args.model, sha, "vlm", args.recipe, cache=cache)
        if size != "512x512":
            lock_command += f" --image-size {size}"
        lock = {
            "lock_version": cv.LOCK_VERSION, "task": "vlm",
            "command": lock_command,
            "source": {"repo": args.model, "revision": sha, "commit_date": commit_date, "files": files},
            "recipe": {"id": args.recipe, "decoder": {"form": decoder_form, "algorithm": decoder_algo},
                       "export_kwargs": {"cache_length": cache, "prefill_lengths": PREFILL,
                       "externalize_embedder": True, "single_token_embedder": True},
                       "image_size": size, "encoder": ENCODER, "adapter": ADAPTER, "decoder_activation": "fp32",
                       "float_fc_regex": FLOAT_FC, "exporter": decisions["decoder_exporter"],
                       "patch_sha256": cv.sha256_file(PATCH), "mrope_sha256": cv.sha256_file(SCRIPTS / "mrope.py"),
                       "fixtures": ARCHIVE,
                       "fixture_sha256": fixture_hashes},
            "template": {"sha256": cv.sha256_file(template_path)},
            "toolchain": tc, "converter": cv.converter_info(), "bundle": ident, "check": None,
            "process": {"PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")},
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": cv.host_info(),
        }
        cv.write_lock(lock_path, lock)
        report.update(bundle=str(bundle), bundle_bytes=ident["size"], lock=str(lock_path))
        rendered = cv.read_runtime_renders(bundle, fixtures / next(iter(IMAGES)))
        live = report["chat_turns"] = rendered.pop("live_three_turn")
        decisions["template_runtime"] = rendered
        for name, (_, generate) in template_cases().items():
            if generate and rendered.get(name) != cases[name]["bundle"]:
                cv.fail(f"packed bundle prompt differs for {name}", stage="bundle",
                        hint="compare decisions.template_runtime with decisions.template")
        if live["passed"] is False:
            what, hint = failure_message(live)
            cv.fail(what, stage="generate", hint=hint)
        if not args.no_gate and not args.smoke:
            stage("generate")
            image_start = time.monotonic()
            full = out_dir / "hf_oracle_full.json"
            reference_env = {}
            if not args.reference:
                args.reference = str(out_dir / "author_fp32.json")
                reference_env["TEXT_REFERENCE"] = args.reference
            suite = out_dir / "suite_cpu.json"
            for path in [full, suite, *map(Path, reference_env.values())]:
                path.unlink(missing_ok=True)

            def suite_args(directory, output):
                return [sys.executable, SCRIPTS / "suite_gate_vl.py", bundle, "--backend", "cpu",
                        "--litert-lm", cli, "--full", full, "--fixtures", directory,
                        "--tokenizer", snap, "--blank-control", "--out", output]

            raw_argv = None
            try:
                w, h = int(width), int(height)
                pictures = comparison_fixtures(fixtures, work / f"fixtures_{size}", (w, h))
                command([sys.executable, SCRIPTS / "hf_oracle_gen.py", full], raise_error=True,
                        **reference_env, **dict(env, FIXTURES=str(pictures)))
                suite_work = work / suite.name
                try:
                    rc = command(suite_args(pictures, suite_work), check=False)
                    if not suite_work.is_file():
                        raise ValueError(f"image suite exited {rc} without writing its scores")
                    scores = json.loads(suite_work.read_text())
                    scores["passed"] = scores["passed"] and rc == 0
                    suite_work.replace(suite)
                    report["image_gate"] = scores
                except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                    report["image_gate"] = {"passed": False, "error": str(exc)}
                if pictures != fixtures:
                    import PIL

                    report["image_gate"].update(
                        comparison="fixed input size", width=w, height=h, grid_thw=[1, h // 16, w // 16],
                        merged_grid_hw=[h // 32, w // 32], resizer=f"Pillow {PIL.__version__} RGB bicubic stretch",
                        original_sha256=fixture_hashes, derived_sha256={n: cv.sha256_file(pictures / n) for n in IMAGES},
                        reference_sha256=cv.sha256_file(full), bundle_sha256=ident["sha256"],
                        runtime=runtime_version(cli, tc), runtime_pixel_transform="not checked")
                    # The oracle already stretches each original to exactly these pixels.
                    # Reuse its answers and change only the attachments passed to the CLI.
                    raw_argv = suite_args(fixtures, work / "suite_cpu_raw.json")
            except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as e:
                report["image_gate"] = {"passed": False, "error": str(e)}
            if reference_env and not Path(args.reference).is_file():
                args.reference = None  # no source answers were written: score with the plain bar
            report["image_gate_seconds"] = round(time.monotonic() - image_start)
            cv.write_report(report)
            if raw_argv is not None:
                # Keep the private photos through finalization. Propagate its exit unchanged.
                try:
                    return cv.finish_conversion(args, report, out_dir, bundle, lock, lock_path, gate_backend="cpu")
                except SystemExit as exc:
                    if exc.code in (0, 1) and report["stage"] is None:
                        raw_diagnostic(cv, report, raw_argv, dict(base_env, TMPDIR=temp),
                                       getattr(args, "max_minutes", None))
                    raise
    cv.finish_conversion(args, report, out_dir, bundle, lock, lock_path, gate_backend="cpu")
