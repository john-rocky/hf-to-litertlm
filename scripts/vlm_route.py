"""Explicit Qwen3.5 fast_vlm image route for scripts/convert.py."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "qwen35vl_work"
TORCH_REPO = "https://github.com/john-rocky/litert-torch"
TORCH_REV = "115a13607c730c81018bb9789138a3e5e5119e3d"
PATCH = ROOT / "qwen35_work/qwen35_hybrid_litert_torch.patch"
ENCODER = "vision_encoder_fp16.tflite"
ADAPTER = "vision_adapter_int8.tflite"
PREFILL = "1024,256,64,16,4,1"
FLOAT_FC = "Linear_in_proj_(a|b);"


def wants_vlm(args):
    return args.task == "vlm"


def supports(cfg):
    vision = (cfg or {}).get("vision_config")
    return isinstance(vision, dict) and bool(vision) and cfg.get("model_type") == "qwen3_5"


def run(cv, args, report, info, api, out_dir):
    out_dir = out_dir.resolve()
    sha = report["revision"]
    report["stage"] = "gate"
    cfg = json.loads(cv.hub_text(args.model, "config.json", sha) or "{}")
    decisions = report["decisions"]
    decisions.update(task="vlm", model_type=cfg.get("model_type"), lock=False)
    if not supports(cfg):
        cv.refuse(report, "vlm_architecture",
                  f"--task vlm needs qwen3_5 with vision_config (got {cfg.get('model_type')!r})",
                  "use a Qwen3.5 image-text checkpoint or select --task text")
    if cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config"):
        cv.refuse(report, "pre_quantized", "the decoder needs float weights", "use the full-precision source repo")
    if args.recipe != "int8":
        cv.refuse(report, "vlm_recipe", "the image route exports an int8 decoder", "use --recipe int8")
    names = cv.pick_source_files({s.rfilename for s in info.siblings or []})
    if "tokenizer.json" not in names or not any(n.endswith(".safetensors") for n in names):
        cv.refuse(report, "vlm_source", "missing tokenizer.json or safetensors", "use a full image-text checkpoint")
    gates = ["8 text answers scored by each question's expected-answer rule, "
             "bar = min(--min-correct, source model float32 score)",
             "9 image/prompt pairs vs sequential-position float32 reference, other photos and black image"]
    if args.smoke:
        gates = ["text smoke"]
    decisions.update(route="fast_vlm", source_files=names, image_size=512, vision_encoder=ENCODER,
                     vision_adapter=ADAPTER, decoder_activation="fp32", prefill=PREFILL, cache=4096,
                     float_fc_regex=FLOAT_FC, decoder_exporter=f"{TORCH_REPO}@{TORCH_REV}",
                     decoder_patch=str(PATCH.relative_to(ROOT)), gate_backend="cpu",
                     template_check="compare source and bundle prompts for text and image+text",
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
    from build_qwen35vl_bundle import compare_templates
    from fixtures import IMAGES
    from vision_ops import op_hist

    try:
        cases = compare_templates(snap)
    except Exception as e:
        cv.refuse(report, "vlm_template", f"could not render source and bundle prompts: {e}",
                  "check the source chat template and image processor")
    decisions["template"] = cases
    for turn, case in cases.items():
        if not case["equal"]:
            cv.refuse(report, "vlm_template", f"source and bundle chat prompts differ for {turn}",
                      "compare the rendered prompts in decisions.template")
    if args.check:
        report["status"] = "accepted"
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    # These script overrides change the graph, its calibration, or the oracle.
    # Use the recipe defaults regardless of the calling shell.
    overrides = ("IMG_H IMG_W IMAGE_SIZE IMAGE_H IMAGE_W IMG_RENDER BARRIER FP16SAFE NBLOCKS CALIB_FILES "
                 "LN_SCALES SKIP_EXPORT EMB DECODE VENC_ACT N_NEW FIXTURE_FILES PROMPTS_FILE ORACLE_DEVICE "
                 "TEXT_REFERENCE POS1D PYTHONPATH").split()  # only the decoder export gets PYTHONPATH
    base_env = {k: v for k, v in os.environ.items() if k not in overrides}

    def command(argv, *, check=True, raise_error=False, **env):
        line = " ".join(map(str, argv))
        print("+", line, flush=True)
        rc = subprocess.run(argv, env={**base_env, **env}).returncode
        if rc and check:
            if raise_error:
                raise subprocess.CalledProcessError(rc, line)
            cv.fail(f"{line[:300]} exited {rc}", stage=report["stage"])
        return rc

    cli = cv.resolve_litert_lm_cli()
    if not cli:
        cv.fail("litert-lm is required to pack executor metadata", stage="gate", hint="run uv sync")
    stage("fetch")
    snap, cached = cv.download_source(report, args.model, sha, names)
    cv.verify_source(report, api, args.model, sha, snap, names, cached)
    tc = cv.toolchain_info()
    report["toolchain"] = {k: tc[k] for k in ("id", "python", "pinned_env", "uv_lock_sha256")}
    bundle = out_dir / f"{args.model.split('/')[-1]}-VL_int8.litertlm"
    with tempfile.TemporaryDirectory(dir=out_dir, prefix="vlm-") as temp:
        work = Path(temp)
        fixtures = work / "fixtures"
        checkout = work / "litert-torch"
        vis, dec = work / "vision", work / "decoder"
        env = dict(MODEL=str(snap), IMG="512", FIXTURES=str(fixtures))
        command(["git", "init", "-q", checkout])
        git = ["git", "-C", checkout]
        fetch = [*git, "fetch", "--depth", "1", TORCH_REPO, TORCH_REV]
        if command(fetch, check=False):
            print("retrying the pinned Git fetch once", flush=True)
            command(fetch)
        command([*git, "checkout", "--detach", TORCH_REV])
        command([*git, "apply", PATCH])
        command([sys.executable, SCRIPTS / "fixtures.py", fixtures])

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
                PREFILL=PREFILL, CACHE="4096", QWEN35_FLOAT_FC_REGEX=FLOAT_FC, PYTHONPATH=str(checkout))
        report["export_seconds"] = round(time.monotonic() - start)
        stage("bundle")
        command([sys.executable, SCRIPTS / "build_qwen35vl_bundle.py"], DEC=str(dec), VIS=str(vis),
                TOK=str(snap / "tokenizer.json"), VENC=ENCODER, VADP=ADAPTER, DEC_ACT="fp32",
                CACHE="4096", OUT_DIR=temp, OUT_NAME="raw.litertlm")
        # The raw float decoder alone can take several GB. Packing executor metadata
        # needs only the raw bundle, and temporarily unpacks its sections again.
        for directory in (dec, vis, checkout):
            shutil.rmtree(directory)
        packed = work / bundle.name
        command([sys.executable, ROOT / "scripts/add_executor_metadata.py", work / "raw.litertlm",
                 packed, "--litert-lm", cli])
        packed.replace(bundle)
        (work / "raw.litertlm").unlink()
        report.update(bundle=str(bundle), bundle_bytes=bundle.stat().st_size)
        decisions["executor_metadata"] = "retrofitted"
        if not args.no_gate and not args.smoke:
            stage("generate")
            image_start = time.monotonic()
            oracle = out_dir / "hf_oracle_pos1d.json"
            full = out_dir / "hf_oracle_full.json"
            reference_env = {}
            if not args.reference:
                args.reference = str(out_dir / "author_fp32.json")
                reference_env["TEXT_REFERENCE"] = args.reference
            suite = out_dir / "suite_cpu.json"
            suite_work = work / suite.name
            for path in [full, oracle, suite, *map(Path, reference_env.values())]:
                path.unlink(missing_ok=True)
            try:
                command([sys.executable, SCRIPTS / "hf_oracle_gen.py", full], raise_error=True,
                        **reference_env, **env)
                command([sys.executable, SCRIPTS / "hf_oracle_gen.py", oracle], raise_error=True,
                        POS1D="1", **env)
                rc = command([sys.executable, SCRIPTS / "suite_gate_vl.py", bundle, "--backend", "cpu",
                              "--litert-lm", cli, "--pos1d", oracle, "--full", full, "--fixtures", fixtures,
                              "--tokenizer", snap, "--blank-control", "--out", suite_work], check=False)
                if not suite_work.is_file():
                    raise ValueError(f"image suite exited {rc} without writing its scores")
                scores = json.loads(suite_work.read_text())
                scores["passed"] = scores["passed"] and rc == 0
                suite_work.replace(suite)
                report["image_gate"] = scores
            except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as e:
                report["image_gate"] = {"passed": False, "error": str(e)}
            if reference_env and not Path(args.reference).is_file():
                args.reference = None  # no source answers were written: score with the plain bar
            report["image_gate_seconds"] = round(time.monotonic() - image_start)
            cv.write_report(report)
    cv.finish_conversion(args, report, out_dir, bundle, None, None, gate_backend="cpu")
