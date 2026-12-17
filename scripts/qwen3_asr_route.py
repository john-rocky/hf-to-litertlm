"""Offline transformers Qwen3-ASR to an audio-in LiteRT-LM bundle."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import uuid
import zlib

import asr_route as asr

ROOT = asr.REPO_ROOT
ASR = asr.ASR_ENV
EXPORT = ASR / "export_qwen3_asr.py"
GATE = ROOT / "scripts/qwen3_asr_gate.py"
CLIPS = ASR / "qwen3_asr_clips.py"
PINS = ASR / "fleurs_test.json"
ARCH = "Qwen3ASRForConditionalGeneration"
INDEX = "model.safetensors.index.json"
WINDOW = dict(input_sec=30, cache_length=1024, prefill_lengths=[128])
FLEURS = json.loads(PINS.read_text())


def fleurs_config(card):
    languages = (card or {}).get("language") or []
    first = languages if isinstance(languages, str) else next(iter(languages), "")
    key = str(first).strip().lower().replace("-", "_")
    key = {"zh_yue": "yue", "zh_hk": "yue"}.get(key, key)
    if key in FLEURS["sha256"]:
        config = key
    else:
        code = key.split("_")[0]
        config = FLEURS["aliases"].get(code) or next(
            (k for k in FLEURS["sha256"] if k.split("_")[0] == code), None)
    return None if config == "en_us" else config


def source_files(cv, args, report, cfg, files, info):
    """Resolve only native model weights. A second graph's weights cannot be silently discarded."""
    def refuse(reason, detail):
        cv.refuse(report, reason, detail, f"use an offline {ARCH} checkpoint saved with transformers")

    if "streaming_config.json" in files or cfg.get("streaming_config") is not None:
        refuse("asr_streaming", "streaming_config.json or streaming_config requires a streaming encoder")
    if cfg.get("quantization_config") is not None or files.intersection({"quantize_config.json", "quant_config.json"}):
        refuse("pre_quantized", "the release declares quantized weights")
    if "model.safetensors" in files:
        weights = {"model.safetensors"}
        index = set()
        if INDEX in files:
            refuse("asr_extra_weights", "both model.safetensors and an indexed checkpoint are present")
    elif INDEX in files:
        index = {INDEX}
        try:
            mapping = json.loads(cv.hub_text(args.model, INDEX, report["revision"]) or "{}")["weight_map"]
            weights = set(mapping.values())
        except (ValueError, KeyError, AttributeError, TypeError):
            refuse("no_weights", f"invalid {INDEX} weight_map")
        if not weights or any(not isinstance(w, str) or "/" in w or not w.endswith(".safetensors")
                              or w not in files for w in weights):
            refuse("no_weights", f"{INDEX} must name existing top-level safetensors shards")
    else:
        refuse("no_weights", f"missing model.safetensors or {INDEX}")
    extra = sorted(f for f in files - weights if f.lower().endswith((".safetensors", ".bin", ".pt", ".pth", ".ckpt")))
    if extra:
        refuse("asr_extra_weights", f"extra weights outside the transformers checkpoint: {extra[0]}")
    if cfg.get("architectures") != [ARCH] or not cv.native_model_type("qwen3_asr"):
        refuse("remote_code" if cfg.get("auto_map") else "asr_layout", f"expected native {ARCH}")
    for key, mt in (("audio_config", "qwen3_asr_encoder"), ("text_config", "qwen3")):
        part = cfg.get(key)
        if not isinstance(part, dict) or part.get("model_type", mt) != mt:
            refuse("asr_layout", f"expected top-level {key} for {mt}")
        if part.get("quantization_config") is not None:
            refuse("pre_quantized", f"{key} declares quantized weights")
    params = getattr(getattr(info, "safetensors", None), "parameters", None) or {}
    if any(dtype not in {"F32", "F16", "BF16"} for dtype in params):
        refuse("pre_quantized", f"expected floating-point model weights, found {sorted(params)}")
    if "tokenizer.json" not in files:
        refuse("asr_no_tokenizer", "missing tokenizer.json for the audio prompt")
    if not files.intersection({"processor_config.json", "preprocessor_config.json"}):
        refuse("asr_layout", "missing audio processor configuration")
    metadata = files.intersection({*asr.SOURCE_FILES, "chat_template.jinja", "chat_template.json",
                                   "special_tokens_map.json", "added_tokens.json"}) | index
    return sorted(metadata), sorted(weights)


def validate_native(snap, params):
    """Instantiate only the native structure and processor before requesting tensors."""
    import torch
    import transformers as hf

    cfg = hf.AutoConfig.from_pretrained(snap, local_files_only=True, trust_remote_code=False)
    with torch.device("meta"):
        model = hf.Qwen3ASRForConditionalGeneration(cfg)
    expected = sum(p.numel() for p in model.parameters())
    # Tied output embeddings can be stored once or as two equal tensors.
    if params and params not in (expected, sum(p.numel() for p in model.state_dict().values())):
        raise ValueError(f"native model expects {expected} parameters, Hub reports {params}")
    proc = hf.AutoProcessor.from_pretrained(snap, local_files_only=True, trust_remote_code=False)
    if not isinstance(proc, hf.Qwen3ASRProcessor) or proc.audio_token_id != cfg.audio_token_id:
        raise ValueError("incompatible processor or audio_token_id")
    prompt = proc.apply_chat_template([{"role": "user", "content": [{"type": "audio", "audio": "x"}]}],
                                      add_generation_prompt=True, tokenize=False)
    if prompt.count("<|audio_pad|>") != 1:
        raise ValueError("chat template must render one audio placeholder")
    audio = cfg.audio_config
    if audio.output_dim != cfg.text_config.hidden_size:
        raise ValueError("incompatible projector and language model dimensions")
    if audio.n_window != 50 or audio.n_window_infer < 100:
        raise ValueError("expected 100-frame mel chunks and at least one chunk per attention window")
    for k, v in dict(n_fft=400, sampling_rate=16000, hop_length=160, feature_size=audio.num_mel_bins,
                     n_window=50, dither=0, padding_value=0).items():
        if getattr(proc.feature_extractor, k) != v:
            raise ValueError(f"unsupported feature extractor, expected {k}={v}")
    return 13 * (audio.n_window_infer // 100)


def prepare(cv, work, lang, smoke):
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, str(ASR))
    from smoke import DUMMY_SHA256
    plan = {"en": dict(asr.CLIPS, count=1 if smoke else 73, sha256=DUMMY_SHA256)}
    if lang and not smoke:
        plan[lang] = dict(repo=FLEURS["repo"], revision=FLEURS["revision"], count=30,
                          file=f"parquet-data/{lang}/test-00000-of-00001.parquet", sha256=FLEURS["sha256"][lang])
    for spec in plan.values():
        spec["path"] = hf_hub_download(spec["repo"], spec["file"], repo_type="dataset",
                                       revision=spec["revision"], token=False)
    (work / "plan.json").write_text(json.dumps(plan))
    cmd = asr.side_env([CLIPS, work])
    if not cmd or subprocess.call(cmd, env=asr.side_env_vars()):
        cv.fail("could not prepare the pinned audio with the asr environment", stage="fetch")


def tokenizer_hash(bundle):
    from litert_lm_builder.litertlm_peek import read_litertlm_header
    from litert_lm_builder.litertlm_header_schema_py_generated import AnySectionDataType

    sections = read_litertlm_header(str(bundle), io.StringIO()).SectionMetadata()
    with bundle.open("rb") as f:
        for i in range(sections.ObjectsLength()):
            section = sections.Objects(i)
            if section.DataType() == AnySectionDataType.HF_Tokenizer_Zlib:
                f.seek(section.BeginOffset())
                raw = f.read(section.EndOffset() - section.BeginOffset())
                return hashlib.sha256(zlib.decompress(raw[8:])).hexdigest()
    raise ValueError("missing HF tokenizer section")


def run(cv, args, report, cfg, files, info, api, out_dir):
    if args.recipe != "int8":
        cv.refuse(report, "asr_recipe", "Qwen3-ASR supports int8", "use the default recipe")
    metadata, weights = source_files(cv, args, report, cfg, files, info)
    sha = report["revision"]
    decisions = report["decisions"]
    params = getattr(getattr(info, "safetensors", None), "total", None)
    lang = fleurs_config(getattr(info, "card_data", None))
    names = sorted(metadata + weights)
    decisions.update(source_files=names, params=params, fleurs=lang, window=WINDOW, prompt="litert",
                     runtime="LiteRT-LM CPU", encoder="fp16", lm="dynamic_wi8_afp32", embedder="int8")
    snap, cached = cv.download_source(report, args.model, sha, metadata)
    metadata_seconds = report.get("download", {}).get("seconds", 0)
    try:
        decisions["attention_window_tokens"] = validate_native(snap, params)
    except (ValueError, TypeError, KeyError, OSError, AttributeError, ImportError, RuntimeError) as exc:
        cv.refuse(report, "asr_layout", f"transformers cannot use this Qwen3-ASR layout: {exc}",
                  "save the native model, processor and chat template with transformers")
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    out_dir = out_dir.resolve()
    report["stage"] = "fetch"
    cv.write_report(report)
    name = args.model.split("/")[-1]
    bundle = out_dir / f"{name}_int8.litertlm"
    lock = out_dir / f"{name}.lock.json"
    gate_json = out_dir / "asr_gate.json"
    with TemporaryDirectory(dir=out_dir) as tmp:
        work = Path(tmp)
        if not args.no_gate:
            prepare(cv, work, lang, args.smoke)
        snap, cached_weights = cv.download_source(report, args.model, sha, weights)
        report["download"].update(files=len(names), files_already_cached=len(cached | cached_weights),
                                  seconds=round(metadata_seconds + report["download"]["seconds"], 1))
        source = cv.verify_source(report, api, args.model, sha, snap, names, cached | cached_weights)
        toolchain = cv.toolchain_info()
        # transformers also reads files of a cached snapshot that this run did not list or hash.
        snapshot, snap = snap, work / "source"
        snap.mkdir()
        for file in names:
            (snap / file).symlink_to((snapshot / file).resolve())
        report["toolchain"] = {k: toolchain[k] for k in ("id", "python", "pinned_env", "uv_lock_sha256")}
        header = dict(uuid=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{args.model}@{sha}#asr-int8#{toolchain['id']}")),
                      creation_timestamp=decisions["commit_date"])
        report["stage"] = "convert"
        cv.write_report(report)
        start = time.monotonic()
        rc = subprocess.call([sys.executable, EXPORT, snap, work, header["uuid"], header["creation_timestamp"]])
        if rc or not (work / "model.litertlm").is_file():
            cv.fail(f"{EXPORT.name} exit {rc}, see the export log", stage="convert")
        report["export_seconds"] = round(time.monotonic() - start, 2)
        report["export"] = json.loads((work / "export.json").read_text())
        report["stage"] = "bundle"
        identity = cv.bundle_identity(work / "model.litertlm")
        identity["file"] = bundle.name
        report["export"]["tokenizer_sha256"] = tokenizer_hash(work / "model.litertlm")
        if report["export"]["tokenizer_sha256"] != cv.sha256_file(snap / "tokenizer.json"):
            cv.fail("packed tokenizer differs from the pinned tokenizer.json", stage="bundle")
        report["bundle"] = dict(path=str(bundle), size=identity["size"], sha256=identity["sha256"],
                                sections=[s["type"] for s in identity["sections"]])
        (work / "model.litertlm").replace(bundle)
        gate_json.unlink(missing_ok=True)
        scripts = [Path(__file__), EXPORT, GATE, CLIPS, PINS, ASR / "smoke.py", ASR / "uv.lock",
                   ROOT / "scripts/paired_asr.py",
                   ROOT / "scripts/quant_recipes.py", *[ROOT / "qwen3_asr17_work" / f for f in
                   ("common.py", "export_bundle.py", "templates.py", "encoder_window.py")]]
        recipe = dict(id=args.recipe, export=dict(WINDOW, task="automatic_speech_recognition",
                      quantization_recipe="dynamic_wi8_afp32", encoder="fp16", log_mel="float32", prompt="litert"),
                      scripts={str(s.relative_to(ROOT)): cv.sha256_file(s) for s in scripts}, system_metadata=header)
        record = dict(lock_version=cv.LOCK_VERSION, task="asr", command=cv.lock_command(args.model, sha, "asr", "int8"),
                      source=dict(repo=args.model, revision=sha, commit_date=decisions["commit_date"], files=source),
                      recipe=recipe, toolchain=toolchain, converter=cv.converter_info(), bundle=identity,
                      process={"PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")}, gate=None,
                      built_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), host=cv.host_info())
        cv.write_lock(lock, record)
        report["lock"] = str(lock)
        if not args.no_gate:
            report["stage"] = "gate"
            cv.write_report(report)
            start = time.monotonic()
            rc = subprocess.call([sys.executable, GATE, work, bundle, snap])
            if rc not in (0, 1) or not (work / gate_json.name).exists():
                cv.fail(f"{GATE.name} exit {rc} without a comparison", stage="gate")
            (work / gate_json.name).replace(gate_json)
            data = json.loads(gate_json.read_text())
            rows = data.pop("clips")
            plan = json.loads((work / "plan.json").read_text())
            if (set(data["languages"]) != set(plan) or
                    len(rows) + len(data["excluded"]) != sum(spec["count"] for spec in plan.values())):
                cv.fail("asr_gate.json does not hold the planned recordings", stage="gate")
            gate = dict(data, clips=len(rows), exit=rc, kind="smoke" if args.smoke else "gate")
            record["gate"] = gate
            cv.write_lock(lock, record)
            report.update(gate=gate, gate_seconds=round(time.monotonic() - start, 2))
            report["check"] = {"engine": data["runtime"], "backend": "cpu", "pass": data["pass"],
                               "answer_head": rows[0]["litert"][:120], "seconds": rows[0]["litert_s"]}
            if rc or not data["pass"]:
                report["status"] = "smoke_failed" if args.smoke else "converted_gate_failed"
                failed = [k for k, v in gate["languages"].items() if not v["pass"]]
                report["failure"] = cv.failure("gate", f"Qwen3-ASR comparison failed for {', '.join(failed)}",
                                               hint="read the per-clip edits in asr_gate.json", **cv.failure_fields())
                cv.write_report(report)
                print(report["failure"]["line"], file=sys.stderr)
                return 1
    report.update(stage=None, status="built" if args.no_gate else "smoke_pass" if args.smoke else "converted_pass")
    cv.write_report(report)
    print(f"{report['status']} {bundle}")
    return 0
