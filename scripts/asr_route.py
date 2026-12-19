"""convert.py's speech recognition route: Speech2TextMetadata, Qwen3-ASR audio bundles and a Granite NAR host.

    uv run python scripts/convert.py <org>/<model> --task asr [--revision SHA] [--smoke] [--check]

Taken with --task asr, or without it when config.json's model_type is a standalone speech recognition type. Today
it converts transformers' ParakeetForTDT checkpoints (model_type parakeet_tdt: nvidia/parakeet-tdt-0.6b-v3 and its
finetunes saved by transformers), NeMo .nemo-only repos of the same FastConformer + TDT family (asr/nemo_to_hf.py
writes the transformers layout first: nvidia/parakeet-tdt-0.6b-v2), Cohere Transcribe 2 (model_type cohere_asr_v2:
CohereLabs/cohere-transcribe-2.0 and -nano) and Cohere Transcribe 03-2026 and its finetunes (model_type cohere_asr;
the gated Cohere repos stop at convert.py's gated check before this route), and Whisper / Distil-Whisper
(model_type whisper). Pinned Granite Speech NAR uses run_nar below and writes LiteRT graphs and a host
(docs/granite-nar.md). Other speech recognition types are refused with a reason. For the bundle route,
see the field by field match with litert-torch PR #1426 and the measurements in docs/asr-route.md.

  1. entry gate   config.json and the repo's files (convert.py's gated check has already run)
  2. fetch        the configs, tokenizer.json and the safetensors at the pinned commit, each checked against the Hub
  3. convert      asr/export_<model_type>.py in this environment (litert-torch 0.11.1, transformers 5.14.1): the
                  encode / decode (/ decode_1) graphs, int8 by default (dynamic_wi8_afp32), PyTorch checks
  4. bundle       asr/pack_speech2text.py in the asr/ environment (asr/uv.lock: litert-lm-builder 0.19.0) with the
                  source commit timestamp and a deterministic UUID
  5. gate         compare MediaPipe AudioTranscriber with the original on the same English LibriSpeech audio
                  (73 clips, one for --smoke). Both run on CPU. See paired_asr.py for the decision.

Writes out/<name>/<name>_<recipe>.litertlm, <name>.lock.json, convert_report.json, asr_work/ (the .tflite files and
the export record) and asr_gate.json. The report's status words and its check / export_seconds / gate_seconds
fields are the LLM path's (smoke_pass, converted_pass, built, ...), so a tool that reads convert_report.json
reads both routes the same way; the first clip is the check. Exit codes as convert.py: 0 converted and gated, 1 the gate failed, 2 refused, 3 failed.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parent.parent
ASR_ENV = REPO_ROOT / "asr"
NEMO_TO_HF = ASR_ENV / "nemo_to_hf.py"  # a .nemo-only repo -> the ParakeetForTDT layout the Parakeet export reads
EXPORTERS = {"whisper": ASR_ENV / "export_whisper.py",
             "parakeet_tdt": ASR_ENV / "export_parakeet_tdt.py",
             "cohere_asr_v2": ASR_ENV / "export_cohere_asr_v2.py",
             "cohere_asr": ASR_ENV / "export_cohere_asr.py"}
# Default export windows. Parakeet uses 5 s and four slots unless the exact revision opts in below.
# Whisper and Cohere Transcribe use the Whisper runtime's 30 s window with 192 token slots (the
# decoder prompt included: 6 tokens for cohere_asr_v2, 10 for cohere_asr; transformers wrote 126 for the longest
# LibriSpeech dummy clip, 29.4 s, with cohere_asr_v2's nano).
WINDOWS = {"whisper": {"input_sec": 30.0, "decode_tokens": 192},
           "parakeet_tdt": {"input_sec": 5.0, "stateful_after": 4},
           "cohere_asr_v2": {"input_sec": 30.0, "decode_tokens": 192},
           "cohere_asr": {"input_sec": 30.0, "decode_tokens": 192}}
# Each measured revision opts into padding inference, explicit FFT framing and a window in seconds.
PARAKEET_PADDING = {
    # Passed Polish and English gates, 5 s failed Polish. At 8 s there were
    # 977 errors in 14,388 Polish words and 40 in 1,150 English words.
    ("shefowl/parakeet-tdt-0.6b-pl", "7c18d10a360b8e6fdb6cd904d25c07dd737f2413"): 8.0,
    # 17 s failed the four-language check. On new recordings (Linux CPU, 2026-12-19), word errors for
    # original / old 5 s / 17 s were
    # English 139 / 489 / 146 of 6,830, German 187 / 314 / 174 of 3,322,
    # French 166 / 395 / 175 of 3,957, Spanish 158 / 274 / 197 of 4,028.
    # English, German and French passed the paired rule. Spanish failed when 1751/3165183570881615798.wav
    # began in English, from 0 to 30 errors in 41 words.
    # On a four-core x86 Linux CPU, audio to first interim text rose from 4.8 s to 10.2 s.
    # From an earlier 8 s bundle to 17 s, peak memory rose from 1,471.7 to 1,671.7 MiB and the file grew
    # from 615,505,200 to 621,132,592 bytes.
    # Use --parakeet-window 8 for earlier text (see docs/asr-route.md).
    ("nvidia/parakeet-tdt-0.6b-v3", "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"): 17.0,
}
# Standalone speech recognition model types this route answers for (with a refusal when unsupported).
# Other LLM-based speech models (granite_speech, voxtral, ...) are separate: those are audio-in
# LLM bundles (LlmMetadata + an audio encoder), REPRODUCE.md "Qwen3-ASR-1.7B" and the other audio-in entries.
STANDALONE_ASR = {
    "granite_speech_nar": "only the pinned IBM checkpoint has a static writer (docs/granite-nar.md)",
    "parakeet_tdt": None,
    "cohere_asr_v2": None,
    "cohere_asr": None,
    "parakeet_ctc": "an encoder-only CTC graph (Speech2TextMetadata TF_LITE_AUDIO_ENCODER); this route exports "
                    "TDT only so far",
    "parakeet_rnnt": "RNN-T without durations: LiteRT-LM v0.19.0's Parakeet runtime decodes TDT logits",
    "whisper": None,
    "moonshine": "Moonshine's encoder-decoder graph is not exported by this route",
    "nemotron_asr_streaming": "a cache-aware streaming RNN-T; Speech2TextModelType has no entry for it "
                              "(nemotron_asr_stream_work/ converts it to plain .tflite graphs for a host loop)",
    "nemotron3_5_asr": "a cache-aware streaming RNN-T; Speech2TextModelType has no entry for it "
                       "(nemotron_asr_stream_work/ converts it to plain .tflite graphs for a host loop)",
}
SOURCE_FILES = ("config.json", "generation_config.json", "processor_config.json", "preprocessor_config.json",
                "tokenizer.json", "tokenizer_config.json")
ORIGINAL_ENV = {"whisper": "root", "parakeet_tdt": "audio", "cohere_asr": "audio", "cohere_asr_v2": "cohere-v2"}
V2_PROCESSOR = {"chat_template.jinja", "alignment_tokenizer/tokenizer.json",
                "alignment_tokenizer/tokenizer_config.json"}
# Only Granite NAR uses the absolute bars.
SMOKE_CLIPS, SMOKE_BAR = 1, 0.2
# asr/smoke.py steps (its FAIL line) that fail outside the bundle: the run fails at that stage, with no gate verdict
SMOKE_INFRA = {"args": "gate", "imports": "engine-load", "clips": "fetch", "report": "gate"}
GATE_CLIPS, GATE_BAR = 73, 0.10
# the gate's clips (asr/smoke.py checks the file's sha256): 73 LibriSpeech dev-clean utterances, CC BY 4.0
CLIPS = {"repo": "hf-internal-testing/librispeech_asr_dummy", "revision": "5be91486e11a2d616f4ec5db8d3fd248585ac07a",
         "file": "clean/validation-00000-of-00001.parquet"}


# This checkpoint has auto_map. Only this exact revision has a static, data-only writer.
NAR_MODEL = "ibm-granite/granite-speech-4.1-2b-nar"
NAR_PIN = "2a43cb08122f9ec35ecfa12f67dc7d8a242dae6d"
NAR_SOURCE = {
    "config.json": "d6c760e672df122eedd873adb77a318b785221b06f9fbe9db08c51a1f8302936",
    "preprocessor_config.json": "e12be1e9d4ec5c459741328f28d9d8c00c3c688e8fe4230a6ec28df5470db8b3",
    "model.safetensors": "a187681b05e9598028b6177bba4588a27a76b97ab6840870877d69e1770a5094",
    "tokenizer.json": "64c10a88b2495872bd7da5a885861a1757d9c23590c40fd378546ae176d280f6",
    "README.md": "e4b15fab1cd6619ad0d5fab77fa4f129d0f50fa090c329b05622343e62704541",
}


def run_nar(cv, args, report, out_dir):
    """Pinned NAR route. Speech2TextMetadata has no session for a parallel CTC editor."""
    from huggingface_hub import hf_hub_download, snapshot_download

    command = cv.lock_command(NAR_MODEL, NAR_PIN, "asr", args.recipe)
    report["decisions"].update(task="asr", model_type="granite_speech_nar", runtime="LiteRT CPU",
                               max_seconds=30, encoder_block=200, editor_passes=1)
    if args.model != NAR_MODEL or args.revision not in (None, NAR_PIN):
        cv.refuse(report, "nar_source", "the static writer requires the pinned Granite Speech NAR source", command)
    if args.recipe not in ("float32", "int8", "int4"):
        cv.refuse(report, "asr_recipe", "Granite Speech NAR supports float32, int8 and mixed int4",
                  "choose --recipe int8")
    if args.curated or args.reference or args.source_check or args.check_script:
        cv.refuse(report, "nar_gate", "NAR has its own LibriSpeech gate", command)
    report["revision"] = NAR_PIN
    names = ["config.json", "preprocessor_config.json", "README.md"] if args.check else list(NAR_SOURCE)
    snap = Path(snapshot_download(NAR_MODEL, revision=NAR_PIN, allow_patterns=names, token=False))
    for name in names:
        if not (snap / name).is_file() or cv.sha256_file(snap / name) != NAR_SOURCE[name]:
            cv.refuse(report, "nar_digest", f"missing or different pinned file {name}", command)
    report["decisions"]["source_files"] = names
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    from granite_nar_writer import export
    checker = ASR_ENV / "check_granite_nar.py"
    runner = ASR_ENV / "granite_nar.py"
    out_dir = out_dir.resolve()
    clips, bar = (SMOKE_CLIPS, SMOKE_BAR) if args.smoke else (GATE_CLIPS, GATE_BAR)
    with TemporaryDirectory(dir=out_dir) as tmp:
        work = Path(tmp)
        if not args.no_gate:
            parquet = hf_hub_download(CLIPS["repo"], CLIPS["file"], repo_type="dataset",
                                      revision=CLIPS["revision"], token=False)
            cmd = side_env([checker, work / "clips", "--prepare", parquet, "--clips", clips])
            if not cmd or subprocess.call(cmd, env=side_env_vars()):
                cv.fail("preparing LibriSpeech clips requires uv and the asr environment", stage="fetch")
        report["stage"] = "convert"
        cv.write_report(report)
        start = time.monotonic()
        export(snap, work, args.recipe)
        for src, dest in ((snap / "tokenizer.json", "tokenizer.json"), (snap / "README.md", "MODEL_CARD.md"),
                          (REPO_ROOT / "LICENSE", "LICENSE"), (runner, runner.name)):
            shutil.copyfile(src, work / dest)
        report["export_seconds"] = round(time.monotonic() - start, 2)
        artifacts = {p.name: dict(size=p.stat().st_size, sha256=cv.sha256_file(p))
                     for p in sorted(work.iterdir()) if p.is_file()}
        gate = None
        if not args.no_gate:
            report["stage"] = "gate"
            cv.write_report(report)
            start = time.monotonic()
            rc = subprocess.call([sys.executable, checker, work / "clips", "--model", work,
                                  "--clips", str(clips), "--bar", str(bar)])
            if rc not in (0, 1) or not (work / "asr_gate.json").exists():
                cv.fail(f"{checker.name} exit {rc} without a gate verdict", stage="gate")
            result = json.loads((work / "asr_gate.json").read_text())
            gate = {k: v for k, v in result.items() if k != "clips"}
            gate.update(clips=clips, first=result["clips"][0], exit=rc)
            report.update(gate=gate, gate_seconds=round(time.monotonic() - start, 2))
            report["check"] = {"engine": gate["runtime"], "backend": "cpu", "pass": gate["pass"],
                               "answer_head": gate["first"]["text"][:120], "seconds": gate["first"]["transcribe_s"]}
        lock = out_dir / (NAR_MODEL.split("/")[-1] + ".lock.json")
        scripts = [Path(__file__), REPO_ROOT / "scripts/granite_nar_writer.py", REPO_ROOT / "scripts/wemm_writer.py",
                   runner, checker, ASR_ENV / "granite_nar_reference.json", ASR_ENV / "smoke.py", ASR_ENV / "uv.lock"]
        hashes = {str(s.relative_to(REPO_ROOT)): cv.sha256_file(s) for s in scripts}
        for name in artifacts:
            (work / name).replace(out_dir / name)
        (out_dir / "asr_gate.json").unlink(missing_ok=True)
        if gate:
            (work / "asr_gate.json").replace(out_dir / "asr_gate.json")
        cv.write_lock(lock, dict(lock_version=cv.LOCK_VERSION, task="asr", kind="granite-nar", command=command,
                                 source=dict(repo=NAR_MODEL, revision=NAR_PIN, files=NAR_SOURCE),
                                 recipe=dict(id=args.recipe, scripts=hashes), gate=gate,
                                 toolchain=cv.toolchain_info(), converter=cv.converter_info(), artifacts=artifacts))
    report.update(lock=str(lock), artifacts=artifacts)
    if gate and not gate["pass"]:
        report["status"] = "smoke_failed" if args.smoke else "converted_gate_failed"
        report["failure"] = cv.failure("gate", f"NAR gate failed, WER {gate['wer']} on {clips} clips",
                                       hint="read asr_gate.json for word errors and empty transcripts",
                                       **cv.failure_fields())
        cv.write_report(report)
        print(report["failure"]["line"], file=sys.stderr)
        return 1
    status = "smoke_pass" if args.smoke else "converted_pass"
    report.update(stage=None, status=status if gate else "built")
    cv.write_report(report)
    summary = f", WER {gate['wer']:.4f}, against IBM {gate['wer_vs_ibm']:.4f}" if gate else ""
    print(f"{report['status']} {out_dir}{summary}")
    return 0


def nemo_file(files):
    """The one top-level .nemo file of a repo that has no config.json (NeMo's own format), else None."""
    nemo = sorted(f for f in files if "/" not in f and f.endswith(".nemo"))
    return nemo[0] if len(nemo) == 1 and "config.json" not in files else None


def asr_tagged(info):
    """The repo says it is speech recognition (its pipeline tag or a tag): the one sign of an ASR .nemo before
    its archive is downloaded (asr/nemo_to_hf.py reads what model it holds, and refuses a non-TDT one, after)."""
    tags = set(getattr(info, "tags", None) or []) | {getattr(info, "pipeline_tag", None)}
    return "automatic-speech-recognition" in tags


def wants_asr(args, cfg, files=(), info=None):
    """--task asr, a standalone ASR model_type, or a single .nemo in a repo tagged automatic-speech-recognition."""
    return args.task == "asr" or (args.task is None and ((cfg or {}).get("model_type") == "qwen3_asr"
                                                         or (cfg or {}).get("model_type") in STANDALONE_ASR
                                                         or (nemo_file(files) is not None and asr_tagged(info))))


def clip_file():
    """The gate's clip parquet through the Hugging Face cache (HF_HUB_CACHE decides where; a batch runner can
    fill its cache beforehand with this function)."""
    from huggingface_hub import hf_hub_download
    return hf_hub_download(CLIPS["repo"], CLIPS["file"], repo_type="dataset", revision=CLIPS["revision"])


def side_env(cmd):
    """A command in the asr/ environment (uv run --frozen --project asr)."""
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        return None
    return [uv, "run", "--frozen", "--project", str(ASR_ENV), "python", *map(str, cmd)]


def side_env_vars():
    """This process's environment without the variables that point uv at the converter's own environment:
    with UV_PROJECT_ENVIRONMENT set, `uv run --project asr` would install asr/uv.lock's packages into it."""
    return {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}


def run_original(mt, snapshot, metadata, work):
    """Use only the verified checkpoint and the same audio as AudioTranscriber."""
    extra = ORIGINAL_ENV[mt]
    env = side_env_vars()
    if extra == "root":
        cmd = [sys.executable]
    else:
        project = ASR_ENV / "reference"
        # Concurrent conversions must not switch transformers under a running process.
        env["UV_PROJECT_ENVIRONMENT"] = str(project / ".venv" / extra)
        cmd = [os.environ.get("UV") or shutil.which("uv"), "run", "--frozen", "--project", project,
               "--extra", extra, "python"]
    p = subprocess.run([*cmd, ASR_ENV / "original.py", mt, snapshot, metadata, work],
                       env=env, stderr=subprocess.PIPE, text=True)
    sys.stderr.write(p.stderr[-4000:])
    if p.returncode:
        last = (p.stderr.strip().splitlines() or [""])[-1]
        raise RuntimeError(f"original.py exit {p.returncode}: {last}")
    return json.loads((work / "original.json").read_text())


def score_bundle(data, source, count):
    """Keep the original smoke report fields, recomputing every score from the paired texts."""
    from paired_asr import score

    rows = data["clips"]
    ids = [r["id"] for r in source["clips"]]
    if len(ids) != count or len(set(ids)) != count or ids != [r["id"] for r in rows]:
        raise ValueError(f"expected {count} matching clips from the original and the bundle")
    for row, ref in zip(rows, source["clips"], strict=True):
        row.update(original=ref["original"], original_s=ref["original_s"], litert=row["text"])
    en = score(rows, ids, "en", chat=False)
    empty_originals = [dict(id=row["id"], reason=f"original transcript has no words for clip {row['id']}")
                       for row in rows if row["original_units"] == 0]
    if empty_originals:
        en["failures"] = empty_originals + en["failures"]
        en["pass"] = False
    for row in rows:
        row.update(edits=row["litert_edits"], ref_words=row["units"])
    data.update(comparison="compared", languages={"en": en}, wer=round(en["litert_rate"], 4),
                bar=round(en["original_rate"] + 0.01, 4), original={k: v for k, v in source.items() if k != "clips"})
    data["pass"] = en["pass"]


def paired_gate(mt, snapshot, metadata, bundle, clips, parquet, gate_json, *, verified_files):
    with TemporaryDirectory(dir=gate_json.parent) as tmp:
        work = Path(tmp)
        p = subprocess.run(side_env([ASR_ENV / "smoke.py", bundle, "--clips", clips, "--parquet", parquet,
                                     "--json", work / "bundle.json", "--paired", work / "audio.npz"]),
                           env=side_env_vars(), stderr=subprocess.PIPE, text=True)
        sys.stderr.write(p.stderr[-4000:])
        if p.returncode:
            line = next((x for x in reversed(p.stderr.splitlines()) if x.startswith("FAIL smoke:")), "")
            return {"pass": False, "comparison": "not_compared"}, p.returncode, line
        data = json.loads((work / "bundle.json").read_text())
        try:
            original_snapshot = snapshot
            if verified_files is not None:
                # Keep extra files in the shared Hub snapshot out of transformers' file lookup.
                original_snapshot = work / "source"
                original_snapshot.mkdir()
                for file in verified_files:
                    name = file["path"]
                    link = original_snapshot / name
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to((snapshot / name).resolve(strict=True))
            source = run_original(mt, original_snapshot, metadata, work)
            score_bundle(data, source, clips)
        except Exception as exc:  # Keep the bundle, its transcripts and a replayable lock on reference failure.
            data.update(comparison="not_compared", error=f"{type(exc).__name__}: {exc}", bar=None)
            data["pass"] = False
        gate_json.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        return data, 3 if "error" in data else int(not data["pass"]), ""


def run(cv, args, report, info, api, out_dir):
    """The route after convert.py's fetch of the repo info and its gated check. Returns the exit code."""
    report["decisions"]["task"] = "asr"
    sha = report["revision"]
    name = args.model.split("/")[-1]
    files = {s.rfilename for s in (info.siblings or [])}
    report["stage"] = "gate"
    nemo = nemo_file(files)
    if nemo:
        entry_decisions = report["decisions"].copy()
        # NeMo's own format: asr/nemo_to_hf.py writes the ParakeetForTDT layout from the archive (TDT checkpoints;
        # it refuses the rest with its reason after the download)
        mt = "parakeet_tdt"
        report["decisions"].update(model_type=mt, source_format="nemo", nemo_file=nemo,
                                   nemo_contents="read after the download (asr/nemo_to_hf.py)")
    else:
        cfg_text = cv.hub_text(args.model, "config.json", sha)
        if not cfg_text:
            cv.refuse(report, "asr_no_config", "no config.json and no single .nemo file",
                      "point at a repo saved with transformers, or a NeMo repo with one top-level .nemo file")
        cfg = json.loads(cfg_text)
        # Explicit ASR skips the automatic config peek. Reuse the pinned read here.
        if args.task == "asr":
            import w2v_ctc_route
            if w2v_ctc_route.selected(cfg, files):
                return w2v_ctc_route.run(cv, args, report, info, api, out_dir, files, cfg)
        mt = cfg.get("model_type")
        report["decisions"]["model_type"] = mt
        if cfg.get("auto_map") and not cv.native_model_type(mt):
            cv.refuse(report, "remote_code", f"config.json declares auto_map and model_type {mt!r} is not in "
                      "transformers", "not converted: remote-code architectures are out of scope")
        if cfg.get("quantization_config"):
            cv.refuse(report, "pre_quantized", "weights are already quantized",
                      "convert from the full-precision source repo instead")
    if mt == "qwen3_asr":
        from qwen3_asr_route import run as run_qwen3
        return run_qwen3(cv, args, report, cfg, files, info, api, out_dir)
    if mt not in EXPORTERS:
        why = STANDALONE_ASR.get(mt) or f"model_type {mt!r} is not a standalone speech recognition type this " \
                                        "route knows"
        cv.refuse(report, "asr_unsupported", f"{mt}: {why}",
                  "supported: model_type parakeet_tdt (transformers ParakeetForTDT, e.g. "
                  "nvidia/parakeet-tdt-0.6b-v3), cohere_asr_v2 (CohereLabs/cohere-transcribe-2.0, -nano) and "
                  "cohere_asr (Cohere Transcribe 03-2026 and its finetunes), whisper (Whisper, Distil-Whisper); "
                  "docs/asr-route.md lists the rest")
    recipes = ("int8", "float32", "int4") if mt == "whisper" else ("int8",)
    if args.recipe not in recipes:
        cv.refuse(report, "asr_recipe", f"--recipe {args.recipe}: {mt} supports {', '.join(recipes)}",
                  "use the default --recipe int8")
    if nemo:
        names = [nemo]
    else:
        # convert.py's own pick, narrowed to what this route reads (so a prefetch by pick_source_files covers it)
        picked = cv.pick_source_files(files)
        weights = [f for f in picked if f.endswith(".safetensors")]
        index = "model.safetensors.index.json" if "model.safetensors.index.json" in files else None
        if mt == "whisper":
            # from_pretrained prefers the unsharded file. Never fetch named variants (Distil's model.fp32).
            weights = ["model.safetensors"] if "model.safetensors" in files else []
            if weights:
                index = None
            elif not index:
                cv.refuse(report, "no_weights", "Whisper requires model.safetensors or indexed shards",
                          "save the model with WhisperForConditionalGeneration.save_pretrained")
        if index:
            # a sharded checkpoint: the shards are the ones its index names (the exporters and from_pretrained open
            # them through the index), each fetched and hashed into the lock
            idx = json.loads(cv.hub_text(args.model, index, sha) or "{}")
            weights = sorted(set((idx.get("weight_map") or {}).values()))
            absent = [w for w in weights if w not in files]
            if not weights or absent:
                cv.refuse(report, "no_weights", f"{index} names shards the repo does not have: {absent[:4]}" if absent
                          else f"{index} has no weight_map", "point at a repo whose index matches its files")
        if not weights:
            cv.refuse(report, "no_weights", "no top-level safetensors file",
                      "point at a repo with transformers weights, or a NeMo repo with one top-level .nemo file")
        if "tokenizer.json" not in files:
            cv.refuse(report, "asr_no_tokenizer", "no tokenizer.json (the bundle carries the repo's own file)",
                      "point at a repo that ships tokenizer.json")
        names = sorted(set(weights) | {f for f in picked if f in SOURCE_FILES} | ({index} if index else set()))
    report["decisions"]["original_environment"] = None if args.no_gate else ORIGINAL_ENV[mt]
    processor_files = files & V2_PROCESSOR if mt == "cohere_asr_v2" and not args.no_gate else set()
    names = sorted(set(names) | processor_files)
    report["decisions"]["source_files"] = names
    report["decisions"]["params"] = getattr(getattr(info, "safetensors", None), "total", None)
    window = dict(WINDOWS[mt])
    padding_window = PARAKEET_PADDING.get((args.model, sha)) if mt == "parakeet_tdt" else None
    override = getattr(args, "parakeet_window", None)
    if padding_window is not None:
        window["input_sec"] = float(override) if override is not None else padding_window
        report["decisions"]["infer_padding"] = True
    report["decisions"]["window"] = window
    if side_env(["-V"]) is None:
        cv.fail("uv not found: the bundle and gate steps run in the asr/ environment", stage="gate",
                code=2)
    if args.check:
        report["status"] = "accepted"
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    gate_json = out_dir / "asr_gate.json"
    gate_json.unlink(missing_ok=True)
    if not args.no_gate:
        # the gate's runtime must load before the export spends its minutes: MediaPipe's Linux library links
        # libEGL / libGLESv2 and its OpenCV libGL, which a headless server may lack (scripts/failure_hints.json
        # names the packages)
        p = subprocess.run(side_env([ASR_ENV / "smoke.py", "--preflight"]), capture_output=True, text=True,
                           env=side_env_vars())
        if p.returncode != 0:
            err = p.stderr.strip().splitlines()
            line = next((x for x in reversed(err) if x.startswith("FAIL smoke:")), err[-1] if err else "")
            cv.fail(f"the gate's runtime (MediaPipe, asr/ environment) does not load: {line}", stage="engine-load",
                    context=p.stderr[-4000:])

    report["stage"] = "fetch"
    snap, cached = cv.download_source(report, args.model, sha, names)
    source_files = cv.verify_source(report, api, args.model, sha, snap, names, cached)
    if nemo:
        import haas_route

        if haas_route.is_kda(snap / nemo):
            # Discard the provisional Parakeet window and gate settings.
            report["decisions"] = entry_decisions
            return haas_route.run(cv, args, report, info, api, out_dir.resolve(), files, snap / nemo, source_files)
    toolchain = cv.toolchain_info()
    report["toolchain"] = {k: toolchain[k] for k in ("id", "python", "pinned_env", "uv_lock_sha256")}

    report["stage"] = "convert"
    work = out_dir / "asr_work"
    export_snap, tokenizer = snap, snap / "tokenizer.json"
    if nemo:
        if not NEMO_TO_HF.exists():
            cv.fail(f"{NEMO_TO_HF.relative_to(REPO_ROOT)} is missing from this copy of the converter", stage="convert")
        hf_dir = work / "hf"
        shutil.rmtree(hf_dir, ignore_errors=True)
        rc = subprocess.call([sys.executable, str(NEMO_TO_HF), str(snap / nemo), str(hf_dir)])
        rec = json.loads((hf_dir / "nemo.json").read_text()) if (hf_dir / "nemo.json").exists() else {}
        if rc == 2:
            cv.refuse(report, "asr_unsupported", "; ".join(rec.get("unsupported") or ["unsupported .nemo"]),
                      "the .nemo path reads FastConformer + TDT checkpoints (docs/asr-route.md)")
        if rc != 0:
            cv.fail(f"{NEMO_TO_HF.name} exit {rc}: the .nemo did not convert (the lines above say why)",
                    stage="convert")
        report["nemo"] = {k: rec.get(k) for k in ("target", "nemo_sha256", "config", "feature_extractor",
                                                  "skipped_count")}
        export_snap, tokenizer = hf_dir, hf_dir / "tokenizer.model"
    exporter = EXPORTERS[mt]
    export_args = [str(export_snap), str(work)]
    for k, v in window.items():
        export_args += ["--" + k.replace("_", "-"), str(v)]
    if padding_window is not None:
        export_args.append("--infer-padding")
    export_args += ["--recipe", args.recipe]
    check_args = []  # not in the lock: they choose the export's own checks, not the bytes
    if mt in ("cohere_asr_v2", "cohere_asr", "whisper"):
        # the export checks its graphs on the gate's first clip (random features give no transcript),
        # written as .npy in the asr/ environment (the converter's environment has no parquet reader)
        work.mkdir(parents=True, exist_ok=True)
        clip = work / "check_clip.npy"
        try:
            p = subprocess.run(side_env([ASR_ENV / "smoke.py", "--parquet", clip_file(), "--save-clip", clip]),
                               capture_output=True, text=True, env=side_env_vars())
            if p.returncode == 0 and clip.exists():
                check_args = ["--clip-npy", str(clip)]
            else:
                print(f"NOTE: the check clip was not written ({(p.stderr.strip().splitlines() or [''])[-1]}); the "
                      "export checks its graphs on random features", file=sys.stderr)
        except Exception as e:  # noqa: BLE001 — the export then checks on random features
            print(f"NOTE: the gate's clips are not available ({type(e).__name__}); the export checks its graphs "
                  "on random features", file=sys.stderr)
    exp_path = work / "export.json"
    exp_path.unlink(missing_ok=True)  # a retry must not read an earlier run's record
    if not exporter.exists():
        cv.fail(f"{exporter.relative_to(REPO_ROOT)} is missing from this copy of the converter", stage="convert")
    cv.write_report(report)
    t0 = time.time()
    rc = subprocess.call([sys.executable, str(exporter), *export_args, *check_args])
    exp = json.loads(exp_path.read_text()) if exp_path.exists() else {}
    if rc == 2:
        cv.refuse(report, "asr_unsupported", "; ".join(exp.get("unsupported") or ["unsupported checkpoint"]),
                  "docs/asr-route.md lists what the runtime reads")
    if rc != 0:
        why = {1: ": a check failed, or the export raised (the lines above say which)",
               3: ": the export raised (the traceback above)"}.get(rc, "")
        cv.fail(f"{exporter.name} exit {rc}" + why, stage="convert",
                context=json.dumps(exp.get("checks", {})))
    report["export"] = {k: exp.get(k) for k in ("shapes", "front_end", "checks", "convert_s", "quantize_s",
                                                "speech2text_metadata", "signatures")}
    if (exp.get("front_end") or {}).get("assumed"):
        print("NOTE: the repo has no processor_config.json; the bundle relies on the runtime's Parakeet front end "
              "(16 kHz, 25 ms / 10 ms framing, pre-emphasis 0.97), with the encoder's num_mel_bins as the mel bin "
              "count (written to the metadata when it is not 128)")
    report["export"]["seconds"] = round(time.time() - t0, 1)
    report["export_seconds"] = round(time.time() - t0)

    report["stage"] = "bundle"
    bundle = out_dir / f"{name}_{args.recipe}.litertlm"
    identity_key = toolchain["id"]
    if padding_window is not None:
        graph_sha = cv.sha256_file(work / f"asr_model_{args.recipe}.tflite")
        meta_sha = cv.sha256_file(work / "speech2text_metadata.json")
        identity_key = f"{graph_sha}#{meta_sha}"
    header = {"uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{args.model}@{sha}#asr-{args.recipe}#{identity_key}")),
              "creation_timestamp": report["decisions"]["commit_date"]}
    pack_cmd = side_env([ASR_ENV / "pack_speech2text.py", work / f"asr_model_{args.recipe}.tflite", tokenizer,
                         work / "speech2text_metadata.json", bundle, "--uuid", header["uuid"],
                         "--timestamp", header["creation_timestamp"]])
    cv.write_report(report)
    p = subprocess.run(pack_cmd, capture_output=True, text=True, env=side_env_vars())
    sys.stderr.write(p.stderr[-4000:])
    if p.returncode != 0 or not bundle.exists():
        cv.fail(f"pack_speech2text.py exit {p.returncode}: {(p.stderr.strip().splitlines() or [''])[-1]}",
                stage="bundle", context=p.stderr[-4000:])
    packed = json.loads(p.stdout.strip().splitlines()[-1])
    (Path(str(bundle) + ".speech2text_metadata.pb")).unlink(missing_ok=True)
    identity = cv.bundle_identity(bundle)
    report["bundle"] = {"path": str(bundle), "sha256": identity["sha256"], "size": identity["size"],
                        "sections": [s["type"] for s in identity["sections"]]}
    print(f"bundle: {bundle} ({identity['size']:,} B, sha256 {identity['sha256']})")

    gate = None
    if not args.no_gate:
        report["stage"] = "gate"
        clips = SMOKE_CLIPS if args.smoke else GATE_CLIPS
        cv.write_report(report)
        try:
            parquet = clip_file()
        except Exception as e:  # noqa: BLE001 — one FAIL line
            cv.fail(f"the gate's clips ({CLIPS['repo']}): {type(e).__name__}: {str(e)[:200]}", stage="fetch")
        t0 = time.time()
        # NeMo already uses a fresh local checkpoint derived from the verified archive.
        g, rc, smoke_fail = paired_gate(mt, export_snap, work / "speech2text_metadata.json", bundle, clips,
                                        parquet, gate_json, verified_files=None if nemo else source_files)
        first = (g.get("clips") or [{}])[0]
        gate = {k: g.get(k) for k in ("runtime", "bar", "wer", "pass", "comparison")}
        gate.update(kind="smoke" if args.smoke else "gate", clips=clips, exit=rc, first=first)
        if "languages" in g:
            gate.update(languages=g["languages"], original=g["original"])
        if ORIGINAL_ENV[mt] != "root":
            gate["original_uv_lock_sha256"] = cv.sha256_file(ASR_ENV / "reference" / "uv.lock")
        if processor_files:
            # Verification rebuilds with --no-gate and only needs the original export inputs.
            gate["processor_files"] = [f for f in source_files if f["path"] in processor_files]
            source_files = [f for f in source_files if f["path"] not in processor_files]
        if "error" in g:
            gate["error"] = g["error"]
        report["gate"] = gate
        report["gate_seconds"] = round(time.time() - t0)
        report["check"] = {"engine": g.get("runtime"), "backend": "cpu", "seconds": first.get("transcribe_s"),
                           "answer_head": (first.get("text") or "")[:120] or None, "pass": gate["pass"],
                           "arithmetic": None}

    # the keys scripts/verify_lock.py reads are the LLM lock's: source, recipe.id, toolchain, converter, bundle
    lock = {
        "lock_version": cv.LOCK_VERSION,
        "command": cv.lock_command(args.model, sha, "asr", args.recipe),
        "task": "asr",
        "source": {"repo": args.model, "revision": sha, "commit_date": report["decisions"]["commit_date"],
                   "files": source_files},
        "recipe": {
            "id": args.recipe,
            "export": {"script": str(exporter.relative_to(REPO_ROOT)), "script_sha256": cv.sha256_file(exporter),
                       "args": export_args[2:],
                       "quantization_recipe": exp.get("quantization_recipe", "dynamic_wi8_afp32"),
                       "speech2text_metadata": exp.get("speech2text_metadata")},
            "bundle_step": {"script": "asr/pack_speech2text.py",
                            "script_sha256": cv.sha256_file(ASR_ENV / "pack_speech2text.py"),
                            "system_metadata": header,
                            "asr_uv_lock_sha256": cv.sha256_file(ASR_ENV / "uv.lock"),
                            "toolchain": packed.get("toolchain")},
        },
        "toolchain": toolchain,
        "process": {"PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")},
        "converter": cv.converter_info(),
        "bundle": identity,
        "gate": gate,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": cv.host_info(),
    }
    if override is not None:
        lock["command"] += f" --parakeet-window {override}"
    if args.recipe == "int4":
        lock["recipe"]["quantization_recipe_sha256"] = cv.sha256_file(cv.INT4_RECIPE)
        report["decisions"]["int4_scale_floor"] = exp["decisions"]["int4_scale_floor"]
    if nemo:  # the step before the export: the .nemo archive -> the ParakeetForTDT layout
        lock["recipe"]["nemo_step"] = {"script": str(NEMO_TO_HF.relative_to(REPO_ROOT)),
                                       "script_sha256": cv.sha256_file(NEMO_TO_HF),
                                       "nemo_sha256": (report.get("nemo") or {}).get("nemo_sha256")}
    cv.write_lock(out_dir / f"{name}.lock.json", lock)
    report["lock"] = str(out_dir / f"{name}.lock.json")
    if gate and "error" in gate:
        cv.fail(f"no comparison with the original: {gate['error']}", stage="gate",
                hint="check the original model and processor in the reported environment; the lock is written")
    step = re.match(r"FAIL smoke: \[(\w+)\]", smoke_fail) if gate is not None else None
    step = step.group(1) if step else None
    if gate is not None and not gate["pass"] and gate["wer"] is None and step in SMOKE_INFRA:
        # asr/smoke.py stopped before it transcribed anything, for a reason outside the bundle: no verdict
        cv.fail(f"asr/smoke.py exit {gate['exit']} at its {step} step: {smoke_fail}", stage=SMOKE_INFRA[step],
                context=smoke_fail, hint="the FAIL smoke line names the error; the bundle and its lock are written")
    if gate is not None and not gate["pass"]:
        report["status"] = "smoke_failed" if args.smoke else "converted_gate_failed"
        if gate["comparison"] == "compared":
            en = gate["languages"]["en"]
            reason = en["failures"][0]["reason"] if en["failures"] else "WER increase above 0.01"
            report["failure"] = cv.failure("gate", f"{reason} (bundle {en['litert_edits']}, original "
                                           f"{en['original_edits']} edits in {en['units']} words)",
                                           hint="read asr_gate.json for both transcripts and per-clip edits",
                                           **cv.failure_fields())
        else:  # the bundle did not load ([engine]) or a transcription raised ([transcribe])
            report["failure"] = cv.failure("gate" if step == "transcribe" else "engine-load",
                                           f"asr/smoke.py exit {gate['exit']}: no transcript",
                                           context=smoke_fail, hint="the FAIL smoke line above names the error",
                                           **cv.failure_fields())
        cv.write_report(report)
        print(report["failure"]["line"], file=sys.stderr)
        return 1
    if gate is None:
        report["status"] = "built"
    else:
        report["status"] = "smoke_pass" if args.smoke else "converted_pass"
    report["stage"] = None
    cv.write_report(report)
    print(f"DONE: {bundle}" + (f" ({gate['kind']}: WER {gate['wer']} on {gate['clips']} clip(s), bar "
                               f"{gate['bar']})" if gate else " (built, no gate)"))
    return 0
