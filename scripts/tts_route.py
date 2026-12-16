"""convert.py's text-to-speech route: a Qwen3-TTS 12 Hz checkpoint -> LiteRT graphs + host tables, gated against the
author's own code.

    uv run python scripts/convert.py <org>/<model> --task tts [--revision SHA] [--voice NAME] [--smoke] [--check]

Taken with --task tts, or without it when config.json's model_type is a type below. The output is not a .litertlm:
LiteRT-LM's omni runtime (v0.20.1) runs Qwen3-TTS bundles with the 0.6B sizes fixed (talker width 1024), and the
route also takes 1.7B checkpoints. It is a folder of .tflite graphs (talker, code predictor, two codec halves) and
host tables with qwen3_tts_litert.json, run by tts/qwen3_tts_runner.py (docs/tts-route.md).

  qwen3_tts   Qwen/Qwen3-TTS-12Hz-{0.6B,1.7B}-{Base,CustomVoice} and their finetunes saved in that layout. Base
              (x-vector voices): the gate's voice is enrolled from one LibriSpeech clip and no voice ships;
              CustomVoice: the gate speaks with the first named speaker. VoiceDesign (instruct text only) is refused.
  spero-tts   a LoRA release on a Qwen3-TTS base (weights/manifest.json, format spero-lora-v1: an anchor adapter and
              one adapter per voice stacked on it, rank / alpha per file, sha256 per file, plus one x-vector per
              voice in voices.safetensors; cloud0day3/spero-1). The route merges base + anchor + the voice's
              adapter in float32 (the author's CPU path: W + alpha/rank * B @ A per adapter) into a plain qwen3_tts
              checkpoint, then converts that; --voice picks the voice (default: the first by name).

  1. entry gate  config.json, the base's config (adapter repos), the adapter manifest
  2. fetch       the base checkpoint at its pinned commit (each file against the Hub), the adapter files against
                 the manifest's sha256
  3. merge       (adapter repos) the merged float32 checkpoint and the voice's x-vector
  4. convert     tts/export_qwen3_tts.py in this environment (litert-torch 0.9.4): talker fp32 + --recipe form
                 (int4 = the blockwise-32 OCTAV file, the default; int8 = dynamic_wi8_afp32), code predictor and codec fp32
  5. reference   tts/reference_qwen3_tts.py in the tts/ environment (tts/uv.lock: qwen-tts 0.1.1 on
                 transformers 4.57.3): the author's generate() in float32 on the gate's texts, greedy (the frames the
                 graphs must equal) and with its own sampling for SAMPLE_SEEDS seeds (the speech yardstick)
  6. gate        tts/gate_qwen3_tts.py: text side, teacher-forced agreement of both talker forms, codec
                 correlation, sampled runs of both forms (--smoke: the first text, one seed)
  7. asr         tts/asr_score.py in the tts/ environment: Whisper small.en's corpus WER of the author's sampled
                 audio and of each form's; each form within WER_MARGIN of the author's

Writes out/<name>/<name>-litert/ (the release), <name>.lock.json, convert_report.json and tts_gate.json; the
report's status words are the LLM path's (converted_pass, converted_gate_failed, built, accepted, smoke_pass).
Exit codes as convert.py: 0 converted and gated, 1 the gate failed, 2 refused, 3 failed.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from hub_retry import check_child, run_child

REPO_ROOT = Path(__file__).resolve().parent.parent
TTS_ENV = REPO_ROOT / "tts"
EXPORTER = TTS_ENV / "export_qwen3_tts.py"
REFERENCE = TTS_ENV / "reference_qwen3_tts.py"
GATE = TTS_ENV / "gate_qwen3_tts.py"
ASR_SCORE = TTS_ENV / "asr_score.py"
WER_MARGIN = 0.05  # each form's corpus WER may exceed the author's audio's by this much (absolute)
# model types this route answers for: None = converted; a string = the refusal's reason
TTS_TYPES = {
    "qwen3_tts": None,
    "vieneu_v3_turbo": None,
    "spero-tts": None,
}
ADAPTER_FORMATS = {"spero-lora-v1"}
# The talker's quantized form when --recipe is not given. On spero-1 (2026-12-08, 4 sentences, greedy, Whisper
# small.en) blockwise-32 OCTAV int4 gave the author's own transcripts (corpus WER 0.0769 = the author's), while dynamic int8
# cut one sentence short (0.1923; with attention kept float32, 0.25): the 2026-09 Qwen3-TTS lane saw the same
# (channelwise int8 babbles, int4 blockwise holds).
DEFAULT_RECIPE = "int4"
TTS_KINDS = {"base", "custom_voice"}
GATE_TEXTS = [  # English, 106 words, no numbers (Whisper writes digits, which would count as word errors)
    "Hello! This is a small test of speech synthesis running on device.",
    "The meeting moved to the afternoon, so we still have plenty of time to prepare.",
    "Could you tell me what time it is? I think we are going to miss the train.",
    "Please call me back when you get this message.",
    "She opened the window and listened to the rain falling on the quiet street.",
    "If you have any questions about your order, our team is happy to help.",
    "The library closes early today, so please return your books before evening.",
    "We walked along the river until the sun went down behind the hills.",
]
MAX_FRAMES = 200  # 16 s of audio: greedy decoding may not stop on its own
SAMPLE_SEEDS = 2  # sampled runs per text for the speech check (the author's and each form's)
# the Base gate's enrolment clip: the first utterance of the ASR route's LibriSpeech parquet (CC BY 4.0)
CLIPS = {"repo": "hf-internal-testing/librispeech_asr_dummy", "revision": "5be91486e11a2d616f4ec5db8d3fd248585ac07a",
         "file": "clean/validation-00000-of-00001.parquet"}
BASE_FILES = ("config.json", "generation_config.json", "merges.txt", "model.safetensors",
              "preprocessor_config.json", "tokenizer_config.json", "vocab.json", "speech_tokenizer/config.json",
              "speech_tokenizer/configuration.json", "speech_tokenizer/model.safetensors",
              "speech_tokenizer/preprocessor_config.json")


def wants_tts(args, cfg, files=()):
    return args.task == "tts" or (args.task is None and (cfg or {}).get("model_type") in TTS_TYPES)


def side_env(cmd):
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        return None
    return [uv, "run", "--frozen", "--project", str(TTS_ENV), "python", *map(str, cmd)]


def side_env_vars():
    return {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}


def score_asr(wav_dir, texts, output):
    from huggingface_hub import snapshot_download, try_to_load_from_cache

    cmd = [ASR_SCORE, wav_dir, texts, "--json", output]
    # The older TTS environment has no wait for a rate limit, so the main Hub client fetches Whisper and the scorer stays offline.
    env = dict(side_env_vars(), HF_HUB_OFFLINE="1")
    whisper = json.loads((TTS_ENV / "voxcpm2" / "sources.json").read_text())["whisper"]
    cached = [try_to_load_from_cache(whisper["repo"], name, revision=whisper["revision"]) for name in whisper["files"]]
    if all(isinstance(path, str) for path in cached):
        cmd += ["--snapshot", str(Path(cached[0]).parent)]
    else:
        try:
            cmd += ["--snapshot", snapshot_download(whisper["repo"], revision=whisper["revision"],
                                                    allow_patterns=list(whisper["files"]))]
        except Exception as exc:
            print(f"Whisper scorer snapshot: {type(exc).__name__}: {exc}", file=sys.stderr)
    proc = run_child(side_env(cmd), env=env)
    check_child(proc)
    return proc.returncode


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_files(cv, report, api, repo, rev, snap, names, cached):
    """convert.py's verify_source over the recursive tree (the codec lives in speech_tokenizer/): every file's size,
    and its LFS sha256 or git blob sha1, against the Hub at the commit. Returns the lock's file rows."""
    tree = {f.path: f for f in api.list_repo_tree(repo, revision=rev, recursive=True) if hasattr(f, "size")}
    rows, fetched = [], 0
    for name in names:
        path, entry = snap / name, tree.get(name)
        if entry is None or not path.is_file():
            cv.fail(f"{name}: not in the snapshot or not in the Hub tree at {rev}", stage="fetch")
        size = path.stat().st_size
        h256 = hashlib.sha256()
        h1 = None if entry.lfs else hashlib.sha1(f"blob {size}\0".encode())
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h256.update(chunk)
                if h1:
                    h1.update(chunk)
        if size != entry.size:
            cv.fail(f"{name}: size mismatch (local {size:,} B, the Hub {entry.size:,} B)", stage="fetch")
        if entry.lfs and h256.hexdigest() != entry.lfs.sha256:
            cv.fail(f"{name}: sha256 mismatch (local {h256.hexdigest()}, the Hub {entry.lfs.sha256})", stage="fetch")
        if h1 and h1.hexdigest() != entry.blob_id:
            cv.fail(f"{name}: blob sha1 mismatch (local {h1.hexdigest()}, the Hub {entry.blob_id})", stage="fetch")
        if name not in cached:
            fetched += size
        rows.append({"path": name, "size": size, "sha256": h256.hexdigest(), "lfs": bool(entry.lfs)})
    report["download"]["bytes_fetched"] = fetched
    report["download"]["verified"] = len(rows)
    return rows


def merge_lora(base_dir, adapters, dst):
    """base model.safetensors + each (tensors, scale) LoRA on talker linears -> dst, float32, other files linked."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    for name in BASE_FILES:
        if name == "model.safetensors" or not (base_dir / name).exists():
            continue
        (dst / name).parent.mkdir(parents=True, exist_ok=True)
        if not (dst / name).exists():
            os.symlink((base_dir / name).resolve(), dst / name)
    deltas = {}
    for path, rank, alpha in adapters:
        scale = float(alpha) / int(rank)
        t = load_file(str(path))
        pairs = {}
        for k, v in t.items():
            for suf, slot in ((".adapter.lora_a", "a"), (".adapter.lora_b", "b")):
                if k.endswith(suf):
                    pairs.setdefault(k[: -len(suf)], {})[slot] = v.float()
                    break
            else:
                raise KeyError(f"{path.name}: unexpected adapter tensor {k!r}")
        for prefix, ab in pairs.items():
            if set(ab) != {"a", "b"}:
                raise KeyError(f"{path.name}: {prefix} lacks lora_a or lora_b")
            d = scale * (ab["b"] @ ab["a"])
            key = f"talker.{prefix}.weight"
            deltas[key] = deltas[key] + d if key in deltas else d
    out, used = {}, set()
    with safe_open(str(base_dir / "model.safetensors"), framework="pt") as r:
        for k in r.keys():
            w = r.get_tensor(k).to(torch.float32)
            if k in deltas:
                if tuple(w.shape) != tuple(deltas[k].shape):
                    raise ValueError(f"{k}: base {tuple(w.shape)} vs delta {tuple(deltas[k].shape)}")
                w = w + deltas[k]
                used.add(k)
            out[k] = w.contiguous()
    missing = sorted(set(deltas) - used)
    if missing:
        raise KeyError(f"adapter targets not in the base: {missing[:3]} ({len(missing)})")
    save_file(out, str(dst / "model.safetensors"), metadata={"format": "pt"})
    return len(used)


def run(cv, args, report, info, api, out_dir):
    """The route after convert.py's fetch of the repo info and its gated check. Returns the exit code."""
    from huggingface_hub import hf_hub_download

    report["decisions"]["task"] = "tts"
    sha = report["revision"]
    name = args.model.split("/")[-1]
    files = {s.rfilename for s in (info.siblings or [])}
    report["stage"] = "gate"
    cfg_text = cv.hub_text(args.model, "config.json", sha)
    if not cfg_text:
        why = ("an ONNX-only release" if any(f.endswith(".onnx") for f in files) else
               "pickled .pt weights" if any(f.endswith(".pt") for f in files) else "no config.json")
        cv.refuse(report, "tts_unsupported", f"{why}: the TTS route reads Qwen3-TTS checkpoints (and LoRA releases "
                  "on them) saved by transformers", "docs/tts-route.md lists what the route converts")
    cfg = json.loads(cfg_text)
    mt = cfg.get("model_type")
    report["decisions"]["model_type"] = mt
    if mt == "vieneu_v3_turbo":
        import vieneu_route
        return vieneu_route.run(cv, args, report, out_dir)
    if mt not in TTS_TYPES or TTS_TYPES[mt]:
        why = TTS_TYPES.get(mt) or ("an ONNX-only release" if any(f.endswith(".onnx") for f in files) else
                                    "pickled .pt weights" if any(f.endswith(".pt") for f in files) else
                                    "not a TTS type this route knows")
        cv.refuse(report, "tts_unsupported", f"model_type {mt!r}: {why}",
                  "supported: model_type qwen3_tts (Qwen3-TTS 12 Hz Base / CustomVoice and finetunes) and "
                  "spero-tts (LoRA releases on a Qwen3-TTS base); docs/tts-route.md")
    if not getattr(args, "recipe_given", True):
        args.recipe = DEFAULT_RECIPE
        report["recipe"] = args.recipe
    if args.recipe not in ("int8", "int4"):
        cv.refuse(report, "tts_recipe", f"--recipe {args.recipe}: the TTS route writes int4 (blockwise-32 OCTAV, "
                  "the default) or int8 (dynamic_wi8_afp32) talker weights, never weight-only",
                  "use --recipe int4 or int8")

    adapter = None
    if mt == "spero-tts":
        man_text = cv.hub_text(args.model, cfg.get("weights_manifest", "weights/manifest.json"), sha)
        if not man_text:
            cv.refuse(report, "tts_unsupported", "spero-tts without weights/manifest.json",
                      "the route reads the manifest's base, adapters and voices")
        man = json.loads(man_text)
        voices = man.get("voices") or {}
        voice = getattr(args, "voice", None) or (sorted(voices)[0] if voices else None)
        if voice not in voices:
            cv.refuse(report, "tts_voice", f"voice {voice!r} not in the manifest ({sorted(voices)})",
                      "--voice <one of the manifest's voices>")
        base_id, base_rev = man.get("base_model") or cfg.get("base_model"), man.get("base_revision")
        if not base_id or not base_rev:
            cv.refuse(report, "tts_unsupported", "the manifest names no base model and revision",
                      "the route merges onto a pinned base")
        wdir = Path(cfg.get("weights_manifest", "weights/manifest.json")).parent
        adapter = {"manifest": man, "voice": voice, "dir": str(wdir), "base": base_id, "base_revision": base_rev}
        report["decisions"].update(adapter_format="spero-lora-v1", voice=voice, base_model=base_id,
                                   base_revision=base_rev)
        base_cfg = json.loads(cv.hub_text(base_id, "config.json", base_rev) or "{}")
    else:
        base_id, base_rev, base_cfg = args.model, sha, cfg
    kind = base_cfg.get("tts_model_type")
    report["decisions"].update(tts_model_type=kind, tts_model_size=base_cfg.get("tts_model_size"),
                               tokenizer_type=base_cfg.get("tokenizer_type"))
    if base_cfg.get("model_type") != "qwen3_tts" or base_cfg.get("tokenizer_type") != "qwen3_tts_tokenizer_12hz":
        cv.refuse(report, "tts_unsupported", f"the base {base_id} is {base_cfg.get('model_type')} / "
                  f"{base_cfg.get('tokenizer_type')}: the route converts Qwen3-TTS with the 12 Hz codec",
                  "docs/tts-route.md")
    if kind not in TTS_KINDS:
        cv.refuse(report, "tts_unsupported", f"tts_model_type {kind!r}: voice design speaks from instruct text, "
                  "which the host loop does not build", "Base and CustomVoice checkpoints are converted")
    speakers = sorted((base_cfg.get("talker_config") or {}).get("spk_id") or {})
    if kind == "custom_voice" and not speakers:
        cv.refuse(report, "tts_unsupported", "custom_voice with no spk_id", "docs/tts-route.md")
    if side_env(["-V"]) is None:
        cv.fail("uv not found: the reference runs in the tts/ environment", stage="gate", code=2)
    report["decisions"]["params"] = getattr(getattr(info, "safetensors", None), "total", None)
    if args.check:
        report["status"] = "accepted"
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    # ---- fetch
    report["stage"] = "fetch"
    work = out_dir / "tts_work"
    work.mkdir(parents=True, exist_ok=True)
    base_tree = {f.path for f in api.list_repo_tree(base_id, revision=base_rev, recursive=True) if hasattr(f, "size")}
    names = [f for f in BASE_FILES if f in base_tree]
    if "model.safetensors" not in names or "speech_tokenizer/model.safetensors" not in names:
        cv.refuse(report, "no_weights", f"{base_id} has no model.safetensors and speech_tokenizer/model.safetensors",
                  "point at a Qwen3-TTS checkpoint saved by transformers")
    snap, cached = cv.download_source(report, base_id, base_rev, names)
    source_files = verify_files(cv, report, api, base_id, base_rev, snap, names, cached)
    toolchain = cv.toolchain_info()
    report["toolchain"] = {k: toolchain[k] for k in ("id", "python", "pinned_env", "uv_lock_sha256")}
    ckpt, voice_npy, voice_name, adapter_files = snap, None, None, []
    if adapter:
        man = adapter["manifest"]
        need = []
        if (man.get("anchor") or {}).get("file"):
            need.append((man["anchor"]["file"], man["anchor"].get("sha256")))
        ventry = man["voices"][adapter["voice"]]
        if ventry.get("adapter"):
            need.append((ventry["adapter"], ventry.get("sha256")))
        need.append((man["voices_file"], man.get("voices_sha256")))
        local = {}
        for fname, want in need:
            rel = f"{adapter['dir']}/{fname}" if adapter["dir"] not in ("", ".") else fname
            p = Path(hf_hub_download(args.model, rel, revision=sha))
            got = sha256_file(p)
            if want and got != want:
                cv.fail(f"{rel}: sha256 {got} != the manifest's {want}", stage="fetch")
            local[fname] = p
            adapter_files.append({"path": rel, "size": p.stat().st_size, "sha256": got})
        report["stage"] = "merge"
        cv.write_report(report)
        t0 = time.time()
        stack = []
        if (man.get("anchor") or {}).get("file") and ventry.get("stack_on_anchor", True):
            a = man["anchor"]
            stack.append((local[a["file"]], a.get("lora_rank", 32), a.get("lora_alpha", 32.0)))
        if ventry.get("adapter"):
            stack.append((local[ventry["adapter"]], ventry.get("lora_rank", 32), ventry.get("lora_alpha", 32.0)))
        ckpt = work / "merged"
        try:
            n = merge_lora(snap, stack, ckpt)
        except (KeyError, ValueError) as e:
            cv.refuse(report, "tts_unsupported", f"adapter merge: {e}", "the adapter does not fit its base")
        from safetensors.torch import load_file
        import numpy as np
        tags = load_file(str(local[man["voices_file"]]))
        voice_name = adapter["voice"]
        if voice_name not in tags:
            cv.fail(f"{man['voices_file']} has no x-vector for {voice_name}", stage="merge")
        (work / "voices").mkdir(exist_ok=True)
        voice_npy = work / "voices" / f"{voice_name}.npy"
        np.save(voice_npy, tags[voice_name].float().numpy())
        report["merge"] = {"linears": n, "adapters": [p.name for p, _, _ in stack], "seconds": round(time.time() - t0, 1)}
        print(f"merged {n} talker linears ({', '.join(p.name for p, _, _ in stack)}) -> {ckpt}")
    elif kind == "custom_voice":
        voice_name = getattr(args, "voice", None) or speakers[0]
        if voice_name.lower() not in speakers:
            cv.refuse(report, "tts_voice", f"speaker {voice_name!r} not in spk_id ({speakers})", "--voice <speaker>")
        report["decisions"]["voice"] = voice_name

    # ---- convert
    report["stage"] = "convert"
    release = out_dir / f"{name}-litert"
    shutil.rmtree(release, ignore_errors=True)
    cv.write_report(report)
    t0 = time.time()
    rc = subprocess.call([sys.executable, str(EXPORTER), str(ckpt), str(release), "--recipe", args.recipe])
    exp = json.loads((release / "export.json").read_text()) if (release / "export.json").exists() else {}
    if rc == 2:
        cv.refuse(report, "tts_unsupported", "; ".join(exp.get("unsupported") or ["unsupported checkpoint"]),
                  "docs/tts-route.md")
    if rc != 0:
        cv.fail(f"{EXPORTER.name} exit {rc}" + {1: ": a check failed (export.json)", 3: ": the export raised"}
                .get(rc, ""), stage="convert", context=json.dumps(exp.get("checks", {})))
    report["export"] = {k: exp.get(k) for k in ("checks", "seconds", "talker_files")}
    report["export_seconds"] = round(time.time() - t0)
    manifest_path = release / "qwen3_tts_litert.json"
    manifest = json.loads(manifest_path.read_text())
    if voice_npy is not None:
        (release / "voices").mkdir(exist_ok=True)
        shutil.copy(voice_npy, release / "voices" / voice_npy.name)
        manifest["voices"] = {voice_name: f"voices/{voice_npy.name}"}
    manifest["source"] = {"repo": args.model, "revision": sha, "base": base_id, "base_revision": base_rev,
                          "voice": voice_name}
    manifest_path.write_text(json.dumps(manifest, indent=1))
    (release / "export.json").rename(work / "export.json")

    gate = None
    if not args.no_gate:
        report["stage"] = "reference"
        texts = GATE_TEXTS[:1] if args.smoke else GATE_TEXTS
        (work / "gate_texts.json").write_text(json.dumps(texts))
        ref_dir = work / "reference"
        shutil.rmtree(ref_dir, ignore_errors=True)
        seeds = 1 if args.smoke else SAMPLE_SEEDS
        ref_cmd = [REFERENCE, ckpt, ref_dir, "--texts", work / "gate_texts.json", "--max-frames", MAX_FRAMES,
                   "--sample-seeds", seeds]
        gate_voice = voice_name
        if voice_npy is not None:
            ref_cmd += ["--voice-npy", voice_npy]
            gate_voice = voice_name
        elif kind == "custom_voice":
            ref_cmd += ["--speaker", voice_name]
        else:  # Base without a shipped voice: enrol one LibriSpeech clip (gate only, not shipped)
            ref_cmd += ["--enroll-parquet", hf_hub_download(CLIPS["repo"], CLIPS["file"], repo_type="dataset",
                                                            revision=CLIPS["revision"]),
                        "--voice-out", work / "voices" / "gate_enrolled.npy"]
        cv.write_report(report)
        t0 = time.time()
        p = subprocess.run(side_env(ref_cmd), env=side_env_vars(), stderr=subprocess.PIPE, text=True)
        sys.stderr.write(p.stderr[-4000:])
        if p.returncode != 0:
            cv.fail(f"{REFERENCE.name} exit {p.returncode}: {(p.stderr.strip().splitlines() or [''])[-1]}",
                    stage="reference", context=p.stderr[-4000:])
        report["reference_seconds"] = round(time.time() - t0)
        gate_args = []
        if kind == "base" and voice_npy is None:
            gate_voice = None
            gate_args = ["--voice-npy", work / "voices" / "gate_enrolled.npy"]
        report["stage"] = "gate"
        gate_json = out_dir / "tts_gate.json"
        gate_json.unlink(missing_ok=True)
        cv.write_report(report)
        t0 = time.time()
        wav_dir = work / "gate_wavs"
        shutil.rmtree(wav_dir, ignore_errors=True)
        wav_dir.mkdir(parents=True)
        for w in sorted((ref_dir / "sample_wavs").glob("ref_*_s*.wav")):  # the author's sampled audio
            shutil.copy(w, wav_dir / w.name)
        cmd = [sys.executable, str(GATE), str(release), str(ref_dir), "--json", str(gate_json),
               "--wav-dir", str(wav_dir), "--sample-seeds", str(seeds), *map(str, gate_args)]
        if gate_voice:
            cmd += ["--voice", gate_voice]
        p = subprocess.run(cmd, stderr=subprocess.PIPE, text=True)
        sys.stderr.write(p.stderr[-4000:])
        g = json.loads(gate_json.read_text()) if gate_json.exists() else {}
        gate = {"kind": "smoke" if args.smoke else "gate", "texts": len(texts), "pass": bool(g.get("pass"))
                and p.returncode == 0, "exit": p.returncode,
                "forms": {f: {k: v for k, v in d.items() if k != "texts"} for f, d in (g.get("forms") or {}).items()}}
        # intelligibility: Whisper on the author's sampled audio and each form's sampled runs, the same texts
        report["stage"] = "asr"
        cv.write_report(report)
        asr_json = out_dir / "tts_asr.json"
        asr_json.unlink(missing_ok=True)
        asr_exit = score_asr(wav_dir, work / "gate_texts.json", asr_json)
        asr = json.loads(asr_json.read_text()) if asr_json.exists() else {}
        wers = {f: d["wer"] for f, d in (asr.get("forms") or {}).items()}
        ref_wer = wers.get("ref")
        gate["asr"] = {"model": (asr.get("asr") or {}).get("model"), "wer": wers, "bar": f"ref + {WER_MARGIN}"}
        asr_ok = asr_exit == 0 and ref_wer is not None and all(
            wers.get(f) is not None and wers[f] <= ref_wer + WER_MARGIN for f in gate["forms"])
        gate["asr"]["pass"] = asr_ok
        gate["pass"] = gate["pass"] and asr_ok
        report["gate"] = gate
        report["gate_seconds"] = round(time.time() - t0)
        first = ((g.get("forms") or {}).get("quantized") or (g.get("forms") or {}).get("fp32") or {}).get("texts", [{}])
        report["check"] = {"engine": "ai-edge-litert Interpreter (tts/qwen3_tts_runner.py)", "backend": "cpu",
                           "seconds": (first[0] if first else {}).get("free_seconds"), "answer_head": None,
                           "pass": gate["pass"], "arithmetic": None}

    release_files = []
    for path in sorted(release.rglob("*")):
        if path.is_file():
            release_files.append({"path": str(path.relative_to(release)), "size": path.stat().st_size,
                                  "sha256": sha256_file(path)})
    lock = {
        "lock_version": cv.LOCK_VERSION,
        "command": f"{cv.COMMAND} {args.model} --revision {sha} --task tts" +
                   (f" --voice {voice_name}" if voice_name and adapter else "") +
                   (f" --recipe {args.recipe}" if args.recipe != DEFAULT_RECIPE else ""),
        "task": "tts",
        "source": {"repo": args.model, "revision": sha, "commit_date": report["decisions"]["commit_date"],
                   "base": {"repo": base_id, "revision": base_rev, "files": source_files},
                   "adapter_files": adapter_files},
        "recipe": {"id": args.recipe,
                   "export": {"script": str(EXPORTER.relative_to(REPO_ROOT)), "script_sha256": sha256_file(EXPORTER),
                              "talker_quantization": {"int8": "dynamic_wi8_afp32",
                                                      "int4": "recipes/qwen3_int4_block32_octav.json"}[args.recipe]
                              + ", output projection float32 (tts/export_qwen3_tts.py talker_recipe)"},
                   "merge": {"script": "scripts/tts_route.py", "script_sha256": sha256_file(Path(__file__)),
                             "voice": voice_name} if adapter else None,
                   "reference_env": {"tts_uv_lock_sha256": sha256_file(TTS_ENV / "uv.lock")
                                     if (TTS_ENV / "uv.lock").exists() else None}},
        "toolchain": toolchain,
        "converter": cv.converter_info(),
        "release": {"dir": release.name, "files": release_files},
        "gate": gate,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": cv.host_info(),
    }
    cv.write_lock(out_dir / f"{name}.lock.json", lock)
    report["lock"] = str(out_dir / f"{name}.lock.json")
    report["release"] = {"dir": str(release), "files": len(release_files),
                         "bytes": sum(f["size"] for f in release_files)}
    if gate is not None and not gate["pass"]:
        report["status"] = "smoke_failed" if args.smoke else "converted_gate_failed"
        asr_bad = not gate.get("asr", {}).get("pass", False)
        parts_ok = gate["exit"] == 0
        why = (f"WER {gate['asr'].get('wer')} over the author's audio + {WER_MARGIN} (tts_asr.json)"
               if parts_ok and asr_bad else "a gate part missed its bar (tts_gate.json names the text and part)")
        report["failure"] = cv.failure("gate", why, hint="read tts_gate.json and tts_asr.json", **cv.failure_fields())
        cv.write_report(report)
        print(report["failure"]["line"], file=sys.stderr)
        return 1
    report["status"] = "built" if gate is None else ("smoke_pass" if args.smoke else "converted_pass")
    report["stage"] = None
    cv.write_report(report)
    print(f"DONE: {release}" + (" (gate pass)" if gate else " (built, no gate)"))
    return 0
