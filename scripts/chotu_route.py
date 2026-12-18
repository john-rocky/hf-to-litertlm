"""Select streaming Chotu checkpoints and verify the exported speech bundle."""

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "chotu_tts_work"
CARAMEL = ROOT / "caramel_tts_work"
PUBLISH = ("LICENSE", "config.json", "stream.py", "stream.tflite", "vocab.json", "voices.json")


def int8_only(files):
    """The older standalone distribution has no float graph or separate voice files."""
    graphs = [n.lower() for n in files if n.lower().endswith(".onnx")]
    return bool(graphs) and all(n.startswith("chotu_tts_") and "int8" in n for n in graphs)


def candidate(config):
    if not isinstance(config, dict):
        return False
    family = str(config.get("model_type") or config.get("model")).lower()
    return family == "chotu-tts" or family.startswith("chotu-tts-")


def sources(config, files):
    onnx = sorted(name for name in files if name.endswith(".onnx"))
    if onnx and all("int8" in name.lower() for name in onnx):
        raise ValueError("int8-only ONNX release: the float32 reference and unquantized predictor are required")
    if not candidate(config) or config.get("sample_rate") != 24000:
        raise ValueError("expected Chotu-TTS at 24000 Hz")
    if config.get("auto_map"):
        raise ValueError("remote code is unsupported")
    declared = config.get("onnx_files", {}).get("fp32")
    graphs = [n for n in onnx if n == declared] if declared else [
        n for n in onnx if not re.search(r"int[48]|fp16|quant", n.lower())]
    if len(graphs) != 1:
        raise ValueError("expected one float32 ONNX graph")
    names = ["config.json", "vocab.json", "LICENSE" if "LICENSE" in files else "README.md"]
    voices = config.get("voices")
    if not isinstance(voices, list) or not voices or not all(
            isinstance(v, str) and re.fullmatch(r"\w+", v) for v in voices):
        raise ValueError("missing or invalid voices")
    pred = config.get("predictor_config", config)
    dim = pred.get("voice_dim")
    if not isinstance(dim, int) or dim < 1:
        raise ValueError("invalid voice_dim")
    if "streaming" in config:
        if "bos_id" in pred or "eos_id" in pred:
            raise ValueError("ambiguous streaming BOS/EOS policy")
        s = config["streaming"]
        steps = [(s.get(k + "_commit"), s.get(k + "_halo")) for k in ("first_chunk", "steady")]
    else:
        if pred.get("bos_id") != 0 or pred.get("eos_id") != 0:
            raise ValueError("expected bos_id and eos_id zero")
        steps = [(config.get("chunk_size_default"), config.get("lookahead_halo_phonemes"))]
    if not all(type(c) is int and c > 0 and type(h) is int and h >= 0 for c, h in steps):
        raise ValueError("invalid streaming commit or lookahead")
    names.extend(f"voices/{v}.bin" for v in voices)
    for path in names:
        if path not in files:
            raise ValueError(f"missing {path}")
    if len(set(voices)) != len(voices):
        raise ValueError("duplicate voice names")
    for name in files:
        if name.startswith("voices/") and name not in names and not name.endswith(".json"):
            raise ValueError(f"unsupported voice file {name}")
    for path in [graphs[0], *names]:
        if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", path) or ".." in Path(path).parts:
            raise ValueError(f"invalid source path {path}")
    selected = [next((v for v in voices if v[1:3] == sex + "_"), None) for sex in "fm"]
    chosen = [v for v in selected if v]
    return graphs[0], sorted(names), chosen if len(chosen) == 2 else voices[:2], dim


def voice_manifest(source, voices):
    files = {row["path"]: row for row in source["files"]}
    entries = []
    for name in voices:
        row = files[f"voices/{name}.bin"]
        entries.append(dict(name=name, repo=source["repo"], revision=source["revision"],
                            path=row["path"], size=row["size"], sha256=row["sha256"]))
    return entries


def check_output(folder, vectors):
    """Reject stale voice files, embedded vectors and renamed copies, including in the graph."""
    import numpy as np

    raw = [v.tobytes() for v in vectors]

    def matches(value):
        return any(value.size == v.size and np.array_equal(value.reshape(-1), v) for v in vectors)

    def contains_vector(obj):
        if isinstance(obj, dict):
            return any(map(contains_vector, obj.values()))
        if isinstance(obj, list):
            if len(obj) == vectors[0].size and all(type(x) in (int, float) for x in obj):
                return matches(np.asarray(obj, dtype="<f4"))
            return any(map(contains_vector, obj))
        return False

    for path in folder.rglob("*"):
        rel = path.relative_to(folder).as_posix()
        if path.is_symlink() or path.suffix.lower() == ".bin":
            raise ValueError(f"unexpected link or voice file in output: {rel}")
        if not path.is_file():
            continue
        data = path.read_bytes()
        if data.startswith(b"PK\x03\x04"):
            # The two private phone inputs deliberately carry a single voice each.
            fixture = rel in ("check/short.input.npz", "check/long.input.npz")
            with np.load(path, allow_pickle=False) as archive:
                found = any(matches(archive[k]) for k in archive if not (fixture and k == "voice"))
        else:
            found = any(v in data for v in raw)
            if not found and data.startswith(b"\x93NUMPY"):
                found = matches(np.load(path, allow_pickle=False))
            if not found and path.suffix.lower() == ".json":
                found = contains_vector(json.loads(data))
        if found:
            raise ValueError(f"checkpoint voice vector in output: {rel}")


def apache(card):
    parts = card.split("---", 2)
    if len(parts) != 3 or parts[0].strip():
        return False
    licenses = re.findall(r"^license:[ \t]*(.*?)\s*$", parts[1], re.M | re.I)
    body = parts[2].replace("*", "")
    return licenses == ["apache-2.0"] and bool(re.search(
        r"(?im)(?:released under|license\s*[:|])\s*apache[- ]2\.0\b", body))


def verdict(rows, recipe):
    if len(rows) != 10 or any(row["words"] <= 0 for row in rows):
        return "expected ten scored sentences"
    sizes = [len(r["ids"]) for r in rows]
    if min(sizes) >= 8 or max(sizes) <= 200:
        return "missing short or long phoneme sequence"
    for i, row in enumerate(rows, 1):
        if (not row["reference_lengths"] or min(row["reference_lengths"]) <= 0
                or row["reference_lengths"] != row["litert_lengths"]):
            return f"sentence {i}: chunk lengths differ or are empty"
        if not row["finite"] or not all(0 <= row[k] <= 65504 for k in ("constant_peak", "runtime_peak")):
            return f"sentence {i}: nonfinite output or float outside fp16 range"
    n = sum(r["words"] for r in rows)
    ref = sum(r["reference_errors"] for r in rows)
    delta = sum(r["litert_errors"] for r in rows) - ref
    if 5 * ref > n:
        return f"inconclusive: reference word errors {ref}/{n} exceed 20%"
    if 20 * delta > n:
        return f"LiteRT has {delta} extra word errors, exceeding 5% of {n} words"
    signal, noise = (sum(r[k] for r in rows) for k in ("signal", "noise"))
    if not (math.isfinite(signal) and signal > 0 and math.isfinite(noise) and noise >= 0):
        return "invalid audio energy"
    minimum = {"float32": 45, "int8": 30}[recipe]
    if noise and 10 * math.log10(signal / noise) < minimum:
        return f"pooled SNR {10 * math.log10(signal / noise):.4f} dB below {minimum} dB"


def run(cv, args, report, api, out, files, config):
    def refuse(why):
        cv.refuse(report, "chotu_streaming", why, "see docs/chotu-tts.md")

    if not args.revision:
        refuse("Chotu-TTS requires --revision")
    recipe = args.recipe if args.recipe_given else "float32"
    if recipe not in ("float32", "int8"):
        refuse("Chotu-TTS supports float32 or int8 vocoder weights")
    if args.voice or args.gate_script or args.source_check or args.reference or args.smoke:
        refuse("Chotu-TTS uses a fixed ten-sentence speech check")
    revision = report["revision"]
    try:
        graph, names, voices, dim = sources(config, files)
    except (ValueError, AttributeError) as exc:
        refuse(str(exc))
    if "LICENSE" not in files and not apache(cv.hub_text(args.model, "README.md", revision) or ""):
        refuse("missing LICENSE and Apache-2.0 statement in both card metadata and body")
    report["publish"] = []
    report["recipe"] = recipe
    report["decisions"].update(task="chotu-tts", route="chotu_streaming", recipe=recipe,
                               requested_revision=args.revision, voices=voices, voice_dim=dim,
                               reference=graph, gate_backend="cpu",
                               license_source="LICENSE" if "LICENSE" in files else "README.md")
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        return 0

    def fetch(repo, sha, paths):
        snap, cached = cv.download_source(report, repo, sha, paths, max_workers=3)
        rows = cv.verify_source(report, api, repo, sha, snap, paths, cached)
        report.setdefault("downloads", {})[repo] = report["download"]
        return snap, dict(repo=repo, revision=sha, files=rows)

    model, source = fetch(args.model, revision, [graph, *names])
    report["source_files"] = source["files"]
    if config != json.loads((model / "config.json").read_text()):
        refuse("config changed during source verification")
    if "LICENSE" not in files and not apache((model / "README.md").read_text()):
        refuse("verified README.md lacks both Apache-2.0 statements")
    env = {k: v for k, v in os.environ.items() if k not in (
        "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "UV_NO_SYNC")}
    env.update(HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_WAIT_POLICY="PASSIVE", TOKENIZERS_PARALLELISM="false")

    def execute(stage, script, *params):
        report["stage"] = stage
        cv.write_report(report)
        print(stage, script, *params, flush=True)
        return subprocess.run(["uv", "run", "--frozen", "--project", str(WORK), "python",
                               str(WORK / script), *map(str, params)], env=env, check=False).returncode

    import numpy as np

    out = out.resolve()
    manifest = voice_manifest(source, config["voices"])
    vectors = []
    for entry in manifest:
        path = model / entry["path"]
        vec = np.fromfile(path, "<f4")
        if entry["size"] != dim * 4 or not np.isfinite(vec).all():
            refuse(f"invalid voice {entry['name']}")
        vectors.append(vec)

    def inspect(folder):
        try:
            check_output(folder, vectors)
        except (ValueError, OSError) as exc:
            refuse(str(exc))

    inspect(out)
    reason = None
    with tempfile.TemporaryDirectory(dir=out) as temp:
        kit = Path(temp)
        (kit / "voices.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for name in ("config.json", "vocab.json"):
            shutil.copyfile(model / name, kit / name)
        shutil.copyfile((model if "LICENSE" in files else ROOT) / "LICENSE", kit / "LICENSE")
        shutil.copyfile(WORK / "stream.py", kit / "stream.py")
        if execute("convert", "export.py", model / graph, kit, recipe):
            if (kit / "refusal.txt").exists():
                refuse((kit / "refusal.txt").read_text())
            cv.fail("Chotu-TTS export failed", stage="convert")
        report["decisions"].update(json.loads((kit / "graph.json").read_text()))
        inspect(kit)
        artifacts = {}
        for name in PUBLISH:
            dest = out / name
            (kit / name).replace(dest)
            artifacts[name] = dict(size=dest.stat().st_size, sha256=cv.sha256_file(dest))

    if not args.no_gate:
        evidence = Path(tempfile.mkdtemp(prefix="gate-", dir=out))
        (out / "check").mkdir(exist_ok=True)
        pin = json.loads((CARAMEL / "sources.json").read_text())["whisper"]
        report["gate"] = dict(evidence=str(evidence), passed=False, asr=dict(
            repo=pin["repo"], revision=pin["revision"], language="en", decoding="greedy", device="cpu"))
        if execute("gate", "gate.py", model / graph, out, evidence, model, *voices):
            if (evidence / "failure.txt").exists():
                report["gate"]["reason"] = (evidence / "failure.txt").read_text()
                report.update(status="converted_gate_failed", stage=None,
                              failure=cv.failure("gate", report["gate"]["reason"], hint=f"inspect {evidence}"))
                cv.write_report(report)
                return 1
            cv.fail("streaming comparison failed", stage="gate")
        whisper, evaluation = fetch(pin["repo"], pin["revision"], list(pin["files"]))
        for row in evaluation["files"]:
            if row["sha256"] != pin["files"][row["path"]]:
                cv.fail(f"{row['path']}: Whisper digest differs from Caramel pin", stage="fetch")
        if execute("asr", "score.py", whisper, evidence):
            cv.fail("Whisper check failed", stage="asr")
        rows = json.loads((evidence / "scores.json").read_text())
        reason = verdict(rows, recipe)
        report["gate"].update(passed=reason is None, reason=reason, rows=rows,
                              **{k: sum(r[k] for r in rows) for k in ("words", "reference_errors", "litert_errors")})
        if all("signal" in row for row in rows):
            signal, noise = (sum(r[k] for r in rows) for k in ("signal", "noise"))
            report["gate"]["snr_db"] = 10 * math.log10(signal / noise) if noise else "inf"

    scripts = [p for p in WORK.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".toml", ".lock", ".sh")]
    scripts += [Path(__file__), CARAMEL / "score.py", CARAMEL / "sources.json", ROOT / "tts/asr_score.py"]
    inspect(out)
    # The locked manifest already pins each remote voice.
    source["files"] = [r for r in source["files"] if not r["path"].startswith("voices/")]
    lock = dict(lock_version=cv.LOCK_VERSION, task="chotu-tts", source=source,
                command=cv.lock_command(args.model, revision, "tts", recipe),
                recipe=dict(id=recipe, scripts={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(scripts)}),
                artifacts=artifacts, toolchain=cv.toolchain_info(), converter=cv.converter_info())
    if not args.no_gate:
        lock["evaluation"] = evaluation
    lock_path = out / f"{args.model.split('/')[-1]}.lock.json"
    cv.write_lock(lock_path, lock)
    report.update(stage=None, lock=str(lock_path), status="built" if args.no_gate else "converted_pass")
    if reason:
        report.update(status="converted_gate_failed",
                      failure=cv.failure("gate", reason, hint=f"inspect {evidence / 'scores.json'}"))
    elif not args.no_gate:
        report["publish"] = list(PUBLISH)
    cv.write_report(report)
    print(report["status"], out, reason or "", flush=True)
    if reason:
        print(report["failure"]["line"], flush=True)
    return int(reason is not None)
