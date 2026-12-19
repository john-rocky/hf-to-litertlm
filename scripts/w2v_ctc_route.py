"""Native wav2vec 2.0 CTC checkpoint to a checked set of static LiteRT graphs."""
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import Request

import asr_route
import hub_retry

ROOT = asr_route.REPO_ROOT
WORK = ROOT / "w2v_ctc_work"
REF = WORK / "reference"
LICENSES = {"apache-2.0": ROOT / "LICENSE", "mit": WORK / "MIT.txt", "cc-by-4.0": WORK / "CC-BY-4.0.txt"}


def selected(cfg, files):
    # Leave adapter-only repositories to the existing base-model checks.
    if "adapter_config.json" in files and not files.intersection(
            {"model.safetensors", "model.safetensors.index.json"}):
        return False
    return (isinstance(cfg, dict) and cfg.get("model_type") == "wav2vec2"
            and cfg.get("architectures") == ["Wav2Vec2ForCTC"])


def header(model, sha, file):
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(model, file, revision=sha)

    def read(offset, count):
        req = Request(url, headers={"Range": f"bytes={offset}-{offset + count - 1}"})
        with hub_retry.urlopen(req, timeout=90) as r:
            if r.status != 206 or not r.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-{offset + count - 1}/"):
                raise ValueError("need byte ranges to inspect safetensors before downloading weights")
            data = r.read(count)
            if len(data) != count:
                raise ValueError("truncated safetensors header")
            return data

    length = int.from_bytes(read(0, 8), "little")
    if not 2 <= length <= 100_000_000:
        raise ValueError("invalid safetensors header length")
    tensors = json.loads(read(8, length))
    tensors.pop("__metadata__", None)
    return tensors


def inspect(cv, args, report, files, cfg, card):
    from w2v_ctc_work import layout, languages

    def small(file):
        return json.loads(cv.hub_text(args.model, file, report["revision"]) or "null")

    report["decisions"]["model_type"] = cfg.get("model_type")
    c = layout.config(cfg, files)
    vocab = small("vocab.json")
    p = layout.parameters(c, vocab, small("tokenizer_config.json"), small("preprocessor_config.json"))
    pins = json.loads((ROOT / "asr/fleurs_test.json").read_text())
    chosen, dropped = languages.languages(card, pins, vocab)
    report["decisions"].update(languages=chosen, dropped_languages=dropped)
    layout.require(chosen, "no card language with a writable FLEURS script")
    notices = sorted(f for f in files if "/" not in f and "\\" not in f
                     and f.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE")))
    metadata = set(layout.META) | set(notices)
    for f in ("special_tokens_map.json", "processor_config.json"):
        if f in files:
            layout.safe_fields(small(f))
            metadata.add(f)
    idx = None
    if layout.INDEX in files:
        metadata.add(layout.INDEX)
        idx = small(layout.INDEX)
    weights = layout.shards(files, idx)
    tensors, mapping = {}, {}
    for file in weights:
        part = header(args.model, report["revision"], file)
        layout.require(not tensors.keys() & part.keys(), "duplicate tensor in shards")
        tensors.update(part)
        mapping.update(dict.fromkeys(part, file))
    layout.require(idx is None or idx["weight_map"] == mapping, "weight index differs from headers")
    layout.validate(c, tensors)
    # Separate the wide waveform frontend and bound the size of each shader and FlatBuffer.
    chunk = min(8, max(1, 300_000_000 // (4 * c["hidden_size"] ** 2 +
                                           2 * c["intermediate_size"] * c["hidden_size"])))
    parts = max(1, (c["num_hidden_layers"] + chunk - 1) // chunk)
    p["graphs"] = ["frontend.tflite"] + [f"encoder_{i}.tflite" for i in range(parts)]
    return dict(config=c, params=p, weights=weights, files=sorted(metadata | set(weights)),
                notices=notices, license=str((card or {}).get("license") or "").strip().lower(),
                variant=report["recipe"], chunk=chunk)


def child(cv, report, stage, command):
    report["stage"] = stage
    cv.write_report(report)
    env = dict(asr_route.side_env_vars(), HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    result = hub_retry.run_child(command, cwd=ROOT, env=env)
    hub_retry.check_child(result)
    if result.returncode:
        last = (result.stderr.strip().splitlines() or [""])[-1]
        cv.fail(f"wav2vec2 CTC {stage} exit {result.returncode}: {last}", stage=stage, context=result.stderr[-4000:])


def identity(cv, path):
    return dict(size=path.stat().st_size, sha256=cv.sha256_file(path))


def run(cv, args, report, info, api, out, files, cfg):
    sys.path.insert(0, str(ROOT))
    variant = args.recipe if args.recipe_given else "fp16"
    report.update(stage="gate", recipe=variant)
    d = report["decisions"]
    d.update(task="asr", route="wav2vec2_ctc", model_type="wav2vec2")
    if variant not in ("fp16", "float32", "int8"):
        cv.refuse(report, "ctc_recipe", "expected fp16, float32 or checked int8", "use the default fp16 recipe")
    try:
        plan = inspect(cv, args, report, files, cfg, getattr(info, "card_data", None))
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        cv.refuse(report, "ctc_layout", str(exc), "use a native Wav2Vec2ForCTC checkpoint with a plain vocab.json")
    p = plan["params"]
    d.update(source_files=plan["files"], params=p, phone_graphs=p["graphs"], layers=plan["config"]["num_hidden_layers"],
             stable=plan["config"]["do_stable_layer_norm"],
             activation=plan["config"]["hidden_act"], feature_activation=plan["config"]["feat_extract_activation"],
             window_seconds=16)
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        return 0
    sha = report["revision"]
    report["stage"] = "fetch"
    (out / (args.model.split("/")[-1] + ".lock.json")).unlink(missing_ok=True)
    cv.write_report(report)
    snapshot, cached = cv.download_source(report, args.model, sha, plan["files"], max_workers=4)
    source = cv.verify_source(report, api, args.model, sha, snapshot, plan["files"], cached)
    out = out.resolve()
    with TemporaryDirectory(dir=out) as temporary:
        tmp = Path(temporary)
        src, product = tmp / "source", tmp / "product"
        src.mkdir()
        product.mkdir()
        for f in plan["files"]:
            (src / f).symlink_to((snapshot / f).resolve())
        planfile = tmp / "plan.json"
        planfile.write_text(json.dumps(plan))
        notices = plan["notices"]
        for f in ("vocab.json", *notices):
            shutil.copyfile(src / f, product / f)
        if not notices and plan["license"] in LICENSES:
            text = LICENSES[plan["license"]].read_bytes()
            attribution = f"Checkpoint: {args.model}\nRevision: {sha}\n\n"
            (product / "LICENSE").write_bytes(attribution.encode() + text)
        shutil.copyfile(WORK / "run.py", product / "run.py")
        cv.write_json(product / "params.json", p)
        start = time.monotonic()
        child(cv, report, "convert", [sys.executable, "-m", "w2v_ctc_work.export", src, product, planfile])
        report["export_seconds"] = round(time.monotonic() - start, 2)
        return finish(cv, args, report, plan, source, tmp, out)


def finish(cv, args, report, plan, source, tmp, out):
    product = tmp / "product"
    recipe = report["recipe"]
    sha = report["revision"]
    gate = None
    checks = {}
    if not args.no_gate or recipe == "int8":
        from w2v_ctc_work.check import compare
        report["stage"] = "gate"
        cv.write_report(report)
        start = time.monotonic()
        gate = compare(cv, report, tmp, child)
        report.update(gate=gate, gate_seconds=round(time.monotonic() - start, 2),
                      check={"engine": "ai-edge-litert", "backend": "cpu", "pass": gate["passed"]})
        check = out / "check"
        check.mkdir(exist_ok=True)
        # Publish attribution first, including when a failed int8 gate withholds the graphs.
        pending = tmp / "check"
        (pending / "NOTICE.txt").replace(check / "NOTICE.txt")
        for f in sorted(pending.iterdir()):
            checks[f.name] = identity(cv, f)
            f.replace(check / f.name)
        report["comparison"] = "check/comparison.json"
    if gate is None or gate["passed"] or recipe != "int8":
        files = {f.name: identity(cv, f) for f in sorted(product.iterdir()) if f.is_file()}
        # verify_lock compares one bundle digest. Hash a canonical inventory of the
        # complete runnable folder so changing even one shard changes that digest.
        manifest = product / "artifacts.json"
        cv.write_json(manifest, files)
        bundle = dict(file=manifest.name, **identity(cv, manifest),
                      sections=[dict(type=k, **v) for k, v in files.items()],
                      system_metadata=dict(uuid=None, creation_timestamp=None))
        scripts = [Path(__file__).resolve(), *WORK.glob("*.py"), WORK / "phone_check.sh",
                   REF / "uv.lock", REF / "pyproject.toml", WORK / "NOTICE.txt",
                   ROOT / "tts/voxcpm2/graph.py", ROOT / "asr/fleurs_test.json",
                   ROOT / "asr/smoke.py", ROOT / "asr/qwen3_asr_clips.py", ROOT / "scripts/paired_asr.py",
                   WORK / "runner.cc", WORK / "build.sh", ROOT / "irodori_tts_work/phone/dit.cc"]
        tools = cv.toolchain_info()
        command = cv.lock_command(args.model, sha, "asr", recipe).removesuffix(" --recipe fp16")
        record = dict(lock_version=cv.LOCK_VERSION, task="asr", kind="wav2vec2_ctc", command=command,
                      source=dict(repo=args.model, revision=sha, files=source),
                      recipe=dict(id=recipe, export=plan, scripts={str(s.relative_to(ROOT)): cv.sha256_file(s)
                                  for s in sorted(scripts) if not s.name.startswith("test_")}),
                      toolchain=tools, converter=cv.converter_info(), artifacts=files, bundle=bundle,
                      checks=checks, gate=gate)
        for file in product.iterdir():
            file.replace(out / file.name)
        lock = out / (args.model.split("/")[-1] + ".lock.json")
        cv.write_lock(lock, record)
        report.update(lock=lock.name, artifacts=files, toolchain={k: v for k, v in tools.items() if k != "packages"})
    if gate and not gate["passed"]:
        report.update(status="converted_gate_failed", failure=cv.failure(
            "gate", "wav2vec2 CTC comparison failed", hint="see check/comparison.json", **cv.failure_fields()))
        cv.write_report(report)
        print(report["failure"]["line"], file=sys.stderr)
        return 1
    report.update(status="built" if gate is None else "converted_pass", stage=None)
    cv.write_report(report)
    print(f"{report['status']} {out}")
    return 0
