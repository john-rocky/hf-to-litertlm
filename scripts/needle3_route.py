"""Pinned Needle 3 text export and single-turn CPU tool-call gate."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import uuid

MODEL = "Cactus-Compute/needle3"
REVISION = "c95d25b4efa1e9601e785d92438e4ade0dbddbf8"
FILES = {
    "config.json": "d65e8e076d42b26ed473313e4890dfd8397274a238fd6c1715fff539b464c04e",
    "tokenizer/tokenizer.model": "97dfd5666620b19875deba9e55953d312364e7763bd08bee428b94f1b9491b25",
    "checkpoints/needle3.safetensors": "c234c70dccc7a9115e7c41ac2e41d3655fea3b85c245dd898b46179fb90c6c0c",
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}
CASES = Path(__file__).resolve().parents[1] / "needle3_work/cases.json"
# Cactus build_prompt takes either unframed text or a fully rendered tool turn.
# The host supplies the latter, including the schema. Never wrap it a second time.
TEMPLATE = (
    "{% for m in messages %}{% if m.content is string %}{{ m.content }}"
    "{% else %}{% for part in m.content %}{{ part.text }}{% endfor %}{% endif %}{% endfor %}"
)


def pack(graph, tokenizer, bundle, cache):
    from bundle_types import build_bundle, model_type
    import litert_lm_builder as lb
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

    md = LlmMetadata(max_num_tokens=cache, jinja_prompt_template=TEMPLATE)
    md.start_token.token_ids.ids.append(2)
    md.stop_tokens.add().token_ids.ids.append(1)
    md.llm_model_type.qwen2p5.SetInParent()  # <tool_call> JSON fences
    md.sampler_params.type = md.sampler_params.GREEDY
    md.prompt_templates.user.prefix = ""
    metadata = graph.with_suffix(".pb")
    metadata.write_bytes(md.SerializeToString())
    builder = lb.LitertLmFileBuilder()
    builder.add_llm_metadata(str(metadata))
    builder.add_sentencepiece_tokenizer(str(tokenizer))
    builder.add_tflite_model(str(graph), model_type("prefill_decode"), prefer_activation_type="fp32")
    with bundle.open("wb") as stream:
        build_bundle(builder, stream)


def calls(text):
    if text.count("<tool_call>") != 1 or not text.endswith("</tool_call><|im_end|>"):
        return None
    try:
        return json.loads(text.split("<tool_call>")[1].removesuffix("</tool_call><|im_end|>"))
    except ValueError:
        return None


def check(bundle, smoke):
    import litert_lm as lm

    cases = json.loads(CASES.read_text())
    rows = []
    with lm.Engine(str(bundle), backend=lm.Backend.CPU(thread_count=3), cache_dir=":nocache") as engine:
        for case in cases[:1] if smoke else cases:
            with engine.create_session(apply_prompt_template=False, max_output_tokens=64,
                                       sampler_config=lm.SamplerConfig(top_k=1, temperature=0.0)) as session:
                session.run_prefill([case["prompt"]])
                text = session.run_decode().texts[0]
            actual = calls(text)
            rows.append({**case, "actual": actual, "passed": actual == case["expected"]})
    return rows


def run(cv, args, report, out_dir, files):
    from huggingface_hub import hf_hub_download

    report["decisions"].update(task="text", route="needle3", model_type="needle",
                               params=121019861, config_total_parameters=121021910, gate_backend="cpu")
    if report["revision"] != REVISION or not FILES.keys() <= files:
        cv.refuse(report, "needle3_source", "Needle 3 requires the complete pinned checkpoint",
                  f"use {MODEL} --revision {REVISION}")
    if args.recipe not in ("float32", "int8", "int4"):
        cv.refuse(report, "needle3_recipe", f"unsupported Needle 3 recipe {args.recipe}",
                  "use --recipe float32, int8 or int4")
    if args.check_script or args.reference or args.source_check or args.base is not None:
        cv.refuse(report, "needle3_check", "Needle 3 uses its own tool-call gate",
                  "omit the stock gate overrides")
    if args.check:
        report["status"] = "accepted"
        cv.write_report(report)
        return 0

    import needle3_writer as writer

    paths = {}
    source_files = []
    for name, digest in FILES.items():
        path = Path(hf_hub_download(MODEL, name, revision=REVISION, token=False))
        if cv.sha256_file(path) != digest:
            cv.fail(f"{name} differs from the pinned Needle 3 file", stage="fetch")
        source_files.append(dict(path=name, sha256=digest, size=path.stat().st_size))
        paths[name] = path
    report["stage"] = "export"
    cv.write_report(report)
    toolchain = cv.toolchain_info()
    date = report["decisions"]["commit_date"]
    identity = f"{MODEL}@{REVISION}#{args.recipe}#{toolchain['id']}"
    cv.pin_system_metadata(str(uuid.uuid5(uuid.NAMESPACE_URL, identity)), date)
    bundle = out_dir / f"needle3_{args.recipe}.litertlm"
    with TemporaryDirectory(dir=out_dir) as tmp:
        graph = Path(tmp) / "decoder.tflite"
        writer.export(paths["checkpoints/needle3.safetensors"], graph, args.recipe)
        packed = Path(tmp) / bundle.name
        pack(graph, paths["tokenizer/tokenizer.model"], packed, writer.CACHE)
        ident = cv.bundle_identity(packed)
        if not any(s["type"] == "SP_Tokenizer" and s["sha256"] == FILES["tokenizer/tokenizer.model"]
                   for s in ident["sections"]):
            cv.fail("packed SentencePiece differs from the pinned model", stage="bundle")
        packed.replace(bundle)
    lock = out_dir / "needle3.lock.json"
    cv.write_lock(lock, {
        "lock_version": cv.LOCK_VERSION, "task": "text",
        "command": cv.lock_command(MODEL, REVISION, "text", args.recipe),
        "source": {"repo": MODEL, "revision": REVISION, "commit_date": date, "files": source_files},
        "recipe": {"id": args.recipe, "cache": writer.CACHE, "prefill": writer.PREFILL,
                   "scripts": {name: cv.sha256_file(cv.REPO_ROOT / "scripts" / name) for name in
                               ("needle3_route.py", "needle3_writer.py", "wemm_writer.py")}},
        "toolchain": toolchain, "converter": cv.converter_info(), "bundle": ident,
    })
    report.update(lock=str(lock), bundle=str(bundle), bundle_sha256=ident["sha256"],
                  bundle_bytes=ident["size"], status="built")
    passed = True
    if not args.build_only:
        report["stage"] = "check"
        cv.write_report(report)
        rows = check(bundle, args.smoke)
        passed = all(r["passed"] for r in rows)
        report.update(check=rows, status="converted_pass" if passed else "converted_check_failed")
        if not passed:
            bad = [str(i) for i, row in enumerate(rows, 1) if not row["passed"]]
            report["failure"] = cv.failure("check", "Needle 3 tool-call mismatch on " + ", ".join(bad),
                                           hint="inspect expected and actual calls in convert_report.json",
                                           **cv.failure_fields())
            print(report["failure"]["line"], file=sys.stderr)
    cv.write_report(report)
    if getattr(args, "card_check", False):
        cv.record_card_check(report, out_dir, bundle, context=writer.CACHE)
    print(f"{report['status']} {bundle}")
    return 0 if passed else 1
