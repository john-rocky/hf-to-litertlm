"""Rebuild Xiaomi-OCR-0 with original vision, embedder, tokenizer and LlmMetadata bytes."""
import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import litert_lm_builder as lm
from litert_lm_builder.runtime.proto.executor_metadata_pb2 import ExecutorMetadata

from census import inspect, table

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from add_executor_metadata import build_pbtext
from bundle_types import build_bundle, model_type

PUBLISHED = "abefa73d81b2dcb880db6909ccf04413867f14b8b4e3abd368b9340442564e5d"
DEC = "tf_lite_prefill_decode"
EXEC = "ExecutorMetadataProto"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sections(path, directory=None):
    rows = {}
    with path.open("rb") as f:
        for r in table(f):
            key = r["type"]
            if "model_type" in r:
                key += "." + r["model_type"]
            assert key not in rows
            f.seek(r["begin"])
            payload = f.read(r["bytes"])
            assert len(payload) == r["bytes"]
            sha = hashlib.sha256(payload).hexdigest()
            assert r.get("sha256", sha) == sha
            rows[key] = dict(r, sha256=sha)
            if directory:
                (directory / key).write_bytes(payload)
            if key == EXEC:
                executor = ExecutorMetadata.FromString(payload)
            del payload
    return rows, executor


def validate(path):
    signatures = inspect(path)
    expected = {"decode", *(f"prefill_{t}" for t in (1024, 256, 64, 16, 4, 1))}
    assert len(signatures) == 7 and {r["signature"] for r in signatures} == expected
    states = None
    for r in signatures:
        name = r["signature"]
        decode = name == "decode"
        steps = 1 if decode else int(name.split("_")[1])
        inputs = r["inputs"]
        assert inputs["embeddings"] == [[1, steps, 1024], "FLOAT32"]
        assert inputs["input_pos"] == [[steps], "INT32"]
        assert r["fc"] == {"FLOAT32": 36, "INT8": 151 if decode else 145}
        assert r["projections"]["a_FLOAT32"] == r["projections"]["b_FLOAT32"] == 18
        assert r["projections"]["lm_head_INT8"] == int(decode)
        assert r["custom"][f"gated_delta_update ({6 if steps == 1 else 7} inputs)"] == 18
        assert r["composites"]["odml.short_conv_step"] == 18
        assert r["composites"]["odml.cache_update"] == 6
        assert r["composites"]["odml.sdpa_transposed"] == (6 if decode else 5)
        assert r["conv_operands"] == {"[1, 3, 6144]": 18}
        current = sorted((k, v[0]) for k, v in inputs.items() if k.startswith("kv_cache_"))
        assert len(current) == 48 and (states is None or current == states)
        states = current
        for k, dims in current:
            assert inputs[k] == r["outputs"][k]
            if k.startswith(("kv_cache_k_", "kv_cache_v_")):
                assert max(dims) == 4096
        print(name, r["fc"], r["projections"], len(current), "state pairs")
    return build_pbtext(states)


def assemble(work, decoder, weights, out):
    b = lm.LitertLmFileBuilder()
    b.add_system_metadata(lm.Metadata(key="Authors", value="", dtype=lm.DType.STRING))
    # Release header at fe314d4a. Preserve its build identity only
    # when the freshly exported decoder matches the release graph.
    if digest(decoder) == "8b039cab1f4131bd3adce1f30c0456e129fd0f7132377671147e074308eecd95":
        created = "2026-12-17T17:26:01.565346+00:00"
        os.environ["SOURCE_DATE_EPOCH"] = str(int(datetime.fromisoformat(created).timestamp()))
        b.add_system_metadata(lm.Metadata(key="uuid", value="3cc5c95c-480e-4173-9f6e-a94864281576",
                                          dtype=lm.DType.STRING))
        b.add_system_metadata(lm.Metadata(key="creation_timestamp", value=created, dtype=lm.DType.STRING))
    b.add_llm_metadata(str(work / "llm.pb"))
    b.add_executor_metadata(str(work / "executor.pbtext"))
    b.add_hf_tokenizer(str(work / "tokenizer.zlib"))
    for kind, act in (("embedder", None), ("prefill_decode", "fp32"),
                      ("vision_encoder", "fp16"), ("vision_adapter", None)):
        src = decoder if kind == "prefill_decode" else work / f"TFLiteModel.tf_lite_{kind}"
        b.add_tflite_model(str(src), model_type(kind), prefer_activation_type=act)
    for kind in ("embedder", "prefill_decode", "vision_adapter"):
        src = weights if kind == "prefill_decode" else work / f"TFLiteWeights.tf_lite_{kind}"
        b.add_tflite_weights(str(src), model_type(kind))
    # The input already contains external weights. Keep its runtime metadata.
    b._with_external_weights_min_runtime_version = lambda sections: sections
    with out.open("wb") as f:
        build_bundle(b, f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("published", type=Path)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    assert digest(args.published) == PUBLISHED
    metadata = validate(args.decoder)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp)
        original, _ = sections(args.published, work)
        (work / "LlmMetadataProto").rename(work / "llm.pb")
        (work / "HF_Tokenizer_Zlib").rename(work / "tokenizer.zlib")
        (work / "executor.pbtext").write_text(metadata)
        out = work / "new.litertlm"
        assemble(work, args.decoder, args.weights, out)
        final, new = sections(out)
        assert new == parse(metadata)
        assert len(new.llm_executor_metadata.state_buffers) == 48
        assert final["TFLiteModel." + DEC]["prefer_activation_type"] == "fp32"
        assert final["TFLiteModel.tf_lite_vision_encoder"]["prefer_activation_type"] == "fp16"
        assert list(final) == list(original)
        for k, r in final.items():
            same = r["sha256"] == original[k]["sha256"]
            r["same_as_published"] = same
            print(k, r["bytes"], r["sha256"], "same", same, flush=True)
            if k not in ("TFLiteModel." + DEC, EXEC):
                assert same, k
        assert final["TFLiteModel." + DEC]["sha256"] == digest(args.decoder)
        assert final["TFLiteWeights." + DEC]["sha256"] == digest(args.weights)
        out.replace(args.output)
    report = dict(path=str(args.output.resolve()), size=args.output.stat().st_size,
                  sha256=digest(args.output), sections=final)
    print(report["path"], report["size"], report["sha256"])
    Path("records/manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    Path("records/executor.pbtxt").write_text(str(new))


def parse(metadata):
    from google.protobuf import text_format
    return text_format.Parse(metadata, ExecutorMetadata())


if __name__ == "__main__":
    main()
