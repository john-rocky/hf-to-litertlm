"""Pack the updated decoder with the published sections and hash the stored bytes."""

import hashlib
import json
import mmap
from pathlib import Path
import sys
import tomllib

import numpy as np
from ai_edge_litert import schema_py_generated as S
from litert_lm_builder import LitertLmFileBuilder, externalize_tflite_flatbuffer, litertlm_peek

PUBLISHED = Path("Unlimited-OCR-2_int8.litertlm")
CANDIDATE = Path("Unlimited-OCR-2_int8_litert-lm-0.20.1.litertlm")
PUBLISHED_SHA256 = "91157398dae0dec0cda80f029c0cf0ce4b667589c9506f18d1daaf132523d57a"
PUBLISHED_UNPACK = Path("published")
CHANGED_SECTIONS = {"TFLiteModel:prefill_decode", "TFLiteWeights:prefill_decode"}
SECTION_NAMES = CHANGED_SECTIONS | {
    "ExecutorMetadata", "LlmMetadata", "HF_Tokenizer", "TFLiteModel:embedder",
    "TFLiteModel:vision_encoder", "TFLiteModel:vision_adapter", "TFLiteWeights:embedder",
}


def section_name(section):
    kind = section["section_type"]
    model = section.get("model_type")
    return f"{kind}:{model}" if model else kind


def published_section(kind, model):
    config = tomllib.loads((PUBLISHED_UNPACK / "model.toml").read_text())
    path, = (s["data_path"] for s in config["section"]
             if s["section_type"] == kind and s.get("model_type") == model)
    return PUBLISHED_UNPACK / path


def section_metadata(path):
    return litertlm_peek.read_litertlm_header(str(path), sys.stdout).SectionMetadata()


def digest(path, names):
    meta = section_metadata(path)
    assert meta.ObjectsLength() == len(names)
    rows = {}
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        for i, name in enumerate(names):
            item = meta.Objects(i)
            lo, hi = item.BeginOffset(), item.EndOffset()
            assert 0 <= lo < hi <= len(blob), name
            with memoryview(blob)[lo:hi] as payload:
                rows[name] = dict(offset=lo, bytes=hi - lo, sha256=hashlib.sha256(payload).hexdigest(),
                                  type=item.DataType(), model=litertlm_peek.get_model_type(item))
        return dict(file=path.name, bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(), sections=rows)


class PreserveMetadata(LitertLmFileBuilder):
    def _with_external_weights_min_runtime_version(self, sections):
        # Keep the version metadata of the input bundle as published.
        return sections


def restore_rope():
    """Reuse the published position table bytes across CPU math implementations."""
    def tables(model):
        for i in range(2):
            sg = model.Subgraphs(i)
            t, = [x for x in (sg.Tensors(j) for j in range(sg.TensorsLength()))
                  if b"RopeTable_table" in (x.Name() or b"") and list(x.ShapeAsNumpy()) == [256, 4096]]
            yield t

    old_path = published_section("TFLiteModel", "prefill_decode")
    with old_path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        old = S.Model.GetRootAs(blob, 0)
        bid, = {t.Buffer() for t in tables(old)}
        original = old.Buffers(bid).DataAsNumpy().tobytes()
    assert len(original) == 4 * 256 * 4096
    with open("parts/model.tflite", "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as blob:
        new = S.Model.GetRootAs(blob, 0)
        ids = {t.ExternalBuffer() for t in tables(new)}
        locations = {(b.Offset(), b.Length()) for b in
                     (new.ExternalBuffers(j) for j in range(new.ExternalBuffersLength())) if b.Id() in ids}
    (offset, size), = locations
    assert size == len(original)
    with open("parts/tflite_weights", "r+b") as f:
        f.seek(offset)
        delta = np.frombuffer(original, np.float32) - np.frombuffer(f.read(size), np.float32)
        print("Position table differing entries", np.count_nonzero(delta), "max absolute", np.abs(delta).max())
        f.seek(offset)
        f.write(original)


def executor_metadata():
    census = json.loads(Path("decoder_census.json").read_text())
    inputs = census["signatures"]["decode"]["io"]["inputs"]
    states = sorted((key.removeprefix("decode_"), v[0]) for key, v in inputs.items() if "kv_cache_" in key)
    assert len(states) == 24
    blocks = []
    for name, shape in states:
        kind = {"k": "TYPE_LOCAL_KEY_CACHE", "v": "TYPE_LOCAL_VALUE_CACHE"}[name.split("_")[2]]
        axis = shape.index(max(shape))
        blocks.append("  state_buffers {\n"
                      f'    prefill_input_name: "{name}"\n    prefill_output_name: "{name}"\n'
                      f'    decode_input_name: "{name}"\n    decode_output_name: "{name}"\n'
                      f"    type: {kind}\n    sequence_axis: {axis}\n    maximum_sequence_length: {max(shape)}\n  }}")
    Path("executor_local.pbtext").write_text("llm_executor_metadata {\n  max_history_size: 0\n"
                                            + "\n".join(blocks) + "\n}\n")


def pack(config, sections):
    executor_metadata()
    # Externalize fully connected weights and keep the expert inputs in the TFLite graph.
    externalize_tflite_flatbuffer.externalize(Path("ring_int8.tflite"), Path("parts"), "tflite_weights", 256)
    restore_rope()
    md = section_metadata(PUBLISHED).Objects(0)
    assert sections[0]["section_type"] == "LlmMetadata"
    with PUBLISHED.open("rb") as f:
        f.seek(md.BeginOffset())
        Path("original_metadata.pb").write_bytes(f.read(md.EndOffset() - md.BeginOffset()))
    changes = {"TFLiteModel:prefill_decode": "parts/model.tflite",
               "TFLiteWeights:prefill_decode": "parts/tflite_weights",
               "ExecutorMetadata": "executor_local.pbtext",
               "LlmMetadata": "original_metadata.pb"}
    for s in sections:
        name = section_name(s)
        if name in changes:
            config = config.replace(s["data_path"], "../" + changes[name])
    builder = PreserveMetadata.from_toml_str(config, parent_dir=str(PUBLISHED_UNPACK))
    assert isinstance(builder, PreserveMetadata)
    with CANDIDATE.open("xb") as f:
        builder.build(f, weights_in_model_graph=True)


def verify(sections):
    names = [section_name(s) for s in sections]
    assert len(names) == len(SECTION_NAMES) and set(names) == SECTION_NAMES, names
    old = digest(PUBLISHED, names)
    new = digest(CANDIDATE, names)
    assert old["sha256"] == PUBLISHED_SHA256
    assert new["bytes"] == 3_791_863_808, new["bytes"]
    for name, original in old["sections"].items():
        rebuilt = new["sections"][name]
        assert (original["type"], original["model"]) == (rebuilt["type"], rebuilt["model"]), name
        if name not in CHANGED_SECTIONS:
            assert original["sha256"] == rebuilt["sha256"], name
    Path("sections.json").write_text(json.dumps(new, indent=2) + "\n")
    print("All sections outside the decoder match the published 0.19.0 bundle")


if __name__ == "__main__":
    config = (PUBLISHED_UNPACK / "model.toml").read_text()
    sections = tomllib.loads(config)["section"]
    if sys.argv[1] == "pack":
        pack(config, sections)
    elif sys.argv[1] == "verify":
        verify(sections)
    else:
        raise SystemExit("Usage: pack.py {pack,verify}")
