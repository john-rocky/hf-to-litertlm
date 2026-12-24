"""Pack the graphs, metadata, tokenizer and weights into a LiteRT-LM file.

With --fill, insert the container and graphs before the layer weights in place.
The filesystem must support fallocate --insert-range."""
import argparse
import dataclasses
import json
import mmap
import os
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import family  # noqa: E402
from litert_lm_builder import externalize_tflite_flatbuffer, litertlm_builder as builder  # noqa: E402
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata  # noqa: E402
import once  # noqa: E402,F401  Reuse digests of shared weights.
from meta import llm_metadata  # noqa: E402

if os.environ.get("TINY_MODEL"):  # Store large scales after the main graph in the trial too.
    externalize_tflite_flatbuffer._MAX_INLINE_BUFFER_BYTES = 1 << 16

shareable = externalize_tflite_flatbuffer._shareable_weight_tensor_indices


def quantized(model):
    """Keep the float32 position tables in the graph for the GPU."""
    float32 = externalize_tflite_flatbuffer.schema.TensorType.FLOAT32
    return {(g, t) for g, t in shareable(model) if model.subgraphs[g].tensors[t].type != float32}


externalize_tflite_flatbuffer._shareable_weight_tensor_indices = quantized

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("src", type=pathlib.Path)
ap.add_argument("graphs", type=pathlib.Path)
ap.add_argument("form")
ap.add_argument("out", type=pathlib.Path)
ap.add_argument("--fill", type=pathlib.Path)
ap.add_argument("--layers", type=int)
a = ap.parse_args()
read_bytes = pathlib.Path.read_bytes


def mapped(self):  # the builder reads each graph whole; a large one stays a file
    if self.stat().st_size < 1 << 30:
        return read_bytes(self)
    with open(self, "rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)


pathlib.Path.read_bytes = mapped
meta = llm_metadata(a.model, a.src)

big = {}


class Filled(builder.LitertLmFileBuilder):
    def _externalize_sections(self, work_dir, *args, **kwargs):
        from fill import fill
        sections, summary = super()._externalize_sections(work_dir, *args, **kwargs)
        kinds = [(s.data_type, builder._get_model_type(s)) for s in sections]
        at = kinds.index((builder.schema.AnySectionDataType.TFLiteModel, "tf_lite_prefill_decode"))
        assert kinds[-1] == (builder.schema.AnySectionDataType.TFLiteWeights, "tf_lite_prefill_decode"), kinds
        graph = work_dir / "filled.tflite"
        big["codes"], big["bytes"], big["sha"] = fill(a.model, a.layers, a.form, pathlib.Path(sections[at].source_path),
                                                      pathlib.Path(sections[-1].source_path), a.fill, graph)
        sections[at] = dataclasses.replace(sections[at], data_writer=builder._file_data_writer(graph), source_path=str(graph))
        sections[-1] = dataclasses.replace(sections[-1], data_writer=lambda f: f.seek(big["bytes"], os.SEEK_CUR))
        return sections, summary


sha_of = builder._compute_sha256_for_range


def sha_range(stream, start, end, *args):
    if big and end - start == big["bytes"]:
        big["begin"] = start
        return big["sha"]
    return sha_of(stream, start, end, *args)


builder._compute_sha256_for_range = sha_range
a.out.parent.mkdir(parents=True, exist_ok=True)
work = a.out.parent / f".pack-{a.out.name}"
shutil.rmtree(work, ignore_errors=True)
work.mkdir()
pb, part = work / "llm_metadata.pb", work / "out.litertlm"
pb.write_bytes(meta.SerializeToString())
w = Filled() if a.fill else builder.LitertLmFileBuilder()
w.add_llm_metadata(str(pb))
if (a.graphs / "executor_metadata.pb").exists():
    w.add_executor_metadata(str(a.graphs / "executor_metadata.pb"))
w.add_hf_tokenizer(str(a.src / "tokenizer.json"))
w.add_tflite_model(str(a.graphs / f"{a.form}-model.tflite"), LlmMetadata.TF_LITE_PREFILL_DECODE)
if (a.graphs / f"{a.form}-embedder.tflite").exists():
    w.add_tflite_model(str(a.graphs / f"{a.form}-embedder.tflite"), LlmMetadata.TF_LITE_EMBEDDER)
(work / "split").mkdir()
with part.open("w+b") as f:
    summary = w.build(f, validate_metadata=True, weights_in_model_graph=False, externalization_work_dir=str(work / "split"))
    f.flush()
    if a.fill:
        f.truncate(big["begin"])  # up to the aligned start of the weights
    os.fdatasync(f.fileno())
if a.fill:
    begin, codes = big["begin"], big["codes"]
    size = codes.stat().st_size
    assert begin % 4096 == 0 and size == big["bytes"]
    codes = codes.rename(work / "codes")  # Move the codes into the packing folder before inserting the header.
    subprocess.run(["fallocate", "--insert-range", "--offset", "0", "--length", str(begin), str(codes)], check=True)
    with part.open("rb") as f, codes.open("r+b") as g:
        left = begin
        while left:
            chunk = f.read(min(left, 16 << 20))
            assert chunk
            g.write(chunk)
            left -= len(chunk)
            if g.tell() % (64 << 20) == 0:
                g.flush()
                os.fdatasync(g.fileno())
        g.flush()
        os.fdatasync(g.fileno())
    assert codes.stat().st_size == begin + size
    part = codes
part.replace(a.out)
shutil.rmtree(work)
print("PACKED", a.out, a.out.stat().st_size, summary)
print(json.dumps(dict(stops=[list(s.token_ids.ids) for s in meta.stop_tokens], tools=meta.tool_call_config.fence_start, template_bytes=len(meta.jinja_prompt_template.encode()))))
