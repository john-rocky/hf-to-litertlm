"""FlatBuffer tools: merge DiT buckets into one multi-signature file, cast constants to fp16, audit."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
import mmap
from pathlib import Path
import resource
import time

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as fb

BUCKETS = (250, 750, 1500)
PARTS = ("text_encoder", "caption_encoder", "speaker_encoder",
         "duration_predictor", "dacvae_decoder_250", "dacvae_encoder")


def open_model(stack, path):
    file = stack.enter_context(path.open("rb"))
    # ModelT contains NumPy views of the mapped file. Keep the mapping alive
    # with the views and let Python close it when the last view is released.
    mapped = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    model = fb.ModelT.InitFromObj(fb.Model.GetRootAs(mapped))
    for buffer in model.buffers:
        if buffer.offset:
            buffer.data = np.frombuffer(mapped, np.uint8, buffer.size, buffer.offset)
            buffer.offset = buffer.size = 0
    return model


def pack(model):
    builder = flatbuffers.Builder(1024 * 1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    return builder.Output()


def align(value):
    return (value + 63) // 64 * 64


def write_model(model, path):
    """Stream large buffers as in-file TFLite offset buffers."""
    staged = path.with_suffix(".partial.tflite")
    payloads = []
    for buffer in model.buffers:
        if buffer.data is not None and len(buffer.data) >= 4096:
            payloads.append((buffer, memoryview(buffer.data)))
            buffer.size = len(buffer.data)
            buffer.data = None
            buffer.offset = 1  # Reserve the offset field in the header.
    start = align(len(pack(model)))
    end = start
    for buffer, _ in payloads:
        buffer.offset = end
        end = align(end + buffer.size)
    header = pack(model)
    assert len(header) <= start
    with staged.open("wb") as file:
        file.write(header)
        for buffer, data in payloads:
            file.seek(buffer.offset)
            file.write(data)
    staged.replace(path)


def merge(paths, path):
    """Copy intact subgraphs, unifying byte-identical constant buffers."""
    with ExitStack() as stack:
        result = fb.ModelT(version=3, description="Irodori-TTS DiT velocity",
                           operatorCodes=[], subgraphs=[], buffers=[fb.BufferT()],
                           signatureDefs=[])
        buffer_ids, opcode_ids = {}, {}
        logical_bytes = 0
        for width, source in zip(BUCKETS, paths, strict=True):
            model = open_model(stack, source)
            assert model.version == result.version and len(model.subgraphs) == 1
            assert len(model.signatureDefs) == 1 and not model.externalBuffers
            buffer_map = {}
            for i, buf in enumerate(model.buffers):
                if buf.data is None or not len(buf.data):
                    buffer_map[i] = 0
                    continue
                logical_bytes += len(buf.data)
                key = (len(buf.data), sha256(buf.data).digest())
                if key not in buffer_ids:
                    buffer_ids[key] = len(result.buffers)
                    result.buffers.append(buf)
                buffer_map[i] = buffer_ids[key]
            if width == BUCKETS[0]:
                result.metadata = [entry for entry in model.metadata or []
                                   if entry.name != b"buffer_location"]
                for entry in result.metadata:
                    entry.buffer = buffer_map[entry.buffer]
            code_map = {}
            for i, code in enumerate(model.operatorCodes):
                key = (code.deprecatedBuiltinCode, code.builtinCode, code.customCode, code.version)
                if key not in opcode_ids:
                    opcode_ids[key] = len(result.operatorCodes)
                    result.operatorCodes.append(code)
                code_map[i] = opcode_ids[key]
            subgraph = model.subgraphs[0]
            signature = model.signatureDefs[0]
            assert signature.subgraphIndex == 0
            for tensor in subgraph.tensors:
                assert not tensor.isVariable
                tensor.buffer = buffer_map[tensor.buffer]
            for op in subgraph.operators:
                assert not op.largeCustomOptionsOffset
                assert op.builtinOptionsType not in (
                    fb.BuiltinOptions.IfOptions, fb.BuiltinOptions.WhileOptions,
                    fb.BuiltinOptions.CallOnceOptions,
                )
                op.opcodeIndex = code_map[op.opcodeIndex]
            signature.signatureKey = f"frames_{width}"
            signature.subgraphIndex = len(result.subgraphs)
            result.subgraphs.append(subgraph)
            result.signatureDefs.append(signature)
        unique_bytes = sum(len(buf.data) for buf in result.buffers if buf.data is not None)
        write_model(result, path)
    return {"logical_buffer_bytes": logical_bytes, "unique_buffer_bytes": unique_bytes}


def fp16(source, path, *, preserve_shapes=()):
    """Lower finite, representable matrix/filter constants to fp16 + DEQUANTIZE."""
    with ExitStack() as stack:
        model = open_model(stack, source)
        model.metadata = [entry for entry in model.metadata or [] if entry.name != b"buffer_location"]
        dequant = next((i for i, code in enumerate(model.operatorCodes)
                        if code.builtinCode == fb.BuiltinOperator.DEQUANTIZE and code.version == 3),
                       len(model.operatorCodes))
        if dequant == len(model.operatorCodes):
            model.operatorCodes.append(fb.OperatorCodeT(
                deprecatedBuiltinCode=fb.BuiltinOperator.DEQUANTIZE,
                builtinCode=fb.BuiltinOperator.DEQUANTIZE, version=3,
            ))
        converted = {}
        skipped = []
        for subgraph in model.subgraphs:
            inputs_and_outputs = set(subgraph.inputs) | set(subgraph.outputs)
            used = {int(i) for op in subgraph.operators for i in op.inputs if i >= 0}
            ops = []
            for i, tensor in enumerate(list(subgraph.tensors)):
                data = model.buffers[tensor.buffer].data
                if (i in inputs_and_outputs or i not in used or tensor.type != fb.TensorType.FLOAT32
                        or tensor.isVariable or (tensor.quantization is not None
                                                 and tensor.quantization.scale is not None)
                        or tensor.shape is None or len(tensor.shape) < 2 or tuple(tensor.shape) in preserve_shapes
                        or data is None or len(data) < 1024):
                    continue
                original = tensor.buffer
                if original not in converted:
                    values = np.asarray(data).view("<f4")
                    if not np.isfinite(values).all() or np.max(np.abs(values)) > 65504:
                        skipped.append(tensor.name.decode())
                        continue
                    converted[original] = len(model.buffers)
                    model.buffers.append(fb.BufferT(data=values.astype("<f2").view(np.uint8)))
                half_index = len(subgraph.tensors)
                subgraph.tensors.append(fb.TensorT(
                    shape=tensor.shape, type=fb.TensorType.FLOAT16, buffer=converted[original],
                    name=(tensor.name or b"") + b"_fp16", hasRank=True,
                ))
                tensor.buffer = 0
                ops.append(fb.OperatorT(opcodeIndex=dequant, inputs=[half_index], outputs=[i]))
            subgraph.operators = ops + subgraph.operators
        used_buffers = {tensor.buffer for subgraph in model.subgraphs for tensor in subgraph.tensors}
        for original in converted.keys() - used_buffers:
            model.buffers[original].data = None
        write_model(model, path)
    return {"converted_buffers": len(converted), "unrepresentable_tensors": skipped}


def audit(path):
    with ExitStack() as stack:
        model = open_model(stack, path)
        tensor_types = {code: name for name, code in vars(fb.TensorType).items()
                        if isinstance(code, int)}
        stored = {}
        scale_counts = Counter()
        graphs = {}
        for signature in model.signatureDefs:
            sg = model.subgraphs[signature.subgraphIndex]
            for t in sg.tensors:
                data = model.buffers[t.buffer].data
                if data is not None and len(data):
                    stored[t.buffer] = (tensor_types[t.type], len(data))
                    if t.type == fb.TensorType.INT8:
                        scales = 0 if t.quantization is None or t.quantization.scale is None else len(t.quantization.scale)
                        axis = t.quantization.quantizedDimension if t.quantization else 0
                        if scales == 1 and t.shape[axis] == 1:
                            kind = "single_output_channel"
                        else:
                            kind = "per_channel" if scales > 1 and scales == t.shape[axis] else "invalid"
                        scale_counts[kind] += 1
            graphs[signature.signatureKey.decode()] = {
                "inputs": {i.name.decode(): tensor_types[sg.tensors[i.tensorIndex].type]
                           for i in signature.inputs},
                "outputs": {i.name.decode(): tensor_types[sg.tensors[i.tensorIndex].type]
                            for i in signature.outputs},
                "dequantize_ops": sum(
                    model.operatorCodes[op.opcodeIndex].builtinCode == fb.BuiltinOperator.DEQUANTIZE
                    for op in sg.operators
                ),
            }
        totals = Counter()
        for kind, size in stored.values():
            totals[kind] += size
    return {"constant_bytes_by_type": dict(totals), "int8_tensor_views": dict(scale_counts),
            "signatures": graphs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--keep-text-factors", action="store_true",
                        help="Keep the text rotary tables and RMSNorm scales in float32")
    args = parser.parse_args()
    from environment import OUT
    started = time.monotonic()
    path = OUT / "fp16" / (args.part + ".tflite")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Small errors in text conditioning can cross the duration rounding boundary.
    # The published RF reproduction keeps the original casting policy by default.
    preserve = ()
    if args.keep_text_factors:
        if args.part != "text_encoder":
            parser.error("--keep-text-factors requires text_encoder")
        from environment import TEXT_LEN
        preserve = ((1, 1, TEXT_LEN, 64), (1, 1, 768), (1, 1, 512))
    stats = fp16(OUT / "graphs" / path.name, path, preserve_shapes=preserve)
    stats.update(audit(path), bytes=path.stat().st_size, wall_seconds=time.monotonic() - started,
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if not stats["constant_bytes_by_type"].get("FLOAT16"):
        raise ValueError("No fp16 storage was produced")
    path.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
