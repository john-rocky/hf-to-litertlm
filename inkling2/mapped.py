"""Use the LiteRT native converter for V2's serialized StableHLO + weight index."""

import json
import math
import mmap
import os
import resource
import time
from pathlib import Path

from litert_converter import converter_api_ext as api
from litert_converter.mlir import ir, passmanager
from litert_converter.mlir.dialects import func, stablehlo


def report(*args):
    print(time.ctime(), "peak KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, *args, flush=True)


def lower(path, out):
    path = Path(path)
    meta = json.loads((path / "weights_metadata.json").read_text())
    with (path / "params.bin").open("rb") as f:
        mapping = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    mapping.madvise(mmap.MADV_SEQUENTIAL)
    if len(mapping) > 32 * 1024**3:
        import trim_mapping

        trim_mapping.limit(mapping)
    with ir.Context() as ctx, ir.Location.unknown():
        api.prepare_mlir_context(ctx)
        modules = []
        attrs = {}
        for name, params in meta["signatures"].items():
            report("loading", name)
            m = stablehlo.deserialize_portable_artifact(ctx, (path / (name + ".mlirbc")).read_bytes())
            fn = next(o for o in m.body.operations if isinstance(o, func.FuncOp) and o.name.value == "main")
            entry = fn.entry_block
            with ir.InsertionPoint.at_block_begin(entry):
                for spec in sorted(params, key=lambda x: -x["arg_index"]):
                    idx = spec["arg_index"]
                    arg = entry.arguments[idx]
                    tt = ir.RankedTensorType(arg.type)
                    offset = spec["offset"]
                    count = math.prod(tt.shape)
                    size = (count * tt.element_type.width + 7) // 8
                    if offset not in attrs:
                        data = memoryview(mapping)[offset : offset + size]
                        if len(data) != size:
                            raise ValueError(f"truncated parameters at offset {offset}")
                        if count > 64:
                            attr = ir.DenseResourceElementsAttr.get_from_buffer(
                                data, f"dense_resource_off_{offset}", tt, alignment=64
                            )
                        else:
                            attr = ir.DenseElementsAttr.get(data, type=tt)
                        attrs[offset] = attr
                    attr = attrs[offset]
                    if attr.type != tt:
                        raise ValueError(f"inconsistent resource types at offset {offset}")
                    const = stablehlo.ConstantOp(attr)
                    arg.replace_all_uses_with(const.result)
                    entry.erase_argument(idx)
            fn.attributes["function_type"] = ir.TypeAttr.get(
                ir.FunctionType.get([a.type for a in entry.arguments], fn.type.results)
            )
            m.operation.verify()
            api.set_signature(
                m.operation, name, meta["signature_inputs"][name], meta["signature_outputs"][name]
            )
            modules.append(m)
        report("merge", len(attrs), "constants")
        merged = api.merge_modules(modules)
        cfg = api.ConvertToTFLConfig()
        cfg.model_origin_framework = "PYTORCH"
        cfg.unsafe_fuse_dynamic_shaped_broadcast = True
        cfg.canonicalizing_inf_as_min_max_float = False
        report("native passes")
        api.run_convert_to_tfl_passes(merged, passmanager.PassManager(), cfg)
        report("exporting", out)
        api.export_flatbuffer_to_file(merged.operation, str(out))
        report("saved", os.stat(out).st_size)


def install(merged_shards):
    from experts import Experts
    from litert_torch._convert import converter_v2

    experts = Experts()
    save = converter_v2.ParameterRegistry.save

    def save_params(registry, bin_path, json_path, weights_loader=None):
        save(registry, bin_path, json_path, weights_loader)
        experts.compact(registry, bin_path, weights_loader)

    def convert(flags, input_dir, output_path):
        lower(input_dir, output_path)
        experts.restore(output_path)
        if Path(output_path).name == "model.tflite":
            for shard in merged_shards:
                if not shard.is_symlink():
                    shard.unlink()

    converter_v2.ParameterRegistry.save = save_params
    converter_v2._convert_mlir_bytecode = convert
