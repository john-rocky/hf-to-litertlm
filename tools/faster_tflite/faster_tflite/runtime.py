"""Case input handling, CPU tracing, and LiteRT execution."""

from dataclasses import dataclass
from glob import glob
import math
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from ai_edge_litert.compiled_model import CompiledModel
from ai_edge_litert.cpu_options import CpuOptions
from ai_edge_litert.gpu_options import GpuOptions
from ai_edge_litert.hardware_accelerator import HardwareAccelerator
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from ai_edge_litert.options import Options

from .model import Error, Model, OP, TYPE, TYPE_NAMES, code, has_cpu16, items, name, shape


NUMPY_TYPES = {
    getattr(TYPE, key): np.dtype(value) for key, value in {
        "FLOAT16": "float16", "FLOAT32": "float32", "FLOAT64": "float64",
        "INT8": "int8", "UINT8": "uint8", "INT16": "int16", "UINT16": "uint16",
        "INT32": "int32", "UINT32": "uint32", "INT64": "int64", "UINT64": "uint64",
        "BOOL": "bool", "COMPLEX64": "complex64", "COMPLEX128": "complex128",
    }.items()
}
FLOAT_TYPES = {TYPE.FLOAT32, TYPE.FLOAT16, TYPE.FLOAT64, TYPE.BFLOAT16}
FP16_MAX = float(np.finfo(np.float16).max)
THREADS = 2
XNNPACK_FORCE_FP16 = 0x00000004  # TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16


@dataclass
class Case:
    path: Path
    values: dict[str, np.ndarray]


def case_files(directory):
    for path in sorted(directory.glob("*.npz")):
        if not path.is_file():
            continue
        if path.name.startswith("._"):
            with path.open("rb") as stream:
                if stream.read(4) == b"\x00\x05\x16\x07":  # AppleDouble metadata
                    continue
        yield path


def load_cases(paths):
    cases = []
    files = []
    for argument in paths:
        path = Path(argument)
        if path.is_dir():
            children = list(case_files(path))
            if not children:
                raise Error(f"Supply a directory containing NPZ cases for {path}")
            files.extend(children)
        else:
            files.append(path)
    for path in files:
        try:
            with np.load(path, allow_pickle=False) as archive:
                cases.append(Case(path, {key: archive[key] for key in archive.files}))
        except (ValueError, AttributeError, OSError) as exc:
            raise Error(f"Provide a readable NPZ of named arrays for {path} ({exc})") from exc
    return cases


def split_cases(paths, check_paths=()):
    """Keep held captures out of calibration, even for a directory of both."""
    cases = load_cases(paths)
    held = load_cases(check_paths)
    if not held:
        held = [c for c in cases if re.search(r"(^|[.])held", c.path.stem)]
    excluded = {case.path.resolve() for case in held}
    train = [case for case in cases if case.path.resolve() not in excluded]
    if held and not train:
        raise Error("Supply calibration inputs separate from the held cases")
    return train, held


def case_selectors(case, signatures):
    return {label.split("/", 1)[0] for label in case.values if "/" in label} & set(signatures)


def input_values(source, signature, values, prefixes=()):
    graph = source.model.subgraphs[signature.graph]
    selected = None
    for prefix in (signature.key, *prefixes):
        prefixed = {key[len(prefix) + 1:]: value for key, value in values.items()
                    if key.startswith(f"{prefix}/")}
        if set(signature.inputs) <= prefixed.keys() or (
            prefixed and not set(signature.inputs) <= values.keys()
        ):
            selected = prefixed
            break
    if selected is None:
        selected = values
    if not set(signature.inputs) <= selected.keys():
        # Some captures use the interpreter's tensor names instead of signature aliases.
        names = {label: name(graph.tensors[i].name) for label, i in signature.inputs.items()}
        if len(set(names.values())) == len(names) and all(n and n in selected for n in names.values()):
            selected = {label: selected[n] for label, n in names.items()}
    result = {}
    for label, index in signature.inputs.items():
        if label not in selected:
            raise Error(f"Supply input {label!r} for signature {signature.key!r}")
        tensor = graph.tensors[index]
        array = np.asarray(selected[label])
        expected = tuple(int(i) for i in items(tensor.shapeSignature)) or shape(tensor)
        unknown_rank = tensor.shape is None and not tensor.hasRank and not expected
        if not unknown_rank and (len(array.shape) != len(expected) or any(
            dim >= 0 and dim != actual for dim, actual in zip(expected, array.shape)
        )):
            raise Error(f"Supply input {label!r} with shape {expected} for {signature.key!r} (got {array.shape})")
        dtype = NUMPY_TYPES.get(tensor.type)
        if dtype is None and tensor.type == TYPE.BFLOAT16:
            import ml_dtypes  # Installed by LiteRT.
            dtype = np.dtype(ml_dtypes.bfloat16)
        if tensor.type == TYPE.STRING:
            if array.dtype.kind not in "SU":
                raise Error(f"Supply a string array for input {label!r}")
            array = array.astype(object)
        elif dtype is None or array.dtype != dtype:
            raise Error(f"Supply input {label!r} with dtype {TYPE_NAMES[tensor.type]} (got {array.dtype})")
        result[label] = np.require(array, requirements="C")
    return result


def matched(source, cases, keys=None):
    """Match case files by signature prefix, input names, shape, and dtype."""
    result = {key: [] for key in (keys if keys is not None else source.signatures)}
    for case in cases:
        selectors = case_selectors(case, source.signatures)
        failures = []
        hits = 0
        for key in result:
            if selectors and key not in selectors and not set(source.signatures[key].inputs) <= case.values.keys():
                continue
            try:
                values = input_values(source, source.signatures[key], case.values)
            except Error as exc:
                if key in selectors:
                    raise Error(f"Supply a matching case for {case.path}, signature {key} ({exc})") from exc
                failures.append(str(exc))
                continue
            result[key].append((case, values))
            hits += 1
        if not hits and (keys is None or not selectors or selectors & result.keys()):
            detail = "; ".join(failures) or "use input names from look"
            raise Error(f"Supply a matching case for {case.path} ({detail})")
    return result


class CpuRunner:
    """Interpreter execution with optional preservation of intermediate tensors."""

    def __init__(self, source, signature, *, preserve=False, reference=False):
        self.signature = signature
        resolver = OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES if preserve or reference else OpResolverType.AUTO
        options = dict(num_threads=THREADS, experimental_preserve_all_tensors=preserve,
                       experimental_op_resolver_type=resolver)
        if (reference or preserve) and any(
            code(source.model.operatorCodes[op.opcodeIndex]) == OP.RSQRT and g.tensors[op.inputs[0]].type == TYPE.FLOAT16
            for g in source.model.subgraphs for op in g.operators
        ):
            from .half_cpu import simulate
            with tempfile.TemporaryDirectory() as work:
                plain = simulate(source, Path(work) / "reference.tflite", reference=True)
                self.interpreter = Interpreter(model_path=str(plain.path), **options)
        else:
            self.interpreter = Interpreter(model_path=str(source.path), **options)
        self.runner = self.interpreter.get_signature_runner(signature.key) if signature.named else None
        self.dimensions = None

    def call(self, values):
        if self.runner is not None:
            return self.runner(**values)
        self.invoke(values)
        return {label: self.tensor(index) for label, index in self.signature.outputs.items()}

    def invoke(self, values):
        # The public signature runner also copies every output. Use the same
        # subgraph calls directly when tracing, where outputs are read as needed.
        native = self.interpreter._interpreter
        graph = self.signature.graph
        dimensions = {label: array.shape for label, array in values.items()}
        if dimensions != self.dimensions:
            for label, index in self.signature.inputs.items():
                native.ResizeInputTensor(index, np.asarray(dimensions[label], dtype=np.int32),
                                         not self.signature.named, graph)
            native.AllocateTensors(graph if self.signature.named else -1)
            self.dimensions = dimensions
        for label, index in self.signature.inputs.items():
            native.SetTensor(index, values[label], graph)
        native.Invoke(graph)

    def tensor(self, tensor, graph=None):
        return self.interpreter.get_tensor(tensor, self.signature.graph if graph is None else graph)

    def tensor_view(self, index):
        native = self.interpreter._interpreter
        try:
            return native.tensor(native, index, self.signature.graph)
        except (ValueError, RuntimeError):
            return self.tensor(index)


def gpu_available():
    if sys.platform.startswith("linux"):
        return bool(glob("/dev/dri/renderD*") or glob("/dev/mali*") or glob("/dev/nvidia[0-9]*")
                    or glob("/dev/kgsl-3d0"))
    return sys.platform in ("darwin", "win32")


def _gpu_operator_report(log):
    """Extract names only from LiteRT's per-op GPU rejection report."""
    starts = "Following operations are not supported by GPU delegate:"
    ends = r"(?:\d+ operations will run on the GPU|No operations will run on the GPU)"
    names = set()
    for report in log.split(starts)[1:]:
        block = re.split(ends, report, maxsplit=1)
        if len(block) == 2:
            names.update(re.findall(r"^[ \t]*([A-Za-z][\w.]*)[ \t]*:[ \t]+[^\n]+$", block[0], re.M))
    return sorted(names - {"INFO", "WARNING", "ERROR", "DEBUG", "FATAL", "Note"})


def compile_model(path, backend, *, share=False, cache_path=None):
    hardware = HardwareAccelerator.CPU
    gpu = backend.startswith("gpu")
    if gpu:
        if not gpu_available():
            raise Error("Run the GPU backend on a machine with a supported GPU")
        hardware |= HardwareAccelerator.GPU
    flags = {"xnnpack_flags": XNNPACK_FORCE_FP16} if backend == "cpu16" else {}
    if share and not gpu:
        if not cache_path or not hasattr(CpuOptions, "xnnpack_weight_cache_path"):
            raise Error("CPU sharing requires LiteRT with an XNNPACK weight cache path")
        flags["xnnpack_weight_cache_path"] = str(cache_path)
    cpu = CpuOptions(num_threads=THREADS, **flags)
    gpu_options = GpuOptions(enforce_f32=backend == "gpu32", constant_tensor_sharing=gpu and share)
    options = Options(hardware, cpu_options=cpu, gpu_options=gpu_options)
    if backend == "cpu":
        return CompiledModel.from_file(str(path), options=options), ""
    # Capture the delegate's native report, which is written to stderr.
    # This runs only during CLI compilation, before any timed calls.
    with tempfile.TemporaryFile() as logs:
        original = os.dup(2)
        try:
            os.dup2(logs.fileno(), 2)
            model = CompiledModel.from_file(str(path), options=options)
        finally:
            os.dup2(original, 2)
            os.close(original)
            logs.seek(0)
            log = logs.read().decode(errors="replace")
            # Compilation can return a model which fails only at buffer allocation.
            if backend == "cpu16":
                refused = re.search(r"failed to delegate (\w+) node #\d+", log)
                if refused:
                    hint = (" Try fc for a constant right side, then check again."
                            if refused[1] == "BATCH_MATMUL" else " Try --backend cpu.")
                    raise Error(f"cpu16 {refused[0]}.{hint}")
    if backend == "cpu16":
        from .half_cpu import native
        if native() and has_cpu16(Model(path).model):
            # Run it as an app does, by the mark alone. The flag chooses other kernels and can hide a wrong answer.
            plain = Options(hardware, cpu_options=CpuOptions(num_threads=THREADS), gpu_options=gpu_options)
            model = CompiledModel.from_file(str(path), options=plain)
    return model, log


def delegation(model, log):
    metrics = model.get_delegation_metrics()
    gpu = sum(entry["delegated_node_count"] for entry in metrics["accelerators"]
              if entry["hardware_type"] & HardwareAccelerator.GPU)
    return {
        "total_nodes": metrics["total_node_count"],
        "gpu_nodes": gpu,
        "cpu_nodes": metrics["total_node_count"] - gpu,
        "reported_unsupported_ops": _gpu_operator_report(log),
    }


class CompiledRunner:
    """Reuse allocated buffers so timing covers writes, execution, and reads."""

    def __init__(self, source, signature, backend, compiled=None, *, timing=False):
        self.simulation = None
        if backend == "cpu16" and not timing:
            from .half_cpu import native, runner
            if not native():
                # Keep the native preflight (e.g. constant BATCH_MATMUL refusal).
                if not compiled:
                    compile_model(source.path, backend)
                self.delegation = None
                self.simulation = runner(source, signature)
                return
        self.model, log = compiled or compile_model(source.path, backend)
        self.delegation = delegation(self.model, log) if backend.startswith("gpu") else None
        if self.delegation is not None and not self.delegation["gpu_nodes"]:
            raise Error("Use the CPU backend or a supported GPU because LiteRT delegated zero operations to GPU")
        available = self.model.get_signature_list()
        self.key = signature.key if signature.named else next(iter(available))
        info = available[self.key]
        graph = source.model.subgraphs[signature.graph]

        def labels(side, mapping):
            if signature.named:
                return {label: label for label in mapping}
            # For unnamed graphs LiteRT exposes the original tensor names in graph order.
            indices = graph.inputs if side == "inputs" else graph.outputs
            aliases = {index: label for label, index in mapping.items()}
            return {aliases[index]: label for index, label in zip(indices, info[side], strict=True)}

        self.inputs = labels("inputs", signature.inputs)
        self.outputs = labels("outputs", signature.outputs)
        if any(len(side) != len(set(side.values())) for side in (self.inputs, self.outputs)):
            raise Error("Export unique tensor names before compiling this graph")
        self.dimensions = None

    def prepare(self, values):
        if self.simulation is not None:
            return
        dimensions = {label: value.shape for label, value in values.items()}
        if dimensions == self.dimensions:
            return
        input_details = self.model.get_input_tensor_details(self.key)
        for label, dims in dimensions.items():
            actual = self.inputs[label]
            if tuple(input_details[actual]["shape"]) != dims:
                self.model.resize_input_tensor_by_name(self.key, actual, dims, strict=True)
        self.input_buffers = {label: self.model.create_input_buffer_by_name(self.key, label)
                              for label in self.inputs.values()}
        self.output_buffers = {label: self.model.create_output_buffer_by_name(self.key, label)
                               for label in self.outputs.values()}
        self.output_details = self.model.get_output_tensor_details(self.key)
        self.dimensions = dimensions

    def call(self, values):
        if self.simulation is not None:
            return self.simulation.call(values)
        for label, actual in self.inputs.items():
            self.input_buffers[actual].write(values[label])
        self.model.run_by_name(self.key, self.input_buffers, self.output_buffers)
        result = {}
        for label, actual in self.outputs.items():
            details = self.output_details[actual]
            dims = tuple(details["shape"])
            result[label] = self.output_buffers[actual].read(math.prod(dims), details["dtype"]).reshape(dims)
        return result


def output_metrics(reference, candidate):
    if reference.shape != candidate.shape:
        raise Error(f"Use models with equal output shapes (got {reference.shape} and {candidate.shape})")
    if reference.dtype.kind in "OSU" or candidate.dtype.kind in "OSU":
        equal = np.array_equal(reference, candidate)
        return float("inf") if equal else -float("inf"), float(not equal), 0, 0, None
    a_finite, b_finite = np.isfinite(reference), np.isfinite(candidate)
    a_bad, b_bad = int(reference.size - a_finite.sum()), int(candidate.size - b_finite.sum())
    if np.iscomplexobj(reference) or np.iscomplexobj(candidate):
        dtype = np.complex128
    elif reference.dtype.kind in "uib" or candidate.dtype.kind in "uib":
        dtype = np.longdouble
    else:
        dtype = np.float64
    a, b = reference.astype(dtype), candidate.astype(dtype)
    common = a_finite & b_finite
    delta = np.abs(a[common] - b[common])
    maximum = float(delta.max(initial=0)) if a_bad == b_bad == 0 else float("inf")
    # Whole numbers of 32 or 64 bits are often indices, where a near number is another answer.
    whole = any(v.dtype.kind == "b" or v.dtype.kind in "ui" and v.itemsize >= 4
                for v in (reference, candidate))
    if whole and not maximum and np.finfo(dtype).nmant < 63 and any(
        v.dtype.kind in "ui" and v.itemsize == 8 for v in (reference, candidate)
    ):
        # Some platforms have only 53 bits of precision even in longdouble.
        if reference.dtype == candidate.dtype:
            equal = np.array_equal(reference, candidate)
        else:
            equal = np.array_equal(reference.astype(object), candidate.astype(object))
        if not equal:
            return -math.inf, math.inf, a_bad, b_bad, None
    if a_bad or b_bad or (whole and maximum):
        db = -float("inf")
    elif not maximum:
        db = float("inf")
    else:
        signal = np.abs(a).max(initial=0)
        if not signal:
            db = -float("inf")
        else:
            db = float(20 * (np.log10(signal) - np.log10(maximum)) +
                       10 * np.log10(np.sum((np.abs(a) / signal) ** 2) / np.sum((delta / maximum) ** 2)))
    argmax = None
    if a.ndim and a.size:
        rows = (a_finite & b_finite).all(axis=-1)
        if rows.any():
            argmax = float(np.mean((np.argmax(a, axis=-1) == np.argmax(b, axis=-1))[rows]))
    return db, maximum, a_bad, b_bad, argmax
