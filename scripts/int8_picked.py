"""Read and verify the float32 exclusions in a dynamic int8 decoder."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import mmap
import os
import re

HEAD_SCOPE = r"^decode_logits_output;$"
OPS = ("FULLY_CONNECTED", "EMBEDDING_LOOKUP")

# Keep logical output names stable for callers. During a retry, the
# exporter and validator must both use the same private working directory.
_stage = ContextVar("int8_stage", default=None)


@contextmanager
def staged_outputs(directory):
    token = _stage.set(directory)
    try:
        yield
    finally:
        _stage.reset(token)


def output_path(path):
    """Map a logical output file to this retry's private copy, including relative --out paths."""
    stage = _stage.get()
    if stage is None:
        return path
    if stage.parent.absolute() != path.parent.absolute():
        raise ValueError(f"unexpected int8 output outside {stage.parent}: {path}")
    return stage / path.name


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def op_scope(graph, op):
    # Mirror get_op_scope in LiteRT Quantizer 0.12.
    def names(length, tensor_index):
        return [graph.Tensors(idx).Name() for idx in map(tensor_index, range(length)) if idx >= 0]

    tensors = list(filter(None, names(op.OutputsLength(), op.Outputs)))
    if not tensors:
        tensors = list(filter(None, names(op.InputsLength(), op.Inputs)))
    return "".join(name.decode() + ";" for name in tensors)[:10000]


def inspect_weights(path, *, hash_float_fc=False, bundle=False):
    """Read graph metadata via mmap so multi-GB weight buffers stay on disk."""
    from ai_edge_litert import schema_py_generated as schema

    builtin = schema.BuiltinOperator
    target = {getattr(builtin, name): name for name in OPS}
    dtypes = {value: name.lower() for name, value in vars(schema.TensorType).items() if isinstance(value, int)}
    weights, heads = [], set()
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        offset = 0
        if bundle:
            from gpu_recipe import is_decoder_section, model_sections
            offsets = [s.BeginOffset() for _, s, _ in model_sections(data) if is_decoder_section(s)]
            if len(offsets) != 1:
                raise ValueError(f"{path}: expected one prefill/decode graph, got {len(offsets)}")
            offset = offsets[0]
        if not schema.Model.ModelBufferHasIdentifier(data, offset):
            raise ValueError(f"{path}: expected TFLite FlatBuffer")
        model = schema.Model.GetRootAs(data, offset)
        codes = [model.OperatorCodes(i).BuiltinCode() for i in range(model.OperatorCodesLength())]
        logits = {}
        for i in range(model.SignatureDefsLength()):
            sig = model.SignatureDefs(i)
            for j in range(sig.OutputsLength()):
                output = sig.Outputs(j)
                if output.Name() == b"logits":
                    logits.setdefault(sig.SubgraphIndex(), set()).add(output.TensorIndex())
        for i in range(model.SubgraphsLength()):
            graph = model.Subgraphs(i)
            operators = [graph.Operators(j) for j in range(graph.OperatorsLength())]
            producers = {op.Outputs(k): j for j, op in enumerate(operators)
                         for k in range(op.OutputsLength()) if op.Outputs(k) >= 0}
            for tensor_id in logits.get(i, ()):
                producer = producers.get(tensor_id)
                # Allow shape changes and casts between the projection and the signature output.
                while producer is not None:
                    op = operators[producer]
                    code = codes[op.OpcodeIndex()]
                    if code == builtin.FULLY_CONNECTED:
                        heads.add((i, producer))
                        break
                    if code not in (builtin.CAST, builtin.RESHAPE):
                        break
                    producer = producers.get(op.Inputs(0))
            for j, op in enumerate(operators):
                code = codes[op.OpcodeIndex()]
                if code not in target:
                    continue
                # Both ops take the data/activation first and the weights second.
                idx = op.Inputs(1)
                producer = producers.get(idx)
                dequantized = producer is not None and codes[operators[producer].OpcodeIndex()] == builtin.DEQUANTIZE
                if dequantized:
                    idx = operators[producer].Inputs(0)
                tensor = graph.Tensors(idx)
                buffer = model.Buffers(tensor.Buffer())
                stored = buffer.DataLength() > 0 or buffer.Size() > 0
                dtype = dtypes[tensor.Type()]
                quant = tensor.Quantization()
                weight = dict(kind=target[code], subgraph=i, op=j, scope=op_scope(graph, op),
                              dtype=dtype, stored=stored, dequantized=dequantized,
                              shape=tuple(tensor.Shape(k) for k in range(tensor.ShapeLength())),
                              scales=quant.ScaleLength() if quant else 0)
                if hash_float_fc and code == builtin.FULLY_CONNECTED and dtype == "float32" and stored:
                    if buffer.DataLength():
                        weight["sha256"] = hashlib.sha256(buffer.DataAsNumpy()).hexdigest()
                    else:
                        start = offset + buffer.Offset()
                        with memoryview(data)[start:start + buffer.Size()] as payload:
                            weight["sha256"] = hashlib.sha256(payload).hexdigest()
                weights.append(weight)
    return weights, heads


def count_weights(weights):
    return {kind: dict(sorted(Counter(w["dtype"] for w in weights if w["kind"] == kind).items())) for kind in OPS}


def picked_manifest_path(recipe):
    return recipe.with_suffix(".weights.json")


def load_picked_layers(recipe, model, revision):
    manifest = picked_manifest_path(recipe)
    if not manifest.is_file():
        raise ValueError(f"{manifest} is missing. Regenerate {recipe.name} with sensitivity.py --recipe-only.")
    data = read_json(manifest)
    if data["identity"] != dict(model=model, revision=revision):
        raise ValueError(f"{manifest}: picked layers were measured on a different model or revision")
    picked = data["layers"]
    exclusions = [(entry["regex"], entry["operation"], entry["algorithm_key"]) for entry in read_json(recipe)[1:]]
    expected = [(layer["regex"], "FULLY_CONNECTED", "no_quantize") for layer in picked.values()]
    if exclusions != expected:
        raise ValueError(f"{recipe} and {manifest} describe different exclusions")
    return picked


def picked_source_hashes(snapshot, picked):
    """Hash the source Linears in the float32 layout of a TFLite FC."""
    from safetensors import safe_open

    single = snapshot / "model.safetensors"
    index = snapshot / "model.safetensors.index.json"
    tensor_files = read_json(index)["weight_map"] if not single.is_file() and index.is_file() else {}
    by_file = defaultdict(dict)
    for name, layer in picked.items():
        # Transformers usually saves the shared vocabulary table only once.
        for module in (name, layer.get("tied_lookup")):
            if not module:
                continue
            key = f"{module}.weight"
            file = single if single.is_file() else snapshot / tensor_files.get(key, "")
            if file.is_file():
                by_file[file].setdefault(name, []).append(key)
    hashes = {}
    for file, names in by_file.items():
        with safe_open(file, framework="pt", device="cpu") as tensors:
            keys = set(tensors.keys())
            for name, candidates in names.items():
                key = next((k for k in candidates if k in keys), None)
                if key is not None and name not in hashes:
                    weight = tensors.get_tensor(key).float().contiguous().numpy().astype("<f4", copy=False)
                    hashes[name] = hashlib.sha256(weight).hexdigest()
    return hashes


def bind_stock_subgraphs(weights, heads, layers):
    """Prove the owner mapping before calibration and retain it for lock replay."""
    # A softcap can hide the final projection behind arithmetic and change
    # its scope. It cannot safely be excluded, but still runs in int8.
    head = next((name for name, layer in layers.items() if layer["regex"] == HEAD_SCOPE), None)
    unbound = set()
    patterns = {name: re.compile(layer["regex"]) for name, layer in layers.items()}
    present = {name: set() for name in layers}
    for op in weights:
        if op["kind"] != "FULLY_CONNECTED":
            continue
        where = (op["subgraph"], op["op"])
        matches = [name for name, pattern in patterns.items() if pattern.search(op["scope"])]
        if (head and (not matches or (matches == [head] and where not in heads))
                and tuple(layers[head]["shape"]) == op["shape"]):
            if op["subgraph"] in unbound:
                raise ValueError(f"cannot identify stock FC {where}: multiple possible heads")
            unbound.add(op["subgraph"])
            continue
        if len(matches) != 1:
            raise ValueError(f"cannot identify stock FC {where}: matches {matches}, scope {op['scope']}")
        name, = matches
        if (op["subgraph"] in present[name] or tuple(layers[name]["shape"]) != op["shape"]
                or (patterns[name].pattern == HEAD_SCOPE) != (where in heads)):
            raise ValueError(f"cannot identify a unique stock FC for {name} at {where}")
        present[name].add(op["subgraph"])
    for name, graphs in present.items():
        if name == head and (unbound or not graphs):
            if unbound & graphs:
                raise ValueError(f"cannot identify a unique stock FC for {name}")
            del layers[name]
            continue
        if not graphs:
            raise ValueError(f"cannot identify a stock FC for {name}")
        layers[name]["stock_subgraphs"] = sorted(graphs)


def validate_picked(weights, heads, picked, source_hashes):
    fcs = {weight["subgraph"]: [] for weight in weights}
    for weight in weights:
        if weight["kind"] == "FULLY_CONNECTED":
            fcs[weight["subgraph"]].append(weight)
    patterns = {name: re.compile(layer["regex"]) for name, layer in picked.items()}
    head_graphs = {subgraph for subgraph, _ in heads}
    exclusions = set()
    # Older diagnostic manifests predate the stock census.
    required_graphs = {
        name: set(picked[name].get("stock_subgraphs", head_graphs if pattern.pattern == HEAD_SCOPE else fcs))
        for name, pattern in patterns.items()
    }
    for name, graphs in required_graphs.items():
        if not graphs:
            raise ValueError(f"int8-picked: no stock FC for {name}")
    for subgraph in sorted(set(fcs).union(*required_graphs.values())):
        ops = fcs.get(subgraph, [])
        for name, pattern in patterns.items():
            is_head = pattern.pattern == HEAD_SCOPE
            required = int(subgraph in required_graphs[name])
            matches = [op for op in ops if pattern.search(op["scope"])]
            if len(matches) != required:
                raise ValueError(f"int8-picked: subgraph {subgraph} matched {len(matches)} FC ops for {name}, "
                                 f"expected {required}. Matched ops: {[op['op'] for op in matches]}")
            for op in matches:
                where = (subgraph, op["op"])
                if where in exclusions or (is_head and where not in heads):
                    raise ValueError(f"int8-picked: invalid or overlapping scope for {name} at {where}")
                shape = tuple(picked[name]["shape"])
                if op["shape"] != shape:
                    raise ValueError(f"int8-picked: {name} at {where} has shape {op['shape']}, expected {shape}")
                if name in source_hashes and op["dtype"] == "float32" and op.get("sha256") != source_hashes[name]:
                    raise ValueError(f"int8-picked: {name} at {where} does not have the source float32 weight")
                exclusions.add(where)
    for ops in fcs.values():
        for op in ops:
            where = (op["subgraph"], op["op"])
            expected = "float32" if where in exclusions else "int8"
            if op["dtype"] != expected or not op["stored"]:
                raise ValueError(f"int8-picked: FC at {where} has {op['dtype']} weights, expected constant {expected}")
            if expected == "int8" and (op["scales"] <= 1 or op["dequantized"]):
                raise ValueError(f"int8-picked: FC at {where} is not dynamic channelwise int8")
    if not exclusions:
        raise ValueError("int8-picked: no float32 exclusions found")
    return exclusions


def validate_bundle(bundle, snapshot, picked):
    hashes = picked_source_hashes(snapshot, picked)
    weights, heads = inspect_weights(output_path(bundle), hash_float_fc=bool(hashes), bundle=True)
    validate_picked(weights, heads, picked, hashes)
    for weight in weights:
        if weight["kind"] == "EMBEDDING_LOOKUP" and weight["dtype"] != "int8":
            raise ValueError(f"int8-picked: expected int8 lookup at op {weight['op']}")
