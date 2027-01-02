"""The first half of the line "kernels": what the runtime or a GPU would refuse or misread in the new graph, and what no number of the
other lines shows, because they run copies of its parts.

The conditions of the kernels stand in contract.py, and what the runtime does to shapes in check_lists.py. One more stands here, about
the numbers of a GPU that computes in 16 bits."""
from . import contract
from .check_file import TYPE, Line
from .check_lists import shared_lists
from .check_picture_pair import ENCODER
from .container import Container, Source
from .errors import Refused, Unusable
from .old_graph import OUTSIDE, Model, constant

LOWEST = -65504.0  # of 16 bits. A lower number is minus infinity there


def compare_conditions(old, new):
    """A failure or a note about the rotation, or None. `old` is None when there is no older file."""
    from .check_half import fault

    if problem := fault(getattr(new, "original_file", new)):
        return problem
    if spoiled := shared_lists(new):
        length, shape, other = spoiled[0]
        more = f" ({len(spoiled) - 1:,} more of this kind)" if len(spoiled) > 1 else ""
        text = f"the runtime writes another length over the {length:,} in {shape}, and the same bytes are {other}: it then takes another tensor"
        return Line(False, text + more, {"shared_lists": spoiled})
    model = _open(new)
    findings = contract.broken(model) + list(_picture_conditions(new))
    faults = [f for f in findings if f.effect in (contract.REFUSED, contract.WRONG)]
    faults.extend(_states(new, model))
    faults.extend(_inkling(model))
    faults.extend(_lookups(new))
    previous, shared_positions = None, set()
    if old and any(f.check == "float_positions" for f in faults):
        previous = _open(old)
        previous_positions = {
            name for name in previous.signature_names
            if any(check == "float_positions" for check, _, _ in contract.Net(previous.signature(name)).places())
        }
        kinds = {_graph_kind(name) for name in previous_positions}
        shared_positions = {f.where for f in faults if f.check == "float_positions" and _graph_kind(f.where) in kinds}
        faults = [f for f in faults if f.check != "float_positions" or f.where not in shared_positions]
    if faults:
        does = "does not open it" if faults[0].effect == contract.REFUSED else "computes something else"
        more = f" ({len(faults) - 1:,} more of this kind)" if len(faults) > 1 else ""
        details = {"conditions": [{"check": f.check, "effect": f.effect, "where": f.where, "text": f.text} for f in faults]}
        if faults[0].check == "one_block":
            return Line(False, faults[0].text + more, details | {"now": "write the file anew with this version"})
        return Line(False, f"a GPU {does}: {faults[0]}{more}", details)
    where = _hides_too_low(model)
    before = _hides_too_low(previous or _open(old)) if old and where else None
    if where and not before:
        name, number = where
        text = f"{name} hides slots of the cache with {number:.0e}, which is minus infinity in the 16 bits of most GPUs"
        return Line(False, f"{text}; a row that sees no slot, as they stand behind a short prompt, has no result there")
    notes, details = [], {}
    if warning := next((f for f in findings if f.check == "texture"), None):
        notes.append(str(warning))
        details["texture"] = str(warning)
    if shared_positions:
        notes.append("Beyond 2,048 a GPU that computes in 16 bits turns the heads as coarsely as with the old file.")
        details["float_positions"] = sorted(shared_positions)
        details["old_float_positions"] = sorted(n for n in previous_positions if _graph_kind(n) in set(map(_graph_kind, shared_positions)))
    if before:
        notes.append("Both files have a mask below the 16-bit range.")
        details["shared_mask"] = {"old": before, "new": where}
    if notes:
        return Line(True, " ".join(notes), details)


def _states(file, model):
    """Attention alone can use the default buffers. Mamba needs the state names too, and each has to connect one state with itself."""
    from .metadata import ExecutorMetadata

    if "decode" not in model.signature_names:
        return
    names = {n for n in model.signature("decode").inputs if n.startswith("kv_cache_")}
    if not any(n.startswith(("kv_cache_mc_", "kv_cache_mr_")) for n in names):
        return
    states = [b for (kind, _), data in file.others().items() if kind == "ExecutorMetadataProto"
              for b in ExecutorMetadata.FromString(bytes(data)).llm_executor_metadata.state_buffers]
    if missing := names - {b.decode_input_name for b in states}:
        text = f"The Mamba states need executor buffer declarations. Missing {min(missing)}."
        yield contract.Break("states", contract.REFUSED, text, "decode")
    calls = [("decode", name) for name in model.signature_names if name == "decode"] + [("prefill", name) for name in model.signature_names if name.startswith("prefill")]
    for kind, name in calls:
        call = model.signature(name)
        for side, ports in (("input", call.inputs), ("output", call.outputs)):
            bound = [getattr(b, f"{kind}_{side}_name") for b in states]
            own = {port for port in ports if port.startswith("kv_cache_")}
            wrong = sorted({p for p in bound if p not in own or bound.count(p) > 1} | {b.decode_input_name for b, p in zip(states, bound) if p in own and p != b.decode_input_name})
            if wrong:
                text = f"The executor buffer declarations connect {wrong[0] or 'a state without a name'} with no {side} or with another state of this graph."
                yield contract.Break("states", contract.REFUSED, text, name)


def _inkling(model):
    """Compare the fixed taps with the order of the rows in the dynamic filter body."""
    for name in model.signature_names:
        call = model.signature(name)
        if "kv_cache_c_0_0" not in call.inputs:
            continue
        for op in call.graph.operators:
            if op.kind == "odml.cache_update" and name == "decode" and op.inputs[2] is call.inputs.get("param_tensor"):
                text = "GPU decode can leave the first slot in param_tensor at zero. Use input_pos for the cache write."
                yield contract.Break("live_range", contract.WRONG, text, f"{name}, operator {op.at} ({op.kind})")
                break
        for op in call.graph.operators:
            if op.kind != "odml.short_conv_step" or not op.attributes.get("num_heads"):
                continue
            body = model.graph(op.body)
            if (any(o.kind == "RESHAPE" and o.inputs[0] is body.inputs[2] for o in body.operators)
                    and any(o.kind == "GATHER" and constant(body, o.inputs[1]) and o.inputs[1].values().ravel()[:4].tolist() == [3, 2, 1, 0]
                            for o in body.operators)):
                text = "The body reads both filters from lag zero. The GPU reads the fixed taps oldest first."
                yield contract.Break("tap_order", contract.WRONG, text, f"{name}, operator {op.at} ({op.kind})")
                break


def _lookups(file):
    from .embedder import EMBEDDER, INT8_BLOCKS

    for g in file.helpers:
        if str(g.model_type).lower() == EMBEDDER:
            for name in g.signatures:
                sub = g.subgraph(name)
                for o in sub.operators:
                    if g.name(o) == "EMBEDDING_LOOKUP":
                        table = sub.tensors[o.inputs[1]]
                        if table.type == TYPE.INT8 and table.quantization and table.quantization.details:
                            yield contract.Break("word_table", contract.REFUSED, INT8_BLOCKS, name)


def _encoders(box, strict=True):
    """The picture encoders that go to a GPU. The runtime puts one without a backend note on the CPU."""
    from .weight_map import opened

    for section in box.sections:
        if section.kind == "TFLiteModel" and str(section.model_type).lower() == ENCODER:
            backend = section.items.get("backend_constraint") or "cpu"
            if strict and not isinstance(backend, str):
                raise Unusable("The backend_constraint of the picture encoder has to be text. Write the file again.")
            if "gpu" in str(backend).lower():
                yield opened(box, section), "picture "


def _picture_conditions(file):
    """The vision encoder is compiled separately when the first picture arrives."""
    if any(str(g.model_type).lower() == ENCODER for g in file.helpers):
        models = list(_encoders(Container(file.path)))
        yield from contract.gpu_inputs(models)
        for eye, prefix in models:
            for name, graph in [(prefix + n, eye.signature(n).graph) for n in eye.signature_names] or [("picture", eye.graph(0))]:
                for fault in (*contract.choices(graph, name), *contract.uneven_constants(graph, name)):
                    yield contract.Break(*fault)


def preflight(models, *, stream=None, announced=False):
    """Check graph headers before writing weights, even with --no-gpu or --no-test."""
    for finding in contract.gpu_inputs(models):
        if finding.effect == contract.REFUSED:
            raise Refused(f"A GPU cannot open this file. {finding}")
        if not announced:
            print(f"notice    {finding}", file=stream, flush=True)
        return str(finding)


def check_input(box, path, *, stream=None):
    """Of an old file only the picture encoder: every command copies it. The decoder is written anew, or the new one is checked."""
    if path != "cpu":
        return preflight(_encoders(box, strict=False), stream=stream)


def check_new(graph, encoder=None, **options):
    models = [(Model(Source(graph)), "")]
    if encoder is not None:
        models.append((Model(Source(encoder.graph_header)), "picture "))
    return preflight(models, **options)


def _graph_kind(signature):
    """The kind of graph, regardless of how many tokens a prompt graph takes."""
    return "decode" if signature == "decode" else "prompt"


def _open(file):
    container = Container(str(file.path))
    own = next(section.model_type for section in container.sections if section.begin == file.decoder.begin)

    def weights(group):
        """The section in which a group of numbers lies that is not in the graph itself: "tflite_weights", or with ":" and another model."""
        name, _, other = group.partition(":")
        return container.weights_of(other.lower() or own) if name == OUTSIDE else None

    return Model(container.source, file.decoder.begin, weights)


def fixed_mask(graph, op):
    """A fixed router mask leaves at least one real logit in every row."""
    if op.kind != "SELECT_V2":
        return
    mask, visible, hidden = op.inputs
    if (mask.type == "BOOL" and constant(graph, mask) and len(visible.shape) == 3 and not constant(graph, visible)
            and mask.shape == (1, 1, visible.shape[-1]) and constant(graph, hidden) and not hidden.shape):
        keep = mask.values().ravel()
        real = int(keep.sum())
        if (hidden.values().item() == float("-inf") and len(keep) % 4 == 0
                and 1 <= len(keep) - real <= 3 and keep[:real].all()):
            return keep


def _hides_too_low(model):
    """(graph, number) where a softmax gets a number below LOWEST for a hidden slot, or None."""
    for name in model.signature_names:
        graph = model.signature(name).graph
        scores = {id(o.inputs[0]) for o in graph.operators if o.kind == "SOFTMAX"}
        for o in graph.operators:
            if o.kind in ("SELECT", "SELECT_V2") and id(o.outputs[0]) in scores:
                if fixed_mask(graph, o) is not None:
                    continue
                for t in o.inputs[1:]:
                    if constant(graph, t) and t.values().min() < LOWEST:
                        return name, float(t.values().min())
    return None
