"""The first half of the line "kernels": what the runtime or a GPU would refuse or misread in the new graph, and what no number of the
other lines shows, because they run copies of its parts.

The conditions of the kernels stand in contract.py, and what the runtime does to shapes in check_lists.py. One more stands here, about
the numbers of a GPU that computes in 16 bits."""
from . import contract
from .check_file import Line
from .check_lists import shared_lists
from .container import Container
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
    faults = [fault for fault in contract.broken(model) if fault.effect in (contract.REFUSED, contract.WRONG)]
    previous, shared_positions = None, set()
    if old and any(f.check == "float_positions" for f in faults):
        previous = _open(old)
        kinds = {
            _graph_kind(name) for name in previous.signature_names
            if any(check == "float_positions" for check, _, _ in contract.Net(previous.signature(name)).places())
        }
        shared_positions = {f.where for f in faults if f.check == "float_positions" and _graph_kind(f.where) in kinds}
        faults = [f for f in faults if f.check != "float_positions" or f.where not in shared_positions]
    if faults:
        does = "does not open it" if faults[0].effect == contract.REFUSED else "computes something else"
        more = f" ({len(faults) - 1:,} more of this kind)" if len(faults) > 1 else ""
        details = {"conditions": [{"check": f.check, "effect": f.effect, "where": f.where, "text": f.text} for f in faults]}
        if faults[0].check == "one_block":
            return Line(False, faults[0].text + more, details | {"now": "write the file anew with this version"})
        return Line(False, f"a GPU {does}: {faults[0]}{more}", details)
    if (where := _hides_too_low(model)) and not (old and _hides_too_low(previous or _open(old))):
        name, number = where
        text = f"{name} hides slots of the cache with {number:.0e}, which is minus infinity in the 16 bits of most GPUs"
        return Line(False, f"{text}; a row that sees no slot, as they stand behind a short prompt, has no result there")
    if shared_positions:
        text = "Beyond 2,048 a GPU that computes in 16 bits turns the heads as coarsely as with the old file."
        return Line(True, text, {"float_positions": sorted(shared_positions)})
    return None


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


def _hides_too_low(model):
    """(graph, number) where a softmax gets a number below LOWEST for a hidden slot, or None."""
    for name in model.signature_names:
        graph = model.signature(name).graph
        scores = {id(o.inputs[0]) for o in graph.operators if o.kind == "SOFTMAX"}
        for o in graph.operators:
            if o.kind in ("SELECT", "SELECT_V2") and id(o.outputs[0]) in scores:
                for t in o.inputs[1:]:
                    if constant(graph, t) and t.values().min() < LOWEST:
                        return name, float(t.values().min())
    return None
