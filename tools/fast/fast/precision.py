"""16-bit floats on a GPU, asked for by one note in the header of the file. Graph and weights stay as they are.

    why_not(section, skim)   a sentence if the decoder in `section` can not be switched, None if it can
    fact(section)            a sentence if the file asks for 32 bits, None if it does not

Without a note the runtime computes the text model in 16 bits. Some files ask for 32, which is slower on many GPUs. Whether the answers
of a model stay as good in 16 bits can not be seen in the file, only on a GPU; what can be seen is what is sure to go wrong.
"""
import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

FORM = "activations.fp16"
NOTE, FULL, HALF = "prefer_activation_type", ("fp32", "float32"), "fp16"
WHAT = "The file asks a GPU for 16-bit floats in place of 32-bit ones. Graph and weights stay as they are."
WARNING = (
    "Whether the answers of this model stay as good in 16 bits has not been tested, and neither the file nor a CPU can show it: "
    "there are models that answer with nothing but \"!!!\". Score the answers of both files on a GPU before you use or share the new one."
)
FACT = "This file asks the GPU to compute in 32-bit numbers."

ROTATIONS = {"odml.rope": 1, "odml.qkv_norm_rope": 1}  # a GPU computes these angles in 32 bits always; the input with the positions
LARGEST = 65504.0  # of the 16-bit floats


def fact(section):
    return FACT if str(section.items.get(NOTE)).lower() in FULL else None


def why_not(section, skim):
    note = section.items.get(NOTE)
    if note is None:
        return "The file does not ask for 32-bit floats, and without such a note a GPU computes the text model in 16 bits already."
    if str(note).lower() == HALF:
        return "The file asks for 16-bit floats already."
    if str(note).lower() not in FULL:
        return f"The file asks for `{note}`, a mixture of 16 and 32 bits, and this tool leaves that as it is."
    seen = set()
    for name, call in skim.signatures.items():
        if reason := _spoiled(skim, call.graph, f"the graph {name}", seen):
            return reason
    return None


def _spoiled(skim, graph, where, seen, inner=False):
    """What is sure to go wrong in 16 bits, in a graph or in the body of an operator that a GPU may take apart."""
    if graph.index in seen:
        return None
    seen.add(graph.index)
    for op in graph.operators:
        if op.name in ("SIN", "COS"):
            return f"In 16 bits, positions behind 2,048 are no longer exact, and {where} computes angles itself (operator {op.name})."
        if op.name in ROTATIONS:
            if graph.kind(op.inputs[ROTATIONS[op.name]]) == tfl.TensorType.FLOAT32:
                return f"In 16 bits, positions behind 2,048 are no longer exact, and {where} turns them into floats before {op.name}."
        elif op.body is not None and (reason := _spoiled(skim, skim.graph(op.body), f"the body of {op.name}", seen, inner=True)):
            return reason
        if not inner and (number := next(filter(_too_large, (x for t in op.inputs for x in graph.few_floats(t))), None)) is not None:
            return f"In 16 bits, the number {number:g} that {where} holds (operator {op.name}) becomes infinite."
    return None


def _too_large(x):
    return np.isfinite(x) and abs(x) > LARGEST
