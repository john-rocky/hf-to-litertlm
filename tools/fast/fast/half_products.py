"""Put FLOAT16 boundaries around the large products in a decoder signature."""
from .errors import Refused
from .graph import OP, filled, tfl

HALF = tfl.TensorType.FLOAT16
KIMI = {"qa", "qb"}
ROLES = {"z", "channels", "dt", "in_proj", "gate", "gu", "up", "down", "qkv", "q", "k", "v", "o"}
# The largest difference when 16-bit numbers are simulated, for the products alone as for a whole decoder. Rounding errors grow with the layers: with all numbers in 16 bits
# Qwen2.5-1.5B has 0.001 behind its 28 layers. Layers with experts add more. A proof without this rounding runs first, with its own limit.
LIMIT = .1


def requested(parts):
    return any(parts.get(name) == "fp16" for name in ("products", "kimi_products"))


def refusal(config, *, experts=None):
    """The activation note comes from the model settings or the actual decoder section."""
    from .precision import FULL

    if experts is None:
        experts = getattr(config, "expert_layers", ())
    if not (experts or getattr(config, "blocks", ())):
        return "products.fp16 needs 32-bit activations and either experts or a Nemotron-H schedule. This decoder has neither."
    note = getattr(config, "activation_note", None)
    if str(note).lower() not in FULL:
        why = f"asks for {note}" if note else "has no activation note, so the GPU uses 16 bits"
        return f"products.fp16 needs 32-bit activations. This decoder {why}."


def copies(open_model):
    """Keep the casts and their edges, but let every float pass through in 64 bits."""
    def open_full(sizes):
        model = open_model(sizes)
        model.copy_casts = True
        return model

    return open_full


def insert_casts(g, config, *, kimi=False, standard=True):
    if reason := refusal(config):
        raise ValueError(reason)
    # Keep the original tensor numbers, including the links to the expert scales.
    ops, g.sub.operators = g.sub.operators, []
    inputs = {}

    def cast(x, y):
        options = filled(tfl.CastOptionsT(), inDataType=g.types[x], outDataType=g.types[y])
        g.sub.operators.append(filled(tfl.OperatorT(), opcodeIndex=g.model.code(OP.CAST), inputs=[x], outputs=[y],
                                      builtinOptionsType=tfl.BuiltinOptions.CastOptions, builtinOptions=options))

    for op in ops:
        code = g.model.schema.operatorCodes[op.opcodeIndex]
        if code.builtinCode == OP.FULLY_CONNECTED:
            role = g.sub.tensors[op.inputs[1]].name.rpartition(".")[2]
            large = (standard and role in ROLES) or (kimi and role in KIMI)
        else:
            large = standard and code.customCode == b"moe"
        if not large:
            g.sub.operators.append(op)
            continue
        x, y = op.inputs[0], op.outputs[0]
        if x not in inputs:
            inputs[x] = g.tensor(g.shapes[x], HALF)
            cast(x, inputs[x])
        op.inputs[0] = inputs[x]
        op.outputs[0] = g.tensor(g.shapes[y], HALF)
        g.sub.operators.append(op)
        cast(op.outputs[0], y)


def mixed(graph, config=None):
    """Only a qualifying decoder gets the mixed-precision proof limit."""
    found = any(o.kind in ("FULLY_CONNECTED", "custom operator moe") and o.inputs[0].type == o.outputs[0].type == "FLOAT16"
                for o in graph.operators)
    if found and config is not None and (reason := refusal(config)):
        raise Refused(reason)
    return found
