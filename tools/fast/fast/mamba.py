"""Read Mamba-2 from its two states and the projections on either side."""

import numpy as np

from . import convolutions, gated_delta, short_conv
from .errors import Refused
from .flow import Flow
from .recurrent import SizeError

CONV = dict(channels_last=True, conv_L_cache=4, is_gated=False, use_silu=True)
FORM = "mamba.step"


def dimensions(roles):
    flow, i = roles.flow, roles.mamba[0]
    conv = flow.tensors[flow.inputs[f"kv_cache_mc_{i}"]].shape
    state = flow.inputs.get(f"kv_cache_mr_{i}")
    if state is None or len(flow.tensors[state].shape) != 4 or len(conv) != 3:
        raise Refused("Each Mamba layer needs a history and a matrix for each head.")
    _, h, p, s = flow.tensors[state].shape
    if conv[1] == 3:
        p, s = s, p
    if any(n < 16 or n & (n - 1) for n in (p, s)):
        raise SizeError(f"Mamba layer {i} has P = {p} and S = {s}, but gated_delta_update needs powers of two of at least 16.")
    n = max(conv)
    groups, rest = divmod(n - h * p, 2 * s)
    if rest or h <= 0 or groups <= 0 or h % groups:
        raise SizeError(f"The Mamba convolution needs {p} value channels per head and two {s}-element vectors per group, with the groups dividing the heads evenly.")
    return dict(mamba_heads=h, mamba_width=p, state_size=s, groups=groups)


def layer(flow, i, h, n, width):
    """Locate the small constants, including the copies used only in a prompt.
    A rate reaches the state, while the direct term D reaches only the output."""
    conv, state = (f"kv_cache_m{k}_{i}" for k in "cr")
    ends = {name: x for x, name in flow.outputs.items()}
    products = {s.index for s in flow.steps if s.kind == "FULLY_CONNECTED"}
    if state not in ends or conv not in ends or state not in flow.inputs or conv not in flow.inputs:
        raise Refused(f"Layer {i} needs both Mamba states.")
    steps, inputs, values = flow.backward([ends[state], ends[conv]], products)
    if len(inputs) != 1 or not {flow.inputs[conv], flow.inputs[state]} <= values:
        raise Refused(f"Layer {i} must read both of its states and one joined Mamba projection.")
    projection, = inputs
    path, outputs, _ = flow.forward(projection.outputs, products)
    if len(outputs) > 1:
        raise Refused(f"Layer {i} has more than one output matrix behind Mamba.")
    constants = {}
    for step in path:
        if step.kind == "MUL":
            for x in step.inputs:
                source = flow.maker.get(x)
                if source and source.kind == "RESHAPE" and source.inputs[0] in flow.fixed and flow.size(x) == h:
                    constants["skip"] = source, source.inputs[0]
    for step in path + [s for s in steps if s.kind == "BROADCAST_TO"]:
        for x in step.inputs:
            if x not in flow.fixed or flow.tensors[x].type != "FLOAT32":
                continue
            shape = flow.tensors[x].shape
            size = flow.size(x)
            if step.kind == "DEPTHWISE_CONV_2D" and x == step.inputs[1]:
                role = "filter"
            elif step.kind == "MUL" and shape == (1, n, 4):
                role = "filter"
            elif step.kind == "ADD" and size == n:
                role = "conv_bias"
            elif step.kind == "ADD" and size == h:
                # With a single head both the norm epsilon and the one in
                # log(1 + exp(time)) have the size of the time bias.
                if h == 1 and (step.outputs[0] not in values or any(
                    flow.maker[y].kind == "EXP" for y in step.inputs if y in flow.maker
                )):
                    continue
                role = "dt_bias"
            elif step.kind == "BROADCAST_TO" and size == h:
                role = "rate" if len(shape) == 3 else "dt_bias"
            elif step.kind == "MUL" and size == h:
                role = "rate" if step.outputs[0] in values else "skip"
            elif step.kind == "MUL" and size == width:
                role = "out_norm"
            else:
                continue
            if role in constants and constants[role][1] != x:
                raise Refused(f"Layer {i} has two candidates for its Mamba weight {role}.")
            constants[role] = step, x
    return projection, outputs, constants


def projections(roles):
    d = dimensions(roles)
    h, p, s = d["mamba_heads"], d["mamba_width"], d["state_size"]
    order = []
    for i in roles.conv:
        n = h * p + 2 * d["groups"] * s
        proj, outputs, constants = layer(roles.flow, i, h, n, h * p)
        if not outputs:
            raise Refused(f"The Mamba layer {i} needs an output matrix.")
        order.append(proj.index)
        roles.name(f"{i}.mamba", proj)
        roles.name(f"{i}.mo" if i in roles.attentions else f"{i}.o", outputs[0])
        for role, (step, x) in constants.items():
            runs = None
            if role == "filter" and roles.flow.tensors[x].shape == (1, n, 4):
                runs = [(j * 4 + k, 1) for k in range(4) for j in range(n)]
            roles.name(f"{i}.{role}", step, x, runs)
            roles.gains.pop(step.index, None)
            roles.stop.discard(step.index)
    if order != sorted(set(order)):
        raise Refused("The Mamba states do not follow the order of the layers.")


def config(roles, hidden):
    d = dimensions(roles)
    h, p, s = d["mamba_heads"], d["mamba_width"], d["state_size"]
    n = h * p + 2 * d["groups"] * s
    parallel = bool(set(roles.conv) & set(roles.attentions))
    if parallel and set(roles.conv) != set(roles.attentions):
        raise Refused("Use either separate Mamba and attention layers or both in every layer.")
    norm = f"{roles.conv[0]}.out_norm" in roles.tensors
    shapes = {"mamba": (h * p + n + h, hidden), "mo" if parallel else "o": (hidden, h * p),
              "filter": (1, 4 * n), "dt_bias": (1, h), "conv_bias": (1, n), "skip": (1, h), "rate": (1, h), "out_norm": (1, h * p)}
    d.update(conv_layers=roles.conv, parallel_attention=parallel, mamba_norm=norm)
    for name in ("gate", "down"):
        step = roles.steps["0." + name]
        factors = roles.flow.numbers_of(roles.flow.readers[step.outputs[0]], ("MUL",))
        if factors:
            d[name + "_scale"] = factors[0][1]
    if roles.gate_factor is not None:  # in a row of factors behind the joined matrix
        d["gate_scale"] = roles.gate_factor
    return d, {f"{i}.{name}": shape for i in roles.conv for name, shape in shapes.items()}


def constants(model, c):
    known, places = {}, {}
    for name in ["decode", *(n for n in model.signature_names if n != "decode")]:
        call = model.signature(name)
        flow, order = Flow(call), []
        h, n = c.mamba_heads, c.channels
        for i in c.conv_layers:
            proj, outputs, found = layer(flow, i, h, n, h * c.mamba_width)
            order.append(proj.index)
            need = {"filter", "conv_bias", "dt_bias", "rate"}
            if outputs:
                need.add("skip")
                if c.mamba_norm:
                    need.add("out_norm")
            if set(found) != need:
                raise Refused(f"Check the Mamba weight {min(set(found) ^ need)} in layer {i} of {name}.")
            for role, (_, x) in found.items():
                t, key = flow.tensors[x], f"{i}.{role}"
                a = t.values()
                if not np.isfinite(a).all() or role == "rate" and a.max() >= 0:
                    raise Refused(f"The weight {key} needs finite numbers and Mamba rates must be negative.")
                if role == "filter" and a.shape == (1, n, 4):
                    a = a.transpose(0, 2, 1)
                data = a.tobytes()
                if known.setdefault(key, data) != data:
                    raise Refused(f"The weight {key} of {name} differs from decode.")
                places[t.place[0]] = key
        if order != sorted(set(order)):
            raise Refused(f"The Mamba states of {name} are out of layer order.")
    return places


def stand_in(weights, name):
    """Exercise a range of negative rates and small time steps without saturating a long chunk."""
    from .simulate import random

    n = weights.shapes[name][1]
    a = random(name, n)
    role = name.split(".")[-1]
    if role == "rate":
        weights.made[name] = -np.abs(weights(name))
    elif role == "dt_bias":
        weights.made[name] = a - 5
    elif role in ("filter", "conv_bias"):
        weights.made[name] = a * .25


def check_mask(call, makers, count, update):
    """The sum cannot detect a permutation of the flags. Follow both gates back to the same rows of the mask."""
    def source(x, kind, i=0):
        op = makers.get(x)
        if not op or op.kind != kind or len(op.inputs) <= i:
            raise Refused(f"Check the mask of the Mamba update in {call.name}.")
        return op.inputs[i]

    flags = source(source(count, "CAST"), "SUM")
    rows = source(source(source(flags, "CAST"), "RESHAPE"), "REDUCE_ANY")
    mask = call.inputs["mask"]
    if mask.type != "BOOL":
        rows = source(rows, "GREATER")
    for gate in update.inputs[3:5]:
        dt = source(source(gate, "TRANSPOSE"), "MUL")
        if rows is not mask or source(dt, "MUL", 1) is not flags:
            raise Refused(f"The Mamba update in {call.name} must use the mask rows in the order counted by the convolution.")


def ports(call, c):
    t, h, p, s, n = call.inputs["input_pos"].shape[0], c.mamba_heads, c.mamba_width, c.state_size, c.channels
    ops = call.graph.operators
    makers = {x: o for o in ops for x in o.outputs}
    steps = [o for o in ops if o.kind == short_conv.NAME]
    updates = [o for o in ops if o.kind == gated_delta.UPDATE]
    fused = bool(steps or updates)
    if fused and (len(steps) != len(c.conv_layers) or len(updates) != len(steps)):
        raise Refused("Each Mamba layer must have one convolution and one update.")
    wanted = {f"kv_cache_{k}_{i}" for i in range(c.layers) if c.parallel_attention or i not in c.conv_layers and (not c.blocks or c.blocks[i] == "*") for k in "kv"}
    if fused:
        # The runtime's choice of in-place updates applies to the whole decoder.
        caches = [o for o in ops if o.kind == "odml.cache_update"]
        written = c.blocks and "param_tensor" not in call.inputs and not caches
        if not written and ("param_tensor" not in call.inputs or 2 * len(caches) != len(wanted)
                or {x for o in caches for x in o.inputs[3:5]} != {call.inputs.get(n) for n in wanted}
                or {x for o in caches for x in o.outputs} != {call.outputs.get(n) for n in wanted}):
            raise Refused(f"{call.name} needs in-place updates for all attention caches. Supply param_tensor and matching key and value cache inputs and outputs.")
    for j, i in enumerate(c.conv_layers):
        conv, state = c.states(i)
        wanted.update((conv, state))
        history, matrix = ((1, 3, n), (1, h, s, p)) if fused else ((1, n, 4), (1, h, p, s))
        for side in call.inputs, call.outputs:
            for port, shape in ((conv, history), (state, matrix)):
                if port not in side or side[port].shape != shape or side[port].type != "FLOAT32":
                    raise Refused(f"The state {port} of {call.name} does not fit Mamba layer {i}.")
        if not fused:
            continue
        step, update = steps[j], updates[j]
        convolutions.same_filter(call.graph.model.graph(step.body), step.inputs[2])
        kinds, _ = short_conv.sizes(step.attributes, step.inputs, step.outputs)
        if (kinds != ["x", "state", "weight", "bias"] + ["count"] * (t > 1) or step.attributes != CONV
                or step.inputs[1] is not call.inputs[conv] or step.outputs[1] is not call.outputs[conv]):
            raise Refused(f"Check the convolution for {conv} in {call.name}.")
        key, value, gate = (1, c.groups, t, s), (1, h, t, p), (1, h, t)
        if (update.attributes != gated_delta.PLAIN or any(x.type != "FLOAT32" for x in update.inputs + update.outputs)
                or [x.shape for x in update.inputs + update.outputs] != [key, key, value, gate, gate, matrix, value, matrix]
                or update.inputs[5] is not call.inputs[state] or update.outputs[1] is not call.outputs[state]):
            raise Refused(f"Check the gated delta update for {state} in {call.name}.")
        if t > 1:
            check_mask(call, makers, step.inputs[4], update)
    for side in call.inputs, call.outputs:
        if {n for n in side if n.startswith("kv_cache_")} != wanted:
            raise Refused(f"The states of {call.name} differ from decode.")


def switches_for(c, switches):
    from .recurrent import ByName

    named = any(name.rpartition(":")[2] == FORM for name in switches)
    if not c.mamba_heads:
        if named:
            raise Refused("Use mamba.step only with a Mamba model.")
        return switches
    if c.blocks and FORM not in switches:
        return [FORM, *switches]
    if FORM not in switches:
        raise ByName("Use --form mamba.step to write the Mamba layers for both prompts and decode.")
    return switches


def softplus(flow, time, x):
    """The upper limit on EXP must apply to the same input that restores the linear tail."""
    for kind in ("LOG", "ADD", "EXP", "MINIMUM"):
        op = flow.maker.get(x)
        if not op or op.kind != kind:
            return False
        if kind in ("ADD", "MINIMUM") and flow.number(op.inputs[1]) != (1 if kind == "ADD" else 80):
            return False
        x = op.inputs[0]
    return x == time


def operations(flow):
    """Extra operators along the Mamba path. Only softplus may choose by a hidden value."""
    if not any(n.startswith("kv_cache_mr_") for n in flow.inputs):
        return set()
    stop = {s.index for s in flow.steps if s.kind == "FULLY_CONNECTED"}
    ends = [x for x, name in flow.outputs.items() if name.startswith("kv_cache_mr_")]
    _, products, _ = flow.backward(ends, stop)
    steps = flow.forward([s.outputs[0] for s in products], stop)[0]
    allowed = set()
    for s in steps:
        if s.kind in ("EXP", "LOG", "CUMSUM", gated_delta.UPDATE):
            allowed.add(s.index)
        elif s.kind in ("SELECT", "SELECT_V2"):
            test, a, other = s.inputs
            check, log = flow.maker.get(test), flow.maker.get(other)
            if test in flow.fixed and flow.number(a) in (0, -np.inf):
                allowed.add(s.index)
            elif (check and check.kind == "GREATER" and check.inputs[0] == a and flow.number(check.inputs[1]) == 20
                  and log and log.kind == "LOG"):
                allowed.update((s.index, check.index))
        elif s.kind == "RELU" and flow.maker[s.inputs[0]].kind in ("SELECT", "SELECT_V2"):
            allowed.add(s.index)
        elif s.kind == "MAXIMUM" and softplus(flow, *s.inputs):
            allowed.add(s.index)
        elif s.kind == "MINIMUM":
            a, limit = s.inputs
            if (flow.number(limit) == np.inf and flow.maker[a].kind == "RELU"
                    or flow.number(limit) == 80 and all(r.kind == "EXP" for r in flow.readers[s.outputs[0]])):
                allowed.add(s.index)
    return allowed


def requires_full(activation_form):
    return Refused(f"mamba.step requires 32-bit activations. Remove --form {activation_form}.")


def check_form(form, reasons, blocks=()):
    for parts in form.values():
        if not blocks and (parts.get("attention") not in ("one_operator", "two_products") or parts.get("cache") != "operator"):
            raise Refused("mamba.step needs cache.operator and either attention.one_operator or attention.two_products. Select these forms for both prompt and decode.")
        if "activations" in parts:
            raise requires_full(f"activations.{parts['activations']}")
    reasons.append("mamba.step requests 32-bit activations for the reciprocal powers of two")
