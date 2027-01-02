"""The two states of a linear attention layer and the weights that feed them.

Read the layer between its input and output projections, with composite bodies open, just as for
ordinary attention. The proof follows every operation between those projections.
"""
import numpy as np

from . import gated_delta
from .errors import Refused


class SizeError(Refused):
    """A layer identified as linear attention that cannot use the kernel."""


class ProofError(Refused):
    """Keep the explanation from the whole decoder if the edit in place also fails."""


class NeedsOriginal(ProofError):
    """A decoder of this tool whose state update cannot be rebuilt from the file alone."""
    front = ""


class ByName(Refused):
    """The whole decoder is only written when its form is asked for by name. An edit in place comes first."""

    front = "By itself this tool leaves this file as it is. "


def groups(layers, matrices):
    """Only stack weights with the same representation. The two small gates
    are sometimes stored in floating point beside a quantized z."""
    for parts in (("zba",), ("z", "ba")):
        if len(parts) == 1 and ("basis" in matrices or f"{layers[0]}.z_gain" in matrices):
            continue
        def alike(layer):
            weights = [matrices[f"{layer}.{n}"] for n in parts[-1]]
            return len({(m.bits, m.block, m.scale_bits) for m in weights}) == 1

        if all(map(alike, layers)):
            return parts
    return "z", "b", "a"


def softplus(flow, steps):
    """The two branches of max(x, 0) + log(1 + exp(-abs(x))) must start at the very same sum."""
    from .mamba import small_step

    def source(x, kind):
        s = flow.maker.get(x)
        return s if s and s.kind == kind else None

    def other(step, number):
        if step:
            x, y = step.inputs
            if flow.number(y) == number:
                return x
            if flow.number(x) == number:
                return y
        return None

    for s in steps:
        if s.kind != "RELU":
            continue
        x = s.inputs[0]
        for join in flow.readers[s.outputs[0]]:
            if join.kind != "ADD":
                continue
            if series := small_step(flow, join.outputs[0]):
                yield s, next(flow.steps[i] for i in series[1] if flow.steps[i].kind == "ABS")
                continue
            log = source(join.inputs[1 - join.inputs.index(s.outputs[0])], "LOG")
            add = log and source(log.inputs[0], "ADD")
            exp = source(other(add, 1), "EXP")
            negative = exp and source(exp.inputs[0], "MUL")
            absolute = source(other(negative, -1), "ABS")
            if absolute and absolute.inputs == [x] and (source(x, "ADD") or flow.counted and source(x, "FULLY_CONNECTED")):
                yield s, absolute


def rates(flow, steps):
    """The value of softplus, including the sum of its two branches in the stable form."""
    found = {s.outputs[0] for s in steps if s.kind in ("LOG", "SELECT", "SELECT_V2")}
    for relu, _ in softplus(flow, steps):
        found.update(s.outputs[0] for s in flow.readers[relu.outputs[0]] if s.kind == "ADD")
    return found


def time_bias(flow, steps, heads):
    """The sum before exp, or the one shared by both branches of a stable softplus."""
    added = {s.inputs[0] for s in steps if s.kind == "EXP"}
    added.update(s.inputs[0] for s, _ in softplus(flow, steps))
    return [x for s in steps if s.kind == "ADD" and s.outputs[0] in added for x in s.inputs
            if x in flow.fixed and flow.tensors[x].type == "FLOAT32" and flow.size(x) == heads]


def sliced_filter(flow, steps, history, width):
    """Match the four filter slices to the three old rows and the new projection, in either order of addition."""
    turned = [s for s in steps if s.kind == "TRANSPOSE" and s.inputs[0] in flow.fixed and flow.tensors[s.inputs[0]].shape == (1, 4, width)]
    if turned:
        return transposed_filter(flow, history, width, turned)
    rows = {}
    for s in steps:
        if s.kind != "SLICE" or s.inputs[0] not in flow.fixed or flow.tensors[s.inputs[0]].shape != (1, 4, width):
            continue
        weight, start, size = s.inputs
        if start not in flow.fixed or size not in flow.fixed or flow.values(size).tolist() != [1, 1, width]:
            raise Refused("The filter must be cut into four rows of the channel width.")
        users = flow.readers[s.outputs[0]]
        if len(users) != 1 or users[0].kind != "MUL":
            raise Refused("Each filter row must multiply one row of projections.")
        product = users[0]
        x = product.inputs[1 - product.inputs.index(s.outputs[0])]
        source = flow.maker.get(x)
        i = 3
        if source and source.kind == "SLICE":
            tensor, offset, _ = source.inputs
            joined = flow.maker.get(tensor)
            if tensor != history and not (joined and joined.kind == "CONCATENATION" and joined.inputs[0] == history):
                raise Refused("The filter does not read the convolution history.")
            if offset not in flow.fixed or flow.values(offset).size != 3:
                raise Refused("The convolution must take each history row at a fixed offset.")
            i = int(flow.values(offset).reshape(-1)[1])
        if i in rows or flow.values(start).tolist() != [0, i, 0]:
            raise Refused("A row of the convolution filter multiplies the wrong projection.")
        rows[i] = weight, s
    if set(rows) != set(range(4)) or len({x for x, _ in rows.values()}) != 1:
        raise Refused("The convolution needs four rows of one filter.")
    return rows[0]


def transposed_filter(flow, history, width, turned):
    """One dot product for decode, four separate products for a prompt."""
    def fixed(x, want):
        return x in flow.fixed and flow.values(x).tolist() == want

    def only(x, kind):
        uses = flow.readers[x]
        if len(uses) != 1 or uses[0].kind != kind:
            raise Refused(f"The transposed convolution needs one {kind}.")
        return uses[0]

    step = turned[0]
    if len(turned) != 1 or not fixed(step.inputs[1], [2, 0, 1]):
        raise Refused("The convolution must put the channels of one filter first.")
    w = only(step.outputs[0], "RESHAPE").outputs[0]
    past = only(history, "TRANSPOSE")
    join = only(past.outputs[0], "CONCATENATION")
    line = join.outputs[0]
    if not fixed(past.inputs[1], [0, 2, 1]) or len(join.inputs) != 2 or join.inputs[0] != past.outputs[0] or join.operator.option(0) != 2:
        raise Refused("The convolution needs three previous rows before the current projections.")
    if flow.tensors[w].shape == (1, width, 4):
        product = only(w, "MUL")
        if line not in product.inputs or not fixed(only(product.outputs[0], "SUM").inputs[1], [2]):
            raise Refused("The convolution must sum over the four taps.")
    else:
        rows = set()
        for cut in flow.readers[w]:
            if cut.kind != "SLICE" or cut.inputs[1] not in flow.fixed or not fixed(cut.inputs[2], [width, 1]):
                raise Refused("The filter must be cut into four columns.")
            product = only(cut.outputs[0], "MUL")
            x = product.inputs[1 - product.inputs.index(cut.outputs[0])]
            source = flow.maker.get(x)
            i = 3
            if x != join.inputs[1]:
                if not source or source.kind != "SLICE" or source.inputs[0] != line or source.inputs[1] not in flow.fixed:
                    raise Refused("The convolution must take each history row at a fixed offset.")
                i = int(flow.values(source.inputs[1]).reshape(-1)[-1])
                if not 0 <= i < 3 or not fixed(source.inputs[1], [0, 0, i]):
                    raise Refused("The convolution must read its three previous rows.")
            if i in rows or not fixed(cut.inputs[1], [0, i]):
                raise Refused("A column of the convolution filter multiplies the wrong projection.")
            rows.add(i)
        if len(rows) != 4:
            raise Refused("A column of the convolution filter multiplies the wrong projection.")
    return step.inputs[0], step


def projections(roles):
    """The projection that enters the convolution, the three gates and the matrix at their meeting."""
    flow, matrices = roles.flow, {s.index for s in roles.matrices}
    order = []
    for layer in roles.conv:
        p = f"{layer}."
        history, running = [f"kv_cache_{roles.linear[layer]}{n}_{layer}" for n in "cr"]
        inputs = [s for s in roles.matrices if history in roles.reach[s.index][0]]
        if len(inputs) != 1 or len(roles.reach[inputs[0].index][1]) != 1:
            raise Refused(f"The convolution of layer {layer} does not lead to one output matrix.")
        channels = inputs[0]
        out, = roles.reach[channels.index][1]
        order.append(out.index)
        roles.name(p + "channels", channels)
        roles.name(p + "o", out)
        gates = [s for s in roles.matrices if s is not channels and roles.reach[s.index][1] == [out]]
        if not 1 <= len(gates) <= 3:
            raise Refused(f"Linear attention in layer {layer} needs three gate projections.")
        shape = flow.tensors[flow.inputs[running]].shape
        if len(shape) != 4:
            raise Refused("Linear attention needs a matrix for each value head.")
        _, h, _, d = shape
        for s in gates:
            if len(gates) < 3:
                # The kernel reads consecutive rows of z, b and a.
                widths = dict(z=h * d, b=h, a=h)
                group = "zba" if len(gates) == 1 else "z" if roles.shape(s)[0] == h * d else "ba"
                first = 0
                for role in group:
                    roles.name(p + role, s, rows=((first, widths[role]),))
                    first += widths[role]
                if roles.shape(s)[0] != first:
                    raise Refused(f"The gate projections of layer {layer} have the wrong number of rows.")
                continue
            ports, _, steps = roles.reach[s.index]
            readers = flow.readers[s.outputs[0]]
            if len(readers) == 1 and readers[0].kind == "CONCATENATION" and len(readers[0].inputs) == 3:
                role = "zba"[readers[0].inputs.index(s.outputs[0])]
            else:
                role = "z" if running not in ports else "a" if "LOG" in steps else "b"
            roles.name(p + role, s)
            if role == "a":
                roles.bias(p + role, s)
        z = roles.steps[p + "z"]
        source = flow.maker.get(z.inputs[0])
        while source and source.kind == "RESHAPE":
            source = flow.maker.get(source.inputs[0])
        if source and source.kind == "MUL" and channels.inputs[0] in source.inputs:
            gain = source.inputs[1 - source.inputs.index(channels.inputs[0])]
            if gain in flow.fixed and flow.size(gain) == roles.shape(z)[1]:
                roles.name(p + "z_gain", source, gain)
                roles.gains.pop(source.index, None)
                roles.stop.discard(source.index)
        ends = [x for x, name in flow.outputs.items() if name == running]
        if len(ends) != 1:
            raise Refused(f"The graph does not return {running}.")
        before = flow.backward(ends, matrices)[0]
        if layer == roles.conv[0]:
            roles.linear_mean = any(s.kind == "MEAN" for s in before)
        state = {s.index for s in before}
        if p + "a_bias" not in roles.tensors:
            for x in time_bias(flow, before, h):
                roles.name(p + "a_bias", roles.steps[p + "a"], x)
        steps = flow.backward(out.inputs[:1], matrices)[0]
        if not any(s.kind == "DEPTHWISE_CONV_2D" for s in steps):
            weight, cut = sliced_filter(flow, steps, flow.inputs[history], roles.shape(channels)[0])
            roles.name(p + "filter", cut, weight)
        soft = rates(flow, steps)
        for s in steps:
            if s.kind == "DEPTHWISE_CONV_2D":
                roles.name(p + "filter", s)
            if s.kind == "EXP" and s.inputs[0] in flow.fixed and flow.size(s.inputs[0]) == h:
                roles.name(p + "a_log", s, s.inputs[0])
            if s.kind != "MUL" or s.index in roles.signs:
                continue
            for x in s.inputs:
                if x not in flow.fixed or flow.tensors[x].type != "FLOAT32":
                    continue
                other = flow.maker.get(s.inputs[1 - s.inputs.index(x)])
                if other and other.outputs[0] in soft:
                    roles.name(p + "rate", s, x)
                elif flow.size(x) > 1 and s.index not in state:
                    roles.name(p + "out_norm", s, x)
                else:
                    continue
                roles.gains.pop(s.index, None)
                roles.stop.discard(s.index)
    if order != sorted(set(order)):
        raise Refused("The states of the linear attention layers are out of order.")


def dimensions(roles):
    """What the state ports say about the sizes of the heads, checked against the kernel parser."""
    i = roles.conv[0]
    prefix = roles.linear[i]
    flow = roles.flow
    shape = flow.tensors[flow.inputs[f"kv_cache_{prefix}r_{i}"]].shape
    width = roles.shape(roles.steps[f"{i}.channels"])[0]
    if len(shape) != 4 or shape[1] < 1:
        raise Refused("Linear attention needs a matrix for each value head.")
    _, h, _, d = shape
    inputs = [[1, 1, width], [1, 1, h * (d + 2)], [h], [h], [d], list(shape)]
    try:
        keys, _ = gated_delta.sizes(inputs, [[1, 1, h * d], list(shape)])
    except Refused:
        raise SizeError(f"Layer {i} has unsupported sizes of its heads: use 128 numbers per key, 16 to 128 per value in multiples of 16, and whole groups of value heads per key.") from None
    history = flow.tensors[flow.inputs[f"kv_cache_{prefix}c_{i}"]].shape
    if history not in ((1, width, 3), (1, width, 4), (1, 3, width), (1, 4, width)):
        raise SizeError("Linear attention needs three or four previous projections.")
    logged = f"{i}.a_log" in roles.tensors
    return dict(linear_heads=h, linear_keys=keys, linear_value=d, state_prefix=prefix, conv_length=min(history[1:]) + 1,
                channel_gates=roles.first + "channel_gate" in roles.tensors, log_rate=logged, linear_mean=roles.linear_mean,
                z_gain=f"{i}.z_gain" in roles.tensors, basis=roles.shape(roles.steps["basis"])[0] if "basis" in roles.steps else 0)


def shapes(roles, sizes, hidden):
    """The weights that differ from plain attention."""
    h, k, d = (sizes["linear_" + part] for part in ("heads", "keys", "value"))
    width = 2 * k * gated_delta.KEY_WIDTH + h * d
    layer = {"channels": (width, hidden), "o": (hidden, h * d), "filter": (1, 4 * width), "z": (h * d, hidden),
             "b": (h, hidden), "a": (h, hidden), "a_log" if sizes["log_rate"] else "rate": (1, h), "a_bias": (1, h), "out_norm": (1, d)}
    return {f"{i}.{key}": value for i in roles.conv for key, value in layer.items()}


def padding_id(signature, makers, flag):
    cast = makers.get(flag)
    if cast and cast.kind == "RESHAPE" and cast.inputs[0].shape == flag.shape:
        cast = makers.get(cast.inputs[0])
    if not cast or cast.kind != "CAST" or flag.type != "FLOAT32":
        return None
    test = makers.get(cast.inputs[0])
    if not test or test.kind != "NOT_EQUAL" or test.inputs[0] is not signature.inputs.get("tokens"):
        return None
    pad = test.inputs[1]
    if pad.type == "INT32" and pad.place and pad.values().size == 1:
        return pad.values().item()


def token_flag(signature, step, block):
    """A one-token graph can mask both the projection and the update by the same token comparison."""
    makers = {t: o for o in signature.graph.operators for t in o.outputs}
    if padding_id(signature, makers, block.inputs[6]) is None:
        return False
    row = makers.get(step.inputs[0])
    if not row or row.kind != "MUL" or row.option(0, "b"):
        return False
    mask = makers.get(row.inputs[1])
    return mask and mask.kind == "RESHAPE" and mask.inputs[0] is block.inputs[6] and mask.outputs[0].shape == (1, 1, 1)


def ports(signature, c):
    """Check both ends of the states, including the pairing that a GPU takes from the operator."""
    from . import convolutions, olmicro, short_conv

    if c.channels_apart:
        return olmicro.ports(signature, c)
    t = signature.inputs["input_pos"].shape[0]
    h, k, v = c.linear_heads, c.key_width, c.linear_value
    history = (1, c.conv_length - 1, c.channels)
    matrix = (1, h, k, v)
    ops = signature.graph.operators
    fused = {o.inputs[1]: o for o in ops if o.kind == short_conv.NAME and len(o.inputs) >= 3}
    blocks = {o.inputs[5]: o for o in ops if o.kind == gated_delta.NAME and len(o.inputs) >= 6}
    counted = getattr(signature.graph, "counted", {})
    order = []
    for layer in c.conv_layers:
        conv, state = c.states(layer)
        for port, shape in ((conv, history if fused or c.query_rank else (1, c.channels, c.conv_length - 1)), (state, matrix)):
            if any(side[port].shape != shape or side[port].type != "FLOAT32" for side in (signature.inputs, signature.outputs)):
                raise SizeError(f"The state {port} of {signature.name} does not fit its linear attention layer.")
        if c.query_rank and not fused and "param_tensor" not in signature.inputs:
            # The proof runs these operators with the states of the calls before, so here only the reader counts.
            readers = [o for o in ops if signature.inputs[conv] in o.inputs]
            if blocks or [o.kind for o in readers] != ["CONCATENATION"] or readers[0].inputs[0] is not signature.inputs[conv]:
                raise Refused(f"Check the convolution and state of Kimi layer {layer}.")
            continue
        if c.query_rank:
            step = fused.get(signature.inputs[conv])
            if not step or blocks or step.outputs[1] is not signature.outputs[conv] or step.attributes != conv_attributes(c):
                raise Refused(f"Check the convolution and state of Kimi layer {layer}.")
            kinds, _ = short_conv.sizes(short_conv.attributes(step.attributes), step.inputs, step.outputs)
            if kinds != ["x", "state", "weight"] + ["count"] * (t > 1):
                raise Refused(f"Check the token count of Kimi layer {layer}.")
            convolutions.same_filter(signature.graph.model.graph(step.body), step.inputs[2])
            continue
        if not fused and not blocks:
            continue
        step, block = fused.get(signature.inputs[conv]), blocks.get(signature.inputs[state])
        if counted:
            layer_info = counted.get(state)
            if not step or not layer_info or step.outputs[0].index != layer_info.conv or step.outputs[1] is not signature.outputs[conv]:
                raise Refused(f"The convolution and update of layer {layer} in {signature.name} read different states.")
            kinds, _ = short_conv.sizes(short_conv.attributes(step.attributes), step.inputs, step.outputs)
            update = next(o for o in ops if o.kind == gated_delta.UPDATE and o.inputs[5] is signature.inputs[state])
            counted_inputs = kinds == ["x", "state", "weight", "count"] and len(update.inputs) == 7 and step.inputs[3] is update.inputs[6]
            single = t == 1 and len(kinds) == 3 and len(update.inputs) == 6
            masked_inputs = layer_info.padding is not None and kinds == ["x", "state", "weight", "count"] and len(update.inputs) == 6
            if not (single or counted_inputs or masked_inputs) or short_conv.attributes(step.attributes) != short_conv.attributes(conv_attributes(c)):
                raise Refused(f"The convolution and update of layer {layer} must agree on the real tokens and apply SiLU.")
            if layer_info.eps != float(np.float32(c.norm_eps)) or layer_info.norm_eps != float(np.float32(c.norm_eps)):
                raise Refused(f"The norms of layer {layer} do not match the linear attention kernel.")
            convolutions.same_filter(signature.graph.model.graph(step.body), step.inputs[2])
            order.append(update.at)
            continue
        masked = block and t == 1 and len(block.inputs) == 7 and block.inputs[6].place and block.inputs[6].values().tolist() == [[1.0]]
        if step and block and t == 1 and len(block.inputs) == 7 and not masked:
            masked = token_flag(signature, step, block)
        if not step or not block or len(block.inputs) != 6 + (t > 1) and not masked:
            raise Refused(f"The two states of layer {layer} in {signature.name} need a convolution and a gated delta block.")
        order.append(block.at)
        kinds, _ = short_conv.sizes(short_conv.attributes(step.attributes), step.inputs, step.outputs)
        if kinds != ["x", "state", "weight"] + ["count"] * (t > 1) or step.attributes != conv_attributes(c):
            raise Refused(f"The convolution for {conv} must mix the channels and apply SiLU.")
        gated_delta.sizes([list(x.shape) for x in block.inputs], [list(x.shape) for x in block.outputs])
        if (block.attributes != attributes(c) or any(x.type != "FLOAT32" for x in block.inputs + block.outputs)
                or block.inputs[0] is not step.outputs[0] or step.outputs[1] is not signature.outputs[conv]
                or block.outputs[1] is not signature.outputs[state]):
            raise Refused(f"The operators for layer {layer} in {signature.name} disagree with its states or its norms.")
        for op in (step, block):
            body = signature.graph.model.graph(op.body)
            if [(x.shape, x.type) for x in body.inputs + body.outputs] != [(x.shape, x.type) for x in op.inputs + op.outputs]:
                raise Refused(f"The body of {op.kind} in {signature.name} has different ports from its operator.")
        convolutions.same_filter(signature.graph.model.graph(step.body), step.inputs[2])
        same_rate(signature.graph.model.graph(block.body), block.inputs[2], c.log_rate)
    if order and (order != sorted(set(order)) or len(fused) != len(counted or blocks) or len(counted or blocks) != len(order)):
        raise Refused(f"The states of {signature.name} do not follow the order of its layers.")


def same_rate(body, log, logged=False):
    """The CPU reads the original rate. The GPU gets the logarithm of its magnitude."""
    from .graph import WEIGHT

    if logged:
        # A GPU reads the logarithm directly. Keep the CPU's exp on that very input:
        # precomputing it with a different library can change the last bit.
        exp = [o.outputs[0] for o in body.operators if o.kind == "EXP" and o.inputs[0] is body.inputs[2]]
        if len(exp) == 1:
            products = [o for o in body.operators if o.kind == "MUL" and exp[0] in o.inputs]
            if len(products) == 1:
                sign = products[0].inputs[1 - products[0].inputs.index(exp[0])]
                if sign.place and sign.type == "FLOAT32" and sign.values().size == 1 and sign.values().item() == -1:
                    return
        raise Refused("The rate of a linear layer must be minus the exponential of its constant input.")
    soft = {op.outputs[0] for op in body.operators if op.kind in ("LOG", "SELECT", "SELECT_V2")}
    rates = [x for op in body.operators if op.kind == "MUL" and soft.intersection(op.inputs)
             for x in op.inputs if x not in soft]
    if len(rates) == 1:
        rate = rates[0]
        if log.place and rate.place:
            values = rate.values().astype("f8")
            if np.all(values < 0) and np.array_equal(log.values(), np.log(-values).astype("f4")):
                return
        elif log.name.startswith(WEIGHT) and log.name.endswith(".a_log") and rate.name == log.name[:-5] + "rate":
            return
    raise Refused("The rate in the body of a linear layer differs from the one a GPU reads.")


def conv_attributes(c):
    return {"conv_L_cache": c.conv_length, "is_gated": False, "use_silu": True}


def attributes(c):
    return {"eps": float(np.float32(c.norm_eps)), "norm_eps": float(np.float32(c.norm_eps)), "mode": 0}


def operations(flow):
    """Additional operations allowed only on the way to a running state. The conditional form
    of softplus has to choose x itself above 20. A limit, if present, must leave room for the product."""
    ends = [x for x, name in flow.outputs.items() if name.startswith(("kv_cache_lr_", "kv_cache_r_"))]
    if not ends:
        return set()
    stop = {s.index for s in flow.steps if s.kind == "FULLY_CONNECTED"}
    steps, _, values = flow.backward(ends, stop)
    # A chunk reads its initial matrix with q times exp(cumulative decay). That last
    # exponential contributes to the result only, not to the matrix at the end.
    steps += [s for x in values for s in flow.readers[x] if s.kind == "EXP" and flow.maker.get(x) and flow.maker[x].kind in ("SLICE", "RESHAPE")]
    allowed = {s.index for pair in softplus(flow, steps) for s in pair}
    for s in steps:
        if s.kind in ("EXP", "LOG", "CUMSUM", gated_delta.UPDATE):
            allowed.add(s.index)
        if s.kind == "MINIMUM":
            x, limit = s.inputs
            product = flow.maker.get(x)
            bias = product.inputs[2] if product and product.kind == "FULLY_CONNECTED" and len(product.inputs) == 3 else None
            if (flow.number(limit) is None or bias not in flow.fixed
                    or flow.number(limit) - flow.values(bias).max() < gated_delta.ROOM):
                raise Refused("The limit on the decay of a linear layer leaves too little room above its bias.")
            allowed.add(s.index)
        if s.kind in ("SELECT", "SELECT_V2"):
            test, a, other = s.inputs
            check, log = flow.maker.get(test), flow.maker.get(other)
            if not (check and check.kind == "GREATER" and check.inputs[0] == a and flow.number(check.inputs[1]) == 20
                    and log and log.kind == "LOG"):
                raise Refused("A linear layer chooses between numbers in a way that does not fit softplus.")
            allowed.update((s.index, check.index))
    return allowed


def constants(model, c):
    """Small weights by layer, including the copies of the time bias outside the matrix product.
    Exact bytes matter even where saturation would hide a changed number from the proof."""
    from .flow import Flow
    from .stored import StoredFilter

    known, places = {}, {}
    for name in ["decode", *(n for n in model.signature_names if n != "decode")]:
        call = model.signature(name)
        flow = Flow(call)
        stop = {s.index for s in flow.steps if s.kind == "FULLY_CONNECTED"}
        ends = {port: x for x, port in flow.outputs.items()}
        order = []
        for i in c.conv_layers:
            conv, state = c.states(i)
            if conv not in flow.inputs or state not in ends:
                raise Refused(f"The two states of layer {i} are missing from {name}.")
            steps, products, values = flow.backward([ends[state]], stop)
            if flow.inputs.get(state) not in values or flow.inputs[conv] not in values:
                raise Refused(f"Layer {i} of {name} reads the wrong states.")
            filters = [s for s in steps if s.kind == "DEPTHWISE_CONV_2D"]
            if not filters:
                weight, cut = sliced_filter(flow, steps, flow.inputs[conv], c.channels)
                filters = [cut]
                matches = [op for op in call.graph.operators if op.kind == "odml.short_conv_step" and op.inputs[1] is call.inputs[conv]]
                if len(matches) != 1 or matches[0].inputs[2] is not flow.tensors[weight]:
                    raise Refused(f"The filter of {conv} must be the one read by its convolution.")
            else:
                weight = filters[0].inputs[1]
            soft = rates(flow, steps)
            factors = [x for s in steps if s.kind == "MUL" and soft.intersection(s.inputs) for x in s.inputs if x in flow.fixed]
            if c.log_rate:
                factors = [s.inputs[0] for s in steps if s.kind == "EXP" and s.inputs[0] in flow.fixed]
            biases = [s.inputs[2] for s in products if len(s.inputs) == 3 and s.inputs[2] is not None]
            if not biases:
                biases = time_bias(flow, steps, c.linear_heads)
            if len(filters) != 1 or len(factors) != 1 or len(biases) != 1:
                raise Refused(f"Layer {i} in {name} needs one filter, rate and time bias.")
            order.append(filters[0].index)
            for role, x in (("filter", weight), ("a_log" if c.log_rate else "rate", factors[0]), ("a_bias", biases[0])):
                key, t = f"{i}.{role}", flow.tensors[x]
                if role == "filter" and x in flow.fixed and t.type == "INT8":
                    f = StoredFilter(call.graph, t)
                    data = bytes(f.codes(0, 1)), bytes(f.scales(0, 1))
                    places[t.place[0]] = key
                elif x not in flow.fixed or t.type != "FLOAT32" or not np.isfinite(t.values()).all():
                    raise Refused(f"The weight {key} of {name} needs finite constant numbers in 32 bits.")
                else:
                    data = t.values().tobytes()
                if role == "rate" and t.values().max() >= 0:
                    raise Refused(f"The rate of layer {i} must be negative.")
                if role == "a_log":
                    with np.errstate(over="ignore", under="ignore"):
                        rates32 = -np.exp(t.values())
                    if not (np.isfinite(rates32) & (rates32 < 0)).all():
                        raise Refused(f"The rate of layer {i} must be finite and negative in 32 bits.")
                if known.setdefault(key, data) != data:
                    raise Refused(f"The weight {key} in {name} differs from that of decode.")
                if role == "a_bias":
                    places[t.place[0]] = key
        if order != sorted(set(order)):
            raise Refused(f"The convolution states of {name} do not follow the order of its layers.")
    return places


def token_blocks(signature):
    """Does the single-token graph mask its linear blocks by token id?"""
    blocks = [o for o in signature.graph.operators if o.kind == gated_delta.NAME and len(o.inputs) == 7]
    if not blocks:
        return False
    makers = {t: o for o in signature.graph.operators for t in o.outputs}
    return any(padding_id(signature, makers, o.inputs[6]) is not None for o in blocks)


def last_token(signature, padding):
    """Recognize the last real position inside a masked delta block.

    Real tokens form a prefix. Number them from one so an empty prefix gives zero.
    Only the update may read the integer result.
    """
    from .old_graph import constant

    allowed = set()
    outer = {t: o for o in signature.graph.operators for t in o.outputs}
    for block in signature.graph.operators:
        if block.kind != gated_delta.NAME or len(block.inputs) != 7:
            continue
        token = padding_id(signature, outer, block.inputs[6])
        if token is None:
            continue
        if padding is not None:
            padding.add(token)
            if len(padding) != 1:
                raise Refused("Use the same padding token in every linear block and signature.")
        body = signature.graph.model.graph(block.body)
        if len(body.inputs) != 7:
            raise Refused("The block needs a mask for its token count.")
        makers = {t: o for o in body.operators for t in o.outputs}
        mask = body.inputs[6]
        for update in body.operators:
            if update.kind != gated_delta.UPDATE or len(update.inputs) != 7:
                continue
            count = update.inputs[6]
            cast = makers.get(count)
            maximum = cast and cast.kind == "CAST" and makers.get(cast.inputs[0])
            if not maximum or maximum.kind != "REDUCE_MAX":
                continue
            row, axis = maximum.inputs
            mul = makers.get(row)
            if not mul or mul.kind != "MUL" or mask not in mul.inputs:
                continue
            ramp = mul.inputs[1 - mul.inputs.index(mask)]
            if (len(mask.shape) != 2 or mask.shape[0] != 1 or ramp.shape != mask.shape or mul.option(0, "b")
                    or count.type != "INT32" or count.shape != (1,) or cast.inputs[0].type != "FLOAT32"
                    or not constant(body, ramp) or ramp.type != "FLOAT32"
                    or not np.array_equal(ramp.values()[0], np.arange(1, mask.shape[1] + 1))
                    or not constant(body, axis) or axis.values().tolist() != [1] or maximum.option(0, "?")
                    or any(o is not cast and cast.inputs[0] in o.inputs for o in body.operators)
                    or any(o is not update and count in o.inputs for o in body.operators)):
                raise Refused("The linear update must count real tokens from one to the last unmasked position.")
            allowed.update((maximum, cast))
    return allowed
