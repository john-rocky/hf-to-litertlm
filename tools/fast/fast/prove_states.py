"""State memory in a draft proof. A GPU binds only the second result of a state operator."""
from dataclasses import replace

import numpy as np

from .draft_caches import scratch
from .drafter_weights import HALF
from .graph import WEIGHT

from . import gated_delta, mamba, short_conv
from .errors import Differs, Refused

UPDATES = gated_delta.UPDATE, "gated_delta_update"  # an operator of the runtime, or a composite with this name


def matrices(c):
    """Whether a layer keeps the rows of a convolution and a matrix for each head."""
    return bool(c.linear_heads or c.mamba_heads)


def initial(c, state):
    if matrices(c):
        return tuple(x.astype("f8") for x in state)
    return state.astype("f8")


def after(c, result, count):
    """The plain decoder returns the old rows followed by the new ones."""
    if matrices(c):
        return result[0][count:], result[2 if c.parallel_attention else -1]  # keys and values stand behind the matrices there
    return result[count:]


def items(c, layer, state):
    if matrices(c):
        return zip(c.states(layer), state, strict=True)
    return [(f"kv_cache_c_{layer}", state)]


def settings(signature, c, drafter):
    from . import late, recurrent

    queues = set(late.queues(c, drafter.config.layers))
    for op in signature.graph.operators:
        if op.kind == gated_delta.NAME:
            expected = recurrent.attributes(c)
            if signature.name == "verify":
                expected["norm_eps"] = late.RAW[1]
        elif op.kind in UPDATES:
            expected = gated_delta.PLAIN if c.parts or c.mamba_heads else None
        elif op.kind == short_conv.NAME:
            expected = recurrent.conv_attributes(c) if c.linear_heads else dict(conv_L_cache=c.conv_length, is_gated=False, use_silu=False)
            state = op.inputs[1]
            if state.name in queues:
                expected.update(conv_L_cache=state.shape[1] + 1, use_silu=False)
            elif c.mamba_heads:
                expected = mamba.CONV
            elif c.parts:
                expected["channels_last"] = True
        else:
            continue
        if op.attributes != expected:
            raise Refused(f"The settings of {op.kind} in {signature.name} do not match the state operator. Keep the original file.")


class Memory:
    def __init__(self, caches, alone=False):
        """`alone`: the recurrence is an operator of its own and not inside a linear attention layer."""
        self.values, self.counts = {}, {}
        for name, x in caches.items():
            if not name.startswith(("kv_cache_k_", "kv_cache_v_")):
                x.fill(np.nan)
        self.names = (gated_delta.NAME, short_conv.NAME) + (UPDATES if alone else ())

    @property
    def kernels(self):
        # Storing bound methods on self kept whole sets of matrices alive
        # after each trial (and between the two activation widths).
        return dict.fromkeys(self.names, self.step)

    def check(self, signature):
        """Even a read whose result never reaches a score is illegal."""
        self.counts.clear()
        states = {x for name, x in signature.inputs.items() if name.startswith("kv_cache_") and not name.startswith(("kv_cache_k_", "kv_cache_v_"))}
        used = set()
        for op in signature.graph.operators:
            for i, x in enumerate(op.inputs):
                if x in states:
                    if op.kind not in self.names or i != (1 if op.kind == short_conv.NAME else 5):
                        raise Refused(f"{op.kind} reads the unbound state input {x.name}.")
                    result = op.outputs[1]
                    scratch = any(t is result and name.startswith("w_prime_") for name, t in signature.outputs.items())
                    if result.name in used or not scratch and signature.outputs.get(x.name) is not result:
                        raise Refused(f"The state {x.name} has no unique owner in {signature.name}.")
                    used.add(result.name)

    def committed(self, signature, c, at, count):
        """Check the count itself. A full history can hide a count clipped by the kernel."""
        for i in c.conv_layers:
            port = c.states(i)[0] if c.mamba_heads else f"kv_cache_c_{i}"
            got = self.counts.get(signature.outputs[port].name)
            if got != count:
                raise Differs(f"The row count for {port} in {signature.name} at position {at} is {got} instead of {count}.", 1.)

    def step(self, op, inputs):
        i = 1 if op.kind == short_conv.NAME else 5
        result = op.outputs[1]
        if not np.isnan(inputs[i]).all():
            raise Refused(f"The state input of {op.kind} was bound to memory.")
        if result.name not in self.values:
            scratch = result.name.startswith("out_w_prime_")
            self.values[result.name] = np.full(result.shape, 1000.0 if scratch else 0.0, dtype=inputs[i].dtype)
        inputs[i] = self.values[result.name]
        if op.kind in UPDATES:
            y, new = gated_delta.custom_update(op, *inputs)
        elif i == 1 and op.attributes.get("residual_scale"):
            from .inkling_verify import filter_step
            y, new = filter_step(op.attributes, *inputs)
        elif i == 1:
            kinds, _ = short_conv.sizes(short_conv.attributes(op.attributes), op.inputs, op.outputs)
            if "count" in kinds:
                self.counts[result.name] = int(inputs[kinds.index("count")].item())
            y, new = short_conv.kernel(op.attributes, **dict(zip(kinds, inputs)))
            new = new.copy()  # a few history rows would retain the entire padded prompt
        else:
            y, new = gated_delta.kernel(op.attributes, *inputs)
        self.values[result.name] = new
        return y, new


def look_shapes(c):
    from .look_ahead import COLUMNS
    from .read_hf import shapes

    parts = {name[2:]: shape if len(shape) == 2 else (1, *shape) for name, shape in shapes(c).items() if name.startswith("0.")}
    parts.update(dict.fromkeys(("e", "h", "h2", "back"), (c.hidden, c.hidden)))
    parts.update(channel_gate=(c.heads * c.head_dim, c.hidden), small_in=(COLUMNS, c.hidden), small_out=(c.vocab, COLUMNS))
    return {"look." + name: shape for name, shape in parts.items()}


class Pairs:
    """Rebuild the pairs from the plain reply, including the unknown successor at each prompt boundary."""

    def __init__(self, passes):
        self.p = passes
        self.following = []

    def watch(self, graph):
        """Find both score vectors and the indices actually sent to the lookup."""
        groups = self.p.d.groups
        watch, shortlist = {}, False
        for op in graph.operators:
            if op.kind == "FULLY_CONNECTED" and op.inputs[1].name == "weight:look.small_out":
                watch[op.outputs[0]] = "small scores"
                shortlist = True
            if shortlist and op.kind == "EMBEDDING_LOOKUP" and op.inputs[0].shape == (groups,):
                shortlist = False
                watch[op.inputs[0]] = "candidates"
            if op.kind == "BATCH_MATMUL" and op.option(1, "?") and op.outputs[0].shape == (1, 1, 1, groups):
                watch[op.outputs[0]] = "true scores"
        return watch

    def compare(self, name, at, end, given, out):
        from .plain_look import choose, layer, pair
        from .reference import norm

        p = self.p
        c, d, weights = p.c, p.d, p.weights
        if name.startswith("prefill"):
            if p.pictures:
                vectors = p.pictures.vectors(at, given[:end-at])
                self.following[at:] = [*vectors[1:], vectors[-1]]
            else:
                self.following[at:] = (given[1:] + given[-1:])[:end - at]
        else:
            ids = [int(x.argmax()) for x in p.reply.scores[at:end]]
            self.following[at:] = weights("embed").take(np.array(ids)) if p.pictures else ids
        states = norm(np.stack(p.reply.taps[:end]), weights("norm"), float(np.float32(c.norm_eps)), c.norm_groups, c.mean_by_sum)
        vectors = np.array(self.following)
        rows = pair(d, weights, vectors if p.pictures else weights("embed").take(vectors), states)
        waves = lambda extra: p.pictures.waves(0, end, extra, look=True) if c.places else None
        state, k, v = layer(d.config, weights, rows, last=True, state=d.state, waves=waves(0))
        for part, wanted in zip("kv", (k, v.swapaxes(1, 2))):
            made = out[f"kv_cache_{part}_{c.draft_start}"][0]
            made = made[:, :end] if part == "k" else made[:, :, :end]
            p.same(f"The {part} of the pairs", name, at, made, wanted)
        if name.startswith("prefill"):
            return
        words = []
        for i in range(p.drafts):
            if i:
                more = pair(d, weights, weights("embed").take(np.array(words[-1:])), state, again=True)
                rows = np.concatenate([rows, more])
                state = layer(d.config, weights, rows, last=True, state=d.state, waves=waves(i))[0]
            scores, ids, true = choose(d, weights, state)
            for key, expected in (("small scores", scores), ("candidates", ids), ("true scores", true)):
                if len(out.get(key, ())) != p.drafts:
                    raise Refused(f"The graph does not compute the {key} for every draft.")
                made = out[key][i].ravel()
                if key == "candidates" and not np.array_equal(made, ids):
                    raise Differs(f"The candidates of draft {i + 1} at position {at} differ from those of the plain layer.", 1.0)
                p.same(f"The {key}", name, at, made, expected.ravel())
            words.append(ids[true.argmax()])
        p.words(at, out, np.array(words), name)


class Pictures:
    """Independent projected cells and the coordinates of two square pictures."""

    def __init__(self, p, starts):
        self.p, self.cells = p, {}
        c = p.c
        draw = np.random.default_rng(42)
        self.rows = np.zeros((c.cache, 4))
        self.prefilled = np.zeros(c.cache, bool)
        self.extra = {layer: {} for layer in c.vectors_between}
        for start in starts:
            for i in range(4):
                self.cells[start + i] = draw.normal(0, .03, c.hidden)
                for rows in self.extra.values():
                    rows[start + i] = draw.normal(0, .03, c.hidden)
                if c.places:
                    self.rows[start + i] = i, i // 2, i % 2, 2 if i == 3 else 0
        self.positions = np.arange(c.cache) - self.rows[:, 3].cumsum().astype(int)
        for start in starts:
            if c.places:
                self.positions[start:start+4] = self.positions[start]
        for name in c.place_ports:
            p.caches[name].fill(1)  # a stale picture past the live prefix

    def vectors(self, at, tokens):
        vectors = self.p.weights("embed").take(np.array(tokens))
        for i in range(len(tokens)):
            if at + i in self.cells:
                vectors[i] = self.cells[at + i]
        return vectors

    def prompt(self, at, tokens, real):
        vectors = self.vectors(at, tokens)
        if not self.p.c.places:
            return vectors
        columns = [vectors]
        for rows in self.extra.values():
            columns.append(np.stack([rows.get(at+i, np.zeros(self.p.c.hidden)) for i in range(len(tokens))]))
        return np.column_stack([*columns, np.pad(self.rows[at:at+real], ((0, len(tokens)-real), (0, 0)), constant_values=1)])

    def waves(self, start, end, extra=0, look=False):
        from .places import axes
        from .operators import own_frequencies

        c = self.p.c
        row = np.array(own_frequencies(c), "f4")
        axis = axes(c)
        pos = np.arange(start, end + extra) - (end - 1 - self.positions[end - 1])
        pos[:end-start] = self.positions[start:end]
        xyz = np.repeat(pos[:, None], 3, 1)
        xyz[:end-start, 1:] += self.rows[start:end, 1:3].astype(int)
        angle = xyz[:, axis] * row[:len(axis)]
        if look:
            angle = np.pad(angle, ((0, 0), (0, c.head_dim // 2 - len(axis))))
        # Prompt tables store both the angles' products and the resulting
        # factors at float32 precision. Token calls compute their own factors.
        prompt = np.r_[self.prefilled[start:end], np.zeros(extra, bool)]
        angle[prompt] = angle[prompt].astype("f4")
        factors = np.cos(angle), np.sin(angle)
        for values in factors:
            values[prompt] = values[prompt].astype("f4")
        return factors

    def check(self, name, at, end, out):
        for port in self.p.c.place_ports:
            actual = out[port][0, 0]
            wanted = self.rows[:end]
            if port == self.p.c.place_ports[1]:
                actual = actual.T
                wanted = np.zeros_like(wanted)
                wanted[:, 1] = self.rows[:end, 3]
            self.p.same(f"The picture positions in {port}", name, at, actual[:end], wanted)


def owners(signature, c, d, drafts):
    """Trace the draft context and the second token lookup independently of the language head."""
    own = replace(d.config, cache=c.cache + scratch(d.rows(drafts)))
    context, configs = set(), {}
    lookups, embedding = 0, False
    paired = False
    for op in signature.graph.operators:
        if op.kind == "EMBEDDING_LOOKUP" and op.inputs[1].name in (WEIGHT + "embed", WEIGHT + "head", WEIGHT + "draft.embed"):
            lookups += 1
            embedding = d.kind == "look_ahead"
        if c.prefill_input == "embeddings" and op.kind == "FULLY_CONNECTED" and op.inputs[1].name == WEIGHT + "look.e":
            paired = True
        if d.kind == "copy" and op.kind == "odml.cache_update" and op.inputs[3] is signature.inputs[f"kv_cache_k_{c.draft_start}"]:
            configs[op] = own
        if lookups > 1 or paired:
            configs[op] = own
        elif any(t in context or t.name == WEIGHT + "draft.fc" or t.name.startswith(WEIGHT + "draft.fc_norm.") for t in op.inputs if t is not None):
            context.update(op.outputs)
            configs[op] = own
        if c.parts and op.kind == "odml.swiglu" and op not in configs:
            configs[op] = replace(c, ffn=c.linear_heads * c.linear_value)  # the only gate of a looped file stands behind a linear read
        if d.spark and op.kind == "odml.swiglu" and op in configs and op.attributes.get("activation") != "gelu_tanh":
            raise Refused("Spark's draft gate needs activation gelu_tanh on the GPU.")
        if op.kind == "odml.rms_norm":
            gain = op.inputs[1].name
            if gain.endswith(".out_norm") and c.linear_heads:
                configs[op] = replace(c, norm_eps=c.norm_eps * gated_delta.KEY_WIDTH)
            elif c.parts and op not in configs and not gain.startswith(WEIGHT):
                # unit() of pass_graph.py: the queries and keys of a linear layer, or its reads in front of the last matrix.
                reads = (op.inputs[1].values() == 1).all()
                configs[op] = replace(c, norm_eps=c.linear_width * c.norm_eps if reads else 1e-6 / c.linear_width)
            elif gain == WEIGHT + "draft.context_norm":
                configs[op] = replace(own, norm_eps=own.norm_eps / HALF**2)
            elif (lookups > 1 or paired) and not embedding and gain != WEIGHT + "look.kn":
                configs[op] = d.state_config
            embedding = False
    if d.kind == "eagle3":
        from .eagle import carry
        store = signature.outputs[f"kv_cache_v_{c.draft_start + 1}"]
        for op in signature.graph.operators:
            if store in op.outputs or store in op.inputs:
                configs[op] = carry(own)
            if op.kind == "odml.rms_norm" and op.inputs[1].name.startswith((WEIGHT + "d0.", WEIGHT + "draft.")):
                configs[op] = own if op.inputs[1].name.endswith(".in_norm") else d.state_config
    return configs
