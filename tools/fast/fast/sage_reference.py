"""Full-prefix Sage-NCP decoder and checks of the stateful signatures."""
import numpy as np

from . import gated_delta, simulate
from .errors import Differs, Refused
from .graph import WEIGHT, single
from .prove import LIMIT, difference
from .reference import ACTIVATIONS, norm, softmax, turn
from .sage import STAGES


def times(w, x):
    return w.times(x) if hasattr(w, "times") else x @ w.T


def delta(c, w, inputs, states, i, count):
    # modeling_sage_ncp.py 751-781, 826-835, 911-976
    channels = np.concatenate([times(w(k), x) for k, x in zip("qkv", inputs)], -1)
    rows = np.pad(channels, ((3, 0), (0, 0)))
    taps = w("filter").reshape(4, -1)
    mixed = sum(tap * rows[j:j+len(channels)] for j, tap in enumerate(taps))
    n, h, d = c.linear_keys*c.key_width, c.linear_heads, c.linear_value
    q, k, v = np.split(ACTIVATIONS["silu"](mixed), [n, 2*n], axis=-1)

    def heads(x):
        x = x.reshape(len(x), c.linear_keys, c.key_width)
        return np.repeat(x / np.sqrt((x*x).sum(-1, keepdims=True) + single(1e-6)), h//c.linear_keys, axis=1)

    x = inputs[0]
    beta = 1 / (1 + np.exp(-times(w("b"), x)))
    decay = -np.exp(w("a_log")) * np.logaddexp(0., times(w("a"), x) + w("a_bias"))
    state = np.zeros((h, c.key_width, d), dtype=x.dtype)
    y, state = gated_delta.update(heads(q)[:count] * single(c.key_width**-.5), heads(k)[:count],
                                  v.reshape(-1, h, d)[:count], beta[:count], np.exp(decay[:count]), state)
    conv, matrix = c.states(i)
    states[conv], states[matrix] = rows[None, count:count+3], state[None]
    y = np.pad(y, ((0, len(x)-count), (0, 0), (0, 0)))
    return norm(y, w("out_norm"), single(1e-6)).reshape(len(x), -1) * ACTIVATIONS["silu"](times(w("z"), x))


def mla(c, w, inputs, states, i, count, limits=None):
    # 1133-1175 and rotary_sage_ncp.py 76-100
    q, k, _ = inputs
    t, h, d, r = len(q), c.heads, c.head_dim, c.turned
    unit = lambda x, key: norm(x, w(key + "_norm"), single(c.norm_eps))
    q = times(w("q_up"), unit(times(w("q_down"), q), "q")).reshape(t, h, d)
    latent, kp = np.split(times(w("kv_down"), k), [c.kv_rank], -1)
    kv = times(w("kv_up"), unit(latent, "kv")).reshape(t, h, -1)
    phase = np.outer(np.arange(t, dtype="f4"), np.float32(c.frequencies))[:, None, :].astype("f8")
    cos, sin = np.cos(phase).astype("f4"), np.sin(phase).astype("f4")

    def join(content, pos, key):
        pos = unit(pos, key + "_pos")
        halves = np.concatenate((pos[..., ::2], pos[..., 1::2]), -1)
        rotated = turn(halves, cos, sin) * single(c.rope_gain)
        return np.concatenate((unit(content, key + "_content"), np.broadcast_to(rotated, (t, h, r))), -1).swapaxes(0, 1)

    q = join(q[..., :d-r], q[..., d-r:], "q")
    k = join(kv[..., :d-r], kp[:, None], "k")
    v = kv[..., d-r:].swapaxes(0, 1)
    states[f"kv_cache_k_{i}"] = k[None, :, :count]
    states[f"kv_cache_v_{i}"] = v[None, :, :count].swapaxes(2, 3)
    scores = (q @ k.swapaxes(1, 2)) * single(c.q_scale)
    if limits is not None and count:
        limits.append(float(np.where(np.tri(count, t, dtype=bool), scores[:, :count], -np.inf).max(-1).min()))
    softmax(scores, ~np.tri(t, dtype=bool))
    return (scores @ v).swapaxes(0, 1).reshape(t, h*d)


def route(w, x, sources, roles):
    # 1356-1377 and 1429-1495
    hidden = ACTIVATIONS["gelu"](times(w("first"), norm(x, w("router_norm"), single(1e-6))))
    scores = times(w("second"), hidden) + w("static")
    weights = scores.reshape(len(x), roles, -1)
    softmax(weights, False)
    rows = np.stack([norm(y, w("source_norm"), single(1e-6)) for y in sources], 1)
    return norm(weights @ rows, w("post").reshape(roles, -1), single(1e-6))


def stack(c, weights, stage, x, states, count, banks=(), concept=None, limits=None):
    history, streams = [x], [x]*4
    depth = c.depths[stage]
    for j in range(depth):
        i = sum(c.depths[:stage]) + j
        w = lambda k: weights[f"{i}.{k}"]
        unit = lambda y, k: norm(y, w(k), single(c.norm_eps))
        inputs = [unit(y, "input_norm") for y in streams[:3]]
        y = mla(c, w, inputs, states, i, count, limits) if j % 4 == 3 else delta(c, w, inputs, states, i, count)
        y = streams[3] + unit(times(w("o"), y), "self_attn_output_norm")
        gate, up = np.split(times(w("fc1"), unit(y, "post_norm")), 2, axis=-1)
        raw = y + unit(times(w("down"), ACTIVATIONS["silu"](gate) * up), "mlp_output_norm")
        last = j == depth-1
        mixed = route(lambda k: w("self_" + k), raw, [*history, raw], 1 if last else 4)
        streams = raw[:, None] + mixed
        for b, bank in enumerate(banks):
            cross = lambda k: w(f"cross{b}_" + k)
            streams = streams + cross("gate")[:, None] * route(cross, raw, bank, 4)
        if concept is not None:
            streams += (norm(concept, w("concept_norm"), single(1e-5)) * w("diag"))[:, None]
        streams = streams.swapaxes(0, 1)
        if j % 4 == 3 or last:
            history.append(raw)
    return norm(streams[-1], weights[STAGES[stage] + "_norm"], single(c.norm_eps)), history


def decode(c, weights, ids, last=False, limits=None):
    # 1755-1824. A partial chunk cannot reach any earlier token.
    states, t = {}, len(ids)
    table = weights["embed"]
    x = table[ids] if isinstance(table, np.ndarray) else table.take(ids)
    encoded, bank = stack(c, weights, 0, x, states, t, limits=limits)
    rows = np.concatenate([encoded, *bank], 1)
    states[c.histories[0]] = np.pad(rows, ((3, 0), (0, 0)))[None, -3:]
    pooled = np.pad(rows, ((0, -t % 4), (0, 0))).reshape(-1, 4, rows.shape[1]).mean(1)
    start, *sources = np.split(pooled, 1+len(bank), axis=1)
    hidden, summaries = stack(c, weights, 1, start, states, t//4, [sources], limits=limits)
    parts = []
    for j in range(c.books):
        logits = times(weights[f"prediction_{j}"], hidden) + weights[f"bias_{j}"]
        parts.append(logits @ weights[f"book_{j}"])
    previous = np.pad(np.concatenate([*parts, *summaries], 1), ((1, 0), (0, 0)))
    states[c.histories[1]] = previous[None, t//4:t//4+1]
    aligned = previous[np.arange(1, t+1)//4]
    concept, *prior = np.split(aligned, 1+len(summaries), axis=1)
    fusion = norm(encoded, weights["encoder_fusion"], single(c.norm_eps))
    fusion += weights["fusion_alpha"] * norm(concept, weights["repeated_fusion"], single(c.norm_eps))
    decoded, _ = stack(c, weights, 2, fusion, states, t, [bank, prior], concept, limits)
    return times(weights["head"], decoded[-1:] if last else decoded), states


def original_scores(original, tokens, pool, head):
    from .check_agreement import Matrix

    weights = {k: Matrix(k, w, pool, None) for k, w in original.weights.items()}
    for k, w in original.vectors.items():
        data = np.frombuffer(w.codes(0, w.shape[0]), "<f4")
        weights[k] = data.reshape(w.shape) if w.shape[0] > 1 or k.startswith("book_") else data
    class Table:
        def take(self, ids):
            return np.concatenate([original.weights["embed"].rows(int(token), 1) for token in ids])
    weights["embed"] = Table()
    if head is not None:
        weights["head"] = head
    return decode(original.config, weights, tokens)[0]


def prove(model, c, weights):
    from .sage_weights import layout

    made = {}
    for key, _, shape, how, _ in layout(c):
        if how in ("split", "matrix"):
            made[key] = simulate.StandIn(key, shape, .4)
        elif how == "keep":
            made[key] = simulate.random(key, shape) * (.4 / shape[-1]**.5)
        else:
            scale = .05 if key.endswith(("_post", "_output_norm")) else 1.
            made[key] = simulate.gain(key, weights.shapes[key][-1]) * scale
    def stand(tensor):
        if tensor.name.startswith(WEIGHT):
            x = made[tensor.name[len(WEIGHT):]]
            return x.reshape(tensor.shape) if isinstance(x, np.ndarray) else x

    worst = 0.
    for name in model.signature_names:
        if name == "decode":
            continue
        t = model.signature(name).inputs["input_pos"].shape[0]
        ids = np.random.default_rng(42).integers(c.vocab, size=min(c.cache, max(10, t+6)))
        # Both a prompt and a reply must finish a chunk with a previous one in the cache.
        calls = [(0, t, name), (7, min(t, 3), name), (len(ids)-1, 1, "decode"), (3, 1, "decode"), (7, 1, "decode")]
        for start, n, which in calls:
            before = decode(c, made, ids[:start], True)[1] if start else {}
            scores, states = decode(c, made, ids[:start+n], True)
            if which == "decode":
                states["logits"] = scores[None]
            gap = compare(model.signature(which), c, stand, ids[start:start+n], start, before, states)
            worst = max(worst, gap)
    return worst


def predictor_ports(program):
    """Follow the concept back to the pool, stopping before the encoder."""
    needed = {program.outputs["kv_cache_c_concept"]}
    for op in reversed(program.sub.operators):
        if needed.intersection(op.outputs) and program.inputs["kv_cache_c_pool"] not in op.inputs:
            needed.update(op.inputs)
    return {name for name, i in program.inputs.items() if i in needed}


def live(c, name, data, end, predictors=()):
    if not name.startswith(("kv_cache_k_", "kv_cache_v_")):
        return data
    if c is None:
        predictor = name in predictors
    else:
        i = int(name.split("_")[-1])
        predictor = c.depths[0] <= i < sum(c.depths[:2])
    stride = 4 if predictor else 1
    slots = slice(stride-1, end, stride)
    return data[:, :, slots] if "_k_" in name else data[..., slots]


def compare(call, c, stand, ids, start, before, expected):
    """Expand one cache at a time. Only the fourth slots of predictor layers are ever read."""
    from .hybrid_proof import inputs

    def supply(port):
        data = np.zeros(port.shape)
        if start:
            live(c, port.name, data, start)[:] = before[port.name]
        return data

    cache = {p.name: lambda p=p: supply(p) for p in call.graph.inputs if p.name.startswith("kv_cache_")}
    given = inputs(call, ids, start, cache)
    args = [cache.get(p.name, x) for p, x in zip(call.graph.inputs, given)]
    ports = {p: key for key, p in call.outputs.items()}
    if set(expected) != set(call.outputs) or cache.keys() != expected.keys() - {"logits"}:
        raise Refused(f"Check the Sage-NCP state ports of {call.name}.")
    worst = 0.

    def check(port, data):
        nonlocal worst
        if port not in ports:
            return
        key = ports[port]
        want = expected.pop(key)
        actual = live(c, key, data, start + len(ids))
        gap = difference(actual, want) if want.size else float(actual.size != 0)
        if not gap <= LIMIT:
            raise Differs(f"{call.name} differs from the plain Sage-NCP decoder at {key} by {gap:.4g}.", gap)
        worst = max(worst, gap)

    simulate.run(call.graph, args, stand, watch=check, keep=False)
    if expected:
        raise Refused(f"{call.name} did not return {min(expected)}.")
    return worst


def check_counts(program, made, threads):
    """Layers between the two extra histories advance only at chunk ends."""
    from .check_file import TYPE
    from .check_kernels import Disagree, _computed, _numbers

    predictor, wanted = False, []
    for op in program.sub.operators:
        name = program.graph.name(op)
        if name == "odml.short_conv_step":
            if len(op.inputs) != 4 or program.sub.tensors[op.inputs[3]].type != TYPE.INT32:
                raise Disagree("a Sage-NCP convolution needs an integer token count")
            wanted.append((int(op.inputs[3]), predictor, 0))
            if op.inputs[1] == program.inputs["kv_cache_c_pool"]:
                predictor = True
            if op.inputs[1] == program.inputs["kv_cache_c_concept"]:
                predictor = False
        if name == "odml.gated_delta_block":
            if len(op.inputs) != 7:
                raise Disagree("a Sage-NCP delta block needs a token mask")
            wanted.append((int(op.inputs[6]), predictor, int(program.sub.tensors[op.inputs[0]].shape[1])))
    for start in range(min(4, program.slots-program.count+1)):
        for real in _numbers(program.count):
            got = _computed(program, made, sorted({x for x, _, _ in wanted}), start, threads, real)
            for x, chunks, rows in wanted:
                n = (start+real)//4 if chunks else real
                if not np.array_equal(got[x].ravel(), np.arange(rows) < n if rows else [n]):
                    raise Disagree("a Sage-NCP state advances on the wrong tokens")


def check_written(file, original, found, programs, threads):
    """Read the rounded matrices a few rows at a time, as the graph does."""
    from concurrent.futures import ThreadPoolExecutor
    from .check_limits import Limits, compare_limits
    from .check_agreement import Matrix
    from .check_text import ordinary_tokens
    from .hybrid_proof import probes, unpack
    from .pass_checks import products
    from .reading import numbers_of

    c = original.config
    ids = probes(c, None, 16)
    text = ordinary_tokens(file, 8)
    ids[:len(text)] = text
    if missing := original.weights.keys() - products(file.decoder).keys():
        raise Refused(f"The Sage-NCP decoder lacks the product for {min(missing)}.")

    class Rows:
        def __init__(self, name):
            self.name, self.shape = name, found[name].shape

        def rows(self, start, count):
            return numbers_of(found[self.name], start, count)

        def take(self, ids):
            return np.concatenate([self.rows(int(i), 1) for i in ids])

    lowest = []
    with ThreadPoolExecutor(threads) as pool:
        weights = {k: Matrix(k, Rows(k), pool, None) for k in original.weights}
        weights["embed"] = Rows("embed")
        weights.update({k: unpack(found[k]) for k in original.vectors})
        expected = decode(c, weights, ids, limits=lowest)
    limits = Limits(lambda at: ("ordinary" if at < len(text) else "random", int(ids[at])), programs["decode"])
    logits, control = trials(programs, threads, ids, limits, c, expected)
    yield "logits", logits
    yield "control", control
    line = compare_limits(Limits(None, programs["decode"]), limits)
    if lowest and not limits.lowest:  # Sage uses two products, without a fused attention kernel.
        line = line._replace(sentence=f"{line.sentence}. The lowest winning score was {min(lowest):.4g}.",
                             details={"lowest_score": min(lowest)})
    yield "limits", line


def trials(programs, threads, ids, limits, c=None, expected=None, old=None):
    """Finish the second chunk once in prefill and once in decode."""
    from itertools import zip_longest
    from .check_file import Line
    from .check_logits import Broken, LIMIT, Question, Text, _gap, ask
    from .pass_checks import products

    class Passage(Text):
        def port(self, question, name):
            if name in self.cache:
                return self.cache[name]
            return super().port(question, name)

    def keep(question, key, before, after):
        if not question.wrong:
            question.rows[key] = after

    def read(programs, name, prefix, control, whole):
        text = Passage(ids)
        at, scores, error = 0, [], 0.
        while at < len(ids):
            p = programs[name if at < prefix else "decode"]
            n = min(p.count, 8, prefix-at) if at < prefix else 1
            q = Question(p, at, p.count, filled=n)
            questions, wrong = [q], None
            if control and at+n == len(ids):
                questions.append(Question(p, at, wrong=True))
                wrong = products(p.graph)["head"].identity
            ask(questions, text, threads, keep, wrong, limits.look if programs is not old else None)
            at += n
            text.cache = q.rows
            if p.signature == "decode":
                scores.append(q.answers["logits"])
            if wrong is not None:
                error = _gap(scores[-1], questions[-1].answers["logits"])
        if whole:
            return scores, text.cache, error
        predictors = predictor_ports(programs["decode"]) if c is None else ()
        return scores, {k: live(c, k, v, at, predictors) for k, v in text.cache.items()}, error

    def prompts(side):
        names = side.keys() - {"decode", "last"}
        if not names:
            raise Refused("The Sage-NCP check needs a prompt graph.")
        return sorted(names, key=lambda name: side[name].count)

    new = prompts(programs)
    before = prompts(old) if old else new

    def replays():
        for name, previous in zip_longest(new, before):
            name, previous = name or new[-1], previous or before[-1]
            a, b = programs[name], (old or programs)[previous]
            whole = old is not None and a.count == b.count and a.slots == b.slots
            yield name, previous, 9 if max(a.count, b.count) <= 4 else 14, whole
            yield name, previous, 4, whole

    worst, bent, where = -1., 0., ""
    for name, previous, prefix, whole in replays():
        try:
            if old:
                scores, states, _ = read(old, previous, prefix, False, whole)
            else:
                scores, states = expected
                scores = scores[prefix:]
            got, cache, error = read(programs, name, prefix, not bent, whole)
        except Broken as e:
            raise Refused(str(e)) from e
        if cache.keys() != states.keys():
            raise Refused(f"Check the Sage-NCP state ports of {name}.")
        gaps = {f"logits after {n} tokens": _gap(a, b) for n, (a, b) in enumerate(zip(scores, got, strict=True), prefix+1)}
        for key, want in states.items():
            actual = cache[key]
            gaps[key] = _gap(want, actual) if want.shape == actual.shape else np.inf
        key = max(gaps, key=gaps.get)
        if gaps[key] > worst:
            worst, where = gaps[key], f"{name}, {key}"
        bent = max(bent, error)
    logits = Line(worst <= LIMIT, f"Prefill then single tokens, largest relative difference {worst:.3g} at {where}, limit {LIMIT:g}.",
                  {"largest_difference": worst, "limit": LIMIT, "position_range": [0, len(ids)-1]})
    control = Line(bent > LIMIT, f"Changing alternate output rows moved the logits by {bent:.3g}.", {"largest_difference": bent})
    return logits, control
