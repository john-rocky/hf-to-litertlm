"""Whether a kernel for odml.gated_delta_block computes what the operators in its body do.

The kernels of LiteRT for this composite (ml_drift_delegate/delegate/composite/gated_delta_update_kernel.cc for a GPU,
tflite/delegates/ynnpack/gated_delta.cc for a CPU) take one layer of linear attention as a whole, from the attributes and the inputs,
and never read the body. `kernel` is their definition. It is compared with the body on random numbers, in 64 bits, and what their
parser demands of the sizes is checked first."""
import numpy as np
from flatbuffers import flexbuffers

from .errors import Refused
from .simulate import COMPUTE, number_type, reduce

NAME = "odml.gated_delta_block"
UPDATE = "custom operator gated_delta_update"
KEY_WIDTH, VALUE_WIDTHS = 128, range(16, 129, 16)  # the only ones that the parser takes
ATTRIBUTES = {"eps", "norm_eps", "mode"}  # another name is ignored by the parser, without a word
GAP = 3e-6  # of the largest number of a head. All is computed in 64 bits, but a_log is the logarithm of a constant, both held in 32
OPERATORS = COMPUTE | {"REDUCE_MAX": reduce(np.max), "SELECT": COMPUTE["SELECT_V2"]}
PLAIN = {"mode": 0, "state_dtype": "float32"}  # token by token, with a state in 32 bits
KNOWN = set()  # the kinds of layers that were computed with a full prompt
ROOM = 25  # how far above dt_bias the decay is tried; in the files on Hugging Face the product in front of it has a spread of 3.4 at most


def check(folded):
    """Raises Refused where the kernel would refuse the operator, or compute something else than its body."""
    body, a = folded.body, folded.attributes
    if set(a) != ATTRIBUTES or a["mode"] != 0 or not all(isinstance(a[n], float) and a[n] > 0 for n in ("eps", "norm_eps")):
        raise wrong(f"its attributes are {dict(a)}, and this tool knows eps and norm_eps above zero with mode 0")
    heads = sizes([list(t.shape) for t in body.inputs], [list(t.shape) for t in body.outputs])
    if any(t.type != "FLOAT32" for t in (*body.inputs, *body.outputs)):
        raise wrong("an input or a result is not made of 32-bit numbers")
    if any(folded.constants[i] is None for i in (2, 3, 4)) or any(folded.constants[i] is not None for i in (0, 1, 5)):
        raise wrong("a_log, dt_bias and the gains have to be constants, and nothing else")
    if set(folded.unread) - {2, 3, 4}:  # the constants may stand in the body in another form; the comparison sees that
        raise wrong(f"its body does not read the input {min(set(folded.unread) - {2, 3, 4})}")
    if len(body.inputs) == 7 and not folded.truth(6):
        raise wrong("its mask may hold other numbers than 0 and 1")
    for raw in folded.options:
        a_token = flexbuffers.Loads(raw) if raw else {}
        if not a_token.items() <= PLAIN.items():
            raise wrong(f"{UPDATE} in its body has the options {a_token}")
    kind = str(([o.kind for o in body.operators], [t.shape for t in body.inputs], a))
    for real, seed in runs(body.inputs[0].shape[1], kind in KNOWN):
        x = numbers(folded, heads, real, seed)
        for name, have, want in zip(("result", "new state"), compute(body, x), kernel(a, *x), strict=True):
            have, want = (y.reshape(y.shape[1] if y.ndim == 3 else 1, heads[1], -1) for y in (have, want))
            if not (np.abs(have - want).max(-1) <= GAP * np.abs(want).max(-1)).all():  # head by head, and for a result token by token
                raise wrong(f"its body and its kernel disagree about the {name}")
    KNOWN.add(kind)


def runs(tokens, known):
    """[(how many tokens are real ones, seed)]. A long prompt is computed in full for the first layer of a kind. The others differ in their
    constants only, which a few tokens show as well."""
    if tokens <= 16:
        return [(real, seed) for seed in range(3) for real in {tokens, (tokens + 1) // 2}]
    return [(5, 0)] if known else [(5, 0), (tokens, 1), (tokens // 2, 2)]


def wrong(why):
    return Refused(f"A kernel for {NAME} would not compute what the operators in its place did: {why}.")


def sizes(ins, outs):
    """What the parser demands. Returns (heads of k, heads of v)."""
    if len(ins) not in (6, 7) or len(outs) != 2 or len(ins[0]) != 3 or len(ins[5]) != 4:
        raise wrong("the number of its inputs, results or axes")
    (one, tokens, joined), (_, heads, key, value) = ins[0], ins[5]
    keys = joined - heads * value
    if key != KEY_WIDTH or value not in VALUE_WIDTHS or keys <= 0 or keys % (2 * key) or heads % (keys // (2 * key)):
        raise wrong(f"the sizes of its heads, {heads} of {key} and {value} numbers")
    fits = [[1, tokens, joined], [1, tokens, heads * value + 2 * heads], [heads], [heads], [value], [1, heads, key, value]]
    if one != 1 or ins[:6] != fits or outs != [[1, tokens, heads * value], [1, heads, key, value]]:
        raise wrong("the sizes of its inputs or results")
    if len(ins) == 7 and ins[6] not in ([1, tokens], [1, tokens, 1]):
        raise wrong("its mask does not have one number for each token")
    return keys // (2 * key), heads


def numbers(folded, heads, real, seed):
    """Values for all inputs. Those in front of the sigmoid and the decay reach both ends, and lie where the product that makes them puts them;
    the q and k of some heads are close to zero, so that the small number under their root counts too."""
    random = np.random.default_rng(seed)
    x = [random.standard_normal(t.shape) if c is None else c.astype("f8") for t, c in zip(folded.body.inputs, folded.constants)]
    more = np.zeros(x[1].shape[2]) if folded.added(1) is None else folded.added(1).astype("f8")
    x[1] = x[1] * 3 + more
    size = np.where(random.random(x[0].shape[2] // 16) < 0.2, 1e-4, 1.0)
    x[0] = x[0] * np.repeat(size, 16)
    if seed == 0:  # whole heads
        x[0][..., : KEY_WIDTH] *= 1e-4
        x[0][..., KEY_WIDTH * heads[0] : KEY_WIDTH * (heads[0] + 1)] *= 1e-4
        x[1][0, 0, -heads[1] :] = more[-heads[1] :] + ROOM  # the decay of one token, as far as it is tried
    if len(x) == 7:
        x[6] = (np.arange(x[6].size) < real).astype("f8").reshape(x[6].shape)
    return x


def kernel(a, joined, zba, a_log, dt_bias, gain, state, mask=None):
    """The definition: for each head of v, a matrix that forgets, takes in k and v, and is asked with q; then a norm and a gate."""
    _, heads, key, value = state.shape
    keys = (joined.shape[2] - heads * value) // 2
    q, k, v = np.split(joined[0], [keys, 2 * keys], axis=1)
    z, b, forget = np.split(zba[0], [heads * value, heads * value + heads], axis=1)
    m = np.ones(len(q)) if mask is None else mask.reshape(-1)
    q, k = ((x := y.reshape(len(y), -1, key)) / np.sqrt((x * x).sum(-1, keepdims=True) + a["eps"]) for y in (q * m[:, None], k))
    q, k = (np.repeat(y, heads // y.shape[1], axis=1) for y in (q / key**0.5, k))
    take = m[:, None] / (1 + np.exp(-b))
    keep = np.exp(-np.exp(a_log) * np.logaddexp(0, forget + dt_bias) * m[:, None])
    y, state = update(q, k, v.reshape(len(v), heads, value), take, keep, state[0])
    y = y / np.sqrt((y * y).mean(-1, keepdims=True) + a["norm_eps"]) * gain
    return [(y.reshape(z.shape) * z / (1 + np.exp(-z)))[None], state[None]]


def update(q, k, v, take, keep, state):
    """The recurrence, token by token, with all inputs as [tokens, heads, ...] and state [heads, numbers of k, numbers of v]."""
    out, s = np.zeros_like(v), state.copy()
    # Each head has its own matrix. Keep about half a megabyte of them hot
    # across a long prompt, instead of reading several megabytes per token.
    heads = max(1, (1 << 19) // state[0].nbytes) if len(q) > 16 else len(state)
    for i in range(0, len(state), heads):
        group = slice(i, i + heads)
        _update(q[:, group], k[:, group], v[:, group], take[:, group], keep[:, group], s[group], out[:, group])
    return out, s


def _update(q, k, v, take, keep, s, out):
    change = np.empty_like(s, dtype=np.result_type(k, v, take, s))
    # Find the empty rows for the whole group at once. The decisions still
    # apply to one token at a time, including a partly masked group of heads.
    fade = (keep != 1).any(axis=tuple(range(1, keep.ndim)))
    write = take.any(axis=1)
    read = q.any(axis=(1, 2))
    for t in range(len(q)):
        if fade[t]:
            s *= keep[t].reshape(len(s), -1, 1)
        if write[t]:
            new = (v[t] - (k[t][:, None] @ s)[:, 0]) * take[t][:, None]
            # One outer product per head, without a reduction or a change in rounding.
            np.einsum("hi,hj->hij", k[t], new, out=change)
            s += change
        if read[t]:
            out[t] = (q[t][:, None] @ s)[:, 0]


def custom_update(o, q, k, v, take, decay, state, count=None):
    """The same recurrence as an operator of its own: [1, heads, tokens, ...] and the logarithm of what is kept."""
    heads, tokens = v.shape[1:3]
    rows = tokens if count is None else int(np.clip(count.reshape(-1)[0], 0, tokens))
    turned = [np.repeat(x[0], heads // x.shape[1], axis=0).swapaxes(0, 1)[:rows] for x in (q, k, v)]
    gates = [x.reshape(heads, tokens).T[:rows] for x in (take, np.exp(decay))]
    y = np.zeros((tokens, heads, v.shape[3]), dtype=v.dtype)
    if rows:
        y[:rows], state = (lambda y, s: (y, s[None]))(*update(*turned, *gates, state[0]))
    return [y.swapaxes(0, 1)[None], state]


def compute(graph, inputs, inside=False, operators=OPERATORS):
    """Runs the body of a composite in 64 bits. `inside` is one in the body of another."""
    values = {id(t): x for t, x in zip(graph.inputs, inputs, strict=True)}

    def value(t):
        if id(t) not in values:
            values[id(t)] = t.values().astype(number_type(t))
        return values[id(t)]

    for o in graph.operators:
        x = [value(t) for t in o.inputs]
        if o.body is not None:
            out = compute(graph.model.graph(o.body), x, True, operators)
        elif o.kind == UPDATE and not inside:
            out = custom_update(o, *x)
        elif o.kind in operators:
            out = operators[o.kind](o, *x)
        else:
            raise Refused(f"The body of a composite holds {o.kind}, and this tool does not know what that computes.")
        for t, y in zip(o.outputs, out if isinstance(out, list | tuple) else [out], strict=True):
            values[id(t)] = y
    return [value(t) for t in graph.outputs]
