"""NumPy inference from the page counters, head_cls scorer and sorted DASH prior."""
import numpy as np

from .errors import Refused
from .reference import norm, turn
from .simulate import Part


def router_steps(flow, c):
    """The extra nonlinear operations belong only to the index projections
    and their score branch, ending at the addition to the QK product."""
    starts = [s.outputs[0] for s in flow.steps if s.kind == "FULLY_CONNECTED"
              and flow.tensors[s.inputs[1]].name.endswith((".idx_q", ".idx_k"))]
    stop = {s.index for s in flow.steps if s.kind == "ADD" and any(
        x in flow.maker and flow.maker[x].kind == "BATCH_MATMUL" for x in s.inputs)}
    allowed = {"LESS", "REDUCE_MAX", "LOG", "MAXIMUM", "MINIMUM", "SELECT_V2"}
    steps = flow.forward(starts, stop)[0]
    found = {s.index for s in steps if s.kind in allowed or s.kind == "CAST" and flow.tensors[s.inputs[0]].type == "BOOL"}
    if "tokens" in flow.inputs:
        # A token comparison is allowed only for the configured response mark.
        for s in flow.readers[flow.inputs["tokens"]]:
            if s.kind == "EQUAL" and s.inputs[1] in flow.fixed and flow.values(s.inputs[1]).item() == c.page_id:
                found.add(s.index)
                stop = {r.index for r in flow.steps if r.kind in ("MUL", "FULLY_CONNECTED", "SOFTMAX")}
                found.update(r.index for r in flow.forward(s.outputs, stop)[0] if r.kind in
                             ("CAST", "GREATER", "ARG_MAX", "LOGICAL_AND", "SELECT_V2"))
    for s in flow.steps:
        if s.kind == "SELECT_V2":
            name = flow.outputs.get(s.outputs[0], "")
            if name == "logits" and flow.number(s.inputs[2]) == -np.inf:
                found.add(s.index)
            if name.startswith("kv_cache_") and s.inputs[2] == flow.inputs[name]:
                found.add(s.index)  # padded cache update keeps the old row outside the live range
    return found


def checked_scores(got, wanted):
    """Check suppressed tokens exactly and keep them out of the relative error."""
    masked = np.isneginf(wanted)
    if not np.array_equal(np.isneginf(got), masked):
        raise Refused("Check which scores the page count guard suppresses.")
    return np.where(masked, 0., got), np.where(masked, 0., wanted)


def coordinates(positions, width, answer=None):
    """Count rows separately for each page, up to and after the last image."""
    # Synthetic cache trials can start before the picture would fit.
    if answer is not None and answer < 275:
        positions = positions + (275-answer)
        answer = 275
    indices = np.arange(positions[-1]+1)
    marks = indices == 1
    if answer is not None:
        marks |= indices == answer
    count = marks.cumsum()
    page = np.where(indices <= 274, count, count-1)
    page[0] = 0
    run = np.eye(2, dtype=int)[page].cumsum(0)
    tok = run[indices, page]-1
    pairs = width//2-1
    frequencies = 1 / 10000.**(np.arange(pairs)/pairs)
    angles = np.c_[tok[positions, None]*frequencies, page[positions] % 2]
    return tuple(f(angles).astype("f4").astype("f8") for f in (np.cos, np.sin))


def check_marker(signature, c):
    """Read both rows that multiply the marker cache, including every masked suffix."""
    values = signature.outputs.get(c.place_ports[1])
    if values is None or values.shape != (1, 1, 4, c.cache):
        raise Refused("Check the size of the page marker cache.")
    tables = [op.inputs[0] for op in signature.graph.operators if op.kind == "odml.runtime_bmm" and op.inputs[1] is values]
    if len(tables) != 1:
        raise Refused("Check the product that reads the page marker cache.")
    lookup = Part(signature, tables)
    if set(lookup.ports) != {"input_pos"}:
        raise Refused("Use only the current position to select the page marker coefficients.")
    expected = np.zeros((1, 1, 2, c.cache))
    for position in range(c.cache):
        expected[0, 0, :, position] = 1, position-256
        table, = lookup.values(input_pos=np.array([position]))
        if not np.array_equal(table, expected):
            raise Refused(f"Check the page marker coefficients at position {position}.")


def check_tables(model, c):
    check_marker(model.signature("decode"), c)

    prompt = coordinates(np.arange(c.cache), c.head_dim)
    answer = coordinates(275+np.arange(c.cache), c.head_dim, 275)
    for name in model.signature_names:
        expected = np.hstack(prompt)
        if name == "decode":
            expected = np.vstack([expected, np.hstack(answer)])
        tables = [op.inputs[0] for op in model.signature(name).graph.operators if op.kind == "GATHER"
                  and op.inputs[0].place and len(op.inputs[0].shape) == 2]
        if len(tables) != 1 or not np.array_equal(tables[0].values(), expected):
            raise Refused(f"Check all page2d rotations in {name}.")


def prior(scores):
    """Sort and solve the quadratic on each successive prefix, as in entmax15."""
    x = (scores-scores.max(axis=-1, keepdims=True))/2
    sorted_x = np.sort(x, axis=-1)[..., ::-1]
    rank = np.arange(1, x.shape[-1]+1)
    mean = sorted_x.cumsum(-1)/rank
    squares = (sorted_x**2).cumsum(-1)/rank
    delta = (1-rank*(squares-mean**2))/rank
    thresholds = mean-np.sqrt(np.maximum(delta, 0))
    size = (thresholds <= sorted_x).sum(-1, keepdims=True)
    threshold = np.take_along_axis(thresholds, size-1, axis=-1)
    return np.maximum(x-threshold, 0)**2


def route(q, keys, cls, positions, slots, answer):
    d = q.shape[-1]
    scale = float(np.float32(1/np.sqrt(d)))
    blocks = keys.shape[-2]//32
    keys = keys[..., :32*blocks, :].reshape(*keys.shape[:-2], blocks, 32, d)
    score = np.clip((keys*cls).sum(-1)*scale, -1e4, 1e4)
    exp = np.exp(score-score.max(-1, keepdims=True))
    summary = ((exp/exp.sum(-1, keepdims=True))[..., None]*keys).sum(-2)
    raw = np.clip((q @ summary.swapaxes(-1, -2))*scale, -1e4, 1e4)
    remote = np.arange(blocks) <= (positions[:, None]//32 - 4)
    if answer is not None:
        image = np.arange(2, 275)//32
        same = np.isin(np.arange(blocks), image)
        remote &= (positions[:, None] < answer) | same
    scaled = raw*float(np.float32(128/np.sqrt(d)))
    masked = np.where(remote, scaled, -1e4)
    order = np.argsort(-masked, axis=-1)[..., :16]
    probabilities = prior(np.take_along_axis(masked, order, axis=-1))[..., :12]
    order = order[..., :12]
    valid = np.take_along_axis(np.broadcast_to(remote, masked.shape), order, axis=-1)
    logp = np.log(np.maximum(probabilities, float(np.float32(.0001))))
    mean = np.where(valid, logp, 0.).sum(-1, keepdims=True)/np.maximum(valid.sum(-1, keepdims=True), 1)
    bias = np.full((*raw.shape[:-1], blocks+1), -np.inf)
    np.put_along_axis(bias, order, np.where(valid, logp-mean, -np.inf), axis=-1)
    # The supplied mask already excludes future tokens in a causal call.
    return np.where(slots > positions[:, None]-128, 0., bias[..., slots//32])


def router(c, x, weight, layer, waves, positions, slots, stand, answer, previous):
    p = f"{layer}."
    def project(side):
        z = weight(p+"idx_"+side).times(x)
        gain = 1.+weight(p+"idx_"+side+"n")
        z = np.clip(norm(z, gain, float(np.float32(1e-6))), -1e4, 1e4)
        return turn(z, *waves)

    q, k = project("q"), project("k")
    if previous:
        keys = previous(layer)
    else:
        keys = np.zeros((*k.shape[:-2], c.cache, c.head_dim))
    keys[..., stand[slots], :] = k
    bias = route(q, keys, weight(p+"head_cls"), positions, stand, answer)
    return k, bias


def index_states(layer, rows):
    for side in "kv":
        yield f"kv_cache_{side}_idx_{layer}", rows[..., None, :, :]


class Trial:
    def __init__(self, c, slots, decode, tokens, previous):
        self.c, self.slots, self.decode = c, slots, decode
        self.previous = previous
        self.mark = decode and tokens is not None and tokens[0] == c.page_id
        self.count = int(self.previous is not None) + int(self.mark)
        self.start = slots[0] if self.mark else self.previous

    def before(self, name):
        rows = np.zeros((1, 1, self.c.cache, 4))
        if name == self.c.place_ports[0]:
            return rows
        if self.previous is not None:
            rows[0, 0, self.previous] = 1
        return rows.swapaxes(2, 3)

    def behind(self, name):
        rows = self.before(name)
        if self.decode and name == self.c.place_ports[1]:
            rows[0, 0, :, self.slots] = int(self.mark)
        return rows
