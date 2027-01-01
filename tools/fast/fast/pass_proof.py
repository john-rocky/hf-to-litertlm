"""Exercise the prompt signatures, including a partial prompt followed by one reply token."""
from dataclasses import replace

import numpy as np

from . import progress
from .container import Source
from .errors import Differs, Refused
from .graph import WEIGHT
from .old_graph import Model
from .pass_graph import fades
from .pass_reference import decoder
from .passes import FULL
from .prove import difference
from .simulate import StandIn, random, run


def stand_ins(weights):
    made = {}

    def weight(name):
        if name not in made:
            rows, cols = weights.shapes[name]
            role = name.rpartition(".")[2]
            if rows > 1 or role == "reduce":
                size = .05 if role in ("down", "out", "o") else .3
                made[name] = StandIn(name, (rows, cols), size)
            else:
                center = float(role.endswith("norm") or role in ("fade", "gate_gain", "control"))
                made[name] = center + .2 * random(name, cols)
        return made[name]

    return weight


def prompt_ids(random, vocab, count):
    """Include a live zero at both boundaries and among the words."""
    ids = random.integers(0, vocab, count)
    ids[[0, count // 2, -1]] = 0
    return ids


def prove(graph, c, weights):
    model = Model(Source(graph))
    c = replace(c, norm_eps=float(np.float32(c.norm_eps)), q_scale=float(np.float32(c.q_scale)))
    worst = 0.
    weight = stand_ins(weights)

    def stand(tensor):
        if tensor.name.startswith(WEIGHT):
            name = tensor.name[len(WEIGHT):]
            x = weight(name)
            if name.endswith(".fade"):
                return fades(x, tensor.shape)
            return x.reshape(tensor.shape) if isinstance(x, np.ndarray) else x

    def trial(name, start, n, previous):
        nonlocal worst
        progress.part(name)
        call = model.signature(name)
        t = call.inputs["input_pos"].shape[0]
        rng = np.random.default_rng(start)
        ids = rng.integers(0, c.vocab, n) if name == "decode" else prompt_ids(rng, c.vocab, n)
        slots = np.arange(start, start + n)
        mask = np.arange(c.cache) <= slots[:, None]
        padded = np.pad(ids, (0, t-n), constant_values=c.vocab - 1 if start else 0)
        given = dict(tokens=padded, mask=np.pad(mask, ((0, t-n), (0, 0))), input_pos=start + np.arange(t),
                     param_tensor=np.array([start, start+n, start+n, 0, 0, 0, 0]))
        arrays = {}
        for key, port in call.inputs.items():
            arrays[port] = given[key].reshape(port.shape) if key in given else previous.get(key, lambda s=port.shape: np.zeros(s))

        def cached(key):
            return previous[key][0].copy() if key in previous else np.zeros(call.inputs[key].shape[1:])

        def keys(j, q=None):
            x = cached(f"kv_cache_k_{j}")
            return x * c.kv_scales[j][0] if c.kv_scales else x

        def values(j):
            x = cached(f"kv_cache_v_{j}").swapaxes(1, 2)
            return x * c.kv_scales[j][1] if c.kv_scales else x

        def history(j):
            return tuple(cached(k) for k in c.states(j))

        expected = {}
        steps = decoder(c, weight, weight("embed").take(ids), slots, mask, keys, values, -np.inf, history, True, None, True)
        for j, i in enumerate(c.order):
            state = next(steps)
            if c.parts[i] == FULL:
                for kind, x in zip("kv", state):
                    expected[f"kv_cache_{kind}_{j}"] = x.copy()
            elif state:
                cn, sn = c.states(j)
                expected[cn], expected[sn] = state[0][-3:].copy(), state[2]
        if name == "decode":
            expected["logits"] = next(steps)
        ports = {v: k for k, v in call.outputs.items()}
        after = {}

        def check(port, data):
            nonlocal worst
            if port not in ports:
                return
            key, x = ports[port], data[0]
            if key.startswith(("kv_cache_k_", "kv_cache_v_")):
                values_first = key.startswith("kv_cache_v_")
                if values_first:
                    x = x.swapaxes(1, 2)
                if start:
                    prior = previous[key][0]
                    if values_first:
                        prior = prior.swapaxes(1, 2)
                if np.any(x[:, start+n:]) or start and not np.array_equal(x[:, :start], prior[:, :start]):
                    raise Refused(f"{name} changes a slot outside the prompt in {key}.")
                x = x[:, slots]
                if c.kv_scales:
                    x = x.astype("f8") * c.kv_scales[int(key.rsplit("_", 1)[1])][values_first]
            gap = difference(x, expected.pop(key))
            if not gap <= 3e-6:
                raise Differs(f"{name} and the reference differ in {key} by {gap:.2g}.", gap)
            worst = max(worst, gap)
            if n < t or t == 1 and name != "decode":
                after[key] = data

        run(call.graph, [arrays[p] for p in call.graph.inputs], stand, watch=check, keep=False)
        if expected:
            raise Refused(f"{name} did not write {next(iter(expected))}.")
        return after

    lengths = [n for n in model.signature_names if n != "decode"]
    for name in lengths:
        trial(name, 0, model.signature(name).inputs["input_pos"].shape[0], {})
    size = lambda name: model.signature(name).inputs["input_pos"].shape[0]
    short = min((name for name in lengths if size(name) > 1), key=size, default=lengths[0])
    count = max(1, min(2, size(short) - 1))
    # A short continuation must keep the tail of this visit's previous convolution.
    previous = trial(short, 0, 1, {})
    if size(short) < c.cache:
        trial("decode", count + 1, 1, trial(short, 1, count, previous))
    else:
        trial("decode", 1, 1, previous)
    return worst
