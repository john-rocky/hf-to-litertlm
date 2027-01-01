"""Exercise the serialized signatures and compare every state at every visit."""
from dataclasses import replace

import numpy as np

from . import progress
from .container import Source
from .errors import Differs, Refused
from .graph import WEIGHT, single
from .inkling_reference import Decoder
from .inkling_graph import query_scale, tap_order
from .inkling_weights import layout
from .moe import Projection
from .old_graph import Model
from .pack import JOINED
from .prove import difference
from .simulate import StandIn, Stacked, gain, random, run


class Experts:
    """The same low-rank weights as the graph, applied to the plain decoder's chosen ids."""
    def __init__(self, name, n, rows, width, block):
        self.codes = Projection(name + "_codes", (rows, n, 1, width))
        self.scales = gain(name + "_scales", (n, width // (block or width))) * .4

    def project(self, rows, ids):
        return self.codes.apply(rows, ids, self.scales)


def stand_ins(c, weights):
    small, matrices = layout(c)
    made = {}
    for key, shape in weights.shapes.items():
        role = key.rpartition(".")[2]
        if key in small:
            numbers = random(key, np.prod(shape))
            if role.endswith(("norm", "_scale")):
                made[key] = 1. + .15 * numbers
            else:
                made[key] = .15 * numbers
        elif key in matrices:
            size = .15 if role.endswith(("_down", "_forget", "_gain", "_dynamic")) else .5
            made[key] = StandIn(key, shape, size)
    m = c.mixture
    for i in range(c.layers):
        for part, rows, width in (("up", c.ffn, c.hidden), ("gate", c.ffn, c.hidden), ("down", c.hidden, c.ffn)):
            name = f"{i}.expert_{part}"
            bank = Experts(name, m.experts, rows, width, m.block_for(i))
            made[name], made[name + "_codes"], made[name + "_scales"] = bank, bank.codes, bank.scales

    def stand(tensor):
        if not tensor.name.startswith(WEIGHT):
            return None
        name = tensor.name[len(WEIGHT):]
        layer, _, role = name.rpartition(".")
        if name not in made and role in JOINED:
            parts = [made[f"{layer}.{r}"] for r in JOINED[role]]
            return Stacked([(part, 0, part.shape[0]) for part in parts])
        value = made[name]
        if isinstance(value, np.ndarray) and not role.endswith("_scales"):
            return tap_order(name, value).reshape(tensor.shape) * query_scale(c, name)
        return value

    return made.__getitem__, stand


def prove(graph, c, weights):
    model = Model(Source(graph))
    c = replace(c, norm_eps=single(c.norm_eps), q_scale=single(c.q_scale), clip=single(c.clip), rel_clip=single(c.rel_clip))
    weight, stand = stand_ins(c, weights)
    worst = 0.

    def trial(name, plain, n):
        nonlocal worst
        progress.part(name)
        call = model.signature(name)
        t, start = call.inputs["input_pos"].shape[0], plain.position
        ids = np.random.default_rng(42+start).integers(0, c.output, n)
        if n > 1:
            ids[n//2] = 0
        end = start + n
        mask = np.arange(c.cache) <= np.arange(start, end)[:, None]
        # The first prefill can include the token held back for decode in its end.
        limit = end + (not start and n < t)
        given = dict(tokens=np.pad(ids, (0, t-n)), input_pos=np.pad(np.arange(start, end), (0, t-n)),
                     mask=np.pad(mask, ((0, t-n), (0, 0))), param_tensor=np.array([start, limit, limit, 0, 0, 0, 0]))
        expected, old = {}, plain.cache.copy()
        scores = plain.run(ids, logits=name == "decode")
        if scores is not None:
            expected["logits"] = scores[None]

        # A long context can take several GB. Expand one visit's histories at a time.
        def history(key, shape, states, at):
            _, _, kind, visit, *index = key.split("_")
            if not at:
                return np.zeros(shape)
            if kind == "c":
                part = ("k", "v", "attn", "mlp")[int(index[0])]
                return states[int(visit), part][None]
            y = states[int(visit), kind + "_cache"]
            data = np.zeros(shape)
            if kind == "v":
                data = data.swapaxes(2, 3)
            data[0, :, :at] = y.swapaxes(0, 1)
            return data if kind == "k" else data.swapaxes(2, 3)

        def supply(k, port):
            if k in given:
                return given[k].reshape(port.shape)
            return lambda: history(k, port.shape, old, start)

        ports = {port: k for k, port in call.outputs.items()}
        arrays = {port: supply(k, port) for k, port in call.inputs.items()}
        pending = set(call.inputs) - given.keys() | set(expected)

        def check(port, data):
            nonlocal worst
            if port not in ports:
                return
            key = ports[port]
            pending.remove(key)
            if key in expected:
                want = expected[key]
            elif key.startswith("kv_cache_c_"):
                want = history(key, port.shape, plain.cache, end)
            else:
                _, _, kind, visit = key.split("_")
                if kind == "v":
                    data = data.swapaxes(2, 3)
                want = plain.cache[int(visit), kind + "_cache"].swapaxes(0, 1)[None]
                if np.any(data[:, :, end:]) or not np.array_equal(data[:, :, :start], want[:, :, :start]):
                    raise Refused(f"{name} changes a slot outside the input in {key}.")
                data, want = data[:, :, start:end], want[:, :, start:end]
            gap = difference(data, want)
            if not gap <= 1e-5:
                raise Differs(f"{name} disagrees with the Inkling reference in {key} by {gap:.3g}.", gap)
            worst = max(worst, gap)

        run(call.graph, [arrays[p] for p in call.graph.inputs], stand, watch=check, keep=False)
        if pending:
            raise Refused(f"{name} did not return {min(pending)}.")

    prompts = {k: model.signature(k).inputs["input_pos"].shape[0] for k in model.signature_names if k != "decode"}
    for name, length in prompts.items():
        trial(name, Decoder(c, weight, keep_all=True), length)
    short = min((k for k in prompts if prompts[k] > 1), key=prompts.get, default=next(iter(prompts)))
    plain = Decoder(c, weight, keep_all=True)
    trial(short, plain, min(prompts[short], 3))
    trial(short, plain, 1)
    trial("decode", plain, 1)
    if plain.position == c.window and c.cache > plain.position:
        trial("decode", plain, 1)
    return worst
