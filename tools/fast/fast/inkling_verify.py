"""Prove a stream of speculative calls, including a cut in the middle of a block."""
from dataclasses import replace
from math import prod

import numpy as np

from . import progress, prove_drafts
from .container import Source
from .drafter_weights import DIGIT
from .errors import Differs, Refused
from .graph import WEIGHT, single
from .inkling_proof import stand_ins
from .inkling_reference import Decoder
from .inkling_weights import layout, shapes
from .old_graph import Model
from .prove import difference
from .prove_new import stand_in_by_name
from .prove_states import Memory
from .simulate import run


def filter_step(attrs, x, state, weight, *extra):
    """Run a four-tap state update for the range check, including the dynamic variant."""
    heads = attrs["num_heads"]
    t, width = x.shape[1:]
    if (attrs["conv_L_cache"] != 4 or attrs["is_gated"] or not attrs["channels_last"]
            or state.shape != (1, 3, width) or weight.shape != (1, 4, width)):
        raise Refused("Check the shape and settings of the four-tap Inkling convolution.")
    rows = np.concatenate([state, x], 1)
    if heads:
        change, *extra = extra
        scale = np.repeat(change.reshape(1, t, heads, 4), width // heads, axis=2)
        y = sum((weight[:, j] + scale[..., j]) * rows[:, 3-j:3-j+t] for j in range(4))
    else:
        y = sum(weight[:, j] * rows[:, j:j+t] for j in range(4))
    n = int(extra[0].item()) if extra else t
    return (x + y) * attrs["residual_scale"], rows[:, n:n+3]


def sizes(c):
    small, matrices = layout(c)
    return {name: (1, prod(shape)) if name in small else shape for name, shape in shapes(c).items()
            if name in small or name in matrices}


def prove(graph, c, d, drafts, beside):
    model = Model(Source(graph))
    c = replace(c, norm_eps=single(c.norm_eps), q_scale=single(c.q_scale), clip=single(c.clip), rel_clip=single(c.rel_clip))
    weight, target = stand_ins(c, beside)
    beside.made.update({k: weight(k) for k in ("head", "embed", "embed_norm")})
    draft = stand_in_by_name(beside)
    plain = prove_drafts.Plainly(d, drafts, beside)
    rng = np.random.default_rng(42)
    previous, text, worst = {}, [], 0.

    def substitute(t):
        return draft(t) if t.name.startswith(WEIGHT + "d") else target(t)

    def same(what, a, b):
        nonlocal worst
        gap = difference(a, b)
        if not gap <= 1e-5:
            raise Differs(f"Inkling disagrees with the plain decoder and DFlash 2 in {what} by {gap:.3g}.", gap)
        worst = max(worst, gap)

    def trial(name, n, take):
        nonlocal previous
        start = len(text)
        progress.part(f"{name} at {start}")
        s = model.signature(name)
        Memory({}).check(s)
        t = s.inputs["input_pos"].shape[0]
        ids = rng.integers(0, c.output, n).tolist()
        end = start + n
        mask = np.arange(c.cache) <= np.arange(start, end)[:, None]
        given = dict(tokens=np.pad(ids, (0, t-n)), input_pos=np.pad(np.arange(start, end), (0, t-n)),
                     mask=np.pad(mask, ((0, t-n), (0, 0))), param_tensor=np.array([start, end, end, 0, 0, 0, 0]))
        # Re-read the accepted prefix, never using a cache from the graph.
        taps = {}
        decoder = Decoder(c, weight, keep_all=True)
        scores = decoder.run(text + ids, tap=taps.__setitem__)[start:]
        ports = {x: key for key, x in s.outputs.items()}
        found, states = {}, {}

        def supply(key, port):
            if key in given:
                return given[key].reshape(port.shape)
            if key.startswith("kv_cache_c_"):
                return previous[key] if previous else np.zeros(port.shape)

            def expand():
                x = np.zeros(port.shape)
                if previous:
                    view = x.swapaxes(2, 3) if key.startswith("kv_cache_v_") else x
                    view[:, :, :previous[key].shape[2]] = previous[key]
                return x
            return expand

        def watch(port, data):
            if port.name == "candidates" or port.name.startswith("fit "):
                found[port.name] = data
            if port not in ports:
                return
            key = ports[port]
            if key.startswith(("kv_cache_k_", "kv_cache_v_")):
                _, _, kind, visit = key.split("_")
                view = data.swapaxes(2, 3) if kind == "v" else data
                states[key] = view[:, :, :end].copy()
                if int(visit) < c.draft_start:
                    expected = decoder.cache[int(visit), kind + "_cache"]
                    same(key, states[key], expected.swapaxes(0, 1)[None])
            elif key.startswith("kv_cache_c_"):
                states[key] = data.copy()
            else:
                found[key] = data

        arrays = {port: supply(k, port) for k, port in s.inputs.items()}
        run(s.graph, [arrays[x] for x in s.graph.inputs], substitute, watch=watch, keep=False)
        previous = states
        if name in ("decode", "verify"):
            same(name, found["logits"], scores[None])
        if name == "verify":
            # The graph predicts a greedy cut. A non-greedy sampler can accept
            # a different prefix, which the following call must respect.
            best = scores.argmax(1)
            kept = next((i for i in range(drafts) if ids[i+1] != best[i]), drafts)
            context = np.concatenate([taps[j] for j in d.taps], axis=1)
            _, words = plain(context[:start + kept + 1], best[kept])
            for i, (indices, _, corrected) in enumerate(plain.choices):
                same(f"candidates {i}", found["candidates"][0, i], indices)
                same(f"draft {i}", found[f"fit {i}"].ravel(), corrected)
            digits = found["activations"][0, :, :2*drafts]
            proposed = DIGIT * digits[:, ::2] + digits[:, 1::2]
            if not np.all(proposed == words):
                raise Differs("The verification graph proposes different tokens from DFlash 2.", 1.)
        text.extend(ids[:take])

    prompts = [k for k in model.signature_names if k.startswith("prefill_")]
    for name in prompts:
        n = min(model.signature(name).inputs["input_pos"].shape[0], 4)
        previous, text = {}, []
        trial(name, n, n)
    w = drafts + 1
    trial("verify", w, max(1, w // 2))
    trial("verify", w, w)
    trial("decode", 1, 1)
    return worst
