"""Check every live verifier row, with unrelated padding and at the real cache boundary."""
from types import SimpleNamespace

import numpy as np

from .errors import Differs
from .prove import cache, difference
from .prove_new import stand_in_by_name
from .prove_states import Memory
from .reference import decoder
from .simulate import run


def trials(model, c, drafter, drafts, weights, limit):
    signature = model.signature("verify")
    width = drafts + 1
    # An unprimed pass also needs room for its first plain step.
    cases = [(11, n) for n in range(1, width)] + [(c.cache - width - extra, width) for extra in (1, 0)]
    worst = max(trial(signature, c, drafter, weights, at, live, limit) for at, live in cases)
    for kept in sorted({1, 2, width}):  # the input token and none, one or all of the drafts
        last = c.cache - width - kept
        for start in sorted({510, 511, last}):
            if 0 <= start <= last:
                worst = max(worst, trial(signature, c, drafter, weights, start, width, limit, kept))
    return worst


def rows(name, x):
    return x[0].swapaxes(1, 2) if name.startswith("kv_cache_v_") else x[0]


def continued(name, shape, updates):
    # Recreate the unchanged prefix on demand. Keeping every full cache would cost gigabytes.
    x = cache(name, shape)()
    if name in updates:
        at, part = updates[name]
        rows(name, x)[:, at:at + part.shape[1]] = part
    return x


def positions(at, live, width, slots):
    places = at + np.arange(width)
    mask = (np.arange(slots) <= places[:, None]) & (places[:, None] < at + live)
    places[live:] = 0
    return places, mask


def trial(s, c, drafter, weights, at, live, limit, kept=0, prior=None):
    w = s.inputs["tokens"].shape[-1]
    tokens = (np.arange(w) + 7) % c.vocab
    pos, mask = positions(at, live, w, c.cache)
    given = dict(tokens=tokens, input_pos=pos, mask=mask, param_tensor=np.array([at, at + live, at + live, 0, 0, 0, 0]))
    states = {}
    actual, plain, history = {}, {}, {}
    if prior:
        actual, plain, history = prior.written, prior.updates, prior.pending
        tokens[0] = prior.anchor
    for name, t in s.inputs.items():
        if name.startswith(("kv_cache_k_", "kv_cache_v_")):
            given[name] = lambda name=name, shape=t.shape: continued(name, shape, actual)
        elif name.startswith("kv_cache_"):
            states[name] = np.empty(t.shape)
        else:
            given[name] = given[name].reshape(t.shape)
    memory = Memory(states, looped=bool(c.parts))
    if prior:
        memory.values = prior.memory.values
    memory.check(s)
    given.update(states)
    inputs = {t: given[name] for name, t in s.inputs.items()}
    # The graph defers linear updates. Its two queues must contain the very
    # projections the plain decoder uses to advance the state on each live row.
    projected = {}

    def weight(name):
        matrix = weights(name)
        if not name.endswith((".vkq", ".ab") if c.parts else (".channels", ".z", ".b", ".a")):
            return matrix

        def times(x):
            projected[name] = matrix.times(x)
            return projected[name]

        return SimpleNamespace(times=times)

    def before(name):
        return rows(name, continued(name, s.inputs[name].shape, plain))

    expected, pending, updates, written = {}, {}, {}, {}
    state = history.copy()
    for i in c.conv_layers:
        if not prior:
            state[i] = tuple(cache(k, states[k].shape)()[0] * 0.01 for k in c.states(i))
        for key, value in zip(c.states(i), state[i]):
            expected[key] = value
            if not prior:
                memory.values[s.outputs[key].name] = value[None].copy()
    first = c.layers + drafter.config.layers
    if c.linear_heads:
        expected[f"kv_cache_c_{first}"] = np.array([[at // 512, at % 512, 1, 0]])

    def append(name, value, axis=0):
        expected[name] = np.concatenate([expected[name], value], axis) if name in expected else value

    def current(name):
        x = before(name)
        if name in expected:
            part = expected[name]
            x[:, at:at + part.shape[1]] = part
        return x

    # Generate exactly the requested number of matches, then force a rejection.
    # The second pass starts with the plain decoder's winner at that cut.
    for start in range(kept + 1):
        end = start + 1 if start < kept else live
        if start == end:
            break
        pos_now = pos[start:end]
        steps = decoder(c, weight, weights("embed").take(tokens[start:end]), pos_now, pos_now, mask[start:end],
                        lambda i, q: current(f"kv_cache_k_{i}"), lambda i: current(f"kv_cache_v_{i}"), history=state.get, proof=True, in_32_bits=bool(c.parts))
        queue = first + 1
        for i in range(c.layers):
            layer = next(steps)
            if i in c.conv_layers:
                if c.parts:
                    for number, role in enumerate(("vkq", "ab"), queue):
                        bias = f"{i}.{role}_bias"
                        append(f"kv_cache_c_{number}", projected[f"{i}.{role}"] + (weights(bias) if bias in weights.shapes else 0))
                else:
                    append(f"kv_cache_c_{queue}", projected[f"{i}.channels"])
                    append(f"kv_cache_c_{queue + 1}", np.concatenate([projected[f"{i}.{r}"] for r in "zba"], -1))
                queue += 2
                state[i] = layer[0][end - start:], layer[-1]
            elif layer:
                for part, value in zip("kv", layer):
                    key = f"kv_cache_{part}_{i}"
                    append(key, value, 1)
                    if end == kept:
                        updates[key] = at, expected[key]
        logits = next(steps)
        append("logits", logits)
        if end <= kept:
            anchor = int(logits[-1].argmax())
            if end == kept:
                pending = state.copy()
            if end < live:
                tokens[end] = (anchor + int(end == kept)) % c.vocab
    copied = None
    if drafter.kind == "copy":
        from .prove_copy import boundary

        copied = boundary(s, c, at, tokens, live, inputs, expected, prior.copied if prior else None)
        if kept:
            value_key = f"kv_cache_v_{c.layers}"
            updates[value_key] = at, expected[value_key][:, :kept]
    worst = 0.
    names = {t: k for k, t in s.outputs.items()}
    committed = {port for i in c.conv_layers for port in c.states(i)}

    def check(key, value, wanted):
        nonlocal worst
        far = difference(value, wanted)
        if not far <= limit:
            raise Differs(f"{key} differs in verify at position {at} with {live} live rows (difference {far:.2g}).", far)
        worst = max(worst, far)

    def watch(t, x):
        key = names.get(t)
        if key and key.startswith(("kv_cache_k_", "kv_cache_v_")):
            value = rows(key, x)
            if kept:
                written[key] = at, value[:, at:at + w + drafter.block].copy()
            if key not in expected:
                return
            if (prior or kept) and at:
                prefix = rows(key, inputs[s.inputs[key]]) if copied is not None and key == f"kv_cache_k_{c.layers}" else before(key)
                check(key, value[:, :at], prefix[:, :at])
            value = value[:, at:at + live]
        elif key in expected:
            value = x[0] if key in committed else x[0, :live]
        else:
            return
        check(key, value, expected.pop(key))

    run(s.graph, [inputs[t] for t in s.graph.inputs], stand_in_by_name(weights), kernels=memory.kernels, watch=watch, keep=False)
    if expected:
        raise Differs(f"verify did not return {next(iter(expected))}.", 1.)
    if kept:
        prior = SimpleNamespace(memory=memory, written=written, updates=updates, pending=pending, anchor=anchor, copied=copied)
        worst = max(worst, trial(s, c, drafter, weights, at + kept, w, limit, prior=prior))
    return worst
