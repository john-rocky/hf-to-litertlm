"""Check every live verifier row, with unrelated padding and at the real cache boundary."""
from threading import Event
from types import SimpleNamespace

import numpy as np

from . import cores, parallel, progress
from .errors import Differs
from .mamba_step import small_steps
from .prove import cache, difference
from .prove_new import stand_in_by_name
from .prove_states import Memory, after, items, matrices
from .prove_windows import draft_masks
from .reference import decoder
from .simulate import run


def trials(model, c, drafter, drafts, weights, limit, threads=1):
    signature = model.signature("verify")
    width = drafts + 1
    # An unprimed pass also needs room for its first plain step.
    cases = [(11, n, 0) for n in range(1, width)] + [(c.cache - width - extra, width, 0) for extra in (1, 0)]
    boundary = {1, 2, width}
    for kept in range(1, width + 1) if c.expert_layers else sorted(boundary):
        last = c.cache - width - kept
        # Test each cut at the cache end. Only three cuts need the digit boundary too.
        for start in sorted({510, 511, last}) if kept in boundary else (last,):
            if 0 <= start <= last:
                cases.append((start, width, kept))
    worst, ended = 0., Event()
    found = cores.several(cases, lambda case: trial(signature, c, drafter, weights, *case[:2], limit, case[2], ended=ended), at_once(signature, threads), ended.set)
    for n, far in enumerate(found, 1):
        progress.part(f"{n} of {len(cases)} positions of verify")
        worst = max(worst, far)
    return worst


def at_once(signature, threads):
    """How many passes to compare at the same time. Each holds up to ten caches of one layer and four times all states in 64 bits, and half of the free memory stays free."""
    states = sum(int(np.prod(t.shape)) for name, t in signature.inputs.items() if name.startswith("kv_cache_") and not name.startswith(("kv_cache_k_", "kv_cache_v_")))
    size = max((int(np.prod(t.shape)) for name, t in signature.inputs.items() if name.startswith(("kv_cache_k_", "kv_cache_v_"))), default=0)
    free = parallel.available()
    return max(1, min(threads, int((1 << 32 if free is None else free // 2) // max(80 * size + 32 * states, 1))))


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


def trial(s, c, drafter, weights, at, live, limit, kept=0, prior=None, ended=None):
    w = s.inputs["tokens"].shape[-1]
    tokens = (np.arange(w) + 7) % c.vocab
    pos, mask = positions(at, live, w, c.cache)
    given = dict(tokens=tokens, input_pos=pos, mask=mask, param_tensor=np.array([at, at + live, at + live, 0, 0, 0, 0]))
    states = {}
    actual, plain, history = {}, {}, {}
    if prior:
        actual, plain, history = prior.written, prior.updates, prior.pending
        tokens[0] = prior.anchor
    if c.places:
        # A previous picture ends before this pass. Old rows past the cut are dirty.
        shift = min(at // 2, 19) if not prior else prior.shift
        for key in c.place_ports:
            x = np.ones(s.inputs[key].shape)
            rows(key, x)[:, :at] = 0
            if at and key == c.place_ports[1]:
                rows(key, x)[0, 0, :2] = shift // 16 * 16, shift % 16
            if prior:
                start, part = actual[key]
                rows(key, x)[:, start:start + w] = part
            given[key] = x
    else:
        shift = 0
    for name, t in s.inputs.items():
        if name in c.place_ports:
            continue
        if name.startswith(("kv_cache_k_", "kv_cache_v_")):
            given[name] = lambda name=name, shape=t.shape: continued(name, shape, actual)
        elif name.startswith("kv_cache_"):
            states[name] = np.empty(t.shape)
        else:
            given[name] = given[name].reshape(t.shape)
    memory = Memory(states, alone=bool(c.parts or c.mamba_heads))
    if prior:
        memory.values = prior.memory.values
    memory.check(s)
    given.update(states)
    inputs = {t: given[name] for name, t in s.inputs.items()}
    # Linear and Mamba layers queue their projections. A short convolution queues
    # the actual rows that the plain decoder appends to its history.
    projected = {}
    queued = (".vkq", ".ab") if c.parts else (".channels", ".z", ".b", ".a", ".dt", ".mamba")

    def weight(name):
        matrix = weights(name)
        if not name.endswith(queued):
            return matrix

        def times(x):
            projected[name] = matrix.times(x)
            return projected[name]

        return SimpleNamespace(times=times)

    def before(name):
        return rows(name, continued(name, s.inputs[name].shape, plain))

    expected, pending, updates, written = {}, {}, {}, {}
    state = history.copy()

    def random_state(key):
        return cache(key, states[key].shape)()[0] * 0.01

    committed, queues = set(), set()
    for i in c.conv_layers:
        if not prior:
            state[i] = tuple(map(random_state, c.states(i))) if matrices(c) else random_state(f"kv_cache_c_{i}")
        for key, value in items(c, i, state[i]):
            committed.add(key)
            expected[key] = value
            if not prior:
                memory.values[s.outputs[key].name] = value[None].copy()
    first = c.draft_start + drafter.config.layers
    if c.conv_layers:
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
        steps = decoder(c, weight, weights("embed").take(tokens[start:end]), pos_now - shift, pos_now, mask[start:end],
                        lambda i, q: current(f"kv_cache_k_{i}"), lambda i: current(f"kv_cache_v_{i}"), history=state.get, proof=True, in_32_bits=bool(c.parts), small_steps=small_steps(c, s.graph))
        queue = first + 1
        for i in range(c.layers):
            layer = next(steps)
            if i in c.conv_layers:
                if c.mamba_heads:
                    width = c.mamba_heads * c.mamba_width
                    both = ([projected[f"{i}.channels"], projected[f"{i}.dt"]] if c.blocks
                            else np.split(projected[f"{i}.mamba"], [width, width + c.channels], axis=-1)[1:])
                    for key, value in zip((f"kv_cache_c_{queue}", f"kv_cache_c_{queue + 1}"), both):
                        queues.add(key)
                        append(key, value)
                elif not c.linear_heads:
                    key = f"kv_cache_c_{queue}"
                    queues.add(key)
                    append(key, layer[c.conv_length - 1:])
                elif c.parts:
                    for number, role in enumerate(("vkq", "ab"), queue):
                        bias = f"{i}.{role}_bias"
                        append(f"kv_cache_c_{number}", projected[f"{i}.{role}"] + (weights(bias) if bias in weights.shapes else 0))
                else:
                    append(f"kv_cache_c_{queue}", projected[f"{i}.channels"])
                    append(f"kv_cache_c_{queue + 1}", np.concatenate([projected[f"{i}.{r}"] for r in "zba"], -1))
                queue += 2 if matrices(c) else 1
                state[i] = after(c, layer, end - start)
            pair = layer[3] if c.parallel_attention else () if i in c.conv_layers else layer
            if pair:
                for part, value in zip("kv", pair):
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

    def check(key, value, wanted):
        nonlocal worst
        if key == "logits" and c.expert_layers and not np.array_equal(value.argmax(-1), wanted.argmax(-1)):
            raise Differs(f"The greedy tokens differ in verify at position {at} with {live} live rows.", 1.)
        far = difference(value, wanted)
        if not far <= limit:
            raise Differs(f"{key} differs in verify at position {at} with {live} live rows (difference {far:.2g}).", far)
        worst = max(worst, far)

    # Check the real last starts even for a model too large for a token-by-token
    # reply. The CPU body ignores the range that the GPU kernel uses.
    block = drafter.rows(w - 1)
    writes, ranges, parts = {}, set(), {}
    windowed = c.window_layers or any(drafter.windows)
    masks = draft_masks(s, c, drafter, at, w, kept) if kept and block and windowed else {}
    if block and (live == w or windowed):
        for op in s.graph.operators:
            if op.kind == "odml.cache_update" and op.inputs[0].shape[2] > w:
                ranges.add(op.inputs[2])
                if live == w:
                    for source, output in zip(op.inputs[:2], op.outputs, strict=True):
                        writes[source] = names[output]
            if op.kind in ("odml.sdpa_transposed", "odml.runtime_bmm") and (op.kind != "odml.runtime_bmm" or drafter.config.sinks):
                key = names.get(op.inputs[1], "")
                draft = key.startswith("kv_cache_k_") and int(key.rsplit("_", 1)[1]) >= c.draft_start
                if draft or op.inputs[1].shape[2] > c.cache:
                    ranges.add(op.inputs[-1])

    def watch(t, x):
        if ended is not None and ended.is_set():
            raise cores.Ended("Another pass has failed, or the command was stopped.")
        if t in masks and not np.array_equal(x, masks.pop(t)):
            raise Differs(f"The draft attention mask at position {at} does not match the first {kept} rows and the block.", 1.)
        if t in ranges:
            end = at + live + block
            # Only rings use the fourth field. With padding, the two products
            # count the physical rows and fused attention counts live rows.
            if list(x.flat[:3]) != [at, end, end] or x.flat[3] not in (live + block, w + block):
                raise Differs(f"The draft cache range in verify at position {at} must cover {live + block} rows.", 1.)
        if t in writes:
            parts[writes[t]] = x[0]
        key = names.get(t)
        if key in c.place_ports:
            wanted = given[key].copy()
            rows(key, wanted)[:, at:at + w] = 0
            check(key, x, wanted)
            if kept:
                written[key] = at, rows(key, x)[:, at:at + w].copy()
            return
        if key and key.startswith(("kv_cache_k_", "kv_cache_v_")):
            value = rows(key, x)
            if kept:
                written[key] = at, value[:, at:at + w + drafter.block].copy()
            if key not in expected:
                # The draft prefix must survive even when no further verify will fit.
                if at and not np.array_equal(value[:, :at], rows(key, given[key]())[:, :at]):
                    raise Differs(f"verify at position {at} overwrites earlier rows of {key}.", 1.)
                if key in parts:
                    check(key, value[:, at:at + w + block], parts.pop(key))
                return
            if (prior or kept) and at:
                prefix = rows(key, inputs[s.inputs[key]]) if copied is not None and key == f"kv_cache_k_{c.layers}" else before(key)
                if not np.array_equal(value[:, :at], prefix[:, :at]):
                    check(key, value[:, :at], prefix[:, :at])
            value = value[:, at:at + live]
        elif key in queues:
            # Compare logical queue rows, including a partial pass in one wide state row.
            size = expected[key].shape[-1]
            if x.shape not in ((1, w, size), (1, 1, w * size)):
                raise Differs(f"The queue {key} cannot hold {w} convolution inputs.", 1.)
            value = x.reshape(w, size)[:live]
        elif key in expected:
            value = x[0] if key in committed else x[0, :live]
        else:
            return
        check(key, value, expected.pop(key))

    run(s.graph, [inputs[t] for t in s.graph.inputs], stand_in_by_name(weights), kernels=memory.kernels, watch=watch, keep=False)
    if masks:
        raise Differs("The verifier did not make the draft attention mask.", 1.)
    if c.conv_layers and not c.linear_heads:
        memory.committed(s, c, at, prior.kept if prior else 0)
    if expected:
        raise Differs(f"verify did not return {next(iter(expected))}.", 1.)
    if kept:
        prior = SimpleNamespace(memory=memory, written=written, updates=updates, pending=pending, anchor=anchor, kept=kept, shift=shift, copied=copied)
        worst = max(worst, trial(s, c, drafter, weights, at + kept, w, limit, prior=prior, ended=ended))
    return worst
