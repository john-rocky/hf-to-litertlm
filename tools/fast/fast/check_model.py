"""The lines kernels, logits, control and limits for a file that was made from an original model, where there is no older file.

The measure for the logits is the plain decoder of reference.py, which gives what the transformers library gives, with the ROUNDED
numbers that stand in the file. So the rounding plays no part, and the same narrow limit holds as between two files. The angle of a head
(position times frequency) is made as the graph makes it too, in 32 bits: with 64 bits a right file with 32,768 slots was refused. That these
numbers are the original's is shown by the line weights (see check_rounding.py). A process of its own runs it:

    python -m fast.check_model FILE FOLDER CONTEXT THREADS        prints one line of the test after the other as JSON"""
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import tiles
from .check import tell_lines
from .check_expert_weights import placement, tables_by_layer, UnsupportedRouter
from .check_file import File, Line, tables
from .check_judge import DRAWS, Dispute, hard_fault, judge
from .cache_layout import slots_first
from .check_logits import LIMIT, ROUNDING, Comparison, Question
from .check_run import RUNNING, look_up, multiply
from .check_ties import Branches, boundaries
from .grouped_experts import fixed_shares, grouped, with_dense
from .product_places import product_rows
from .reference import ACTIVATIONS, before_a_text, decoder


class Measure:
    """What the reference says about one token: the scores of the next one, and its own rows of the cache."""

    def __init__(self, scores, rows):
        self.answers, self.rows = {"logits": scores.astype("f4")}, rows


class AgainstTheOriginal(Comparison):
    def __init__(self, file, original, threads):
        from .check_half import for_cpu

        file = for_cpu(file)
        if original.config.channels_apart:
            from .check_olmicro import states
            states(file.decoder, original.config)
        super().__init__(file, file, threads)
        for program in self.programs[file].values():
            program.reference = True
            if not program.routers:
                boundaries(program, required=True)
        from .check_cache import balanced
        self.original = balanced(file, original, cache=True)
        self.dash = getattr(original.config, "dash", False)
        if self.dash:
            # The synthetic prefix is unmarked. Page transitions are tried in prove_model.
            self.text.tokens[self.text.tokens == original.config.page_id] = 0
        if 0 < original.config.window < self.size:
            self.decode_positions.add(original.config.window)

    def run(self):
        try:
            logits, control = super().run()
        except UnsupportedRouter as why:
            return Line(False, str(why)), Line(False, "not run")
        if hasattr(self, "questions"):
            for q in [*self.questions, self.wrong]:
                q.disputes.clear()
            self.orders.clear()
        if hasattr(self.text, "writes"):
            logits = logits._replace(details=logits.details | {"cache_rounding_differences": self.text.writes.ties})
        if self.original.config.parts:
            return logits, control
        return logits._replace(details=logits.details | {"angles_of_the_plain_decoder": "32 bits, as in the graph"}), control

    def _compare(self):
        super()._compare()
        # A recurrent gate can nearly silence the changed projection on the last token.
        # Try the same fault at the other decode positions before lowering the limit.
        if self.original.config.linear_heads and max(self.wrong.gaps.values()) <= LIMIT:
            extra = [Question(self.wrong.program, at, wrong=self.wrong.wrong) for at in sorted({0, self.size // 2} - {self.wrong.start})]
            if extra:
                self._ask(extra)
                self.wrong = max([self.wrong, *extra], key=lambda q: max(q.gaps.values()))

    def _branches(self):
        return ReferenceBranches(self.size) if self.original.config.mixture else super()._branches()

    def _read(self):
        """The reference reads the text at once, and behind it the token that the graph gets in the last slot. No token sees a later one,
        so that one changes nothing for the others."""
        positions, wanted = self._positions()
        size, n, programs = self.size, len(positions), self.programs[self.new]
        self.orders, self.lowest = {}, 0.
        with ThreadPoolExecutor(self.threads) as pool:
            from .check_lift import without_lift

            numbers = Numbers(without_lift(self.new), self.original, pool, wanted, cpu=False)
            c = numbers.original.config
            if c.mixture:
                numbers.remember = self.branches.remember
                numbers.orders = self.orders
            if c.kv_scales:
                from .check_cache import Writes
                self.text.writes = Writes(size)
            *caches, scores = self._decode(numbers, positions, False, observe=self.text.writes.remember if c.kv_scales else None)
        states = {name: x for layer in c.conv_layers
                  for name, x in (zip(c.states(layer), caches[layer]) if c.linear_heads or c.mamba_heads else [(f"kv_cache_c_{layer}", caches[layer])])}
        rows = {}
        for layer, pair in enumerate(caches):
            if layer in c.conv_layers:
                continue
            if getattr(c, "dash", False):
                from .check_ocr_dash import index_states
                for name, x in index_states(layer, pair[2]):
                    rows[name] = x.swapaxes(0, 1).astype("f4").reshape(n, 1, 1, -1)
            for part, x in zip("kv", pair):
                name = f"kv_cache_{part}_{layer}"
                shape = slots_first(np.empty(programs["decode"].port(name)[1], "?"), programs["decode"].slots, name, self.new).shape[1:]
                if c.query_rank and shape[-1] != c.head_dim:
                    from .bailing import cache_piece
                    x = cache_piece(c, part, x)
                if c.kv_scales:
                    from .kv_cache import codes
                    x = codes(x, c.kv_scales[layer][part == "v"])
                rows[name] = x.swapaxes(0, 1).astype("i1" if c.kv_scales else "f4", copy=False).reshape(n, *shape)
        self.text.cache = {name: x[:size] for name, x in rows.items()}
        behind = {}
        for name, x in states.items():
            if isinstance(x, dict):  # the matrices of the heads, by how many tokens were read
                x = {end: state[None].astype("f4") for end, state in x.items()}
                self.text.cache[name], behind[name] = x, x[n]
            else:  # the rows of the convolution, behind those before the text
                x, before = x.astype("f4"), c.conv_length - 1
                self.text.cache[name], behind[name] = x[before : before + size], x[-before:]
        at_places = zip(wanted, scores)
        self.measure = {int(positions[at]): Measure(row, {name: x[at : at + 1] for name, x in rows.items()} | (behind if at == n - 1 else {})) for at, row in at_places}

    def _positions(self):
        size, programs = self.size, self.programs[self.new]
        ends = {at + programs[name].count - 1 for at, name in self.places if "logits" in programs[name].outputs}
        positions = np.array([*range(size), *([self.last] if self.last >= size else [])])
        return positions, sorted(self.decode_positions | ends) + list(range(size, len(positions)))

    def _lowest_score(self):
        # Measure the same text with the plain decoder in every form. The GPU
        # mask check sees only some kernels and none at all with two products.
        return self.lowest

    def _observe(self, best):
        self.lowest = min(self.lowest, float(best.min()))

    def _decode(self, numbers, positions, wide, observe=None):
        c, n = numbers.original.config, len(positions)
        tokens = np.take(self.text.tokens, positions, mode="wrap")
        initial = before_a_text(c)

        def copies(x):
            return np.broadcast_to(x.astype("f8"), (DRAWS + 1, *x.shape))

        def history(layer):
            state = initial(layer)
            if isinstance(state, tuple):
                return tuple(copies(a) for a in state)
            return copies(state)

        def empty(*args):
            return np.zeros((c.kv_heads, n, c.head_dim), "f4")

        # Looped layers use the published decay formula at both precisions.
        h = numbers.vectors(tokens)
        ends = None
        if c.linear_heads or c.mamba_heads:
            ends = numbers.ends if wide else self._ends(n)
        return decoder(c, numbers, copies(h) if wide else h, positions, np.arange(n), np.tri(n, dtype="?"),
                       None if wide else empty, None if wide else empty, in_32_bits=not wide or bool(c.parts),
                       history=history if wide else initial, ends=ends, stand=positions, observe=observe,
                       on_best=None if wide else self._observe, small_steps=numbers.by_series)

    def _judge(self, limit):
        immediate = hard_fault(self, limit)
        if immediate:
            return immediate
        positions, _ = self._positions()
        # Only disputed boundaries need a copy of the running state.
        ends, scores, cache_writes = set(), set(), set()
        for q in [*self.questions, self.wrong]:
            end = min(q.start, self.size) + q.count
            for name, gap in q.gaps.items():
                if gap >= limit and name.startswith(RUNNING):
                    ends.add(end)
                if gap >= limit and name == "scores":
                    scores.add(end - 1)
                if gap >= limit and name.startswith("before_") and name in q.disputes:
                    cache_writes.add(name)
        wanted = sorted(scores)
        before = dict.fromkeys(cache_writes)

        def observe(layer, k, v):
            from .kv_cache import codes

            fixed = []
            for name, rows, step in zip((f"kv_cache_k_{layer}", f"kv_cache_v_{layer}"), (k, v),
                                        numbers.original.config.kv_scales[layer]):
                raw = "before_" + name
                if raw in before:
                    before[raw] = rows.swapaxes(-3, -2)
                # The graph comparison also feeds the reference bytes to the next layer.
                value = codes(self.text.writes.raw[name], step).astype("f8") * step
                fixed.append(np.broadcast_to(value, rows.shape))
            return fixed

        with ThreadPoolExecutor(self.threads) as pool:
            numbers = Wide(self.new, self.original, pool, wanted, cpu=False)
            numbers.orders, numbers.ends = self.orders, ends
            steps = self._decode(numbers, positions, True, observe=observe if cache_writes else None)
            return judge(self, limit, numbers, steps, positions[wanted], before)

    def _ends(self, tokens):
        """Behind how many tokens a question begins or ends: there the matrices of the heads are kept."""
        spans = [(at, self.programs[self.new][name].count) for at, name in self.places] + [(at, 1) for at in self.decode_positions]
        return {p for at, count in spans for p in (at, at + count)} | {tokens}


class ReferenceBranches(Branches):
    """Use one rounded router input as in copied graphs, and compare the independent mixture numerically."""

    def remember(self, layer, x, result, gate):
        question = SimpleNamespace(start=0, filled=len(x), writes=True)
        if gate is not None:
            self.gate(question, layer, gate[None])
        for side, values in (("input", x), ("output", result)):
            self.rows(question, layer, side, values[None])

    def gate(self, question, layer, score):
        old = super().gate(question, layer, score)
        name = f"gate_{layer}"
        if not self.writing and ROUNDING < question.gaps[name] < np.inf:
            question.disputes[name] = Dispute(*(rows[0, :question.filled].copy() for rows in (old, score)), self.gate_sizes[layer])

    def input(self, question, layer, value):
        old = super().input(question, layer, value)
        name = f"router_{layer}"
        gap = question.gaps[name]
        if gap > ROUNDING and np.isfinite(gap):
            # Only rows that could cross the final limit need to survive this product.
            keep = np.flatnonzero(question.router_gaps[name] > ROUNDING)
            question.disputes[name] = Dispute(old[0, keep], value[0, keep], np.abs(old).max(), keep)
        return old

    def output(self, question, layer, value):
        old = self.rows(question, layer, "output", value)
        new, old = (rows[:, :question.filled] for rows in (value, old))
        question.compare(f"mixture_{layer}", old[0], new[0])


def cpu_inputs(x):
    """The CPU rounds each input to an asymmetric byte grid that includes zero. This can change the winning token."""
    low = np.minimum(x.min(-1, keepdims=True), 0.)
    high = np.maximum(x.max(-1, keepdims=True), 0.)
    step = (high - low) / 255
    step[step == 0] = 1
    zero = np.rint(-low / step)
    return (np.clip(np.rint(x / step) + zero, 0, 255) - zero) * step


class Numbers:
    """The file's matrices and the original gains for the reference decoder. Use CPU input rounding unless comparing float graphs."""

    def __init__(self, file, original, pool, wanted, *, cpu=True):
        self.cpu = cpu
        self.file, self.table = file, tables(file)[0]
        self.experts = tables_by_layer(file.decoder, "decode", rebuild=True, mixture=original.config.mixture) if original.config.mixture else {}
        if self.experts and original.config.blocks:
            from .errors import Refused
            from .expert_bias import same
            from .expert_inputs import correction

            # Run at the stored origin so a broken FP32 tie does not change all later layers.
            for layer, parts in self.experts.items():
                if not same(correction(original, layer), parts["up"].bias):
                    raise Refused("The scheduled router has a different expert correction.")
        if original.config.mixture:
            original = replace(original, config=placement(original.config, self.experts))
        self.original, self.pool, self.wanted = original, pool, wanted
        self.by_series = False
        if original.config.channels_apart:
            from .check_conditions import _open
            from .mamba_step import small_steps
            self.by_series = small_steps(original.config, _open(file).signature("decode").graph)
        self.parts = {name: (stack, first, rows) for name, stack, first, rows in product_rows(file.decoder, original, original.config, self.experts)}
        self.input, self.products = None, {}
        self.remember = self.orders = None

    def vectors(self, tokens):
        return look_up(self.table, tokens)

    def __call__(self, name):
        if name.endswith(".moe"):
            return lambda x: self.mixture(name.removesuffix(".moe"), x)
        if name in self.parts:
            return Part(self, name)
        if name.endswith("_bias") and (part := self.parts.get(name.removesuffix("_bias"))):
            # A projection can include the bias. A recurrent time offset such as a_bias is separate.
            if any(m.bias is not None for m in part[0]):
                return np.float32(0)
        return np.frombuffer(self.original.vectors[name].codes(0, 1), "<f4")

    def mixture(self, layer, x):
        c = self.original.config
        x = x.astype("f4")
        # A router's dot products must have the same size for a prefill and for one token.
        scores = Part(self, layer + ".expert_router", router=True).times(x)
        tables = self.experts[int(layer)]
        bias = tables["up"].bias
        gate = self(layer + ".shared_gate").times(x) if int(layer) in c.gated_shared else None

        def remember(order):
            self.orders[int(layer)] = order.copy()

        result = grouped(x, scores, c.mixture, ACTIVATIONS[c.activation], lambda part, e: tables[part].floats(e),
                         self.pool, bias, stored=True, shared_gate=gate, exact=bool(c.blocks), remember=remember if self.orders is not None else None)
        for table in tables.values():
            if c.blocks or table.codes.nbytes > tiles.current.get().bytes:
                table.release(self.file)
        if self.remember:
            self.remember(int(layer), x, result, gate)
        return result

    def product(self, m, x, router=False):
        """x with a whole matrix of the file. q, k and v ask one after the other for the same x, and may lie in one matrix."""
        if self.input is not x:
            self.input, self.products = x, {}
        key = m.identity, router
        if key not in self.products:
            rows = x.astype("f4", copy=False)
            if self.cpu and m.bits in (4, 8):
                rows = cpu_inputs(rows)
            self.products[key] = multiply(m, rows, self.pool, router=router)
        return self.products[key]


class Part:
    """Some rows of the matrices that lie at one place of the graph, such as q in a matrix that holds q, k and v."""

    def __init__(self, numbers, name, router=False):
        layer, _, role = name.rpartition(".")
        self.router = router or role == "shared_gate" and numbers.experts[int(layer)]["up"].with_gate
        self.numbers, (self.stack, self.first, self.rows) = numbers, numbers.parts[name]
        self.only = numbers.wanted if name == "head" else None  # the reference asks for the scores behind every token

    def times(self, x):
        x, found, begin = x if self.only is None else x[..., self.only, :], [], 0
        for m in self.stack:
            low, high = max(self.first, begin), min(self.first + self.rows, begin + m.rows)
            if low < high:
                found.append(self.piece(m, x, low - begin, high - begin))
            begin += m.rows
        return found[0] if len(found) == 1 and x.ndim == 3 else np.concatenate(found, -1)

    def piece(self, m, x, low, high):
        return self.numbers.product(m, x, self.router)[:, low:high]


def wide_product(x, rows, read, pool=None, random=None):
    """Widen one block for all readings. The first reading has no added error."""
    result = np.empty((*x.shape[:-1], rows), "f8")
    n = x.shape[-1]
    inputs = x.reshape(-1, n)
    if random is not None:
        squares = np.square(x[0])

    def block(job):
        start, rng = job
        stop = min(start + 256, rows)
        weights = read(start, stop).astype("f8")
        y = result[..., start:stop]
        np.matmul(inputs, weights.T, out=y.reshape(-1, stop - start))
        if rng is not None:
            # Estimate the sum of squared partial sums in random order.
            # The squared terms retain the scale even when the dot product vanishes.
            energy = squares @ np.square(weights, out=weights).T
            variance = ((n + 1) * (2 * np.square(y[0]) + energy) / 6 + energy) / 3
            noise = rng.standard_normal(y[1:].shape)
            noise *= 2**-24 * np.sqrt(variance)
            y[1:] += noise

    starts = range(0, rows, 256)
    jobs = zip(starts, random.spawn(len(starts)) if random is not None else [None] * len(starts))
    if pool is None:
        for job in jobs:
            block(job)
    else:
        list(pool.map(block, jobs))
    return result


class WidePart(Part):
    def piece(self, m, x, low, high):
        y = wide_product(x, high - low, lambda a, b: m.floats(low + a, low + b), self.numbers.pool, self.numbers.random)
        if m.bias is not None:
            y += m.bias[low:high].reshape(-1)
        return y


class Wide(Numbers):
    """Use the same rounded weights and the expert indices saved by the first reading."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.random = np.random.default_rng(0)

    def __call__(self, name):
        if name in self.parts:
            return WidePart(self, name)
        value = super().__call__(name)
        return value.astype("f8") if isinstance(value, np.ndarray) else value

    def mixture(self, layer, x):
        # The decoder pauses before calling the experts. A router fault can stop it here.
        self.layer, self.router, self.gate, self.result = layer, x, None, None
        return self.finish

    def finish(self):
        if self.result is None:
            self.result = self._mix(self.layer, self.router)
            self.router = None
            return self.result
        # The decoder takes the result after the comparison.
        result, self.result = self.result, None
        return result

    def _mix(self, layer, x):
        c = self.original.config
        tables, m = self.experts[int(layer)], c.mixture
        order = self.orders[int(layer)]
        scores = self(layer + ".expert_router").times(x)
        bias = tables["up"].bias
        shares = [fixed_shares(row, order, m, bias, bool(c.blocks)) for row in scores]
        if int(layer) in c.gated_shared:
            self.gate = self(layer + ".shared_gate").times(x)
        if m.inside:
            gates = [None] * len(x) if self.gate is None else self.gate
            parts = [with_dense(order, s, m, g) for s, g in zip(shares, gates)]
            order, shares = parts[0][0], [s for _, s in parts]
        shares = np.stack(shares)

        def selected(expert, random):
            def product(part, inputs):
                table = tables[part]
                return wide_product(inputs, table.rows, lambda a, b: table.floats(expert, a, b), random=random)

            tokens, places = np.nonzero(order == expert)
            inputs = np.ascontiguousarray(x[:, tokens])
            up, gate = product("up", inputs), product("gate", inputs)
            if m.gate:
                hidden = ACTIVATIONS[c.activation](gate) * up
            else:
                hidden = ACTIVATIONS["gelu_tanh"](gate) * up * m.square.weight
            return tokens, product("down", hidden) * shares[:, tokens, places, None]

        result = np.zeros_like(x)
        experts = np.unique(order)
        for tokens, values in self.pool.map(selected, experts, self.random.spawn(len(experts))):
            result[:, tokens] += values
        for table in tables.values():
            table.release(self.file)
        return result


def with_file_vectors(original, path):
    """The plain decoder needs the learned norms too."""
    from .read_lm import named_rows, read
    from .recurrent import ProofError

    try:
        rows = read(path, original=original).matrices
    except ProofError:  # the reader finds the numbers of these kinds only by their names
        rows = named_rows(path, original.vectors)
    return replace(original, vectors={name: rows[name] for name in original.vectors})


def main(path, folder, context, threads, tuned=""):
    from . import spread
    from .check_checkpoint import original as read_model

    file = File(path)
    original = read_model(Path(folder), int(context), file.passes)
    if file.spread:
        original, _ = spread.turned(original)
    if tuned:
        original = with_file_vectors(original, path)
    tell_lines(lambda: AgainstTheOriginal(file, original, int(threads)), alone=True)


if __name__ == "__main__":
    from .check_stopped import guarded

    guarded(main, sys.argv[1:])
