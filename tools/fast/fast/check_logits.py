"""Two lines of the test: do both files compute the same, and would this comparison notice a wrong one?

The old file fills a cache with ordinary text and random tokens. The new prompt graphs read from the start and behind other tokens
where they fit. Decode runs at the start, middle, end and last slot. The mask must hide later tokens already in the cache.

The control repeats decode questions with a wrong copy of the new graph. In one matrix the scales of every second row are
1 % too large. If all of them were, a model with a norm behind this matrix would divide the fault out again. Where even this copy
stays below the limit, the limit is lowered to half of what it does: the comparison has to notice it."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np

from .cache_layout import slots_first
from .check_file import TYPE, Line, Refused, tables
from .check_half import check_product, range_check
from .check_judge import Dispute, first_fault as _first_fault
from .check_limits import NEAR, Limits, attention_mask, hides_with as _hides_with, prompt_kernels
from .gate import first_row
from .check_run import HISTORY, RUNNING, Program, look_up, multiply
from .check_text import ordinary_tokens
from .check_ties import Branches, Difference
from .given import largest_room
from .product_places import matrix_in_the_middle

LIMIT = 1e-4  # a larger difference is a fault, measured against the largest number in the same scores or the same cache
ROUNDING = 1e-6  # so far apart can two right graphs be in 32 bits, because they add the same numbers in another order
WRONG = 1.01
BEHIND = 200  # at least so many tokens stand in front of a prompt graph that runs behind others
ORDINARY = 200  # so many tokens of the text are ordinary ones, or five eighths of a short text
DECODE_READ = "The prompt graphs of the old file give an error on a CPU, so its graph for one token read the text."


def same_steps(a, b):
    """Rows of an 8-bit cache. Another prompt length adds in another order, so a few values near a tie may take the next step."""
    apart = np.abs(np.subtract(a, b, dtype="f4"))
    return apart.max(initial=0) <= 1 and np.count_nonzero(apart) <= 2 * 127 * LIMIT * apart.size


class Broken(Exception):
    """A graph gave an error instead of an answer."""

    def __init__(self, question, message):
        super().__init__(message)
        self.question = question


class Question:
    """One run of a graph: it reads `count` tokens of the text from `start` on."""

    def __init__(self, program, start, count=1, writes=False, wrong=False, filled=None, text=None, keep_answers=True):
        self.program, self.start, self.count, self.writes = program, start, count, writes
        self.wrong = WRONG if wrong is True else wrong  # the factor of the planted fault
        self.filled = count if filled is None else filled
        self.values, self.answers, self.rows, self.gaps, self.router_gaps = {}, {}, {}, {}, {}
        self.text, self.keep_answers = text, keep_answers
        self.disputes = {}

    def compare(self, name, plain, graph, size=None):
        # The control can lower the limit as far as ROUNDING.
        gap = self.gaps[name] = _gap(plain, graph, size)
        if gap > ROUNDING and np.isfinite(gap) and getattr(self.program, "reference", False):
            # A view of one new row can keep a whole cache alive.
            if name.startswith(("kv_cache_k_", "kv_cache_v_")):
                graph = graph.copy()
            self.disputes[name] = Dispute(plain, graph, size)

    def __str__(self):
        what = f"{self.program.signature} " + ("from the start" if self.start == 0 else f"at position {self.start:,}")
        return what + (" (the last slot)" if self.start == self.program.slots - 1 else "")


class Text:
    """What both files read, and the cache that the old file makes of it: {name: [slots, 1, heads, numbers of a head]}."""

    def __init__(self, tokens):
        self.tokens, self.cache = tokens, {}

    def of(self, question):
        """The tokens of a question. A position behind the text gets one from its beginning again."""
        tokens = np.take(self.tokens, np.arange(question.start, question.start + question.count), mode="wrap").astype("i4")
        if question.filled < question.count:
            tokens[question.filled:] = question.program.empty_token() or 0
        return tokens

    def port(self, question, name):
        """The value of an input of the graph, as the runtime would give it."""
        kind, shape = question.program.port(name)
        start, end = question.start, question.start + question.filled
        if name in ("tokens", "token_ids"):
            return self.of(question).reshape(shape)
        if name == "input_pos":
            return self.positions(question).astype("i4").reshape(shape)
        if name == "param_tensor":
            return np.resize([start, end, end, *[0] * (shape[-1] - 3)], shape).astype("i4")
        if name == "mask":
            may_look = self.may_look(question, shape[-1])
            may_look[question.filled:] = False
            value = may_look if kind == TYPE.BOOL else np.where(may_look, 0, np.finfo("f4").min).astype("f4")
            return value.reshape(shape)
        if not name.startswith("kv_cache_"):
            raise Refused(f"{question.program.graph.file.path}: these checks do not know the input {name}.")
        value = np.zeros(shape, "i1" if kind == TYPE.INT8 else "f4")
        if name.startswith(RUNNING):
            return matrix(question, name, self.cache[name][min(start, len(self.tokens))]) if start else value
        if name.startswith(HISTORY):
            if name in self.cache:
                state = history(value)
                stop = min(start, len(self.cache[name]))
                rows = self.cache[name][max(0, stop - len(state)) : stop]
                state[len(state) - len(rows) :] = rows
            return value
        if name in self.cache:
            slots_first(value, question.program.slots, name, question.program.graph.file)[: len(self.cache[name])] = self.cache[name]
        return value

    def separate(self, program, d, values):
        """A single text needs no break in the history."""

    def run(self, program, d, values, threads):
        return program.run(d, values, threads)

    def positions(self, question):
        return np.where(np.arange(question.count) < question.filled, np.arange(question.start, question.start + question.count), 0)

    def may_look(self, question, slots):
        """[tokens, slots]: which slots a token sees."""
        slots, places = np.arange(slots)[None], self.positions(question)[:, None]
        return (slots <= places) & ((slots < len(self.tokens)) | (slots >= question.start))  # no look at slots that were never filled


def matrix(question, name, value):
    """Store Mamba matrices with the state axis first, even when both axes are equal."""
    if name.startswith("kv_cache_mr_") and question.program.port(name.replace("_mr_", "_mc_"))[1][-1] == 4:
        return value.swapaxes(-1, -2)
    return value


def history(cache):
    """[previous tokens, channels] for either layout of a short convolution state."""
    if cache.ndim != 3 or cache.shape[0] != 1 or min(cache.shape[1:]) not in (2, 3, 4, 6):
        raise Refused(f"These checks do not know a convolution history of shape {list(cache.shape)}.")
    return cache[0].T if cache.shape[1] > cache.shape[2] else cache[0]


def ask(questions, text, threads, on_cache=None, wrong_matrix=None, on_attention=None, branches=None):
    """Run questions in step and group shared products at each execution depth.
    Send each cache to `on_cache(question, name, slots before, slots after)` as it updates.
    After each depth's operators run, report attention inputs to `on_attention` when supplied, except for deliberately damaged trials.
    With `branches`, the old text supplies the router inputs and the expected results of moe."""
    with ThreadPoolExecutor(threads) as pool:
        for question in questions:
            for port in ("embeddings", "per_layer_embeddings"):
                if port in question.program.inputs:
                    question.values[question.program.inputs[port]] = _vectors(question, question.text or text, threads, port)
        for d in range(max(q.program.depths for q in questions)):
            here = [q for q in questions if d < q.program.depths]
            for question in here:
                _run(question, d, question.text or text, threads, on_cache, on_attention and (lambda *a: on_attention(*a, pool)), branches)
                _finish(question, d, {p.source for p in question.program.products[d]})
            _multiply([(q, product) for q in here for product in q.program.products[d]], pool, wrong_matrix, branches)
            for question in here:
                _finish(question, d)


def read_decode(program, texts, threads, on_cache, on_attention, extra=(), branches=None):
    """Read each text in order, sharing the products wherever a token reads and writes its cache at the same depth."""
    questions = []
    for text in texts:
        questions.extend(Question(program, at, writes=True, text=text, keep_answers=False) for at in range(len(text.tokens)))
    if program.cache_in_step:
        ask([*questions, *extra], None, threads, on_cache, on_attention=on_attention, branches=branches)
    else:
        for question in [*questions, *extra]:
            ask([question], None, threads, on_cache, on_attention=on_attention, branches=branches)


def _attention_inputs(question, op, values):
    """Keep the physical cache and kernel size, but report scores for actual queries.
    A blank row has no allowed key and hence no best score. Its state is checked
    with the state returned by the full graph, including the blank suffix."""
    n = question.filled
    if n == question.count:
        return values
    query, mask = map(int, (op.inputs[0], op.inputs[3]))
    rows = attention_mask(op, values)
    blank = rows[..., n:, :]
    if (blank if blank.dtype == bool else blank > -1).any():
        raise Broken(question, f"{question} lets the empty rows read the cache.")
    return values | {query: values[query][..., :n, :], mask: rows[..., :n, :]}


def _run(question, d, text, threads, on_cache, on_attention, branches):
    program, values = question.program, question.values
    names = program.input_names
    wanted = program.needs(d) + [p.source for p in program.products[d]]
    values.update({i: text.port(question, names[i]) for i in wanted if i in names and i not in values})
    before = {name: values[program.inputs[name]] for name in program.outputs if program.cache_writes.get(name) == d}
    try:
        program.check_range = None if question.wrong else range_check(program)
        if hasattr(text, "writes") and d in program.cache_writes.values() and any(program.graph.name(op) == "odml.cache_update" for op in program.operators[d]):
            made = program.custom_layer(d, values, threads, compare_cache=lambda *args: text.writes.compare(question, *args))
        else:
            made = text.run(program, d, values, threads)
        if branches:
            for i in program.mixtures.keys() & made.keys():
                branches.output(question, program.mixtures[i], made[i])
        values.update(made)
        del made
        text.separate(program, d, values)
    except (RuntimeError, ValueError) as error:
        raise Broken(question, f"{question}: {' '.join(str(error).split())[:200]}") from error
    for op, causal in program.attentions[d] if on_attention and not question.wrong else ():
        on_attention(question, op, causal, _attention_inputs(question, op, values))
    for name, i in program.outputs.items():
        if program.cache_writes.get(name) == d and i in values:
            after = values[i]
            if program.last_use.get(i, -1) <= d and all(p.source != i for p in program.products[d]):
                del values[i]
            if "kv_cache_c_pool" in program.inputs:
                # The predictor advances by chunks. Hand the whole state to the next call.
                on_cache(question, name, before[name], after)
                continue
            if name.startswith(RUNNING):
                on_cache(question, name, matrix(question, name, before[name]), matrix(question, name, after))
                continue
            if name.startswith(HISTORY):
                old, new = history(before[name]), history(after)
                if question.writes:
                    if name in program.histories:
                        rows = values[program.histories[name]][0]
                        rows = (rows if rows.shape[1] == old.shape[1] else rows.T)[len(old) :]  # time is the first or the last axis
                    else:
                        op = next(op for op in program.sub.operators if i in op.outputs)
                        rows = values[op.inputs[0]][0]
                        if rows.shape[1] != old.shape[1]:
                            left, _, right = np.split(rows, 3, axis=-1)
                            rows = left * right
                    rows = rows[:question.filled]
                    if not np.array_equal(new, np.concatenate([old, rows])[-len(old) :]):
                        raise Broken(question, f"{question} writes the wrong rows to {name}")
                    question.rows[name] = rows.copy()
                on_cache(question, name, old, new)
                continue
            on_cache(question, name, *(slots_first(cache, program.slots, name, program.graph.file) for cache in (before[name], after)))


def _multiply(jobs, pool, wrong_matrix, branches):
    """The products of one depth. The questions that use the same matrix share one multiplication."""
    shared = {}
    for q, p in jobs:
        if p.gate and branches:
            layer, row = p.gate
            branches.measure_gate(q, layer, q.values[p.source], p.matrix.floats(row, row + 1))
        shared.setdefault((p.table, p.key, p.router, bool(p.packed_gate)), []).append((q, p))
    # Read each graph's own inputs before substituting the saved norm for the router and packed gate.
    for (table, key, layer, packed), group in sorted(shared.items(), key=lambda item: (item[0][3], item[0][2] is not None)):
        if layer is not None and branches:
            for q, p in group:
                q.values[p.source] = branches.input(q, layer, q.values[p.source])
        inputs = [q.values[p.packed_gate[1] if packed and branches else p.source].reshape(-1, *([] if table else [p.matrix.columns])) for q, p in group]
        rows = np.concatenate(inputs)
        matrix = group[0][1].matrix
        if packed:
            score = multiply(first_row(matrix), rows, pool, router=True)
            result = np.pad(score, ((0, 0), (0, matrix.rows - 1)))
        else:
            result = look_up(matrix, rows) if table else multiply(matrix, rows, pool, router=layer is not None)
        results = np.split(result, np.cumsum([len(x) for x in inputs])[:-1])
        for (question, product), result in zip(group, results):
            check_product(question, product, result)
            if not question.keep_answers and product.target not in question.program.last_use:
                continue
            result = result.copy()
            if product.relu:
                np.maximum(result, 0, out=result)
            if question.wrong and key == wrong_matrix:
                result[:, ::2] *= np.float32(question.wrong)
            question.values[product.target] = result.reshape(product.shape)


def _finish(question, d, keep=()):
    """Keeps the answers, and forgets what no later operator reads."""
    program, values = question.program, question.values
    if question.keep_answers:
        question.answers.update({name: values[i].reshape(-1) for name, i in program.outputs.items() if i in values and not name.startswith("kv_cache_")})
    for i in [i for i in values if i not in keep and program.last_use.get(i, -1) <= d]:
        del values[i]


def _vectors(question, text, threads, port="embeddings"):
    """The vectors of the tokens, for a graph that does not look them up itself. The file has small graphs for that, one for a single
    token and one or more for many at once. If none has the right size, a smaller one runs several times."""
    file, count, graphs = question.program.graph.file, question.count, {}
    for graph in file.helpers:
        if (graph.model_type == "tf_lite_per_layer_embedder") != (port == "per_layer_embeddings"):
            continue
        for signature in graph.signatures:
            inputs, outputs = graph.ports(signature)
            if len(inputs) == 1 and "embeddings" in outputs:
                size = int(np.prod(graph.subgraph(signature).tensors[next(iter(inputs.values()))].shape))
                graphs[size] = graph, signature
    sizes = [size for size in graphs if count % size == 0]
    if not sizes:
        raise Refused(f"{file.path}: {question.program.signature} wants vectors, and no graph of the file makes {count} of them.")
    program = Program(*graphs[max(sizes)])
    parts = [Question(program, question.start + at, max(sizes)) for at in range(0, count, max(sizes))]
    ask(parts, text, threads)
    _, shape = question.program.port(port)
    return np.concatenate([part.answers["embeddings"] for part in parts]).reshape(shape)


class Comparison:
    """Runs both files. `run` returns the lines logits and control, and leaves in `limits` what the line limits needs."""

    def __init__(self, old, new, threads):
        self.old, self.new, self.threads = old, new, threads
        self.add_cap = False
        if getattr(new, "added_cap", False) and "per_layer_embeddings" in new.decoder.ports("decode")[0]:
            def capped(graph):
                return [graph.name(o) for o in graph.subgraph("decode").operators[-3:]] == ["MUL", "TANH", "MUL"]
            if not capped(new.decoder):
                raise Refused("The new decoder is missing the requested soft cap.")
            self.add_cap = not capped(old.decoder)
        prompts = {file: _prompt_graphs(file) for file in (old, new)}
        slots = {file: largest_room(file.decoder.slots()) for file in (old, new)}
        shortest, longest = min(prompts[old].values()), max(prompts[new].values())
        self.size = min(max(longest + BEHIND, shortest), *slots.values())
        if self.size < max(longest, shortest):
            raise Refused(f"a prompt graph reads more tokens than the cache of {min(slots.values())} slots can hold.")
        self.programs = {file: self._programs(file, prompts[file], slots[file]) for file in (old, new)}
        self.slots, self.reach = slots, {file: min(p.reach() for p in self.programs[file].values()) for file in (old, new)}
        self.last = min(*slots.values(), self.reach[old]) - 1
        self.decode_positions = {0, self.size // 2, self.size - 1}
        self.places = sorted({(at, name) for name, count in prompts[new].items() for at in (0, self.size - count)})
        self.counts, self.prompt_fallback, self.score_fallback = prompts, False, False
        self.rows = min(m.rows for file in (old, new) for m in tables(file))
        tokens = np.random.default_rng(0).integers(0, self.rows, self.size)
        ordinary = ordinary_tokens(old, min(ORDINARY, self.size * 5 // 8))
        tokens[: len(ordinary)] = ordinary
        for empty in {self.programs[old][name].empty_token() for name in prompts[old]} - {None}:
            tokens[tokens == empty] = (empty + 1) % self.rows  # the old graphs would leave it out of their states, and no text has it
        self.hides = _hides_with(old.decoder)
        self.exchanged = self._exchange(tokens, len(ordinary))
        self.text = Text(tokens)

        def reads(position):
            return "ordinary" if position < len(ordinary) else "random", int(tokens[position % len(tokens)])

        self.limits = {file: Limits(reads, self.programs[file]["decode"]) for file in (old, new)}

    def _exchange(self, tokens, ordinary):
        """An old graph may hide a slot with a score such as -10,000. Where all true scores of a token are lower, that graph reads the hidden slots instead,
        and its numbers are no measure for the new file. A token whose own score is higher is safe; the others, mostly entries that no text has, are
        exchanged for ordinary ones. Returns how many. Where most of an ordinary text would have to go, the text stays as it is: with one token again and again
        a prompt graph that reads its tokens in another order would pass."""
        programs = [self.programs[file][name] for file in (self.old, self.new) for name in [*self.counts[file], "decode"]]
        programs = [p for p in programs if any(p.attentions.values())]
        if self.hides is None or not programs:
            return 0
        from .check_short import Beginning, own_scores

        program = max(programs, key=lambda p: p.count)
        file = program.graph.file

        def scores(p):
            return own_scores(Beginning(p.graph, p.signature, p.slots), tokens, self.threads)

        try:
            lowest = scores(program)
        except Broken as error:
            if file is not self.old:
                raise
            if program.signature == "decode":
                raise Refused(f"the old file itself gives an error, {error}") from error
            self.score_fallback = True
            decode = self.programs[file]["decode"]
            try:
                lowest = scores(decode) if any(decode.attentions.values()) else np.full(len(tokens), np.inf)
            except Broken:
                raise Refused(f"the old file itself gives an error, {error}") from error
        sunk = lowest < self.hides + NEAR
        right = tokens[:ordinary][~sunk[:ordinary]]
        if len(right) <= ordinary // 2:
            return 0
        tokens[sunk] = np.resize(right, int(sunk.sum()))
        return int(sunk.sum())

    def _programs(self, file, prompts, slots):
        """The graphs of a file by signature, and decode a second time as "last", with the cache at its full usable length.

        A length that is a prime number, such as 32,771, only holds the place of the length that the runtime puts there when it
        opens the file. The checks do the same with a short one, which saves most of the time. A length that is not prime is fixed: the
        runtime never changes it, and other numbers of the graph may be made of it."""
        short = slots > 1000 and file.decoder.slots() != slots and self.size + 64 < slots
        room = min(prompts.values()) if any(n.startswith(RUNNING) for n in file.decoder.ports("decode")[0]) else 0
        length = min(self.size + max(64, room), slots) if short else slots
        sub = file.decoder.subgraph("decode")
        cache = next((sub.tensors[i].shape for n, i in file.decoder.ports("decode")[0].items() if n.startswith("kv_cache_k_")), ())
        while short and length < slots and length in cache:
            length += 1
        programs = {name: Program(file.decoder, name, length) for name in [*prompts, "decode"]}
        return programs | {"last": Program(file.decoder, "decode", slots) if short else programs["decode"]}

    def run(self):
        if self.reach[self.new] < self.slots[self.new]:
            text = f"the new file has a table of {self.reach[self.new]:,} positions for a cache of {self.slots[self.new]:,} slots"
            return Line(False, f"{text}: behind them it gives an error on a CPU, and wrong answers on a GPU"), Line(False, "not run")
        if "kv_cache_c_pool" in self.programs[self.new]["decode"].inputs:
            from .sage_reference import trials
            return trials(self.programs[self.new], self.threads, self.text.tokens[:16], self.limits[self.new], old=self.programs[self.old])
        with self._branches() as self.branches:
            try:
                self._read()
            except Broken as error:
                raise Refused(f"the old file itself gives an error, {error}") from error
            if self.branches:
                self.branches.writing = False
            try:
                self._compare()
            except (Broken, Difference) as error:
                sentence = f"the new file gives an error, {error}" if isinstance(error, Broken) else str(error)
                return Line(False, f"{sentence}. {DECODE_READ}" if self.prompt_fallback else sentence), Line(False, "not run")
        limit, lowered = self._limit()
        worst, where = max((gap, f"{q}, {name}") for q in self.questions for name, gap in q.gaps.items())
        prompts = ", ".join(map(str, sorted(self.counts[self.new].values(), reverse=True)))
        behind = ", ".join(map(str, sorted((self.counts[self.new][name] for at, name in self.places if at), reverse=True)))
        more = " and behind others" if behind == prompts else f", {behind} behind other tokens" if behind else ""
        ran = f"prompt graphs of {prompts} tokens from the start{more}, single tokens up to the last slot {self.last:,}"
        if self.reach[self.old] < self.slots[self.old]:
            ran += f" that both files reach (the old one has a table of {self.reach[self.old]:,} positions for {self.slots[self.old]:,} slots, and fails behind them)"
        if self.exchanged:
            ran += f", without {self.exchanged} of the {self.size:,} tokens, whose own scores are lower than the {self.hides:,.0f} with which the old file hides a slot"
        details = {
            "largest_difference": worst,
            "limit": limit,
            "tokens_left_out": self.exchanged,
            "position_range": [0, self.last],
            "short_old_table": self.reach[self.old] < self.slots[self.old],
            "slots": self.slots[self.new],
            "prompt_fallback": self.prompt_fallback, "score_fallback": self.score_fallback,
            "questions": [{"graph": q.program.signature, "position": q.start, "tokens": q.count, "largest_difference": max(q.gaps.values())} for q in self.questions],
        }
        bent = max(self.wrong.gaps.values())
        decision = self._judge(limit) if max(worst, bent) >= limit else None
        if worst < limit:
            line = Line(True, f"{ran}: largest difference {worst:.1e}, a fault begins at {limit:.1g}{lowered}", details)
        elif decision and not decision.fault:
            line = Line(True, f"{ran}: largest difference {worst:.1e}", details)
        else:
            fault = decision.fault if decision else _first_fault(self.questions, limit)
            line = Line(False, f"{fault}; the limit is {limit:.1g}{lowered}; the largest difference is {worst:.1e} ({where})", details)
        if self.prompt_fallback:
            line = line._replace(sentence=f"{line.sentence}. {DECODE_READ}")
        what = f"the test must notice a wrong copy: with every second row of one matrix {100 * (self.wrong.wrong - 1):.0f} % too large (layer {self.layer}, behind the attention) the largest difference is {bent:.1e}"
        details = {"factor": self.wrong.wrong, "layer": self.layer, "largest_difference": bent, "limit": limit}
        if decision and decision.fault and not decision.control:
            control = Line(False, "not run")
        elif bent > limit and (not decision or decision.control):
            control = Line(True, f"{what}, and the test refuses that", details)
        else:
            control = Line(False, f"{what}: the test does not notice it, so the line above proves nothing", details)
        return decision.report(line, control) if decision else (line, control)

    def _judge(self, limit):
        return None

    def _branches(self):
        return Branches(self.size) if self.programs[self.new]["decode"].routers else nullcontext()

    def _lowest_score(self):
        return min(min(limits.lowest.values(), default=0.) for limits in self.limits.values())

    def _digits(self):
        return -self._lowest_score() * 2**-24

    def _limit(self):
        """(the limit, why it is lower than usual).

        A model with very low scores loses digits: in 32 bits a score of -11,000 is only known to 0.0007, and the weight that a slot gets
        from it no better. Two right graphs can differ by as much then. The limit is lowered below that only where the planted
        fault stays under it and the two graphs agree far better than these digits promise."""
        digits = self._digits()
        limit, bent = max(LIMIT, digits), max(self.wrong.gaps.values())
        worst = max((gap for question in self.questions for gap in question.gaps.values()), default=digits)
        if bent <= limit and bent / 2 > max(min(digits, worst), ROUNDING):
            return bent / 2, ", lower than usual because one wrong matrix does so little in this model"
        return limit, ""

    def _read(self):
        """The old file reads the text. Its cache and its scores are the measure for the new file."""
        programs, counts, questions, at = self.programs[self.old], self.counts[self.old], [], 0
        by_size = sorted(counts, key=counts.get, reverse=True)
        new = self.programs[self.new]
        ends = {at + new[name].count - 1 for at, name in self.places if "logits" in new[name].outputs}

        def measures():
            found = {at: Question(programs["decode"], at, text=self.text) for at in sorted(self.decode_positions | ends)}
            found[self.last] = Question(programs["last"], self.last, text=self.text)
            return found

        self.measure = measures()
        # A running matrix has no slot axis. Stop and save it at both ends of each
        # question. The last part may be shorter than the smallest prompt graph.
        running = any(n.startswith(RUNNING) for n in programs["decode"].inputs)
        stops = {self.size}
        if running:
            stops |= {p for start, n in self.places for p in (start, start + new[n].count)}
            stops |= {p for start in self.measure for p in (start, start + 1) if p <= self.size}
        for stop in sorted(stops):
            while at < stop:
                name = next((n for n in by_size if counts[n] <= stop - at), by_size[-1])
                start = at if running else min(at, self.size - counts[name])
                if running and start + counts[name] > programs[name].slots:
                    # Even the blank rows must fit in the physical key cache.
                    questions.append(Question(programs["decode"], at, writes=True))
                    at += 1
                    continue
                filled = min(stop - start, counts[name])
                questions.append(Question(programs[name], start, counts[name], writes=True, filled=filled))
                at = start + filled
        limits = self.limits[self.old]
        try:
            ask([*questions, *self.measure.values()], self.text, self.threads, self._keep, on_attention=limits.look, branches=self.branches)
        except Broken as error:
            if error.question.program.signature not in counts:
                raise
            self.prompt_fallback = True
            if self.branches:
                self.branches.reset()
            self.text.cache.clear()
            self.measure = measures()
            limits.lowest.clear()
            limits.faults.clear()
            kernels = prompt_kernels(programs[name] for name in counts)

            def look(question, op, causal, values, pool):
                limits.look(question, op, causal, values, pool, kernels if question.writes else None)

            try:
                read_decode(programs["decode"], [self.text], self.threads, self._keep, look, self.measure.values(), self.branches)
            except Broken:
                raise error from None

    def _keep(self, question, name, before, after):
        text = question.text or self.text
        _keep_rows(question, name, after, text)

    def _compare(self):
        programs = self.programs[self.new]
        self.questions = [Question(programs[name], at, programs[name].count) for at, name in self.places]
        self.questions += [Question(programs["decode"], at) for at in sorted(self.decode_positions)]
        self.questions.append(Question(programs["last"], self.last))
        self.wrong = Question(programs["decode"], self.size - 1, wrong=True)
        self.layer, self.matrix = matrix_in_the_middle(self.new)
        self._ask([*self.questions, self.wrong])
        if max(self.wrong.gaps.values()) <= self._limit()[0]:
            # The large scores of this model round by about as much as this fault changes, so take one ten times as large.
            self.wrong = Question(programs["decode"], self.size - 1, wrong=1 + 10 * (WRONG - 1))
            self._ask([self.wrong])

    def _ask(self, questions):
        ask(questions, self.text, self.threads, self._measure, self.matrix, self.limits[self.new].look, self.branches)
        for question in questions:
            if "logits" in question.answers:
                measure = self.measure[question.start + question.count - 1]
                plain, graph = measure.answers["logits"], question.answers["logits"]
                if self.add_cap:
                    plain = 30 * np.tanh(plain * np.float32(1 / 30))
                if getattr(self, "dash", False):
                    from .check_ocr_dash import checked_scores
                    graph, plain = checked_scores(graph, plain)
                question.compare("scores", plain, graph)

    def _measure(self, question, name, before, after):
        """The new rows of a cache must be those of the old file, and the graph must leave all other rows alone."""
        start, end = question.start, question.start + question.count
        known = self.text.cache[name]
        if name.startswith(RUNNING):
            expected = known[end] if end <= self.size else self.measure[start].rows[name]
            question.compare(name, expected, after)
            return
        if name.startswith(HISTORY):
            expected = np.concatenate([before, known[start:end]])[-len(before) :] if end <= self.size else self.measure[start].rows[name]
            if name.startswith("kv_cache_mc_"):
                expected = expected[-len(after):]
            question.compare(name, expected, after, np.abs(known).max())
            return
        rows = known[start:end] if end <= self.size else self.measure[start].rows[name]
        untouched = np.array_equal(before[:start], after[:start]) and np.array_equal(before[end:], after[end:])
        if after.dtype == np.int8:
            question.gaps[name] = 0. if untouched and same_steps(rows, after[start:end]) else np.inf
        elif untouched:
            question.compare(name, rows, after[start:end], np.abs(known).max())
        else:
            question.gaps[name] = np.inf


def _keep_rows(question, name, after, text):
    """Keep the rows written by a question, or the running state at the end of it."""
    start, end = question.start, question.start + question.filled
    if name.startswith(RUNNING):
        if question.writes:
            text.cache.setdefault(name, {})[end] = after
        else:
            question.rows[name] = after
        return
    rows = after[start:end]
    if name.startswith(HISTORY):
        rows = question.rows.pop(name) if question.writes else after
    if question.writes:
        if name not in text.cache:
            text.cache[name] = np.zeros((len(text.tokens), *after.shape[1:]), "f4")
        text.cache[name][start:end] = rows
    else:
        question.rows[name] = rows.copy()


def _prompt_graphs(file):
    """{signature: how many tokens it reads}."""
    names = [name for name in file.decoder.signatures if name != "decode" and "input_pos" in file.decoder.ports(name)[0]]
    if not names:
        raise Refused(f"{file.path} has no graph that reads a prompt.")
    return {name: Program(file.decoder, name).count for name in names}


def _gap(a, b, size=None):
    if not np.isfinite(a).all() or not np.isfinite(b).all() or size is not None and not np.isfinite(size):
        return np.inf
    if np.array_equal(a, b):
        return 0.
    gap = np.inf if size == 0 or not a.any() or not b.any() else float(np.abs(a - b).max() / (np.abs(a).max() if size is None else size))
    return gap if np.isfinite(gap) else np.inf
