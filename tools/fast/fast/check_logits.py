"""Two lines of the test: do both files compute the same, and would this comparison notice a wrong one?

The old file reads a text: some ordinary sentences, then random tokens. That gives a filled cache, and the scores behind some of its
positions. The new file then answers single questions from this cache: every prompt graph reads its part of the text once from the
start and once behind other tokens, and the graph for one token runs at the start, in the middle, at the end of the text and in the
last slot of the cache. The slots behind the position in question hold the rest of the text, which the mask has to hide.

The control asks one of these questions again with a wrong copy of the new graph: in one matrix the scales of every second row are
1 % too large. If all of them were, a model with a norm behind this matrix would divide the fault out again. Where even this copy
stays below the limit, the limit is lowered to half of what it does: the comparison has to notice it."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .check_file import TYPE, Line, Refused, layers, matrices, tables
from .check_limits import Limits
from .check_run import Program, look_up, multiply
from .check_text import ordinary_tokens

LIMIT = 1e-4  # a larger difference is a fault, measured against the largest number in the same scores or the same cache
ROUNDING = 1e-6  # so far apart can two right graphs be in 32 bits, because they add the same numbers in another order
WRONG = 1.01
BEHIND = 200  # at least so many tokens stand in front of a prompt graph that runs behind others
ORDINARY = 200  # so many tokens of the text are ordinary ones, or five eighths of a short text


class Broken(Exception):
    """A graph gave an error instead of an answer."""


class Question:
    """One run of a graph: it reads `count` tokens of the text from `start` on."""

    def __init__(self, program, start, count=1, writes=False, wrong=False):
        self.program, self.start, self.count, self.writes, self.wrong = program, start, count, writes, wrong
        self.values, self.answers, self.rows, self.gaps = {}, {}, {}, {}

    def __str__(self):
        what = f"{self.program.signature} " + ("from the start" if self.start == 0 else f"at position {self.start:,}")
        return what + (" (the last slot)" if self.start == self.program.slots - 1 else "")


class Text:
    """What both files read, and the cache that the old file makes of it: {name: [slots, 1, heads, numbers of a head]}."""

    def __init__(self, tokens):
        self.tokens, self.cache = tokens, {}

    def of(self, question):
        """The tokens of a question. A position behind the text gets one from its beginning again."""
        return np.take(self.tokens, np.arange(question.start, question.start + question.count), mode="wrap").astype("i4")

    def port(self, question, name):
        """The value of an input of the graph, as the runtime would give it."""
        kind, shape = question.program.port(name)
        start, end = question.start, question.start + question.count
        if name in ("tokens", "token_ids"):
            return self.of(question).reshape(shape)
        if name == "input_pos":
            return self.positions(question).astype("i4").reshape(shape)
        if name == "param_tensor":
            value = np.zeros(shape, "i4")
            value[..., :3] = start, end, end
            return value
        if name == "mask":
            may_look = self.may_look(question, shape[-1])
            value = may_look if kind == TYPE.BOOL else np.where(may_look, 0, np.finfo("f4").min).astype("f4")
            return value.reshape(shape)
        if not name.startswith("kv_cache_"):
            raise Refused(f"{question.program.graph.file.path}: these checks do not know the input {name}.")
        value = np.zeros(shape, "f4")
        if name in self.cache:
            slots_first(value, question.program.slots)[: len(self.cache[name])] = self.cache[name]
        return value

    def positions(self, question):
        return np.arange(question.start, question.start + question.count)

    def may_look(self, question, slots):
        """[tokens, slots]: which slots a token sees."""
        slots, places = np.arange(slots)[None], self.positions(question)[:, None]
        return (slots <= places) & ((slots < len(self.tokens)) | (slots >= question.start))  # no look at slots that were never filled


def slots_first(cache, slots):
    """The same cache with its slots as the first dimension, whatever the order in the file."""
    axes = [axis for axis, n in enumerate(cache.shape) if n == slots]
    if len(axes) != 1:
        raise Refused(f"a cache of the shape {list(cache.shape)}: these checks can not tell its {slots} slots from the rest.")
    return np.moveaxis(cache, axes[0], 0)


def ask(questions, text, threads, on_cache=None, wrong_matrix=None, on_attention=None):
    """Runs all questions in step, so that every matrix is unpacked once for all of them. The answers stay with the question, but
    each cache goes to `on_cache(question, name, slots before, slots after)` at once: all of them together would be large.
    `on_attention(question, operator, whether it is causal, values, pool)` sees every odml.sdpa_transposed right after it has run."""
    with ThreadPoolExecutor(threads) as pool:
        for question in questions:
            if "embeddings" in question.program.inputs:
                question.values[question.program.inputs["embeddings"]] = _vectors(question, text, threads)
        for d in range(max(q.program.depths for q in questions)):
            here = [q for q in questions if d < q.program.depths]
            for question in here:
                _run(question, d, text, threads, on_cache, on_attention and (lambda *a: on_attention(*a, pool)))
            _multiply([(q, product) for q in here for product in q.program.products[d]], pool, wrong_matrix)
            for question in here:
                _finish(question, d)


def _run(question, d, text, threads, on_cache, on_attention):
    program, values = question.program, question.values
    names = {i: name for name, i in program.inputs.items()}
    wanted = program.needs(d) + [p.source for p in program.products[d]]
    values.update({i: text.port(question, names[i]) for i in wanted if i in names and i not in values})
    before = {names[i]: values[i] for i in wanted if i in names}
    try:
        values.update(program.run(d, values, threads))
    except (RuntimeError, ValueError) as error:
        raise Broken(f"{question}: {' '.join(str(error).split())[:200]}") from error
    for op, causal in program.attentions[d] if on_attention and not question.wrong else ():
        on_attention(question, op, causal, values)
    for name, i in program.outputs.items():
        if i in values and name.startswith("kv_cache_"):
            on_cache(question, name, *(slots_first(cache, program.slots) for cache in (before[name], values.pop(i))))


def _multiply(jobs, pool, wrong_matrix):
    """The products of one depth. The questions that use the same matrix share one multiplication."""
    shared = {}
    for question, product in jobs:
        shared.setdefault((product.table, product.key), []).append((question, product))
    for (table, key), group in shared.items():
        inputs = [q.values[p.source].reshape(-1, *([] if table else [p.matrix.columns])) for q, p in group]
        rows = np.concatenate(inputs)
        matrix = group[0][1].matrix
        results = np.split(look_up(matrix, rows) if table else multiply(matrix, rows, pool), np.cumsum([len(x) for x in inputs])[:-1])
        for (question, product), result in zip(group, results):
            result = result.copy()
            if question.wrong and key == wrong_matrix:
                result[:, ::2] *= np.float32(WRONG)
            question.values[product.target] = result.reshape(product.shape)


def _finish(question, d):
    """Keeps the answers, and forgets what no later operator reads."""
    program, values = question.program, question.values
    question.answers.update({name: values[i].reshape(-1) for name, i in program.outputs.items() if i in values})
    for i in [i for i in values if program.last_use.get(i, -1) <= d]:
        del values[i]


def _vectors(question, text, threads):
    """The vectors of the tokens, for a graph that does not look them up itself. The file has small graphs for that, one for a single
    token and one or more for many at once. If none has the right size, a smaller one runs several times."""
    file, count, graphs = question.program.graph.file, question.count, {}
    for graph in file.helpers:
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
    _, shape = question.program.port("embeddings")
    return np.concatenate([part.answers["embeddings"] for part in parts]).reshape(shape)


class Comparison:
    """Runs both files. `run` returns the lines logits and control, and leaves in `limits` what the line limits needs."""

    def __init__(self, old, new, threads):
        self.old, self.new, self.threads = old, new, threads
        prompts = {file: _prompt_graphs(file) for file in (old, new)}
        slots = {file: file.decoder.slots() for file in (old, new)}
        shortest, longest = min(prompts[old].values()), max(prompts[new].values())
        self.size = min(max(longest + BEHIND, shortest), *slots.values())
        if self.size < max(longest, shortest):
            raise Refused(f"a prompt graph reads more tokens than the cache of {min(slots.values())} slots can hold.")
        self.programs = {file: self._programs(file, prompts[file], slots[file]) for file in (old, new)}
        self.slots, self.reach = slots, {file: min(p.reach() for p in self.programs[file].values()) for file in (old, new)}
        self.last = min(*slots.values(), self.reach[old]) - 1
        # Every prompt graph of the new file runs from the start, and once more behind other tokens.
        self.places = sorted({(at, name) for name, count in prompts[new].items() for at in (0, self.size - count)})
        self.counts = prompts
        self.rows = min(m.rows for file in (old, new) for m in tables(file))
        tokens = np.random.default_rng(0).integers(0, self.rows, self.size)
        ordinary = ordinary_tokens(old, min(ORDINARY, self.size * 5 // 8))
        tokens[: len(ordinary)] = ordinary
        self.text = Text(tokens)

        def reads(position):
            return "ordinary" if position < len(ordinary) else "random", int(tokens[position % len(tokens)])

        self.limits = {file: Limits(reads, self.programs[file]["decode"]) for file in (old, new)}

    def _programs(self, file, prompts, slots):
        """The graphs of a file by signature, and decode a second time as "last", with the cache as long as the file spells it.

        A length that is a prime number, such as 32,771, only holds the place of the length that the runtime puts there when it
        opens the file. The checks do the same with a short one, which saves most of the time. A length that is not prime is fixed: the
        runtime never changes it, and other numbers of the graph may be made of it."""
        short = _place_holder(slots) and self.size + 64 < slots
        length = self.size + 64 if short else slots
        cache = file.decoder.subgraph("decode").tensors[file.decoder.ports("decode")[0]["kv_cache_k_0"]].shape
        while short and length in cache:
            length += 1
        programs = {name: Program(file.decoder, name, length) for name in [*prompts, "decode"]}
        return programs | {"last": Program(file.decoder, "decode") if short else programs["decode"]}

    def run(self):
        if self.reach[self.new] < self.slots[self.new]:
            text = f"the new file has a table of {self.reach[self.new]:,} positions for a cache of {self.slots[self.new]:,} slots"
            return Line(False, f"{text}: behind them it gives an error on a CPU, and wrong answers on a GPU"), Line(False, "not run")
        try:
            self._read()
        except Broken as error:
            raise Refused(f"the old file itself gives an error, {error}") from error
        try:
            self._compare()
        except Broken as error:
            return Line(False, f"the new file gives an error, {error}"), Line(False, "not run")
        limit, lowered = self._limit()
        worst, where = max((gap, f"{q}, {name}") for q in self.questions for name, gap in q.gaps.items())
        prompts = ", ".join(str(n) for n in sorted(self.counts[self.new].values(), reverse=True))
        ran = f"prompt graphs of {prompts} tokens from the start and behind others, single tokens up to the last slot {self.last:,}"
        if self.reach[self.old] < self.slots[self.old]:
            ran += f" that both files reach (the old one has a table of {self.reach[self.old]:,} positions for {self.slots[self.old]:,} slots, and fails behind them)"
        details = {
            "largest_difference": worst,
            "limit": limit,
            "questions": [
                {"graph": q.program.signature, "position": q.start, "tokens": q.count, "largest_difference": max(q.gaps.values())} for q in self.questions
            ],
        }
        if worst < limit:
            line = Line(True, f"{ran}: largest difference {worst:.1e}, a fault begins at {limit:.1g}{lowered}", details)
        else:
            line = Line(False, f"{_first_fault(self.questions, limit)}; the limit is {limit:.1g}{lowered}; the largest difference is {worst:.1e} ({where})", details)
        bent = max(self.wrong.gaps.values())
        what = f"with every second row of one matrix 1 % too large (layer {self.layer}, behind the attention) the largest difference is {bent:.1e}"
        details = {"factor": WRONG, "layer": self.layer, "largest_difference": bent, "limit": limit}
        if bent > limit:
            control = Line(True, f"{what}, and the test refuses that", details)
        else:
            control = Line(False, f"{what}: the test does not notice it, so the line above proves nothing", details)
        return line, control

    def _limit(self):
        """(the limit, why it is lower than usual).

        A model with very low scores loses digits: in 32 bits a score of -11,000 is only known to 0.0007, and the weight that a slot gets
        from it no better. Two right graphs differ by as much then, so the limit is never lowered to that."""
        digits = max(-min(limits.lowest.values(), default=0) for limits in self.limits.values()) * 2**-24
        limit, bent = max(LIMIT, digits), max(self.wrong.gaps.values())
        if bent <= limit and bent / 2 > max(digits, ROUNDING):
            return bent / 2, ", lower than usual because one wrong matrix does so little in this model"
        return limit, ""

    def _read(self):
        """The old file reads the text. Its cache and its scores are the measure for the new file."""
        programs, counts, questions, at = self.programs[self.old], self.counts[self.old], [], 0
        by_size = sorted(counts, key=counts.get, reverse=True)
        while at < self.size:
            name = next((n for n in by_size if counts[n] <= self.size - at), by_size[-1])
            start = min(at, self.size - counts[name])  # the last graph may read some tokens a second time
            questions.append(Question(programs[name], start, counts[name], writes=True))
            at = start + counts[name]
        new = self.programs[self.new]
        ends = {at + new[name].count - 1 for at, name in self.places if "logits" in new[name].outputs}
        self.measure = {at: Question(programs["decode"], at) for at in sorted({0, self.size // 2, self.size - 1} | ends)}
        self.measure[self.last] = Question(programs["last"], self.last)
        ask([*questions, *self.measure.values()], self.text, self.threads, self._keep, None, self.limits[self.old].look)

    def _keep(self, question, name, before, after):
        rows = after[question.start : question.start + question.count]
        if question.writes:
            cache = self.text.cache.setdefault(name, np.zeros((self.size, *after.shape[1:]), "f4"))
            cache[question.start : question.start + question.count] = rows
        else:
            question.rows[name] = rows.copy()

    def _compare(self):
        programs = self.programs[self.new]
        self.questions = [Question(programs[name], at, programs[name].count) for at, name in self.places]
        self.questions += [Question(programs["decode"], at) for at in sorted({0, self.size // 2, self.size - 1})]
        self.questions.append(Question(programs["last"], self.last))
        self.wrong = Question(programs["decode"], self.size - 1, wrong=True)
        self.layer, matrix = _matrix_in_the_middle(self.new)
        ask([*self.questions, self.wrong], self.text, self.threads, self._measure, matrix, self.limits[self.new].look)
        for question in [*self.questions, self.wrong]:
            if "logits" in question.answers:
                measure = self.measure[question.start + question.count - 1]
                question.gaps["scores"] = _gap(measure.answers["logits"], question.answers["logits"])

    def _measure(self, question, name, before, after):
        """The new rows of a cache must be those of the old file, and the graph must leave all other rows alone."""
        start, end = question.start, question.start + question.count
        known = self.text.cache[name]
        rows = known[start:end] if end <= self.size else self.measure[start].rows[name]
        untouched = np.array_equal(before[:start], after[:start]) and np.array_equal(before[end:], after[end:])
        question.gaps[name] = _gap(rows, after[start:end], np.abs(known).max()) if untouched else np.inf


def _prompt_graphs(file):
    """{signature: how many tokens it reads}."""
    names = [name for name in file.decoder.signatures if name != "decode" and "input_pos" in file.decoder.ports(name)[0]]
    if not names:
        raise Refused(f"{file.path} has no graph that reads a prompt.")
    return {name: Program(file.decoder, name).count for name in names}


def _place_holder(n):
    return n > 1000 and all(n % d for d in range(2, int(n**0.5) + 1))


def _matrix_in_the_middle(file):
    """(layer, key) of the matrix behind the attention of a layer in the middle: it stands alone in every form of the graph."""
    middle = max(1, layers(file.decoder) // 2)
    return middle - 1, next(m.identity for place, m in matrices(file.decoder, "decode") if place == (middle, 1))


def _gap(a, b, size=None):
    """The largest difference, as a part of the largest number."""
    gap = float(np.abs(a - b).max() / (np.abs(a).max() if size is None else size))
    return gap if np.isfinite(gap) else np.inf


def _first_fault(questions, limit):
    """The first layer in which a difference shows, over all questions: later layers only pass it on."""
    faults = []
    for question in questions:
        for name, gap in question.gaps.items():
            if gap >= limit:
                layer = int(name.rsplit("_", 1)[1]) if name != "scores" else 1 << 20
                faults.append((layer, name, str(question)))
    layer, name, question = min(faults)
    return f"{question}: " + ("the scores differ" if name == "scores" else f"the cache differs from layer {layer} on")
