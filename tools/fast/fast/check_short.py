"""The input of the line "limits": short texts, in which a low score does harm.

A low score only counts when a token sees no better one, and the first tokens of a text see the least. So besides the text of the
line "logits" a file reads
- a conversation as its own template writes it, with a system message and without
- up to 1,024 special tokens alone, through all layers
- single entries up to the first attention. A bound can cover them all. After other layers, a sample can suffice.
- more random tokens, through all layers, when the keys have a bias. A query that points against the bias gets a low score from every
  key, and then no other token helps, wherever it stands. Qwen2.5 1.5B does that to the marks of every conversation.

Many such texts go through a prompt graph at once: the mask keeps them apart."""
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryFile

import numpy as np
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

from .chat_template import TemplateError, parts, render
from .check_experts import compute, is_moe, release
from .check_half import range_check
from .check_file import Line, Refused, tables
from .check_limits import NEAR, Limits, attention_mask, compare_limits, prompt_kernels
from .check_logits import DECODE_READ, Broken, Question, Text, _finish, _keep_rows, _multiply, _run, _vectors, ask, read_decode
from .check_run import Program, attributes
from .check_text import Vocabulary, first_special
from .gated_delta import KEY_WIDTH

QUESTIONS = "What is the capital of France?", "Name three old songs!"  # what both prompts have in common stands in every conversation
SYSTEM = "You are a helpful assistant."
LARGE = 16384  # a vocabulary with more entries than this is read in steps where each entry costs much
STEPS = 512, 4096, 32768  # so many entries first, and more only if a score comes near the limit
MORE = 4  # so many prompts of random tokens more for a model whose keys have a bias


class Packed(Text):
    """Many short texts in one run of a prompt graph. Each begins at position 0 and sees nothing of the others."""

    def __init__(self, texts, count):
        texts = [*texts, *[texts[0][:1]] * (count - sum(map(len, texts)))]
        super().__init__(np.concatenate(texts).astype("i4"))
        self.number = np.repeat(np.arange(len(texts)), [len(text) for text in texts])
        self.position = np.concatenate([np.arange(len(text)) for text in texts])
        self.after = None

    def run(self, program, d, values, threads):
        # A low score can require the same check in the open file. Its convolution
        # and update are separated by ordinary operators, so reset each in turn.
        self.after = None
        if d in program.custom:
            return program.custom_layer(d, values, threads, self)
        # The next change of basis must see the linear-attention output
        # computed separately for each independent input in the packed check.
        ops = program.operators[d]
        outputs = {b.outputs[0] for _, b in getattr(program, "independent", {}).get(d, [])}
        outputs.update(o.outputs[0] for o in ops if program.graph.name(o) == "odml.gated_delta_block")
        at = next((i for i, o in enumerate(ops) if outputs.intersection(o.inputs)), None) if outputs else None
        if at is None:
            return super().run(program, d, values, threads)
        from .check_kernels import _run

        if program.ready[0] != d:
            program.ready = d, {}
        ends = set(program.gives(d))

        def run(part, wanted, inputs):
            targets = [int(i) for o in part for i in o.outputs if i in wanted]
            return dict(zip(targets, _run(program, part, targets, inputs, threads, program.ready[1]), strict=True))

        self.after = lambda inputs: run(ops[at:], ends, inputs)
        return run(ops[:at], ends | {i for o in ops[at:] for i in o.inputs}, values)

    def depthwise(self, program, op, joined):
        rows = joined.reshape(-1, joined.shape[-1])[-program.count:]
        w = program.graph.constant(program.sub.tensors[op.inputs[1]]).reshape(-1, rows.shape[1])
        return self._mix(rows, w).reshape(program.sub.tensors[op.outputs[0]].shape)

    def convolution(self, program, op, have):
        """Resets a convolution at each new text. Only rows of the last text stay in its state."""
        def fixed(i):
            return program.graph.constant(program.sub.tensors[op.inputs[i]])

        rows = have[op.inputs[0]][0]
        total = self._mix(rows, fixed(2).reshape(-1, rows.shape[1]))
        if "channels_last" in attributes(op):  # the convolution of a Mamba layer has a bias
            total = total + fixed(3).reshape(-1)
        have[op.outputs[0]] = (total / (1 + np.exp(-total)))[None]
        state = np.zeros_like(have[op.inputs[1]])
        kept = min(1 + int(self.position[-1]), state.shape[1])
        state[0, -kept:] = rows[-kept:]
        have[op.outputs[1]] = state

    def update(self, op, q, k, v, take, decay, state, count=None):
        from .gated_delta import custom_update

        if v.shape[2] == 3 * len(self.position):
            # Each token has three writes. Reset only at the start of a new text.
            decay = decay.copy()
            decay[:, :, 3 * np.flatnonzero(self.position == 0)] = -np.inf
            return custom_update(op, q, k, v, take, decay, state)
        if not self.position.any() and not state.any():
            # Each token sees only its own outer product.
            inner = np.repeat((q * k).sum(-1), v.shape[1] // k.shape[1], axis=1)
            out = v * take[..., None] * inner[..., None]
            _, new = custom_update(op, *(a[:, :, -1:] for a in (q, k, v, take, decay)), state)
            return out, new
        starts = np.flatnonzero(self.position == 0)
        out = np.empty_like(v)
        for first, last in zip(starts, [*starts[1:], len(self.position)]):
            part = [x[:, :, first:last] for x in (q, k, v, take, decay)]
            # Packed texts contain no padding. A position of zero begins another text, even in a counted graph.
            out[:, :, first:last], new = custom_update(op, *part, state)
        return out, new

    def separate(self, program, d, values):
        """A convolution has no attention mask. At the start of each packed text its history must be zero again."""
        for step, block in getattr(program, "independent", {}).get(d, []):
            self._linear(program, step, block, values)
        for op in program.operators[d]:
            if program.graph.name(op) == "odml.gated_delta_block":
                step = next(o for o in program.operators[d] if op.inputs[0] in o.outputs)
                self._linear(program, step, op, values)
            if program.graph.name(op) != "odml.short_conv_step" or op.outputs[0] not in values:
                continue
            if attributes(op).get("is_gated") is False:
                continue
            a, b, c = np.split(values[op.inputs[0]][0], 3, axis=1)
            rows = a * c
            w = program.graph.constant(program.sub.tensors[op.inputs[2]]).reshape(-1, a.shape[1])
            at = np.flatnonzero(self.position < len(w) - 1)
            total = np.zeros_like(a[at])
            for lag in reversed(range(len(w))):
                keep = self.position[at] >= lag
                total[keep] += rows[at[keep] - lag] * w[-1 - lag]
            values[op.outputs[0]][0, at] = b[at] * total

        if self.after:
            values.update(self.after(values))
            self.after = None

    def _mix(self, rows, w):
        if not self.position.any():
            return rows * w[-1]
        total = np.zeros_like(rows)
        for lag in reversed(range(len(w))):
            at = np.flatnonzero(self.position >= lag)
            total[at] += rows[at - lag] * w[-1 - lag]
        return total

    def _linear(self, program, step, block, values):
        """A packed conversation starts with both states empty. For the vocabulary
        every row starts afresh, so q reads only the rank-one correction of its own k."""
        from . import gated_delta

        def fixed(i):
            return program.graph.constant(program.sub.tensors[i])

        rows = values[step.inputs[0]][0]
        w = fixed(step.inputs[2]).reshape(-1, rows.shape[1])
        total = self._mix(rows, w)
        mixed = total / (1 + np.exp(-total))
        a = attributes(block)
        gates = values[block.inputs[1]][0]
        log, bias, gain = map(fixed, block.inputs[2:5])
        if not self.position.any():
            y = _alone(a, mixed, gates, gain, len(log))
        else:
            empty = np.zeros(program.sub.tensors[block.inputs[5]].shape, "f4")
            starts = np.flatnonzero(self.position == 0)
            y = np.empty((len(rows), len(log) * len(gain)), "f4")
            for first, last in zip(starts, [*starts[1:], len(rows)]):
                y[first:last] = gated_delta.kernel(a, mixed[None, first:last], gates[None, first:last], log, bias, gain, empty)[0][0]
        values[block.outputs[0]] = y[None]

    def positions(self, question):
        return self.position

    def may_look(self, question, slots):
        seen = np.zeros((question.count, slots), "?")
        seen[:, : question.count] = np.tril(self.number[:, None] == self.number[None])
        return seen


def _alone(a, mixed, gates, gain, heads):
    """Linear attention on independent single tokens. The old matrix is zero, so its fade drops out."""
    width = heads * len(gain)
    keys = (mixed.shape[1] - width) // 2
    q, k, v = np.split(mixed, [keys, 2 * keys], axis=1)
    z, b, _ = np.split(gates, [width, width + heads], axis=1)

    def unit(x):
        x = x.reshape(len(x), -1, KEY_WIDTH)
        return x / np.sqrt((x * x).sum(-1, keepdims=True) + a["eps"])

    dots = (unit(q) * unit(k)).sum(-1) / np.float32(KEY_WIDTH ** 0.5)
    take = np.repeat(dots, heads // dots.shape[1], axis=1) / (1 + np.exp(-b))
    y = v.reshape(len(v), heads, -1) * take[..., None]
    y = y / np.sqrt((y * y).mean(-1, keepdims=True) + a["norm_eps"]) * gain
    return y.reshape(z.shape) * z / (1 + np.exp(-z))


class Beginning(Program):
    """The part of a graph that leads to the queries, the keys and the mask of its first attention."""

    def __init__(self, graph, signature, slots=None, angles=None):
        self.angles = angles
        super().__init__(graph, signature, slots)

    def _sort(self):
        super()._sort()
        last = min(d for d in self.attentions if self.attentions[d])
        attention = self.attentions[last][0]
        wanted, self.outputs = {int(attention[0].inputs[n]) for n in (0, 1, 3)}, {}
        self.layer = next(int(n.rsplit("_", 1)[1]) for n, i in self.graph.ports(self.signature)[1].items() if i == attention[0].inputs[1])
        self.attentions = {d: [attention] if d == last else [] for d in range(last + 1)}
        if self.angles:
            self.outputs = dict(zip(("cos", "sin"), self.angles, strict=True))
            wanted = set(self.angles)
            self.attentions[last] = []
        self.products[last] = []
        for d in range(last, -1, -1):
            self.products[d] = [p for p in self.products[d] if p.target in wanted]
            wanted |= {p.source for p in self.products[d]}
            leads = []
            for op in reversed(self.operators[d]):
                if op is not attention[0] and wanted & {int(i) for i in op.outputs}:
                    leads.insert(0, op)
                    wanted |= {int(i) for i in op.inputs}
            self.operators[d] = leads
        self.depths = last + 1
        self._models, self._room_for_models = {}, 16 << 20
        # A prompt kernel would share the states between successive words of the
        # vocabulary. Packed computes those layers for independent words instead.
        self.independent = {}
        for d in range(last + 1):
            ops = self.operators[d]
            blocks = [o for o in ops if self.graph.name(o) == "odml.gated_delta_block"]
            for block in blocks:
                step = next(o for o in ops if block.inputs[0] in o.outputs)
                self.independent.setdefault(d, []).append((step, block))
                ops.remove(step)
                ops.remove(block)

    def model_content(self, d):
        # The vocabulary reaches this short embedding graph many times.
        if d in self._models:
            return self._models[d]
        data = super().model_content(d)
        if "embeddings" in self.inputs and len(data) <= self._room_for_models:
            self._models[d] = data
            self._room_for_models -= len(data)
        return data

    def gives(self, d):
        ends = super().gives(d)
        made = {i for op in self.operators[d] for i in op.outputs}
        return ends + [int(b.inputs[1]) for _, b in self.independent.get(d, []) if b.inputs[1] in made and b.inputs[1] not in ends]


def low_scores(comparison, alone=False, *, reply=False):
    """The line limits. `comparison` has run; or there is no old file, and the new one has read its text `alone`."""
    vocabulary, old, new = Vocabulary(comparison.new), comparison.limits[comparison.old], comparison.limits[comparison.new]
    if alone:
        old = Limits(None, comparison.programs[comparison.new]["decode"])
    sweep_decode = False

    def read(file, limits, decode=None):
        nonlocal sweep_decode
        if getattr(file, "kv_scales", None):
            return ""
        what = []
        programs = [comparison.programs[file][name] for name in sorted(comparison.counts[file], key=comparison.counts[file].get)]
        programs = [program for program in programs if any(program.attentions.values())]
        single = comparison.programs[file]["decode"]
        # If prompts omit a decode layer, check it in both files.
        if limits.decode and not reply:
            sweep_decode |= bool(prompt_kernels([single]).keys() - prompt_kernels(programs).keys())
        if limits.decode and (sweep_decode or reply and (decode is None or not programs)):
            what.append(_all_layers(single, comparison.rows, limits, comparison.threads, vocabulary=vocabulary))
        if programs:
            what.append(read_short_texts(programs, vocabulary, comparison.rows, limits, comparison.threads, decode, alone=alone, reply=reply, swept=bool(what)))
        return ", ".join(what)

    try:
        what = read(comparison.new, new)
    except Broken as error:
        return Line(False, f"the new file gives an error, {error}")
    fallback = False
    if new.faults and not alone:
        old.whole = new.read_whole  # a fault of both files has to be found in both
        decode = comparison.programs[comparison.old]["decode"]
        lowest, faults, reads = old.lowest.copy(), old.faults.copy(), old.reads
        try:
            fallback = comparison.prompt_fallback
            read(comparison.old, old, decode if fallback else None)
        except Broken as error:
            if fallback:
                raise Refused(f"the old file itself gives an error, {error}") from error
            old.lowest, old.faults, old.reads = lowest, faults, reads
            try:
                read(comparison.old, old, decode)
            except Broken:
                raise Refused(f"the old file itself gives an error, {error}") from error
            fallback = True
    line = compare_limits(old, new, vocabulary.word, what)
    return line._replace(sentence=f"{line.sentence}. {DECODE_READ}", details=line.details | {"prompt_fallback": True}) if fallback else line


def read_short_texts(programs, vocabulary, rows, limits, threads, decode=None, *, alone=False, reply=False, swept=False):
    """Lets the prompt graphs of a file read them, the shortest one that has room; `limits` gets every score. `programs` begins with the
    shortest. Returns words for what was read."""
    program = programs[-1]
    prompts, common = conversations(program.graph.file, vocabulary)
    names = first_special(vocabulary.special)
    special = sorted({vocabulary.special[name] for name in names if vocabulary.special[name] < rows})
    texts = [("conversation", prompt[: program.count]) for prompt in prompts] + [("special", [token]) for token in special]
    beginning = Beginning(program.graph, program.signature, program.slots)
    if biased := any(p.matrix.bias is not None for products in beginning.products.values() for p in products):
        size = min(64, program.count)
        texts += [("random", text) for text in np.random.default_rng(1).integers(0, rows, (MORE * program.count // size, size))]
    while texts:
        now, size = [], 0
        while texts and size + len(texts[0][1]) <= program.count:
            size += len(texts[0][1])
            now.append(texts.pop(0))
        fits = next(p for p in programs if p.count >= size)
        if decode is not None:
            _read_separate(now, decode, limits, threads, prompt_kernels([fits]), common)
            continue
        text = Packed([tokens for _, tokens in now], fits.count)

        def reads(position):
            token, number = int(text.tokens[position]), text.number[position]
            kind = now[number][0] if number < len(now) else "special"
            return "ordinary" if kind == "conversation" and token not in common else kind, token

        limits.reads = reads
        ask([Question(fits, 0, fits.count)], text, threads, on_cache=lambda *_: None, on_attention=limits.look)
    bound = limits.vocabulary = every = None
    if reply and decode is None:
        every = _all_layers(program, rows, limits, threads, vocabulary=vocabulary)
    elif decode is None:
        bound = _read_vocabulary(beginning, rows, limits, threads, alone=alone, vocabulary=vocabulary)
    elif any(decode.attentions.values()):
        kernels = prompt_kernels([program])
        if reply:
            every = _all_layers(decode, rows, limits, threads, kernels, vocabulary=vocabulary)
        else:
            _read_vocabulary(Beginning(decode.graph, decode.signature, decode.slots), rows, limits, threads, kernels)
    first = " in the first attention" if swept else ""
    what = [f"{len(prompts)} conversations" if prompts else "no conversation (the file has no template that these checks can read)"]
    what += [f"{len(special):,} special tokens", every or f"all {rows:,} entries of the vocabulary alone{first}"]
    if scan := limits.vocabulary:
        sample = "sample, " if scan["read"] < rows and bound is None else ""
        what[-1] = f"{scan['read']:,} of {rows:,} entries of the vocabulary alone{first} ({sample}lowest score {scan['lowest_score']:,.2f})"
        if bound is not None:
            what[-1] += f". A lower bound of {np.floor(bound):,.0f} covers the other {scan['bounded']:,} entries"
    if biased:
        what.append(f"{MORE * program.count:,} more random tokens, because the keys have a bias: it can sink all scores of a token at once")
    return ", ".join(what)


def _read_separate(now, decode, limits, threads, kernels, common):
    """Run each short text from an empty cache with the old graph for one token."""
    texts = {Text(np.asarray(tokens)): kind for kind, tokens in now}

    def keep(question, name, before, after):
        _keep_rows(question, name, after, question.text)

    def look(question, op, causal, values, pool):
        def reads(position):
            token, kind = int(question.text.tokens[position]), texts[question.text]
            return "ordinary" if kind == "conversation" and token not in common else kind, token

        limits.look(question, op, causal, values, pool, kernels, reads)

    read_decode(decode, texts, threads, keep, look)


def _self_scores(question, op, values):
    q, k = (values[int(i)] for i in op.inputs[:2])
    if k.dtype == np.int8:
        k = k.astype("f4") * question.program.sub.tensors[op.inputs[1]].quantization.scale[0]
    mask = attention_mask(op, values) if op.inputs[3] in values else question.text.port(question, "mask")
    allowed = np.broadcast_to((mask if mask.dtype == bool else mask > -1)[0], (*q.shape[1:3], mask.shape[-1]))
    group = q.shape[1] // k.shape[1]
    heads = [np.einsum("rn,rn->r", q[0, h], k[0, h // group, allowed[h].argmax(1)]) for h in range(q.shape[1])]
    return np.min(heads, 0).reshape(question.count, -1).min(1)


def _all_layers(program, rows, limits, threads, prompt=None, *, vocabulary=None):
    """Run isolated tokens up to and including the last attention, without the output matrix. One entry goes through every layer, so a large
    vocabulary begins with a few entries. They stand for all if the scores of every layer stay far from its limit. With 16-bit products every entry
    has to pass the range check as well. Returns words for what was read."""
    from copy import copy

    run = copy(program)
    last = max(d for d, group in run.attentions.items() if group)
    run.depths = last + 1
    run.products = program.products.copy()
    run.products[last] = []
    layers = {i: int(name.rsplit("_", 1)[1]) for name, i in run.outputs.items() if name.startswith("kv_cache_k_")}
    attentions = [(op.inputs[1], layers[op.inputs[1]], limits.kernels(run, (op, causal)) + (prompt or {}).get(layers[op.inputs[1]], []))
                  for group in run.attentions.values() for op, causal in group]
    scores = {cache: np.empty(rows, "f4") for cache, _, _ in attentions}

    def look(question, op, causal, values, pool):
        scores[op.inputs[1]][question.text.tokens] = _self_scores(question, op, values)

    batch = max(1, min(64, 65536 // run.slots)) if run.count == 1 else 1
    part = "decode" if run.signature == "decode" and not prompt else "prompt"
    steps = () if rows <= LARGE or part in limits.whole or getattr(run.sub, "half_products", None) else STEPS
    order = _by_length(run, rows) if steps else None
    read = np.zeros(rows, bool)
    for count in (*steps, rows):
        take = _few(run, order, vocabulary, count) if count < rows else np.ones(rows, bool)
        tokens = np.flatnonzero(take & ~read)
        for start in range(0, len(tokens), batch * run.count):
            group = [Question(run, 0, run.count, text=Packed(np.take(tokens, np.arange(i, i + run.count), mode="wrap")[:, None], run.count))
                     for i in range(start, min(len(tokens), start + batch * run.count), run.count)]
            ask(group, None, threads, on_cache=lambda *_: None, on_attention=look)
        read |= take
        for cache, layer, _ in attentions:
            _finite(scores[cache][read], layer, np.flatnonzero(read))
        if read.all() or all(_far(scores[cache][read], kernels) for cache, _, kernels in attentions):
            break
    for cache, layer, kernels in attentions:
        _record(limits, kernels, layer, scores[cache][read], sweep=True)  # a sample holds no fault, or it would have grown to all entries
    if read.all():
        limits.read_whole.add(part)
        return f"all {rows:,} entries through every attention layer"
    limits.sampled = True
    lowest = min(float(scores[cache][read].min()) for cache, _, _ in attentions)
    return f"{read.sum():,} of {rows:,} entries through every attention layer (sample, lowest score {lowest:,.2f})"


def _far(scores, kernels, lowest=np.inf):
    """Whether the scores of a sample leave so much room that no other entry can be expected at a limit."""
    lowest, tail = min(float(scores.min()), lowest), scores.mean(dtype="f8") - 10 * scores.std(dtype="f8")
    return all(lowest - limit > abs(limit) / 2 and tail > limit + NEAR for (_, limit, _), _ in kernels)


def own_scores(program, tokens, threads):
    """For each token the lowest score that it gives itself in the first attention. With something in front of it its best score is at least this one."""
    lowest = []

    def look(question, op, causal, values, pool):
        lowest.append(_self_scores(question, op, values))

    # Several whole linear layers can precede the first attention, and the graph for
    # one token asks about a single entry. Unpack the matrices once for a batch of
    # questions. Only the token IDs differ between them: every entry sees just itself
    # at position zero.
    batched = program.count == 1 or program.independent and "tokens" in program.inputs
    together = max(1, 2048 // program.count) if batched else 1
    mixtures = any(is_moe(program.graph, op) for ops in program.operators.values() for op in ops)
    batches = []
    for first in range(0, len(tokens), together * program.count):
        questions = []
        for at in range(first, min(len(tokens), first + together * program.count), program.count):
            text = Packed(np.take(tokens, np.arange(at, at + program.count), mode="wrap")[:, None], program.count)
            questions.append(Question(program, 0, program.count, text=text))
        if mixtures and len(tokens) > program.count:
            batches.append(questions)
        else:
            ask(questions, None, threads, on_attention=look)
    if batches:
        _together(program, batches, threads, look)
    return np.concatenate(lowest)[: len(tokens)]


def _advance(program, questions, threads, pool, look):
    """Like ask, but pause a batch at each mixture until all batches have reached it."""
    if "embeddings" in program.inputs:
        for q in questions:
            q.values[program.inputs["embeddings"]] = _vectors(q, q.text, threads)
    for d in range(program.depths):
        ops = program.operators[d]
        start = 0
        for at, op in enumerate(ops):
            if not is_moe(program.graph, op) or hasattr(program.sub, "execution") and op.outputs[0] not in program.mixtures:
                continue
            keep = set(program.gives(d)) | {p.source for p in program.products[d]} | {i for o in ops[at + 1:] for i in o.inputs}
            ends = keep | set(op.inputs[:3])
            targets = [i for o in ops[start:at] for i in o.outputs if i in ends]
            program.ready = d, {}
            for q in questions:
                if not start:
                    q.values.update({i: q.text.port(q, program.input_names[i]) for i in program.needs(d) if i in program.input_names and i not in q.values})
                q.values.update(program._parts(ops[start:at], targets, q.values.copy(), threads, q.text))
            yield op, d, keep
            start = at + 1
        if start:
            program.ready = d, {}
        for q in questions:
            if start:
                q.values.update(program._parts(ops[start:], program.gives(d), q.values.copy(), threads, q.text))
                q.text.separate(program, d, q.values)
            else:
                _run(q, d, q.text, threads, None, lambda *args: look(*args, pool), None)
            _finish(q, d, {p.source for p in program.products[d]})
        _multiply([(q, p) for q in questions for p in program.products[d]], pool, None, None)
        for q in questions:
            _finish(q, d)


def _together(program, batches, threads, look):
    """The input and output of a mixture can each exceed 3 GB. Map them
    only while needed, and spool the rest of the live values in batch order."""
    program.check_range = range_check(program)
    count = program.count
    size = sum(map(len, batches)) * count
    with ThreadPoolExecutor(threads) as pool, TemporaryFile() as saved, TemporaryFile() as new:
        steps = [_advance(program, group, threads, pool, look) for group in batches]
        previous = None
        while True:
            saved.seek(0)
            new.seek(0)
            at = pos = 0
            with TemporaryFile() as inputs, TemporaryFile() as outputs:
                for group, step in zip(batches, steps):
                    if previous is not None:
                        for q in group:
                            q.values = {i: np.fromfile(saved, dtype, length).reshape(shape) for i, (dtype, length, shape) in q.values.items()}
                            q.values[previous] = result[at:at + count][None].copy()
                            at += count
                        release(result)
                    op, depth, keep = next(step, (None, None, None))
                    if op is None:
                        continue
                    if not pos:
                        x, w, ids = (group[0].values[i] for i in op.inputs[:3])
                        shape = (size, x.shape[-1])
                        rows = np.memmap(inputs, "f4", "w+", shape=shape)
                        shares = np.empty((size, w.shape[-1]), w.dtype)
                        numbers = np.empty(shares.shape, ids.dtype)
                    for q in group:
                        for target, i in zip((rows, shares, numbers), op.inputs):
                            target[pos:pos + count] = q.values[i][0]
                        pos += count
                        _finish(q, depth, keep)
                        for i, v in q.values.items():
                            v.tofile(new)
                            q.values[i] = v.dtype, v.size, v.shape
                    release(rows)
                if op is None:
                    break
                saved, new = new, saved
                previous = op.outputs[0]
                result = np.memmap(outputs, "f4", "w+", shape=shape)
                have = dict(zip(op.inputs, (rows[None], shares[None], numbers[None])))
                compute(program, op, have, threads, output=result)


def _zero_angles(program, rows, threads, angles):
    """Check all the position lookups. Each word stands alone at zero."""
    from .check_score_bound import same_positions

    part = Beginning(program.graph, program.signature, program.slots, angles)
    if part.independent:
        return False
    for d in range(program.depths):
        if any(not p.table for p in part.products[d]):
            return False
        if {p.target for p in program.products[d] if p.table} != {p.target for p in part.products[d]}:
            return False
        for op in program.operators[d]:
            if program.graph.name(op) in ("GATHER", "GATHER_ND") and op not in part.operators[d]:
                return False
    if not same_positions(part, rows):
        return False
    question = Question(part, 0, part.count)
    ask([question], Packed(np.arange(part.count)[:, None], part.count), threads)
    return np.all(question.answers["cos"] == 1) and np.all(question.answers["sin"] == 0)


def _safe_bound(program, rows, kernels, threads):
    from .check_score_bound import Unknown, isolated
    from .errors import Unusable

    try:
        if found := isolated(program):
            bound, *angles = found
            if all(bound > limit + NEAR for (_, limit, _), _ in kernels) and _zero_angles(program, rows, threads, angles):
                return bound
    except (Unknown, Broken, Refused, Unusable, KeyError, ValueError, IndexError, TypeError, AttributeError):
        pass
    return None


def _by_length(program, rows):
    """The entries of the vocabulary, the one with the shortest embedding first. Unpack only a few rows at once."""
    from . import tiles

    table = tables(program.graph.file)[0]
    step = tiles.current.get().rows(table.columns)
    squared = np.empty(rows)
    for i in range(0, rows, step):
        x = table.floats(i, min(i + step, rows))
        squared[i:i + step] = np.einsum("ij,ij->i", x, x, dtype="f8")
    return np.argsort(squared, kind="stable")


def _sample(program, rows, vocabulary):
    """Include both ends of the range of embedding lengths."""
    order = _by_length(program, rows)
    take = np.zeros(rows, bool)
    take[:program.count] = True
    take[np.linspace(0, rows - 1, 8192, dtype=int)] = True
    take[order[:1024]] = take[order[-1024:]] = True
    special = (vocabulary or Vocabulary(program.graph.file)).special
    take[[i for i in special.values() if 0 <= i < rows]] = True
    return take


def _few(program, order, vocabulary, count):
    """Up to about `count` entries: half of them marks such as the one in front of a question, a quarter with the shortest and longest embeddings,
    and a quarter from all over the vocabulary."""
    rows = len(order)
    take = np.zeros(rows, bool)
    vocabulary = vocabulary or Vocabulary(program.graph.file)
    marks = [vocabulary.special[name] for name in first_special(vocabulary.special)]
    take[[i for i in marks if 0 <= i < rows][:count // 2]] = True
    take[order[:count // 8]] = take[order[-(count // 8):]] = True
    take[np.linspace(0, rows - 1, count // 4, dtype=int)] = True
    return take


def _finite(scores, layer, tokens=None):
    if not np.isfinite(scores).all():
        i = np.flatnonzero(~np.isfinite(scores))[0]
        token = i if tokens is None else tokens[i]
        raise Broken(None, f"the score of token {token} in layer {layer} is not finite")


def _read_vocabulary(program, rows, limits, threads, prompt=None, *, alone=False, vocabulary=None):
    kernels = limits.kernels(program, program.attentions[program.depths - 1][0]) + (prompt or {}).get(program.layer, [])
    # Every token must pass the range check for 16-bit products.
    shorten = alone and kernels and not getattr(program.sub, "half_products", None)
    covered = _safe_bound(program, rows, kernels, threads) if shorten and rows > program.count else None
    # Leave out the lookup and the projections of the attention itself.
    if (shorten and covered is None and rows > LARGE and program.layer > 0
            and any(not p.table for d in range(program.depths - 2) for p in program.products[d])):
        take = _sample(program, rows, vocabulary)
        tokens = np.flatnonzero(take)
        scores = own_scores(program, tokens, threads)
        _finite(scores, program.layer, tokens)
        if not _far(scores, kernels, min(limits.lowest.values(), default=np.inf)) and len(scores) < rows:
            # Restore token order for the worst entry, including ties.
            full = np.empty(rows, scores.dtype)
            full[take] = scores
            full[~take] = own_scores(program, np.flatnonzero(~take), threads)
            scores = full
            _finite(scores, program.layer)
        limits.vocabulary = dict(read=len(scores), total=rows, lowest_score=float(scores.min()))
    else:
        # Keep one full batch to exercise the packed graph and record observed scores.
        scores = own_scores(program, np.arange(program.count if covered is not None else rows), threads)
    if covered is not None:
        _finite(scores, program.layer)
        if not np.all(scores >= covered):
            scores = own_scores(program, np.arange(rows), threads)
            covered = None
        else:
            limits.vocabulary_bound = covered
            limits.vocabulary = dict(read=len(scores), bounded=rows - len(scores), total=rows, lowest_score=float(scores.min()))
    _record(limits, kernels, program.layer, scores, alone=alone)
    return covered


def _record(limits, kernels, layer, scores, *, sweep=False, alone=False):
    _finite(scores, layer)
    for (path, limit, cuts), part in kernels:
        off = scores < limit + (0 if cuts else NEAR)
        limits.lowest[path, part] = min(limits.lowest.get((path, part), np.inf), float(scores.min()))
        if off.any():
            fault = {"path": path, "part": part, "layer": layer, "limit": limit, "text": "vocabulary"}
            if not sweep:
                fault["entries"] = int(off.sum())
            tokens = [int(scores.argmin())] if alone else np.flatnonzero(off).tolist()
            for token in tokens:
                limits.faults[path, part, "vocabulary", layer, token] = fault | {"lowest_score": float(scores[token]), "token": token}


def conversations(file, vocabulary):
    """(the tokens of a prompt with a system message and of one without, the tokens that every prompt has)"""
    data = b"".join(data.tobytes() for (kind, _), data in file.others().items() if kind == "LlmMetadataProto")
    settings, start = LlmMetadata.FromString(data), vocabulary.beginning
    begin = next((name for name, number in {**vocabulary.numbers, **vocabulary.special}.items() if [number] == start), "")

    def tokens(*messages):
        text = _prompt(settings, [{"role": role, "content": content} for role, content in messages], begin)
        found = vocabulary.cut(text) if text else []
        return found if not found or found[:1] == start else start + found

    plain, other = (tokens(("user", question)) for question in QUESTIONS)
    return [prompt for prompt in (plain, tokens(("system", SYSTEM), ("user", QUESTIONS[0]))) if prompt], set(plain) & set(other)


def _prompt(settings, messages, begin):
    """What the runtime writes in front of an answer, or None when the template does not take these messages."""
    if not settings.jinja_prompt_template:
        around = settings.prompt_templates
        text = "".join(getattr(around, m["role"]).prefix + m["content"] + getattr(around, m["role"]).suffix for m in messages)
        return text + around.model.prefix if around.user.prefix else None
    for shape in (parts, list):  # some templates want the content of a message in parts, others as one text
        try:
            text = render(settings.jinja_prompt_template, shape(messages), add_generation_prompt=True, bos_token=begin)
        except TemplateError:
            continue
        if all(m["content"] in text for m in messages) and "'type'" not in text:
            return text
    return None
