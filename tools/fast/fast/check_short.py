"""The input of the line "limits": short texts, in which a low score does harm.

A low score only counts when a token sees no better one, and the first tokens of a text see the least. So besides the text of the
line "logits" a file reads
- a conversation as its own template writes it, with a system message and without
- every special token of its vocabulary alone, through all layers
- every entry of its vocabulary alone, in the first layer. There the score that a token gives itself depends on nothing else, and at
  any place of any text its best score is at least this one
- more random tokens, through all layers, when the keys have a bias. A query that points against the bias gets a low score from every
  key, and then no other token helps, wherever it stands. Qwen2.5 1.5B does that to the marks of every conversation.

Many such texts go through a prompt graph at once: the mask keeps them apart."""
import numpy as np
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

from .chat_template import TemplateError, parts, render
from .check_limits import NEAR, Limits, compare_limits
from .check_logits import Question, Text, ask
from .check_run import Program, attributes
from .check_text import Vocabulary
from .gated_delta import KEY_WIDTH

QUESTIONS = "What is the capital of France?", "Name three old songs!"  # what both prompts have in common stands in every conversation
SYSTEM = "You are a helpful assistant."
SPECIAL = 1024  # so many special tokens at most; some models have thousands without a use, and the first layer sees them all
MORE = 4  # so many prompts of random tokens more for a model whose keys have a bias


class Packed(Text):
    """Many short texts in one run of a prompt graph. Each begins at position 0 and sees nothing of the others."""

    def __init__(self, texts, count):
        texts = [*texts, *[texts[0][:1]] * (count - sum(map(len, texts)))]
        super().__init__(np.concatenate(texts).astype("i4"))
        self.number = np.repeat(np.arange(len(texts)), [len(text) for text in texts])
        self.position = np.concatenate([np.arange(len(text)) for text in texts])

    def run(self, program, d, values, threads):
        # A low score can require the same check in the open file. Its convolution
        # and update are separated by ordinary operators, so reset each in turn.
        if d in program.custom:
            return program.custom_layer(d, values, threads, self)
        return super().run(program, d, values, threads)

    def depthwise(self, program, op, joined):
        rows = joined.reshape(-1, joined.shape[-1])[-program.count:]
        w = program.graph.constant(program.sub.tensors[op.inputs[1]]).reshape(-1, rows.shape[1])
        return self._mix(rows, w).reshape(program.sub.tensors[op.outputs[0]].shape)

    def update(self, op, q, k, v, take, decay, state):
        from .gated_delta import custom_update

        starts = np.flatnonzero(self.position == 0)
        out = np.empty_like(v)
        for first, last in zip(starts, [*starts[1:], len(self.position)]):
            part = [x[:, :, first:last] for x in (q, k, v, take, decay)]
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

    def _sort(self):
        super()._sort()
        last = min(d for d in self.attentions if self.attentions[d])
        attention = self.attentions[last][0]
        wanted, self.outputs = {int(attention[0].inputs[n]) for n in (0, 1, 3)}, {}
        self.layer = next(int(n.rsplit("_", 1)[1]) for n, i in self.graph.ports(self.signature)[1].items() if i == attention[0].inputs[1])
        self.attentions = {d: [attention] if d == last else [] for d in range(last + 1)}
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

    def gives(self, d):
        ends = super().gives(d)
        made = {i for op in self.operators[d] for i in op.outputs}
        return ends + [int(b.inputs[1]) for _, b in self.independent.get(d, []) if b.inputs[1] in made and b.inputs[1] not in ends]


def low_scores(comparison, alone=False):
    """The line limits. `comparison` has run; or there is no old file, and the new one has read its text `alone`."""
    vocabulary, old, new = Vocabulary(comparison.new), comparison.limits[comparison.old], comparison.limits[comparison.new]
    if alone:
        old = Limits(None, comparison.programs[comparison.new]["decode"])

    def read(file, limits):
        programs = [comparison.programs[file][name] for name in sorted(comparison.counts[file], key=comparison.counts[file].get)]
        programs = [program for program in programs if any(program.attentions.values())]
        return read_short_texts(programs, vocabulary, comparison.rows, limits, comparison.threads) if programs else ""

    what = read(comparison.new, new)
    if new.faults and not alone:
        read(comparison.old, old)
    return compare_limits(old, new, vocabulary.word, what)


def read_short_texts(programs, vocabulary, rows, limits, threads):
    """Lets the prompt graphs of a file read them, the shortest one that has room; `limits` gets every score. `programs` begins with the
    shortest. Returns words for what was read."""
    program = programs[-1]
    prompts, common = conversations(program.graph.file, vocabulary)
    names = sorted(vocabulary.special, key=lambda name: "unused" in name or "reserved" in name)[:SPECIAL]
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
        text = Packed([tokens for _, tokens in now], fits.count)

        def reads(position):
            token, number = int(text.tokens[position]), text.number[position]
            kind = now[number][0] if number < len(now) else "special"
            return "ordinary" if kind == "conversation" and token not in common else kind, token

        limits.reads = reads
        ask([Question(fits, 0, fits.count)], text, threads, on_cache=lambda *_: None, on_attention=limits.look)
    _read_vocabulary(beginning, rows, limits, threads)
    what = [f"{len(prompts)} conversations" if prompts else "no conversation (the file has no template that these checks can read)"]
    what += [f"{len(special):,} special tokens", f"all {rows:,} entries of the vocabulary alone"]
    if biased:
        what.append(f"{MORE * program.count:,} more random tokens, because the keys have a bias: it can sink all scores of a token at once")
    return ", ".join(what)


def own_scores(program, tokens, threads):
    """For each token the lowest score that it gives itself in the first attention. With something in front of it its best score is at least this one."""
    lowest = []

    def look(question, op, causal, values, pool):
        q, k, mask = (values.get(int(op.inputs[n])) for n in (0, 1, 3))
        mask = text.port(question, "mask") if mask is None else mask  # no operator in front of the attention reads it
        allowed = np.broadcast_to((mask if mask.dtype == bool else mask > -1)[0], (*q.shape[1:3], mask.shape[-1]))
        group = q.shape[1] // k.shape[1]
        heads = [np.einsum("rn,rn->r", q[0, h], k[0, h // group, allowed[h].argmax(1)]) for h in range(q.shape[1])]
        lowest.append(np.min(heads, 0).reshape(question.count, -1).min(1))

    # Several whole linear layers can precede the first attention, and the graph for
    # one token asks about a single entry. Unpack the matrices once for a batch of
    # questions. Only the token IDs differ between them: every entry sees just itself
    # at position zero.
    together = max(1, 2048 // program.count) if (program.independent or program.count == 1) and "tokens" in program.inputs else 1
    for first in range(0, len(tokens), together * program.count):
        questions = []
        for at in range(first, min(len(tokens), first + together * program.count), program.count):
            text = Packed(np.take(tokens, np.arange(at, at + program.count), mode="wrap")[:, None], program.count)
            q = Question(program, 0, program.count)
            if together > 1:
                q.values[program.inputs["tokens"]] = text.port(q, "tokens")
            questions.append(q)
        ask(questions, text, threads, on_attention=look)
    return np.concatenate(lowest)[: len(tokens)]


def _read_vocabulary(program, rows, limits, threads):
    scores = own_scores(program, np.arange(rows), threads)
    for (path, limit, cuts), part in limits.kernels(program, program.attentions[program.depths - 1][0]):
        entries = int((scores < limit + (0 if cuts else NEAR)).sum())
        limits.lowest[path, part] = min(limits.lowest.get((path, part), 0.0), float(scores.min()))
        if entries:
            fault = {"path": path, "part": part, "layer": program.layer, "lowest_score": float(scores.min()), "limit": limit}
            limits.faults[path, part, "vocabulary"] = fault | {"entries": entries, "text": "vocabulary", "token": int(scores.argmin())}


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
