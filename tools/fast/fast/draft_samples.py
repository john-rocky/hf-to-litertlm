"""Independent prompt histories for the packed precision check."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .draft_range import PASSES, prompt_length

# Tokenize separately so even a short prefix reaches the intended subject.
TEXTS = {
    "talk": "Could you help me plan a picnic by the river? We have bread, cheese and a few apples. What should we pack if it rains?",
    "code": "def running_total(values):\n    total = 0\n    for value in values:\n        total += value\n        yield total\n",
    "Spanish": "¿Qué se puede plantar en un balcón pequeño que recibe muy poco sol? Me gustaría cultivar hierbas para cocinar.",
    "long": "A gardener recorded the following daily observations. Which bed needs water first?\n" +
            "".join(f"Day {i}. Bed {i % 7} had {i % 11} mm of rain and {i % 9} hours of sun.\n" for i in range(1, 81)),
    "picture": "Describe the colors and shapes in this picture. What is in the corner near the top?",
}


@dataclass
class Sample:
    name: str
    tokens: np.ndarray
    chunks: tuple
    first: bool = False

    @property
    def length(self):
        return sum(self.chunks)


def prompts(model, tokens, lengths, slots, width, first=False):
    if not isinstance(tokens, dict):
        # A caller with one explicit token sequence can replay its supplied windows.
        prompt = prompt_length(lengths, min(len(tokens), slots) - first, width)
        return [Sample("supplied", np.asarray(tokens), (prompt,), first)] if prompt else []
    slots -= first
    prompt = prompt_length(lengths, slots, width)
    if not prompt:
        return []
    picture = "embeddings" in model.signature(f"prefill_{prompt}").inputs
    room = slots - width * PASSES
    # Prefer one longer signature. Bound repeated passes through the decoder.
    large = max(n for n in lengths if n <= min(room, max(prompt, 128)))
    short = min(lengths) if min(lengths) >= 8 or prompt > 128 else prompt
    repeats = max(2 if large == short else 1, 128 // large)
    long = (large,) * min(4, room // large, repeats)
    found = []
    for name, ids in tokens.items():
        if name == "picture" and not picture:
            continue
        chunks = long if name == "long" else (short,)
        if name == "picture" and short < 4:
            chunks = (short,) * min(room // short, (4 + short - 1) // short)
        found.append(Sample(name, np.resize(np.asarray(ids if len(ids) else [0], "i4"), sum(chunks) + width), chunks, first))
    return found


def picture_rows(x, start, hidden):
    """A synthetic 2 by 2 image in decoder space, including any extra vectors and position columns."""
    rng = np.random.default_rng(42)
    columns = x.shape[1] % hidden
    grid = rng.normal(0, .03, (4, x.shape[1] - columns))
    for j in range(min(len(x), 4 - start)):
        i = start + j
        x[j, :grid.shape[1]] = grid[i]
        if columns == 4:
            x[j, -4:] = i, i // 2, i % 2, 2 if i == 3 else 0


def together(calls, cost):
    """Suspend each interpreter at a matrix. Unpack each strip once for all matching inputs."""
    pending = dict.fromkeys(calls)
    while pending:
        groups = defaultdict(list)
        for call, answer in pending.items():
            try:
                product, x = call.send(answer)
            except StopIteration:
                continue
            groups[product.matrix.identity, product.half].append((call, product, x))
        pending = {}
        for group in groups.values():
            product = group[0][1]
            rows = [x for _, _, x in group]
            batch = np.concatenate(rows) if len(rows) > 1 else rows[0]
            values = product.times(batch, [len(row) for row in rows])
            product.count(batch)
            product.count(values)
            cost["weights"] += int(np.prod(product.shape))
            cost["products"] += int(np.prod(product.shape)) * len(values)
            at = 0
            for call, _, x in group:
                pending[call] = values[at:at + len(x)]
                at += len(x)


def read(full, half, samples, width, cost):
    """Batch independent histories. Replay a block only once its decisions are known."""
    pairs = list(zip(full, half, samples, strict=True))
    for j in range(max(len(sample.chunks) for sample in samples)):
        calls = []
        for a, b, sample in pairs:
            if j < len(sample.chunks):
                n, at = sample.chunks[j], sum(sample.chunks[:j])
                for trial in (a, b):
                    calls.append(trial.call(f"prefill_{n}", sample.tokens[at:at+n], at, picture=sample.name == "picture"))
        together(calls, cost)

    # Keep the run on a supplied sequence in order. With multiple histories,
    # overlap the next full pass with replay of the preceding one.
    first = samples[0].first
    calls_per_sample = PASSES + first
    lag = calls_per_sample if len(samples) == 1 else 1
    for step in range(calls_per_sample + lag):
        calls = []
        for a, b, sample in pairs:
            for trial, j in ((a, step), (b, step - lag)):
                if not 0 <= j < calls_per_sample:
                    continue
                decode = first and j == 0
                at = sample.length if decode else sample.length + first + (j - first) * width
                tokens = sample.tokens[at:at + (1 if decode else width)]
                if j and sample.name != "supplied":
                    previous = a.passes[j-1]
                    at = previous.at + previous.accepted + 1
                    tokens = np.r_[previous.anchor, previous.words].astype("i4")
                calls.append(trial.call("decode" if decode else "verify", tokens, at, a.passes[j] if trial.half else None))
        together(calls, cost)


def acceptance(references, samples, vocab):
    # Count only guesses made by the model. A decode seeds the first look-ahead block.
    actual = [ref.passes for ref, sample in zip(references, samples, strict=True) if sample.name != "supplied"]
    kept = [p.accepted for passes in actual for p in passes[1:]]
    if not kept:
        return {}
    count = len(references[0].passes[0].words)
    chance = sum((1 / vocab)**i for i in range(1, count + 1))
    cuts = sum(p.accepted < count for ref, sample in zip(references, samples, strict=True) if sample.name != "supplied"
               for p in ref.passes[int(getattr(sample, "first", False)):-1])
    return dict(passes=len(kept), accepted=sum(kept), proposed=count * len(kept), after_rejection=cuts,
                random_per_pass=chance, random_level=sum(kept) <= len(kept) * chance)
