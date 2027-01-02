"""Fit a short copy of the file's output table on the states that will use it.

For table T and a square root L of the covariance, minimize the squared error in
T L. Keep its leading right singular vectors P. Then T L P and P' inv(L) are
the two factors. Give each column of the first factor the same RMS before rounding.
"""
import json
from collections import deque
from threading import Lock
from types import SimpleNamespace

import numpy as np

from . import chat_template, check_template, metadata, plain_look, progress, text_inputs
from .check_original import in_own_process
from .check_text import TOKENIZERS
from .drafter_weights import Scaled, active_scales
from .errors import Refused, Unusable
from .look_ahead import COLUMNS
from .look_ahead_weights import Rows
from .quantize import Rounded
from .reading import numbers_of
from .reference import before_a_text, decoder, norm

PIECES = 32
SAMPLE = text_inputs.SAMPLE.with_name("sample_text_ko_ar.json")
# Keep the single piece used for range checks of other draft models unchanged.
TALKS = (0, 89, 34, 123, 68, 157, 13, 102, 47, 136, 81, 26, 115, 60, 149, 5, 94, 39, 128, 73, 18, 107, 52, 141, 86, 31, 120, 65, 154, 10, 99, 44, 133, 78, 23, 112, 57, 146, 2, 91)
BATCH = 4096  # rows of the vocabulary at once


def conversations(meta, pieces):
    template = chat_template.stored(meta)
    if not template:
        raise Refused("The file has no chat template. Make it again with a template for this model.")

    def prompt(messages, **context):
        return chat_template.render(template, chat_template.parts(messages), **context)

    try:
        chat = SimpleNamespace(prompt=prompt)
        return text_inputs.sample_talks(chat, places=TALKS) if pieces == 1 else text_inputs.sample_talks(chat, SAMPLE)
    except Unusable:
        raise Unusable("The chat template in OLD cannot write a question with its answer, and draft reads such texts as a sample. First run "
                       "uv run fast.py file OLD.litertlm BASE.litertlm --form text.original --original MODEL, then give BASE.litertlm to draft.") from None


def tokenize(old, texts=None, *, pieces=PIECES):
    """Use the tokenizer in OLD. Only calibration conversations need the chat template."""
    config = old.config
    found = [s for s in old.container.sections if s.kind in ("LlmMetadataProto", *TOKENIZERS)]
    data = {s.kind: bytes(old.container.data(s)) for s in found}
    if len(found) != 2 or len(data) != 2 or "LlmMetadataProto" not in data:
        raise Refused("Reading the sample needs the tokenizer and chat template. Take a file written by the model command.")
    if texts is None:
        texts = conversations(metadata.LlmMetadata.FromString(data["LlmMetadataProto"]), pieces)
    small = check_template.Config(**check_template.SMALL, vocab=config.vocab, cache=512, theta=10000., norm_eps=1e-6)
    data["ExecutorMetadataProto"] = metadata.caches(small).SerializeToString(deterministic=True)
    sections = [(kind, {}, value) for kind, value in data.items()]
    with check_template.small_model(None, small, None, sections=sections) as path:
        talks, error = in_own_process(check_template.__name__, path, "tokens", data=json.dumps(texts))
    if error:
        raise Unusable(f"LiteRT-LM could not tokenize the sample ({error}). Install the tool's runtime and check the tokenizer.")
    if len(talks) != len(texts):
        raise Refused("The tokenizer did not return one token list per sample text.")
    if any(type(i) is not int or not 0 <= i < config.vocab for talk in talks for i in talk):
        raise Refused("The tokenizer returned a sample token outside the language model's vocabulary.")
    return talks


def sample(old, pieces=PIECES, length=text_inputs.LONG):
    """Build the calibration rows without any of the held-out prompts."""
    needed = 1 + pieces * (length - 1)
    tokens = [token for talk in tokenize(old, pieces=pieces) for token in talk]
    if len(tokens) < needed:
        if pieces != 1 or not tokens:
            raise Refused(f"The sample gives fewer than {needed:,} tokens. Check the tokenizer and the chat template in the language model.")
        # A word-level vocabulary can collapse an entire conversation into one unknown word.
        tokens *= (needed + len(tokens) - 1) // len(tokens)
    rows = np.empty((pieces, length), np.int32)
    rows[:, 0] = tokens[0]
    rows[:, 1:] = np.array(tokens[1:needed]).reshape(pieces, -1)
    return rows


def reader(matrices, products=None):
    """The decoder asks for the same layer once per piece. Clear the cache after the last piece."""
    cache, lock = {}, Lock()

    def weight(name):
        with lock:  # one of the pieces unpacks a matrix for all of them
            if name not in cache:
                w = matrices[name]
                if products and w.bits in (2, 4, 8) and w.shape[0] > 1:
                    from .stored import StoredMatrix
                    if isinstance(w, StoredMatrix):  # never call Rounded.codes from its own pool
                        from .draft_range import Product
                        matrix = Product(w, pool=products)
                        cache[name] = SimpleNamespace(times=lambda x: matrix.times(np.asarray(x, "f4")))
                        return cache[name]
                data = numbers_of(w, 0, w.shape[0])
                if name in ("cos", "sin"):
                    cache[name] = data
                elif w.shape[0] == 1 and not name.endswith((".a", ".b")):
                    cache[name] = data[0]
                else:
                    cache[name] = text_inputs.Watched(data, None, None)
            return cache[name]

    return weight, cache


def read_sample(old, tokens, taps, pool=None):
    """Run complete pieces together, stopping before the output matrix. With a pool each piece has a thread of its own."""
    each = pool.map if pool and len(tokens) > 1 else map
    c, length = old.config, tokens.shape[1]
    from .draft_experts import reader as with_experts

    weight, cache = reader(old.matrices, products=pool if len(tokens) == 1 else None)
    weight = with_experts(old, weight)
    ids, indices = np.unique(tokens, return_inverse=True)
    vectors = np.concatenate([numbers_of(old.matrices["embed"], int(i), 1) for i in ids])[indices.reshape(tokens.shape)]
    positions = np.arange(length)
    empty = lambda *args: np.zeros((c.kv_heads, length, c.head_dim), "f4")
    steps = [decoder(c, weight, x, positions, positions, np.tri(length, dtype=bool), empty, empty,
                     history=before_a_text(c), attention=np.float32, by_layer=True, stored=False) for x in vectors]
    seen = {}
    for i in range(c.layers):
        progress.part(f"reading the sample with layer {i + 1} of {c.layers}")
        list(each(next, steps))  # cache or state
        hidden = list(each(next, steps))
        if i in taps:
            seen[i] = hidden[0]
        cache.clear()
    steps.clear()
    return vectors, hidden, np.concatenate([seen[i] for i in taps], axis=1)


def states(old, d, added, tokens, pool=None, sample_states=None):
    c = old.config
    vectors, hidden, taps = read_sample(old, tokens, d.taps, pool)
    if sample_states is not None:
        sample_states.append((np.concatenate([tokens[0], tokens[1:, 1:].ravel()]), taps))
    last = numbers_of(old.matrices["norm"], 0, 1)[0]
    look, cache = reader(added)
    if d.config.mixture:
        from . import look_experts
        cache["look.moe"] = look_experts.plain(d.config, added)
    found = []
    for x, h in zip(vectors, hidden):
        h = norm(h[:-1], last, c.norm_eps, c.norm_groups, c.mean_by_sum)
        pairs = plain_look.pair(d, look, x[1:], h)
        found.append(plain_look.layer(d.config, look, pairs, state=d.state)[0])
    return np.concatenate(found)


def by_blocks(table, work, pool=None, room=4):
    """work(start, rows) for each block of the table, several at once. The results come in the order of the table, so a sum over them is the same to the
    last bit as without a pool. At most `room` blocks are in memory: a result can be as large as the square of the model's width."""
    def one(start):
        return work(start, numbers_of(table, start, min(BATCH, table.shape[0] - start)))

    starts = range(0, table.shape[0], BATCH)
    if pool is None:
        yield from map(one, starts)
        return
    waiting = deque()
    for start in starts:
        if len(waiting) == room:
            yield waiting.popleft().result()
        waiting.append(pool.submit(one, start))
    while waiting:
        yield waiting.popleft().result()


def moments(table, x, tokens, pool=None):
    """Second moments of the states, with a smaller contribution from the words of the text."""
    x = x.astype("f8")
    cov = x.T @ x / len(x)
    square, words = np.zeros_like(cov), np.zeros_like(cov)
    counts = np.sqrt(np.bincount(tokens.ravel(), minlength=table.shape[0]))

    def products(at, rows):
        rows = rows.astype("f8")
        share = counts[at:at + len(rows)]
        used = rows[share > 0]
        unit = used / np.maximum(np.linalg.norm(used, axis=1, keepdims=True), 1e-30)
        return rows.T @ rows, (unit.T * share[share > 0]) @ unit

    for of_all, of_the_text in by_blocks(table, products, pool):
        square += of_all
        words += of_the_text
    if not np.trace(words) > 0 or not np.trace(cov) > 0:
        raise Refused("The states or the sample words have zero length. Check the language model's weights.")
    cov += (0.3 * np.trace(cov) / np.trace(words)) * words
    cov += np.eye(len(cov)) * (1e-4 * np.trace(cov) / len(cov))
    return cov, square


def group_starts(size, groups):
    """Offsets in the small table, including the end of the last group."""
    width, extra = divmod(size, groups)
    i = np.arange(groups + 1)
    return i * width + np.minimum(i, extra)


def factors(table, cov, square, correction, pool, groups):
    size, n = table.shape
    root = np.linalg.cholesky(cov)
    values, axes = np.linalg.eigh(root.T @ square @ root)
    take = np.flatnonzero(values > values[-1] * 1e-12)[-COLUMNS:][::-1]
    if not len(take):
        raise Refused("The output table gives no scores. Check the file's output weights.")
    scale = np.sqrt(values[take] / size)
    project = ((root @ axes[:, take]) / scale).astype("f4")
    inner = np.zeros((COLUMNS, n), "f4")
    inner[:len(take)] = (np.linalg.solve(root.T, axes[:, take]) * scale).T @ correction
    outer = np.zeros((size, COLUMNS), "f4")
    starts = group_starts(size, groups)

    def put(at, rows):  # each block has rows of its own in the result
        words = np.arange(at, at + len(rows))
        outer[starts[words % groups] + words // groups, :len(take)] = rows @ project

    for _ in by_blocks(table, put, pool):
        pass
    return balance(Rounded(Rows("small_in", inner), 8, pool), Rounded(Rows("small_out", outer), 4, pool))


def balance(inner, outer):
    def minimum(matrix):
        return min(float(s.min(initial=np.inf)) for s in active_scales(matrix))

    left, right = minimum(inner), minimum(outer)
    factor = 1
    while left * factor < 2**-12:
        factor *= 4
    # If both cannot reach the target, maximize the smaller of the two scales.
    while right / factor < 2**-12 and left * factor > 2 * right / factor:
        factor /= 4
    # Reciprocal powers of four are exact, so the codes and every 32-bit product stay the same.
    return Scaled(inner, factor), Scaled(outer, 1 / factor)


def share(table, small, x, corrected, pool, groups):
    """How often the winner of the full table also wins its group after both factors are rounded."""
    best, winners = np.full(len(x), -np.inf), np.zeros(len(x), int)

    def winner(start, rows):
        scores = corrected @ rows.T
        which = scores.argmax(1)
        return start + which, scores[np.arange(len(x)), which]

    for which, value in by_blocks(table, winner, pool):
        winners = np.where(value > best, which, winners)
        best = np.maximum(best, value)
    inner, outer = small
    low = x @ numbers_of(inner, 0, COLUMNS).T
    starts = group_starts(table.shape[0], groups)
    hits = 0
    for group in np.unique(winners % groups):
        use = winners % groups == group
        start, stop = map(int, starts[group:group + 2])
        scores = low[use] @ numbers_of(outer, start, stop - start).T
        hits += np.count_nonzero(scores.argmax(1) == winners[use] // groups)
    return float(hits / len(x))


def fit(old, d, added, pool, sample_states=None):
    progress.step("reading the sample conversations")
    tokens = sample(old)
    progress.step(f"reading {tokens.size:,} sample tokens through the language model and look-ahead layer")
    x = states(old, d, added, tokens, pool, sample_states)
    progress.step("fitting the small table and checking the words that it finds")
    table = old.matrices[d.table]
    correction = np.eye(x.shape[1], dtype="f4") + numbers_of(added["look.back"], 0, x.shape[1])
    corrected = x @ correction.T
    test, train = np.split(np.random.default_rng(0).permutation(len(x)), [len(x) // 4])
    cov, square = moments(table, corrected[train], tokens, pool)
    small = factors(table, cov, square, correction, pool, d.groups)
    hit = share(table, small, x[test], corrected[test], pool, d.groups)
    added["look.small_in"], added["look.small_out"] = small
    return {"candidates": d.groups, "tokens": int(tokens.size), "states": len(x), "held_out": len(test), "share": hit}
