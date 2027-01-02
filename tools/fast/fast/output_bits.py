"""Measure the effect of rounding just the decoder's output matrix."""
import time

import numpy as np

from . import half_products, progress, spread, tiles
from .check_agreement import FIRST, PLACES, SPARE, next_scores
from .check_text import TEXT, Vocabulary
from .errors import Unusable
from .given import opened
from .pack import scale_layout
from .quantize import LEAST_BLOCK_SCALE, RUN, Rounded, finite_rows, unpacked_codes
from .reading import numbers_of

TOKENS = 128
LIMIT = .15  # mean KL saved per prediction, in nats


def bytes_read(matrix):
    rows, width = matrix.shape
    block, scale = scale_layout(matrix)
    return rows * (width * matrix.bits + width // (block or width) * scale) // 8


def compare(weight, x, scale, targets, four, eight, pool, *, cap=None, bias=None):
    """Compare two roundings over the whole vocabulary, a few rows and tokens at a time.

    For original logits u and alternative v, KL = E_p[u-v] + log Z_v - log Z_u.
    Weight each slice's conditional expectation by its share of Z_u.
    """
    vocab, width = weight.shape
    if not 0 < len(targets) <= len(x):
        raise Unusable("The output comparison needs a hidden state for each prediction and at least one target.")
    tile = tiles.current.get()
    step = tile.rows(width, RUN)
    # Copied matrices can share a file cursor. Only parallelize independent reads.
    matrices = four, eight
    workers = (tile.workers or 1) if all(isinstance(m, Rounded) for m in matrices) else 1
    pending = {m: np.empty((vocab, width // (m.block or width)), "<f2" if m.block else "<f4")
               for m in matrices if isinstance(m, Rounded) and m.found is None}

    def part(first):
        count = min(step, vocab - first)
        w = finite_rows(weight, first, count)
        if w.shape != (count, width):
            raise Unusable("The output matrix did not supply the requested rows.")

        def rows(m):
            if not isinstance(m, Rounded):
                return numbers_of(m, first, count)
            if m.found is None:
                scales = m.scales_for((first, count), w)
                pending[m][first:first + count] = scales
            else:
                scales = m.found[first:first + count]
            s = scales.astype("f4", copy=False)
            codes = unpacked_codes(w, s, m.bits, m.block)
            codes.reshape(count, s.shape[1], -1)[:] *= s[:, :, None]
            return codes

        options = w, rows(four), rows(eight)
        top = np.empty((3, len(x)), "f4")
        ids = np.empty(top.shape, int)
        local = np.empty((3, len(targets)), "f8")
        mean = np.empty_like(local[1:])
        for start in range(0, len(x), tile.tokens):
            span = slice(start, start + tile.tokens)
            logits = np.stack([x[span] @ matrix.T for matrix in options]) * scale
            if bias is not None:
                logits += bias[first:first + count] * scale
            if not np.isfinite(logits).all():
                raise Unusable("Non-finite output scores. Check the weights or specify --output-bits.")
            if cap is not None:
                logits = cap * np.tanh(logits / cap)
            top[:, span] = logits.max(2)
            ids[:, span] = first + logits.argmax(2)
            # Agreement can need more positions than the decision.
            if start >= len(targets):
                continue
            target = targets[span] - first
            at = np.flatnonzero((target >= 0) & (target < count))
            actual[:, start + at] = logits[:, at, target[at]]
            scores = logits[:, :len(target)].astype("f8")
            peak = top[:, start:start + len(target)]
            # Keep log sums relative to each peak. Adding log(2) to a large
            # score can erase the entire cost of a tie, even in float64.
            scores -= peak[..., None]
            mass = np.exp(scores)
            sums = mass.sum(2)
            local[:, span] = np.log(sums)
            mean[:, span] = ((scores[:1] - scores[1:]) * mass[:1]).sum(2) / sums[:1]
        return top, ids, local, mean

    peak = np.full((3, len(x)), -np.inf, "f8")
    winners = np.zeros(peak.shape, int)
    actual = np.full((3, len(targets)), np.nan)
    z = expected = None
    for base in range(0, vocab, step * workers):
        starts = range(base, min(vocab, base + step * workers), step)
        parts = map(part, starts) if workers == 1 else pool.map(part, starts)
        for top, ids, local, mean in parts:
            # Merge in row order. Earlier rows win ties.
            np.copyto(winners, ids, where=top > peak)
            if z is None:
                peak[:] = top
                z, expected = local, mean
                continue
            # Move both partial distributions to the same three origins.
            delta = top[:, :len(targets)] - peak[:, :len(targets)]
            left, right = -np.maximum(delta, 0), np.minimum(delta, 0)
            z += left
            local += right
            expected += left[0] - left[1:]
            mean += right[0] - right[1:]
            np.maximum(peak, top, out=peak)
            total = np.logaddexp(z, local)
            expected = expected * np.exp(z[0] - total[0]) + mean * np.exp(local[0] - total[0])
            z = total
    if not np.isfinite(actual).all() or not np.isfinite(z).all() or not np.isfinite(expected).all():
        raise Unusable("The output comparison needs finite scores for each following token.")
    for m, scales in pending.items():
        m.found = scales  # the writer reuses the scale search
    losses = (peak[:, :len(targets)] - actual + z).mean(1)
    result = dict(positions=len(targets), original_loss=float(losses[0]))
    for i, m in enumerate(matrices, 1):
        changed = np.count_nonzero(winners[i, :len(targets)] != winners[0, :len(targets)])
        kl = (expected[i - 1] + z[i] - z[0]).mean()
        result[str(m.bits)] = dict(changed=int(changed), loss_rise=float(losses[i] - losses[0]),
                                   kl=max(0., float(kl)), bytes_per_token=bytes_read(m))
    return result, winners[0]


class Trial:
    """Capture a short prefix at the head. Plain rounding can also supply agreement."""

    def __init__(self, pieces):
        self.tokens = pieces[0][:TOKENS] if pieces else None
        self.sample = "calibration" if pieces else "long outputs"
        self.length = TOKENS
        self.hidden = self.winners = self.ranges = None

    def capture(self, x):
        self.hidden = np.array(x[:self.length], dtype="f4", copy=True)

    def times(self, x):
        self.capture(x)
        return x[:, :0]

    def read(self, a, plan):
        """Read the agreement passage or the first piece of a reused calibration."""
        c = plan.original.config
        if self.tokens is None:
            vocab = Vocabulary(sections=plan.sections)
            passage = plan.passage or vocab.cut(TEXT)
            self.sample = "English" if plan.passage else "vocabulary"
            if len(passage) < 2:
                passage = np.random.default_rng(0).integers(0, getattr(c, "output", c.vocab), TOKENS).tolist()
                self.sample = "random"
            places = min(2 * PLACES + FIRST, opened(c.cache) - SPARE)
            length = max(TOKENS, places + len(vocab.beginning) if not a.no_test else 0)
            self.tokens = (vocab.beginning + passage)[:min(length, opened(c.cache))]
            self.length = len(self.tokens)
            form = plan.form["decode"]
            if not a.no_test and half_products.requested(form):
                from .check_product_range import Ranges
                kimi = ("also" if form.get("products") == "fp16" else "only") if form.get("kimi_products") == "fp16" else ""
                self.ranges = Ranges(plan.original, kimi=kimi)
        next_scores(plan.reader or plan.original, self.tokens, a.threads, self.ranges, head=self, calibration=self.sample == "calibration")
        if self.ranges:
            self.ranges.tokens = len(self.tokens)

    def matches(self, original, tokens, products):
        if self.original is not original or tokens != self.tokens[:len(tokens)]:
            return False
        if products is None:
            return True
        from .check_product_range import Ranges
        return (self.ranges is not None and len(tokens) == len(self.tokens) and
                isinstance(products, Ranges) and products.reuse(self.ranges))

    def choose(self, a, plan, matrices, pool, report):
        progress.step("comparing the output matrix in 4 and 8 bits")
        start = time.monotonic()
        captured = self.hidden is not None
        if not captured:
            self.read(a, plan)
        ready = time.monotonic()
        original = plan.original
        weight = original.weights["head"]
        tied = weight is original.weights["embed"]
        four = matrices["head"]
        shared = tied and a.table == 8
        eight = matrices["embed"] if shared else Rounded(weight, 8, pool, least=LEAST_BLOCK_SCALE)
        x = spread.spread(self.hidden, original.config.norm_groups) if plan.reader else self.hidden
        targets = np.asarray(self.tokens[1:TOKENS])
        options = dict(cap=original.config.cap) if getattr(original.config, "inkling", False) else {}
        if "head_bias" in original.vectors:
            options["bias"] = np.frombuffer(original.vectors["head_bias"].codes(0, 1), "<f4")
        if original.config.logit_cap:
            options["cap"] = original.config.logit_cap
        result, self.winners = compare(weight, x, original.config.logit_scale, targets, four, eight, pool, **options)
        self.hidden = None
        if a.rounding == "plain" and not a.no_test and not captured:
            self.original = original
            a.agreement = self
        gain = result["4"]["kl"] - result["8"]["kl"]
        if gain > LIMIT:
            matrices["head"] = eight
            a.output_bits = 8
            if tied:
                a.table = 8
                matrices["embed"] = eight
            words = a.origin["made_with"].split()
            words[words.index("--output-bits") + 1] = "8"
            words[words.index("--table") + 1] = str(a.table)
            if a.table == 8 and "--output-scales" in words:
                i = words.index("--output-scales")
                del words[i:i + 2]
            a.origin["made_with"] = " ".join(words)
        added = 0 if shared else bytes_read(eight)
        report["output_choice"] = result | dict(
            bits=a.output_bits, tied=tied, measure="mean KL divergence", unit="nats per prediction", sample=self.sample,
            kl_saved=gain, threshold=LIMIT, file_bytes_delta=added - bytes_read(four), captured=captured,
            reading_seconds=ready - start, scoring_seconds=time.monotonic() - ready,
        )
        changed = result["4"]["changed"]
        return (f"output    {a.output_bits} bits. 4 bits change {changed} of {len(targets)} predictions. "
                f"8 bits save {gain:.3f} nats per prediction in mean KL divergence (threshold {LIMIT}).")
