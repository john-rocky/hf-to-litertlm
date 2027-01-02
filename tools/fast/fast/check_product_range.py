"""Measure the FLOAT16 values on the original decoder's text, before any rounding."""
from math import fsum
from threading import Lock

import numpy as np

from .check_activation import LIMIT, energy, relative
from .check_file import Line
from .given import opened
from .half_products import KIMI, ROLES
from .precision import LARGEST
from .reference import ACTIVATIONS


class Ranges:
    def __init__(self, original, products=None, config=None, *, kimi=""):
        """`config`: the original's, with the shared part of its experts where the file has it."""
        self.roles = set() if kimi == "only" else set(ROLES)
        if kimi:
            self.roles.update(KIMI)
        self.original, self.products = original, products
        self.config = products.config if products else config or original.config
        self.square = bool(self.config.blocks) or self.config.activation == "relu2"
        self.maxima, self.lock = {}, Lock()
        self.coverage, self.losses = {}, {}
        self.pending = []
        self.isolated = None
        self.tokens = 0

    def reuse(self, other):
        """Take only the matching passage measurements. Isolated probes still read the file."""
        if (self.products or self.original is not other.original or self.config != other.config
                or self.roles != other.roles or other.pending):
            return False
        self.maxima, self.coverage = other.maxima, other.coverage
        self.losses, self.tokens = other.losses, other.tokens
        return True

    def record(self, kind, **values):
        for stage, value in values.items():
            peak = float(np.abs(value).max(initial=0))
            with self.lock:
                row = self.maxima.setdefault(kind, {})
                row[stage] = max(row.get(stage, 0.), peak if np.isfinite(peak) else np.inf)

    def matrix(self, name, x, y):
        if name == "head":
            with self.lock:
                self.tokens += len(x)
        layer, _, role = name.rpartition(".")
        if not layer or role not in self.roles:
            return
        i = int(layer)
        if role in ("gate", "up", "down"):
            kind = ("shared " if i in self.config.shared_layers else "dense ") + role
        elif self.config.blocks and self.config.blocks[i] == "M":
            kind = "Mamba out" if role == "o" else "Mamba in"
        else:
            kind = role
        if role == "up" and self.square:
            self.record(kind, read=x, inside=y, write=np.maximum(y, 0))
        else:
            self.record(kind, read=x, write=y)

    def add(self, name, start, weights, x, y):
        if name != "head" or not start:
            self.matrix(name, x, y)
        layer, _, role = name.rpartition(".")
        if layer and role == "down" and role in self.roles:
            kind = "shared" if int(layer) in self.config.shared_layers else "dense"
            self.small(int(layer), kind, x, weights, y)
        if self.products:
            self.products.add(name, start, weights, x, y)

    def experts(self, layer, x, scores, pool):
        from .check_products import expert_answer

        ranges = None if self.roles == KIMI else self
        if self.products:
            return self.products.experts(layer, x, scores, pool, ranges=ranges)
        return expert_answer(self.original, layer, x, scores, pool, ranges=ranges)[0]

    def up(self, x, u, gate=None, kind="routed"):
        if self.config.mixture.gate:
            self.record(kind + " gate", read=x, write=gate)
            self.record(kind + " up", read=x, write=u)
            activated, other = ACTIVATIONS[self.config.activation](gate), u
        else:
            f = self.config.mixture.square
            gate, other = f.gate * u, f.up * u
            self.record("routed up", read=x, unscaled=u, gate=gate, up=other)
            activated = ACTIVATIONS["gelu_tanh"](gate)
        hidden = activated * other
        self.record(kind + " product", read=gate, activated=activated, other=other, write=hidden)
        return hidden

    def down(self, kind, product, answer, share):
        m = self.config.mixture
        scale = share if m.gate else share * m.square.weight
        self.record(kind + " down", read=product, inside=answer)
        return answer * scale, scale

    def small(self, layer, kind, product, down, answer, scale=1.):
        """Project the products below the smallest FLOAT16 subnormal, including negative SwiGLU values."""
        if self.square:
            lost = (product > 0) & (product < 2.**-24)
        else:
            lost = (product != 0) & (np.abs(product) < 2.**-24)
        error = energy((np.where(lost, product, 0.) @ down.T) * scale) if lost.any() else 0.
        reference = energy(answer * scale)
        with self.lock:
            self.losses.setdefault(f"{kind} layer {layer}", []).append((error, reference))

    def trials(self, layer, x, selected):
        """Use the largest input norms without adding trial answers to the text."""
        n = self.config.mixture.experts
        counts = [len(selected[e][0]) if e in selected else 0 for e in range(n)]
        rare = [e for e, count in enumerate(counts) if count < 16]
        self.coverage[layer] = dict(reached=sum(count > 0 for count in counts), tried=len(rare), total=n)
        if not rare:
            return {}
        order = np.argsort(-np.linalg.norm(x, axis=1), kind="stable")
        trials = dict.fromkeys(rare, x[np.resize(order, 16)])
        if len(x) < 16:
            # A single decoder step has no full sample. Finish its probes only when asked for the range.
            self.pending.append((layer, trials))
            return {}
        return trials

    def probe(self, trials, expert, part, matrix):
        """Use each checkpoint matrix while it is in memory for the ordinary choices."""
        with np.errstate(over="ignore", invalid="ignore"):
            m = self.config.mixture
            x, gate = trials[expert] if part == "up" and m.gate else (trials[expert], None)
            y = x @ matrix.T
            if part == "gate":
                trials[expert] = x, y
            elif part == "up":
                trials[expert] = self.up(x, y, gate)
            else:
                # A routed expert can receive at most the entire share.
                self.down("routed", x, y, m.total or 1.)

    def read(self, file, threads, *, tuned=False):
        """Read isolated tokens even when agreement already measured the passage."""
        from .check_isolated import examine
        from .check_model import with_file_vectors

        if self.isolated is None:
            original = with_file_vectors(self.original, file.path) if tuned else self.original
            self.isolated = examine(file, original, self.roles, threads)
        if self.maxima:
            return
        from .check_agreement import next_scores
        from .check_products import TOKENS
        from .check_text import TEXT, Vocabulary

        vocabulary = Vocabulary(file)
        passage = vocabulary.cut(TEXT)
        if not passage and self.products:
            # Keep the range probes on their usual inputs. Products can still use random tokens.
            self.products.read(threads)
            self.products = None
        tokens = [*vocabulary.beginning, *passage][:min(TOKENS, opened(self.config.cache))]
        if len(tokens) < 16:
            tokens = np.resize(tokens or [0], 16).tolist()
        next_scores(self.original, tokens, threads, self, picks=True)

    def line(self):
        while self.pending:
            layer, trials = self.pending.pop()
            for part in (("gate", "up", "down") if self.config.mixture.gate else ("up", "down")):
                bank = self.original.weights[f"{layer}.expert_{part}"]
                for e in trials:
                    self.probe(trials, e, part, bank.expert(e))
        peaks = {kind: max(row.values()) for kind, row in self.maxima.items()}
        worst = max(peaks, key=peaks.get)
        top = peaks[worst]
        safe = top <= LARGEST
        warning = safe and top >= LARGEST / 4
        finite = lambda n: n if np.isfinite(n) else None
        details = dict(limit=LARGEST, largest=finite(top), warning=warning,
                       maxima={k: {s: finite(v) for s, v in row.items()} for k, row in self.maxima.items()})
        text = ", ".join(f"{k} {v:,.5g}" for k, v in sorted(peaks.items()))
        advice = "rebuild without --form products.fp16"
        if self.roles == KIMI:
            advice = "rebuild without --form kimi_products.fp16"
        elif self.roles & KIMI:
            advice += " and --form kimi_products.fp16"
        if not safe:
            details["now"] = advice
            text = f"{worst} exceeds the FLOAT16 range. " + text
        elif warning:
            text = f"Warning, {worst} reaches a quarter of the limit or more. Other inputs may overflow. " + text
        details["tokens"] = self.tokens
        text += f" on {self.tokens:,} tokens, limit {LARGEST:,.0f}"
        if self.isolated:
            sample = details["isolated"] = self.isolated
            peak = sample["largest"] if sample["largest"] is not None else np.inf
            text += (f". Checked all {sample['vocabulary']:,} embeddings and the first {sample['all_through']} layers"
                     f" on every token alone, all {sample['layers']} layers on {sample['full']:,} tokens")
            text += f". Stored peak {peak:,.6g} at token {sample['token']} in {sample['product']}"
            if sample["bounds"]:
                text += (f". In exact arithmetic the row bounds cover {sample['below']} of {len(sample['bounds'])} expert sums"
                         " for any input")
            if self.roles != KIMI and (left := len(self.config.expert_layers) - sample["below"]):
                text += f". Safety is unknown for {left} expert sums. For 32-bit products, {advice}"
            text += ". Other inputs and GPU rounding can still overflow"
            if peak > LARGEST:
                safe = False
                details["now"] = advice
                text = f"Token {sample['token']} alone exceeds the FLOAT16 range in {sample['product']}. " + text
            elif peak >= LARGEST / 4:
                details["warning"] = True
                text += ". Warning, the stored peak reaches a quarter of the limit or more"
        if self.coverage:
            details["experts"] = self.coverage
            reached, tried, total = (sum(row[k] for row in self.coverage.values()) for k in ("reached", "tried", "total"))
            missed = details["unchosen"] = total - reached
            seldom = tried - missed
            if missed:
                text += f". {missed:,} of {total:,} experts were not chosen"
            else:
                text += f". The text reached all {total:,} experts"
            if tried:
                if missed:
                    text += "; these" + (f" and {seldom:,} seldom chosen ones" if seldom else "")
                else:
                    text += f". {seldom:,} seldom chosen experts"
                text += " were tried with the 16 largest inputs of the text"
        if self.losses:
            shares = {k: relative(*(fsum(column) for column in zip(*v))) for k, v in self.losses.items()}
            details["underflow"] = {k: finite(v) for k, v in shares.items()}
            failures = []
            for key, value in sorted(shares.items()):
                if value < .001:
                    continue
                kind, layer = key.split(" ", 1)
                part = f"the {kind} part of {layer}"
                message = f"16 bits turn small products of {part} into 0, and its answers change by {100 * value:.1f} %"
                if value > LIMIT:
                    failures.append(f"{message} (allowed: {LIMIT * 100:g} %)")
                else:
                    details["warning"] = True
                    details.setdefault("small_products", []).append(message + ".")
            if failures:
                safe = False
                details["now"] = advice
                text = ". ".join([*failures, text])
        return Line(safe, text, details)
