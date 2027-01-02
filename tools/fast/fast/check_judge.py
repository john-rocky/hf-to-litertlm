"""Measure rounding at each disputed row of the text."""

from typing import NamedTuple

import numpy as np

from .check_run import HISTORY, RUNNING

DRAWS = 8
FACTOR = 10
CAP = 20


class Dispute(NamedTuple):
    """Keep the original scale when only a subset of the rows is saved."""
    plain: np.ndarray
    graph: np.ndarray
    size: float | None = None
    places: np.ndarray | None = None


def first_fault(questions, limit):
    """The first layer in which a difference shows, over all questions: later layers only pass it on."""
    faults = []
    for question in questions:
        for name, gap in question.gaps.items():
            if gap >= limit:
                layer = int(name.rsplit("_", 1)[1]) if name != "scores" else 1 << 20
                if name in question.router_gaps:
                    token = question.start + int((question.router_gaps[name] >= limit).argmax())
                    faults.append((layer, token, name, str(question)))
                else:
                    faults.append((layer, np.inf, name, str(question)))
    return _fault(*min(faults))


def _fault(layer, token, name, question):
    if name.startswith("router_"):
        return f"{question}: the router input differs in layer {layer} at token {token}"
    if name.startswith(("mixture_", "gate_")):
        return f"{question}: the {'dense gate score' if name.startswith('gate_') else 'expert result'} differs in layer {layer}"
    return f"{question}: " + ("the scores differ" if name == "scores" else f"the cache differs from layer {layer} on")


def hard_fault(check, limit):
    """A lost signal, a nonfinite result or a stray write needs no replay."""
    for q in check.questions:
        for name, gap in q.gaps.items():
            if gap >= limit and name not in q.disputes:
                decision = Decision()
                decision.hard = True
                token = int((q.router_gaps[name] >= limit).argmax()) if name in q.router_gaps else 0
                decision.fault = _fault(name.rsplit("_", 1)[-1], q.start + token, name, q)
                return decision


class Decision:
    def __init__(self):
        self.fault = None
        self.hard = False
        self.control = False
        self.rows = []
        self.bent = []

    def report(self, line, control):
        if self.rows:
            if line.passed:
                error = max(max(r["plain_to_64"], r["graph_to_64"]) for r in self.rows)
                digits = max(0, int(-np.log10(error)))
                unit = "digit" if digits == 1 else "digits"
                sentence = line.sentence + f". In 32 bits this model gives about {digits} reliable {unit} here."
            elif self.hard:
                sentence = line.sentence
            else:
                row = self.rows[-1]
                plain, graph = row["plain_to_64"], row["graph_to_64"]
                sentence = line.sentence + f". Against 64 bits the plain decoder differs by {plain:.2e} and the graph by {graph:.2e}. " + row["reason"]
            line = line._replace(sentence=sentence, details=line.details | {"judge": self.rows})
        if self.bent:
            control = control._replace(details=control.details | {"judge": self.bent})
        return line, control


def observations(c, numbers, steps, positions, before):
    """Stop at each cache, router input and mixture before going on to the next layer."""
    for layer in range(c.layers):
        cache = next(steps)
        if layer in c.conv_layers:
            if c.linear_heads or c.mamba_heads:
                yield from zip(c.states(layer), cache)
            else:
                yield f"kv_cache_c_{layer}", cache
        else:
            if getattr(c, "dash", False):
                from .check_ocr_dash import index_states
                for name, rows in index_states(layer, cache[2]):
                    yield name, rows.swapaxes(-3, -2)
            for part, rows in zip("kv", cache):
                name = f"kv_cache_{part}_{layer}"
                raw = "before_" + name
                if raw in before:
                    yield raw, before.pop(raw)
                yield name, rows.swapaxes(-3, -2)
        cache = rows = None
        if layer in c.expert_layers:
            next(steps)
            yield f"router_{layer}", numbers.router
            mixed = numbers.finish()
            if numbers.gate is not None:
                yield f"gate_{layer}", numbers.gate
            yield f"mixture_{layer}", mixed
    scores = next(steps)
    if getattr(c, "dash", False):
        scores[..., 1] = 0.  # the unmarked prefix was checked for suppressed EOS before replay
    yield "scores", dict(zip(positions, scores.swapaxes(0, 1), strict=True))


def portion(question, name, exact, size, history):
    """The extra token follows the text in memory, even when its position lies far beyond it."""
    dispute = question.disputes[name]
    start = min(question.start, size)
    end = start + question.count
    if name == "scores":
        return exact[question.start + question.count - 1]
    if dispute.places is not None:
        return exact[:, start + dispute.places]
    if name.startswith(RUNNING):
        return exact[end][:, None]
    if name.startswith(HISTORY):
        stop = end + history
        return exact[:, stop - len(dispute.plain):stop]
    return exact[:, start:end].reshape(len(exact), *dispute.plain.shape)


def distances(question, name, exact, limit, draws=()):
    """Use the old scale. A large rounding error on one token cannot excuse another."""
    plain, graph, size, places = question.disputes[name]
    scale = float(np.abs(plain).max() if size is None else size)
    count = 1 if name == "scores" or name.startswith(RUNNING) else len(plain)
    if places is not None:
        gaps = question.router_gaps[name][places]
    elif count == 1:
        gaps = np.array([question.gaps[name]])
    else:
        row_scale = size if name.startswith("before_") else np.float32(scale)
        gaps = np.abs(plain - graph).reshape(count, -1).max(1) / row_scale
    indices = np.flatnonzero(gaps >= limit)
    for i in indices:
        at = i if count > 1 else slice(None)
        p, g = (float(np.abs(x[at] - exact[at]).max()) / scale for x in (plain, graph))
        width = p
        if len(draws):
            error = float(np.abs(draws[:, at] - exact[at]).max()) / scale
            width = max(error, p)
        offset = int(places[i]) if places is not None else question.count - count + int(i)
        token = question.start + offset
        finite = np.isfinite(p) and np.isfinite(g) and np.isfinite(width)
        row = dict(question=str(question), name=name, token=token, difference=float(gaps[i]), plain_to_64=p, graph_to_64=g, width=width)
        if not finite:
            row["reason"] = "The replay gave a nonfinite value."
        elif g > CAP * limit:
            row["reason"] = f"The graph error exceeds {CAP} times the limit."
        elif g >= limit and g > FACTOR * width:
            row["reason"] = f"The graph error exceeds {FACTOR} times the rounding width."
        yield row | {"passed": "reason" not in row}


def judge(check, limit, numbers, steps, positions, before=None):
    immediate = hard_fault(check, limit)
    if immediate:
        return immediate
    decision = Decision()
    pending = {}
    for q in [*check.questions, check.wrong]:
        for name, gap in q.gaps.items():
            if q.wrong and gap >= limit and name not in q.disputes:
                decision.control = True
            elif gap >= limit:
                pending.setdefault(name, []).append(q)
    for name, values in observations(numbers.original.config, numbers, steps, positions, {} if before is None else before):
        for q in pending.pop(name, ()):
            if q.wrong and decision.control:
                continue
            if values is None:
                if q.wrong:
                    continue
                decision.hard = True
                decision.fault = _fault(name.rsplit("_", 1)[-1], q.start, name, q)
                return decision
            c = numbers.original.config
            rows = values
            if name.startswith(("kv_cache_k_", "kv_cache_v_")) and c.query_rank and q.disputes[name].plain.shape[-1] != c.head_dim:
                from .bailing import cache_piece
                rows = cache_piece(c, name[9], values)
            exact = portion(q, name, rows, check.size, c.conv_length - 1)
            for row in distances(q, name, exact[0], limit, exact[1:]):
                (decision.bent if q.wrong else decision.rows).append(row)
                if not row["passed"]:
                    if q.wrong:
                        decision.control = True
                        break
                    decision.fault = _fault(name.rsplit("_", 1)[-1], row["token"], name, q)
                    return decision
            del exact
        del values
        if not pending or (decision.control and all(q.wrong for group in pending.values() for q in group)):
            return decision
    raise ValueError("The plain decoder did not reach every disputed result.")
