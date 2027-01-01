"""Read the choices made inside verify, where the draft still has scores for every word."""
import numpy as np

from . import simulate
from .drafter_weights import DIGIT, SMALL
from .errors import Refused
from .lift import PREFIX
from .operators import HIDDEN_16


def corrections(ops):
    """Follow the private results verified by check_lift to the scores or vectors that the next layer sees."""
    return {op.inputs[0]: op for op in ops if op.kind in ("MUL", "MINIMUM") and op.inputs[0].name.startswith(PREFIX.decode())}


def token_vectors(lookup, values, steps, half=False):
    """Replay the decoder's token lookup when supplying a vector directly."""
    t = lookup.outputs[0]
    while t in steps:
        step = steps[t]
        if half:
            values = simulate.half(values)
        values = simulate.COMPUTE[step.kind](step, values, step.inputs[1].values())
        t = step.outputs[0]
    return values


def probabilities(scores):
    """Shift in double precision before exponentiating, then normalize each row."""
    x = scores.astype("f8")
    x -= x.max(axis=-1, keepdims=True)
    np.exp(x, out=x)
    x /= x.sum(axis=-1, keepdims=True)
    return x


def distance(a, b, ids=None):
    """Total variation. A selector has one slot per group, but the token in it can change."""
    p, q = probabilities(a), probabilities(b)
    if ids is None:
        return float(np.abs(p - q).sum() / 2)
    # Each token belongs to exactly one group. Only the same winner in that
    # group can contribute to the overlap; both missing masses count otherwise.
    same = ids[0] == ids[1]
    return float(np.where(same, np.abs(p - q), p + q).sum() / 2)


def ranked_distance(a, b, ids):
    """Top-k ranks can change between precisions. Compare mass on token IDs, including those present in only one list."""
    i, j = ids
    tokens = np.union1d(i, j)
    if len(np.unique(i)) != len(i) or len(np.unique(j)) != len(j):
        raise Refused("The top-k selector returned a token more than once.")
    delta = np.zeros(len(tokens))
    delta[np.searchsorted(tokens, i)] = probabilities(a)
    delta[np.searchsorted(tokens, j)] -= probabilities(b)
    return float(np.abs(delta).sum() / 2)


class Scores:
    """One decode or verify call. Keep only the decisions needed for replay and the score rows."""

    def __init__(self, signature, draft, count=None):
        self.values = {}
        self.previous = {}
        self.dense, self.candidates, self.final = [], [], []
        self.count = count if count is not None else signature.inputs["tokens"].shape[-1] - 1
        self.verifier = None
        self.names = None
        self.ranked = False
        self.tied = {}
        ops = signature.graph.operators
        self.steps = corrections(ops)
        makers = {t: o for o in ops for t in o.outputs}
        shortlist = False
        for op in ops:
            if op.kind == "ARG_MAX" and op.inputs[0] is signature.outputs["logits"]:
                self.verifier = op
            if op.outputs[0] not in draft:
                continue
            if op.kind == "EMBEDDING_LOOKUP":
                ids, table = op.inputs
                if table.name in ("draft.w1", "draft.w1s", "draft.pred", "draft.listed"):
                    self.previous[op] = ids
                elif table.name == "draft.succ":
                    self.candidates.append(ids)
                elif table.name == "draft.names":
                    self.names = table
                elif table.name in ("embed", "head", "draft.embed"):
                    # A shortlist follows the small projection. Its length can
                    # match a block of input words or be smaller than 512.
                    if shortlist:
                        shortlist = False
                        self.candidates.append(ids)
                    elif ids.shape == (1,):
                        self.previous[op] = ids
            elif op.kind == "FULLY_CONNECTED" and op.inputs[1].name in ("head", "draft.head", "look.small_out"):
                self.dense.append(self.steps.get(op.outputs[0], op).outputs[0])
                shortlist = op.inputs[1].name == "look.small_out"
            elif op.kind == "TOPK_V2" and op.inputs[0] in self.dense:
                self.ranked = True
            elif op.kind == "ARG_MAX":
                scores = op.inputs[0]
                # Group selection operates on a reshape. The final choice reads
                # masked fits (DFlash 2), true scores (look-ahead), or logits.
                capped = self.ranked and makers[scores].kind == "MUL" and scores.name.startswith("fit ")
                if capped or scores in self.dense or makers[scores].kind in ("ADD", "FULLY_CONNECTED", "SELECT", "SELECT_V2", "BATCH_MATMUL"):
                    self.final.append(scores)
            elif op.kind == "GATHER" and op.inputs[0].type.startswith("FLOAT"):
                # Tied look-ahead reuses a candidate vector instead of looking
                # the word up again. Its slot may hold a different token in half.
                vectors = makers.get(op.inputs[0])
                if vectors and vectors.kind == "RESHAPE":
                    lookup = makers.get(vectors.inputs[0])
                    while lookup and lookup in self.steps.values():
                        lookup = makers.get(lookup.inputs[0])
                    if lookup and lookup.kind == "EMBEDDING_LOOKUP" and lookup.inputs[1].name == "embed":
                        self.tied[op] = len(self.tied), lookup
        if self.verifier is None or not self.final:
            raise Refused("Could not locate the verifier and draft scores.")
        self.wanted = {self.verifier.outputs[0], *self.previous.values(), *self.final, *self.candidates}
        if self.candidates:
            self.wanted.update(self.dense)

    def overrides(self, weight):
        """Use 32-bit decisions only on the paths *into* later guesses. The
        actual 16-bit winners still reach the output digits and the counters."""
        def lookup(op, rows, table):
            return simulate.lookup(op, self.values[self.previous[op]], table)

        def vector(op, vectors, index):
            i, source = self.tied[op]
            row = simulate.lookup(op, np.array([int(self.words[i])]), weight(source.inputs[1]))
            return token_vectors(source, row, self.steps, half=True)

        return ({self.verifier: lambda op, *x: self.values[op.outputs[0]]}
                | dict.fromkeys(self.previous, lookup) | dict.fromkeys(self.tied, vector))

    def rows(self, tensors):
        rows = [row for t in tensors for row in self.values[t].reshape(-1, t.shape[-1])]
        if len(rows) != self.count:
            raise Refused("Expected one score row for each draft.")
        return rows

    def selected(self):
        rows = self.rows(self.final)
        ids = np.concatenate([self.values[t].ravel() for t in self.candidates])
        if any(len(x) * self.count != ids.size for x in rows):
            raise Refused("Expected one token number for each draft candidate.")
        for x, tokens in zip(rows, ids.reshape(self.count, -1)):
            yield np.where(x == HIDDEN_16, -np.inf, x), tokens

    def winners(self, weight):
        """Recover the expected tokens independently of the output digits."""
        if self.candidates:
            ids = [tokens[row.argmax()] for row, tokens in self.selected()]
        else:
            ids = [row.argmax() for row in self.rows(self.final)]
        if self.names is None:
            return np.asarray(ids)
        digits = weight(self.names).take(ids).astype(int)
        return digits @ np.array([DIGIT * SMALL, SMALL, DIGIT, 1])

    def changes(self, other):
        """Return the final token distances and the distances used by the guard."""
        if not self.candidates:
            final = [distance(x, y) for x, y in zip(self.rows(self.final), other.rows(self.final))]
            return final, final

        # Both stages must survive: an intact shortlist can conceal a broken
        # vocabulary projection and an intact projection can conceal a broken fit.
        compare = ranked_distance if self.ranked else distance
        final = [compare(x, y, (i, j)) for (x, i), (y, j) in zip(self.selected(), other.selected(), strict=True)]
        rows = zip(final, self.rows(self.dense), other.rows(self.dense), strict=True)
        return final, [max(f, distance(u, v)) for f, u, v in rows]
