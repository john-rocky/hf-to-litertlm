"""Run the finished decoder with its own weights, once at each activation width."""
import errno
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import progress, simulate
from .check_conditions import _open
from .check_file import Line
from .check_stopped import MEMORY, not_finished, resource_issue
from .draft_range import PASSES, Product, prompt_length
from .drafter_weights import DIGIT
from .errors import Refused, Unusable
from .operators import HIDDEN_16
from .prove_states import Memory
from .stored import StoredMatrix

LIMIT = 16384


def belonging(graph):
    """Trace from the context projection and the draft's token lookup. The language
    model computes its own logits between those two, even with a shared head."""
    found, masked, embedded = set(), set(), False
    for op in graph.operators:
        lookup = op.kind == "EMBEDDING_LOOKUP" and op.inputs[1].name in ("embed", "head")
        if (lookup and embedded or any(t in found or t.name.startswith(("draft.", "look.")) for t in op.inputs if t is not None)):
            found.update(op.outputs)
            if op.kind in ("SELECT", "SELECT_V2", "CONCATENATION", "RESHAPE", "SLICE"):
                masked.update(op.outputs)
        embedded |= lookup
    return found, masked


class Trial:
    def __init__(self, model, half, pool, looped=False):
        self.pool = pool
        self.model, self.half = model, half
        self.largest, self.bytes, self.finite = 0., 0, True
        self.caches = {k: np.zeros(t.shape, "f4") for k, t in model.signature("verify").inputs.items() if k.startswith("kv_cache_")}
        self.memory = Memory(self.caches, looped=looped)

    def count(self, x):
        self.bytes = max(self.bytes, x.nbytes)

    def call(self, name, tokens, at):
        s, places = self.model.signature(name), np.arange(at, at + len(tokens))
        slots = s.inputs["mask"].shape[-1]
        end = at + len(tokens)
        given = dict(tokens=tokens, input_pos=places, mask=np.arange(slots) <= places[:, None],
                     param_tensor=np.array([at, end, end, 0, 0, 0, 0])) | self.caches
        graph = s.graph
        draft, masked = belonging(graph)
        inputs = {t: given[k].reshape(t.shape) for k, t in s.inputs.items()}

        def weight(t):
            if t.type in ("INT2", "INT4", "INT8") and t.place:
                return Product(StoredMatrix(graph, t), self.count, self.pool, half=self.half)
            return None

        def watch(t, x):
            if t not in draft or x.dtype.kind != "f":
                return
            if not np.isfinite(x).all():
                self.finite = False
                return
            # The selector pads its vocabulary and hides losing candidates.
            if t in masked:
                x = x[x != HIDDEN_16]
            self.largest = max(self.largest, float(np.abs(x).max(initial=0)))

        out = simulate.run(graph, [inputs[t] for t in graph.inputs], weight, self.memory.kernels, watch=watch, half_width=self.half, single=True, count=self.count)
        results = dict(zip(graph.outputs, out))
        for key in self.caches:
            if key.startswith(("kv_cache_k_", "kv_cache_v_")):
                self.caches[key] = results[s.outputs[key]]
        if name == "verify":
            digits = results[s.outputs["activations"]].reshape(len(tokens), -1)[0, :2 * (len(tokens) - 1)]
            return digits[::2] * DIGIT + digits[1::2]

    def read(self, tokens, prompt, width):
        self.call(f"prefill_{prompt}", tokens[:prompt], 0)
        return np.concatenate([self.call("verify", tokens[i:i + width], i) for i in range(prompt, prompt + PASSES * width, width)])


def interrupted(error):
    number = getattr(error, "errno", None)
    if isinstance(error, MemoryError) or number == errno.ENOMEM or MEMORY.search(str(error)):
        return not_finished("There was not enough memory to finish checking the file. Free some memory and try again.")
    if number == errno.EAGAIN or "can't start new thread" in str(error):
        return not_finished("The machine could not start a thread to check the file. Try again with fewer threads.")
    if issue := resource_issue(error):
        return not_finished(issue)
    raise error


def compare(file, tokens, report, threads=1):
    progress.step("running the finished prompt and checking passes at both widths", progress.BY_SIZE)
    try:
        model = _open(file)
        inputs = model.signature("verify").inputs
        width = inputs["tokens"].shape[-1]
        lengths = [int(s[8:]) for s in model.signature_names if s.startswith("prefill_")]
        prompt = prompt_length(lengths, min(len(tokens), inputs["mask"].shape[-1]), width)
        if not prompt:
            return not_finished("The sample or cache has no room for a prompt and three passes. Try a shorter prompt graph.", again=False)
        with ThreadPoolExecutor(threads) as pool, np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            full = Trial(model, False, pool, bool(file.passes))
            words = full.read(tokens, prompt, width)
            size = full.bytes
            del full
            half = Trial(model, True, pool, bool(file.passes))
            guesses = half.read(tokens, prompt, width)
        same, total = int(np.count_nonzero(words == guesses)), len(words)
    except (MemoryError, RuntimeError, OSError) as why:
        return interrupted(why)
    except (Refused, Unusable) as why:
        return not_finished(f"Could not measure the draft model. {why} Check the sample and available memory.")
    top = half.largest if half.finite else None
    report.update(largest_half=top, finite=half.finite, same=same, drafts=total, largest_array_bytes=max(size, half.bytes))
    passed = half.finite and top < LIMIT and 10 * same >= 9 * total
    observed = f"maximum {top:,.6g}" if half.finite else "a non-finite value"
    before = max(report["before"].values())
    return Line(passed, f"published maximum {before:,.6g} in 32 bits, state / {report['state']}, norms / {report['norms']}, "
                        f"{observed} in 16 bits, {same} of {total} drafts agree")
