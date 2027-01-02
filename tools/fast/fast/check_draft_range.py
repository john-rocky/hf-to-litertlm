"""Run the finished decoder with its own weights, once at each activation width."""
import errno
import re
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import numpy as np

from . import draft_samples, precision, progress, simulate
from .check_conditions import _open, fixed_mask
from .check_file import Line
from .check_stopped import MEMORY, not_finished, resource_issue
from .draft_range import Product, square_sum
from .draft_scores import Scores, corrections, token_vectors
from .drafter_weights import DIGIT
from .errors import Refused, Unusable
from .moe import side_by_side
from .operators import HIDDEN_16
from .precision import LARGEST
from .prove_states import Memory, UPDATES
from .quantize import LEAST_BLOCK_SCALE, RUN
from .stored import StoredMatrix

LIMIT = 16384
MAX_CHANGE = 0.1
MAX_ROW = 0.90  # Less than a tenth of the probability still overlaps.
DRAFT_WEIGHT = re.compile(r"(draft|look|d[0-9]+)\.")
SPARK_FLOAT = re.compile(r"draft\.fc_norm\.[0-9]+|d[0-9]+\.head_gate")


def loses_scale(matrix):
    """A raised scale on an active block is unsafe even if it is seldom used.
    Check just the codes at risk, in the same bounded strips as Product."""
    step = max(1, RUN // matrix.shape[1])
    for start in range(0, matrix.shape[0], step):
        count = min(step, matrix.shape[0] - start)
        scales = np.frombuffer(matrix.scales(start, count), f"<f{matrix.scale_bits // 8}")
        tiny = scales < LEAST_BLOCK_SCALE
        if tiny.any():
            codes = np.frombuffer(matrix.codes(start, count), "u1").reshape(len(scales), -1)
            if codes[tiny].any():
                return True
    return False


def belonging(graph):
    """Trace from the context projection and the draft's token lookup. The language
    model computes its own logits between those two, even with a shared head."""
    found, masked, embedded = set(), set(), False
    makers = {t: op for op in graph.operators for t in op.outputs}
    # Picture prompts feed successor vectors straight to the look-ahead norm.
    # There is no second token lookup to mark the start of this branch.
    for op in graph.operators:
        if op.kind == "FULLY_CONNECTED" and op.inputs[1].name == "look.e":
            t = op.inputs[0]
            while t in makers and makers[t].kind in ("MUL", "odml.rms_norm"):
                found.add(t)
                t = makers[t].inputs[0]
    for op in graph.operators:
        lookup = op.kind == "EMBEDDING_LOOKUP" and op.inputs[1].name in ("embed", "head")
        if lookup and embedded or any(t in found or DRAFT_WEIGHT.match(t.name) for t in op.inputs if t is not None):
            found.update(op.outputs)
            if op.kind in ("SELECT", "SELECT_V2", "CONCATENATION", "RESHAPE", "SLICE"):
                masked.update(op.outputs)
        embedded |= lookup
    return found, masked


class HalfLookup(Product):
    """Round the raised scales before multiplying by the codes, as in sixteen.Weight."""
    def rows(self, start, length):
        from .table_lift import codes, scales

        s = scales(self.matrix, start, length).astype("f2").astype("f4")
        x = codes(self.matrix, start, length) * s[..., None]
        self.count(x)
        return x.reshape(length, -1)


class Trial:
    """One run in 32 bits, or in 16. `wide` keeps the decoder in 32 bits and rounds only the draft model and what it reads."""

    def __init__(self, model, half, pool, checked=None, wide=False, processor_table=None):
        self.pool, self.wide = pool, wide
        self.processor_table = processor_table
        self.model, self.half = model, half
        self.largest, self.bytes, self.finite = 0., 0, True
        self.counting = Lock()
        self.norm_sum = 0.
        self.passes, self.changes, self.final_changes = [], [], []
        self.active, self.words = [], []
        self.problem, self.checked = None, {} if checked is None else checked
        self.kv = {}
        self.caches = {k: np.empty(t.shape, "f4") for k, t in model.signature("verify").inputs.items()
                       if k.startswith("kv_cache_") and not k.startswith(("kv_cache_k_", "kv_cache_v_"))}
        self.memory = Memory(self.caches, alone=any(op.kind in UPDATES for op in model.signature("verify").graph.operators))

    def cache(self, key, shape):
        """Expand only the layer being read. Keep just the written prefix between passes."""
        x = np.zeros(shape, "f4")
        if key in self.kv:
            prefix = self.kv[key]
            x[tuple(slice(n) for n in prefix.shape)] = prefix
        return x

    def count(self, x):
        with self.counting:  # several strips of a matrix are expanded at the same time
            self.bytes = max(self.bytes, x.nbytes)

    def call(self, name, tokens, at, reference=None, *, picture=False):
        s, places = self.model.signature(name), np.arange(at, at + len(tokens))
        slots = s.inputs["mask"].shape[-1]
        end = at + len(tokens)
        given = dict(tokens=tokens, input_pos=places, mask=np.arange(slots) <= places[:, None],
                     param_tensor=np.array([at, end, end, 0, 0, 0, 0])) | self.caches
        if "embeddings" in s.inputs:
            reply = self.model.signature("decode").graph
            lookup = next(o for o in reply.operators if o.kind == "EMBEDDING_LOOKUP" and o.inputs[1].name == "embed")
            table = self.processor_table or StoredMatrix(reply, lookup.inputs[1])
            vectors = Product(table, self.count, self.pool).take(tokens)
            if self.processor_table is None:
                vectors = token_vectors(lookup, vectors, corrections(reply.operators))
            given["embeddings"] = np.pad(vectors, ((0, 0), (0, s.inputs["embeddings"].shape[-1] - vectors.shape[-1])))
            if picture:
                draft_samples.picture_rows(given["embeddings"], at, vectors.shape[-1])
        graph = s.graph
        draft, masked = belonging(graph)
        visible = {op.outputs[0]: keep for op in graph.operators
                   if op.outputs[0] in draft and (keep := fixed_mask(graph, op)) is not None}
        scores = None
        if name in ("decode", "verify"):
            count = self.model.signature("verify").inputs["tokens"].shape[-1] - 1
            scores = Scores(s, draft, count)
        # Both widths see the same calls, including each piece of a long prompt.
        current = {}
        self.active.append(current)
        states, norms = set(), {}
        for op in graph.operators:
            if op.kind not in ("odml.rms_norm", "odml.qkv_norm_rope") or op.outputs[0] not in draft:
                continue
            epsilon = op.attributes.get("epsilon", 0)
            if not np.isfinite(epsilon) or epsilon <= 0:
                self.problem = "a draft norm needs a finite positive epsilon"
            row = op.inputs[0]
            if op.kind == "odml.rms_norm":
                states.add(row)
                norms[row] = row.shape[-1], row.shape[-1]
            else:
                # The fused operator normalizes Q and K one head at a time, leaving V alone.
                q, k = op.outputs[:2]
                norms[row] = (q.shape[1] + k.shape[1]) * q.shape[-1], q.shape[-1]
        inputs, results = {}, {}
        ports = {t: k for k, t in s.outputs.items()}
        for k, t in s.inputs.items():
            if k.startswith(("kv_cache_k_", "kv_cache_v_")):
                inputs[t] = lambda k=k, shape=t.shape: self.cache(k, shape)
            else:
                inputs[t] = given[k].reshape(t.shape)

        def weight(t):
            if len(t.shape) == 4 and t.place and ".expert_" in t.name:
                from .draft_experts import table
                return table(t)
            if self.half and t.type == "FLOAT32" and SPARK_FLOAT.fullmatch(t.name) and t.place:
                # Check the stored gains and gates even on channels that
                # happened to be zero in all the sampled embeddings.
                values = t.values()
                if not np.all(np.abs(values) <= LARGEST):
                    self.finite = False
                    self.problem = f"{t.name} has weights outside the 16-bit range"
                    return values  # Preserve the diagnosis through the remaining operators.
                return simulate.half(values)
            if t.type in ("INT2", "INT4", "INT8") and t.place:
                matrix = StoredMatrix(graph, t)
                own = DRAFT_WEIGHT.match(t.name)
                narrow = self.half and (own or not self.wide)
                # Share unpacking across widths only if raising tiny scales cannot change a weight.
                if narrow and matrix.identity not in self.checked:
                    self.checked[matrix.identity] = loses_scale(matrix)
                raised = bool(narrow and self.checked[matrix.identity])
                if raised and own:
                    self.problem = f"{t.name} has a nonzero channel or block with a scale below 2^-14"
                if narrow and self.processor_table is not None and t.name == "embed":
                    return HalfLookup(matrix, self.count, self.pool)
                return Product(matrix, self.count, self.pool, half=raised)
            return None

        def watch(t, x):
            key = ports.get(t, "")
            if key == "logits" and not np.isfinite(x).all():
                self.finite = False
                self.problem = "the verifier produced non-finite scores"
            if key.startswith(("kv_cache_k_", "kv_cache_v_")):
                self.kv[key] = (x[:, :, :end] if key.startswith("kv_cache_k_") else x[..., :end]).copy()
            elif key == "activations":
                results[key] = x
            if scores and t in scores.wanted:
                scores.values[t] = x
            if t in states:
                current[t] = x.any(axis=-1)
            if self.half and t in norms:
                columns, width = norms[t]
                total = square_sum(x[..., :columns].reshape(-1, width))
                if not total <= float(np.finfo("f4").max):
                    self.problem = "a draft norm sum exceeds 32 bits"
                else:
                    self.norm_sum = max(self.norm_sum, total)
            if t not in draft or x.dtype.kind != "f":
                return
            if t in visible:
                x = x[..., visible[t]]
            if not np.isfinite(x).all():
                self.finite = False
                return
            # The selector pads its vocabulary and hides losing candidates.
            if t in masked:
                x = x[x != HIDDEN_16]
            self.largest = max(self.largest, float(np.abs(x).max(initial=0)))

        yield from simulate.run(graph, [inputs[t] for t in graph.inputs], weight, self.memory.kernels, watch=watch,
                                half_width=draft if self.half and self.wide else self.half, batch=True, keep=False, single=True, count=self.count,
                                overrides=reference.overrides(weight) if reference else None)
        if scores:
            rows = results["activations"].reshape(len(tokens), -1)
            scores.words = scores.winners(weight)
            digits = np.stack([scores.words // DIGIT, scores.words % DIGIT], axis=1).ravel()
            if not (rows[:, :digits.size] == digits).all() or rows[:, digits.size:].any():
                self.problem = "the output tokens differ from the draft winners"
            self.words.extend(rows[0, :digits.size:2] * DIGIT + rows[0, 1:digits.size:2])
            if reference is None:
                best = scores.values[scores.verifier.outputs[0]].ravel()
                misses = np.flatnonzero(tokens[1:] != best[:-1])
                scores.at, scores.tokens = at, tokens.copy()
                scores.accepted = int(misses[0]) if len(misses) else len(tokens) - 1
                scores.anchor = int(best[scores.accepted])
                self.passes.append(scores)
            elif self.finite:
                if at != reference.at or not np.array_equal(tokens, reference.tokens):
                    self.problem = "the two widths read different histories"
                final, guarded = reference.changes(scores)
                reference.values.clear()
                self.final_changes.extend(final)
                self.changes.extend(guarded)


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
        for name, slots in file.decoder.cache_layout.lengths.items():
            if inputs[name].shape[2 if name.startswith("kv_cache_k_") else 3] != slots:
                raise Refused(f"The range check opened {name} with the wrong number of slots.")
        width = inputs["tokens"].shape[-1]
        lengths = [int(s[8:]) for s in model.signature_names if s.startswith("prefill_")]
        first = any(t.name == "look.small_out" for t in model.signature("decode").graph.tensors)
        samples = draft_samples.prompts(model, tokens, lengths, inputs["mask"].shape[-1], width, first)
        if not samples:
            return not_finished("The sample or cache has no room for a prompt and three passes. Try a shorter prompt graph.", again=False)
        start, cpu = time.monotonic(), time.process_time()
        cost = dict(weights=0, products=0)
        with ThreadPoolExecutor(threads) as pool, side_by_side(pool), np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            checked, wide = {}, str(file.activation_note).lower() in precision.FULL
            full = [Trial(model, False, pool, processor_table=file.processor_table) for _ in samples]
            half = [Trial(model, True, pool, checked, wide, file.processor_table) for _ in samples]
            draft_samples.read(full, half, samples, width, cost)
            for trial, sample in zip(full, samples, strict=True):
                if sample.name == "supplied":
                    continue
                # Both widths could have borrowed the same guesses from another history.
                for previous, current in zip(trial.passes, trial.passes[1:]):
                    if (current.at != previous.at + previous.accepted + 1 or current.tokens[0] != previous.anchor
                            or not np.array_equal(current.tokens[1:], previous.words)):
                        trial.problem = "a verification pass did not follow its own history"
            for trial in full + half:
                trial.kv.clear()
                trial.caches.clear()
                trial.memory.values.clear()
        cost.update(seconds=round(time.monotonic() - start, 3), cpu_seconds=round(time.process_time() - cpu, 3))
        vocab = model.signature("verify").outputs["logits"].shape[-1]
        accepted = draft_samples.acceptance(full, samples, vocab)
    except (MemoryError, RuntimeError, OSError) as why:
        return interrupted(why)
    except (Refused, Unusable) as why:
        return not_finished(f"Could not measure the draft model. {why} Check the sample and available memory.")
    report.update(cost=cost, acceptance=accepted)
    return verdict(full, half, samples, report)


def verdict(full, half, samples, report):
    trials = full + half
    finite = all(t.finite for t in trials)
    top = max(t.largest for t in half) if all(t.finite for t in half) else None
    norm_sum = max(t.norm_sum for t in half)
    problem = next((t.problem for t in trials if t.problem), None)
    for a, b in zip(full, half, strict=True):
        for before, after in zip(a.active, b.active, strict=True):
            if any(np.any(live & ~after[t]) for t, live in before.items()):
                problem = "16 bits erase a draft state"
    changes = [v for trial in half for v in trial.changes]
    same = sum(int(np.count_nonzero(np.equal(a.words, b.words))) for a, b in zip(full, half))
    total = sum(len(t.words) for t in full)
    report.update(largest_half=top, largest_norm_sum=norm_sum, finite=finite, same=same, drafts=total, largest_array_bytes=max(t.bytes for t in trials),
                  mean_tv=None, max_tv=None, final_mean_tv=None, prompts=[], verify_starts=[], decoder_bits=32 if half[0].wide else 16)
    passed = finite and top < LIMIT and not problem
    observed = f"maximum {top:,.6g}" if finite else "a non-finite value"
    effect = "cannot compare non-finite scores"
    if finite and len(changes) == total and np.isfinite(changes).all():
        for sample, a, b in zip(samples, full, half, strict=True):
            verified = a.passes[int(sample.first):]
            starts = [p.at for p in verified]
            report["verify_starts"].extend(starts)
            report["prompts"].append(dict(kind=sample.name, length=sample.length, starts=starts,
                                          mean_tv=float(np.mean(b.changes)), max_tv=max(b.changes),
                                          kept=[p.accepted for p in verified]))
            if sample.first:
                report["prompts"][-1]["decode"] = a.passes[0].at
        change, worst = float(np.mean(changes)), max(changes)
        final = float(np.mean([v for t in half for v in t.final_changes]))
        means = [p["mean_tv"] for p in report["prompts"]]
        report.update(mean_tv=change, max_tv=worst, final_mean_tv=final,
                      prompt_sd=float(np.std(means, ddof=1)) if len(means) > 1 else None)
        passed &= change <= MAX_CHANGE and worst <= MAX_ROW
        prefixes = {s.tokens[:s.length].tobytes() for s in samples if s.name != "picture"}
        report["distinct_texts"] = len(prefixes)
        histories = "one prompt" if len(samples) == 1 else f"{len(samples)} prompts"
        effect = f"{same} of {total} same guesses on {histories}, mean TV {change:.2%}, largest row {worst:.2%}"
        if worst > MAX_ROW:
            effect += f" above {MAX_ROW:.0%}"
        if full[0].passes[0].candidates:
            effect += f" (worst of both stages per row, final mean TV {final:.2%})"
    else:
        passed = False
    if report.get("distinct_texts", len(samples)) < sum(s.name != "picture" for s in samples):
        effect += ", some texts gave identical tokens"
    if half[0].wide:
        effect += ", with the decoder in 32 bits as the file asks"
    if problem:
        effect += f", {problem}"
    if norm_sum > LARGEST:
        effect += f", norm sums reach {norm_sum:,.6g} and need 32 bits"
    if accepted := report["acceptance"]:
        effect += f", accepted {accepted['accepted']} of {accepted['proposed']}"
        if accepted["random_level"]:
            effect += " (random draft level, no evidence of a speedup)"
    # A repeat check from the two packed files has no unrounded checkpoint.
    source = f"published maximum {max(report['before'].values()):,.6g} in 32 bits, " if "before" in report else ""
    return Line(passed, f"{source}state / {report['state']}, norms / {report['norms']}, "
                        f"{observed} in 16 bits, {effect}")
