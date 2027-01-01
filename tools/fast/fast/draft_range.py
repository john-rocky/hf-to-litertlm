"""Measure the unscaled draft with the rounded matrices. Only values crossing an operator boundary need room on the GPU."""
from dataclasses import replace

import numpy as np

from . import plain_look, progress, small_table, text_inputs
from .drafter import FACTORS
from .drafter_weights import DIGIT, NORM_READERS, SMALL, Scaled, active_scales, scaled
from .errors import Refused
from .precision import LARGEST
from .prove_drafts import Plainly
from .prove_windows import block_rows
from .quantize import LEAST_BLOCK_SCALE, RUN
from .reading import numbers_of
from .reference import norm

TARGET = 8192
MOST = 32768  # half of what 16 bits hold
PLACES = 24
PASSES = 3
ELEMENTS = 1 << 22
STATE = {"start", "input", "middle", "output", "o", "down", "after", "after_product", "e", "h", "h2"}
NORMS = {"in_norm", "post_norm", "before", "before_product"}


class Product:
    """Expand only a strip of a matrix at a time, even for the vocabulary."""

    def __init__(self, matrix, count=lambda x: None, pool=None, half=False):
        self.half = half
        self.matrix, self.shape, self.count = matrix, matrix.shape, count
        self.data, self.pool = None, pool

    def rows(self, start, length):
        if self.data is not None:
            return self.data[start:start + length]
        w = numbers_of(self.matrix, start, length, least=LEAST_BLOCK_SCALE if self.half else 0)
        self.count(w)
        return w

    def times(self, x, lengths=()):
        """A larger product can round to another float16. With `lengths` each history in `x` keeps the product that it has alone."""
        if not lengths:
            return self.many([x])[0]
        return np.concatenate(self.many(np.split(x, np.cumsum(lengths)[:-1])))

    def many(self, inputs):
        """Share an expanded strip without joining the rows of different passes."""
        rows, columns = self.shape
        # A calibration batch also has more live activations.
        limit = ELEMENTS // 2 if inputs[0].ndim == 3 else ELEMENTS
        step = max(1, (RUN if self.pool else limit) // columns)
        outputs = [np.empty((*x.shape[:-1], rows), "f4") for x in inputs]

        def part(i):
            w = self.rows(i, min(step, rows - i))
            for x, out in zip(inputs, outputs):
                np.matmul(x, w.T, out=out[..., i:i + step])

        # Workers write disjoint rows of the result. Never queue expanded strips.
        strips = range(0, rows, step)
        if self.pool and len(strips) > 1:
            list(self.pool.map(part, strips))
        else:
            for i in strips:
                part(i)
        return outputs

    def take(self, ids):
        ids = np.asarray(ids)
        if self.data is not None:
            return self.data[ids]
        rows = np.concatenate([self.rows(int(i), 1) for i in ids.ravel()])
        return rows.reshape(*ids.shape, -1)


class Weights:
    def __init__(self, matrices, d):
        self.matrices, self.cache, self.room = matrices, {}, ELEMENTS * 4
        if d.config.mixture:
            from . import look_experts
            self.cache["look.moe"] = look_experts.plain(d.config, matrices)
        if d.short:
            names = numbers_of(matrices["draft.names"], 0, d.short).astype(int)
            self.ids = names @ np.array([DIGIT * SMALL, SMALL, DIGIT, 1])

    def __call__(self, name):
        if name not in self.cache:
            m = self.matrices[name]
            if m.bits == 32 and not name.endswith(".head_gate"):
                self.cache[name] = numbers_of(m, 0, 1)[0]
            else:
                product = self.cache[name] = Product(m)
                # Repeated lookups and narrow products otherwise round the same rows at every place.
                size = m.shape[0] * m.shape[1]
                if size <= min(self.room, ELEMENTS):
                    product.data = product.rows(0, m.shape[0])
                    self.room -= size
        return self.cache[name]


def look(d, count, weights, tokens, taps, language, places, see):
    hidden = norm(taps[:-1], weights("norm"), language.norm_eps, language.norm_groups, language.mean_by_sum)
    pairs = plain_look.pair(d, weights, weights("embed").take(tokens[1:]), hidden, see=see)
    for end in places:
        rows = pairs[:end]
        for i in range(count):
            if i:
                vector = weights("embed").take([word])
                rows = np.concatenate([rows, plain_look.pair(d, weights, vector, state, True, see)])
            state = plain_look.layer(d.config, weights, rows, last=True, state=d.state, see=see)[0]
            _, ids, true = plain_look.choose(d, weights, state, see)
            word = ids[true.argmax()]


def square_sum(x):
    """Largest sum before a norm divides by the row width."""
    return float(np.einsum("...i,...i->...", x, x, dtype="f8").max(initial=0))


def measure(old, d, drafts, added, tokens, taps, sums=None):
    peaks = {}

    def see(name, values):
        top = float(np.abs(values).max(initial=0))
        if not np.isfinite(top):
            raise Refused(f"The sample gave a non-finite result at {name} in the draft model.")
        peaks[name] = max(peaks.get(name, 0), top)
        if sums is not None and name.endswith((".input", ".middle", ".output")):
            # Only the prediction rows go through the final norm. EAGLE 3 gives one for each place of the sample.
            last = d.kind != "eagle3" and name == f"d{d.config.layers - 1}.output"
            rows = values[d.front:d.front + drafts] if last else values
            sums[name] = max(sums.get(name, 0), square_sum(rows))
        return values

    weights = Weights(old.matrices | added, d)
    places = np.linspace(1, len(tokens) - 1, PLACES, dtype=int)
    with np.errstate(over="ignore"):
        if d.kind == "eagle3":
            from .plain_eagle import Loop
            loop = Loop(d, weights, see)
            context = loop.prefix(taps, tokens)
            progress.part("drafting behind the places of the sample")
            loop.many(context, places, tokens[places], drafts)
        elif d.kind == "look_ahead":
            look(d, drafts, weights, tokens, taps, old.config, places, see)
        else:
            plain = Plainly(d, drafts, weights, see)
            c = d.config
            # Pay for extra live blocks from the existing 64 MiB cache.
            # Include temporaries of the convolutions, gate, max and selector.
            width = max(c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim)
            space = max(block_rows(d, drafts) * (16 * width + 6 * c.ffn),
                        drafts * (6 * width + 3 * (d.short or c.vocab) + 2 * d.selector))
            batch = min(len(places), 1 + weights.room // space)
            weights.room -= (batch - 1) * space
            context = plain.context(taps)
            for i in range(0, len(places), batch):
                ends = places[i:i + batch]
                progress.part(f"drafting behind tokens {ends[0]} to {ends[-1]}")
                if len(ends) == 1:
                    plain.block(context[:ends[0]], int(tokens[ends[0]]))
                else:
                    plain.block(context, tokens[ends], ends)
    return peaks


def counts(matrix, divide):
    """How many nonzero rows or blocks would need the floor at each divisor."""
    low = dict.fromkeys(FACTORS, 0)
    total = 0
    for scales in active_scales(matrix):
        total += len(scales)
        for f in FACTORS:
            bound = LEAST_BLOCK_SCALE * f if divide else LEAST_BLOCK_SCALE / f
            low[f] += np.count_nonzero(scales < bound)
    return total, low


def divisor_for(peak):
    return next((f for f in FACTORS if peak / f < TARGET), FACTORS[-1])


def choose(d, matrices, peaks):
    factors, warnings, changes = {}, [], []
    layers = ["look"] if d.kind == "look_ahead" else [f"d{i}" for i in range(d.config.layers)]
    for kind, roles in (("state", STATE), ("norms", NORMS if d.kind == "dflash2" else set())):
        top, name = max(((size, key) for key, size in peaks.items() if key.split(".")[-1] in roles), default=(0, kind))
        wanted = divisor_for(top)
        divide = kind == "state"
        found, ceiling = {}, FACTORS[-1]
        readers = ("o", "down") if divide else NORM_READERS if roles else ()
        keys = [f"{prefix}.{role}" for prefix in layers for role in readers]
        if divide and d.kind == "eagle3":
            keys.append("draft.fc")
        for key in keys:
            m = matrices[key]
            scales = np.frombuffer(m.scales(0, m.shape[0]), f"<f{m.scale_bits // 8}")
            if not divide:
                largest = float(scales.max())
                if largest > np.finfo("f2").max:
                    raise Refused(f"{key} has a scale too large for 16 bits.")
                if largest:
                    ceiling = min(ceiling, float(np.finfo("f2").max) / largest)
            if scales.min() < float(LEAST_BLOCK_SCALE) * (wanted if divide else 1):
                found[key] = counts(m, divide)
        fits = [f for f in FACTORS if all(20 * low[f] <= total for total, low in found.values())]
        if divide:
            factor = min(wanted, max(fits, default=1))
        else:
            needed = min(fits, default=FACTORS[-1])
            factor = min(max(wanted, needed), max(f for f in FACTORS if f <= ceiling))
        inner = 1
        if divide and d.kind != "look_ahead":
            product = max((size for key, size in peaks.items() if key.endswith(".product")), default=0)
            if max(top / factor, product) >= MOST:
                # The product sees only the input divisor. Reserve room for it
                # in the total divisor before assigning the rest to the matrices.
                need = divisor_for(product)
                if product / need <= float(np.finfo("f2").max):
                    factor = min(factor, FACTORS[-1] // need)
                inner = min(max(wanted // factor, need), FACTORS[-1] // factor)
                if inner != 1:
                    factors["inner"] = inner
        factors[kind] = factor * inner
        if factor * inner < wanted:
            warnings.append(f"{kind} limited to {factor * inner} instead of {wanted} to keep scales normal in 16 bits")
        if inner != 1:
            changes.append(f"{name} reached {top:,.6g}, dividing {kind} by {factor * inner:,}, {inner:,} of it in front of the matrices")
        elif factor > wanted:
            changes.append(f"dividing {kind} by {factor:,} to keep small scales normal in 16 bits")
        elif factor != 1:
            changes.append(f"{name} reached {top:,.6g}, dividing {kind} by {factor:,}")
        for key, (total, low) in found.items():
            warn_floor(warnings, key, low[factor], total)
    for key, m in matrices.items():
        if isinstance(m, Scaled) and m.original is not m.rounded:
            low = total = 0
            for scales in active_scales(m.original):
                low += np.count_nonzero(scales * m.factor < LEAST_BLOCK_SCALE)
                total += len(scales)
            warn_floor(warnings, key, low, total)
        elif getattr(m, "least", 0):
            m.scales(0, 0)
            raised, total = zip(*m.floor_counts.values())
            warn_floor(warnings, key, sum(raised), sum(total))
    for key, value in peaks.items():
        role = key.split(".")[-1]
        divisor = factors["state"] if role in STATE else factors["norms"] if role in NORMS else 1
        if role == "product":
            divisor = factors.get("inner", 1)
        if value / divisor >= TARGET:
            warnings.append(f"{key} still reaches {value / divisor:,.6g} in the sample")
    if changes or warnings:
        print("range     " + ". ".join(changes + warnings), flush=True)
    report = factors | {"before": peaks, "warnings": warnings, "largest_half": None, "finite": None, "same": None, "drafts": None, "mean_tv": None, "largest_array_bytes": None}
    return replace(d, **factors), report


def warn_floor(warnings, name, raised, total):
    if 20 * raised > total:
        warnings.append(f"{name} needs the 16-bit floor for {raised:,} of {total:,} nonzero rows or blocks")


def prompt_length(lengths, room, width):
    fitting = sorted(n for n in lengths if n + PASSES * width <= room)
    return next((n for n in fitting if n >= 16), max(fitting, default=0))


def prepare(old, d, drafts, added, sample_states, lengths=(), pool=None):
    progress.step("measuring the draft model on sample conversations")
    first = int(d.kind == "look_ahead")
    prompt = prompt_length(lengths, old.config.cache - first, drafts + 1)
    needed = max(text_inputs.LONG, prompt + first + PASSES * (drafts + 1))
    if sample_states:
        tokens, taps = sample_states[0]
        if len(tokens) < needed:
            extra = small_table.sample(old, 1, needed)[0]
            tokens = np.concatenate((tokens, extra[len(tokens):]))
    else:
        piece = small_table.sample(old, 1, needed)
        tokens, taps = piece[0], small_table.read_sample(old, piece[:, :text_inputs.LONG], d.taps, pool)[2]
    # The extra tokens are only for checking the packed file. Keep calibration unchanged.
    sums = {}
    peaks = measure(old, d, drafts, added, tokens[:len(taps)], taps, sums)
    d, report = choose(d, added, peaks)
    if sums:
        name = max(sums, key=sums.get)
        report["sample_state_sum"] = total = sums[name] / d.state**2
        if total > LARGEST:
            print(f"range     {name} has a sum of squares of {total:,.6g} after scaling. Norms need 32-bit sums.", flush=True)
    return d, scaled(d, added), tokens, report
