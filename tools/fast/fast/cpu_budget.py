"""Plan the decoder's CPU allocations from shapes before opening its matrices."""
from collections import Counter
from contextlib import contextmanager
from math import ceil, prod

from . import parallel, progress, tiles
from .check_stopped import NotFinished
from .given import opened

MIB = 1 << 20
PROCESS = 112 * MIB   # Python, schema, arrays and allocator slack
CHILD = 128 * MIB     # separate interpreter with runtime and tokenizer


def dimensions(c):
    from .read_hf import shapes

    if c.parts:
        from .condition import matrix_sizes
        return matrix_sizes(c)
    sizes = shapes(c)
    if c.query_rank:
        from .bailing import stored_shapes
        return stored_shapes(c, sizes)
    if c.latent:
        from .latent_weights import sources, stored
        sizes = {k: v for k, v in sizes.items() if k.rpartition(".")[2] not in sources(c)}
        sizes.update({f"{i}.{key}": v for i in range(c.layers) for key, v in stored(c).items()})
    return sizes


class Plan:
    def __init__(self, c, lengths, *, bits=4, scales="32", table=8, output=4, tied=False,
                 writing=True, checking=True, text=False, sums=True, mixed=False, calibration=0, auto_output=False, kv_cache=False):
        from .quantize import FINE, KEPT, weights_per_scale

        self.c, self.lengths = c, lengths
        self.writing, self.checking = writing, checking
        self.auto_output = auto_output
        self.kv_cache = bool(kv_cache or getattr(c, "kv_scales", ()))
        self.text, self.sums, self.mixed, self.calibration = text, sums, mixed, calibration
        self.scales = self.inline = self.rows = self.bank = self.expert = self.matrix = self.vectors = 0
        self.width = c.hidden
        layers = Counter()
        for name, shape in dimensions(c).items():
            layer, _, role = name.rpartition(".")
            if len(shape) == 3 and role.startswith("expert_"):
                _, rows, width = shape
                m = c.mixture
                block = m.block_for(int(layer)) or width
                self.expert = max(self.expert, rows * width)
                scale = 2 * (width // block) * (2 if not m.gate and role == "expert_up" else 1)
                self.bank = max(self.bank, rows * (m.padded + m.inside) * (width * bits // 8 + scale))
                continue
            if len(shape) != 2 or role in ("filter", "position"):
                self.vectors += prod(shape) * 4
                continue
            rows, width = shape
            if role == "expert_router":
                rows = c.mixture.padded
            self.width = max(self.width, width)
            self.matrix = max(self.matrix, rows * width)
            self.rows += rows
            if layer:
                layers[layer] += rows * width
            if role in KEPT or (name == "embed" and tied and table == output):
                continue
            small = bits == 4 and role not in FINE and name != "back" and dict(embed=table, head=output).get(name, 4) == 4
            block = weights_per_scale(scales, role) if small and (not isinstance(scales, dict) or role in scales) else 0
            packed = rows * (2 * (width // block) if block else 4)
            if auto_output and name == "head":
                packed = max(packed, 4 * rows)
            self.scales += packed
            # Signatures share block buffers. Row scales and their INT64 zero points
            # are attached to each tensor, including those with one block per row.
            inline = rows * 12 * (1 + len(lengths))
            if block and block != width:
                inline = max(packed, inline) if auto_output and name == "head" else packed
            self.inline += inline
        self.layer = max(layers.values(), default=0)
        self.prompt = max(lengths, default=1)
        self.proof = parallel.memory(c, self.prompt) if writing and not getattr(c, "hybrid", None) else 0

    def peaks(self, tile):
        """Living sets overlap within each step. File mappings count by active working set."""
        from .quantize import RUN

        c, n, size = self.c, tile.workers, tile.bytes
        h, v, m = c.hidden, c.vocab, c.mixture
        experts = m.experts if m else 0
        chosen, inner = (m.chosen + m.inside, m.width) if m else (0, 0)
        width = max(h, c.ffn, inner, getattr(c, "channels", 0), c.heads * c.head_dim)
        # Tensor and operator objects, then the builder, its growth and the finished bytes.
        schema = (len(self.lengths) + 1) * c.layers * (128 if m else 76) * 1024
        graph = schema + self.vectors + self.inline
        base = PROCESS + v * 192 + self.vectors
        keep = (self.scales + graph) if self.writing else 0
        matrix = max(self.matrix, self.expert)
        run = max(self.width, min(RUN, size // 4, matrix))
        bank = min(size, self.bank)
        code = min(size, self.matrix)
        peaks = {}
        if self.writing:
            peaks["graph"] = base + self.scales + 5 * graph
            peaks["template"] = base + graph + CHILD + v * 256
            peaks["digest"] = base + graph + min(n, 4) * size
            peaks["proof"] = base + 3 * graph + n * (self.proof + 16 * self.prompt * width)
            peaks["scales"] = base + keep + n * 40 * run
            peaks["packing"] = base + keep + 4 * graph + 2 * code + bank + n * 40 * run
            peaks["reread"] = base + keep + 3 * graph + 2 * max(code, bank)
            if self.auto_output:
                from .output_bits import TOKENS
                from .check_agreement import FIRST, PLACES

                t = TOKENS if self.text else min(opened(c.cache), 2 * PLACES + FIRST + 1 if self.checking else TOKENS)
                rows = min(v, tile.rows(h, RUN))
                # The decoder can supply agreement too. It releases its layer before
                # scoring. Three sets of logits and their sums share one row tile.
                routed = (t * chosen + (16 * experts if self.mixed else 0)) * (24 * inner + 8 * h)
                read = (24 * c.heads * t**2 + 64 * width * t + routed
                        + n * (20 * self.expert + 40 * min(matrix, tile.rows(self.width) * self.width)))
                if c.linear_heads:
                    read += 24 * c.linear_heads * c.linear_value * self.key_width()
                if c.mamba_heads:
                    read += 24 * c.mamba_heads * c.mamba_width * c.state_size
                if getattr(c, "hybrid", None):
                    read += 8 * self.layer
                score = 4 * v + 16 * t * h + n * (40 * rows * h + 96 * rows * min(t, tile.tokens) + 256 * t)
                peaks["output_choice"] = base + keep + max(read, score)
            if self.kv_cache:
                from .text_inputs import LONG

                # Key and value peaks remain live until the scales and folds are known.
                peaks["kv_cache"] = base + keep + 16 * c.layers * c.kv_heads * c.head_dim
                if not self.text:
                    pieces = min(6, n)
                    peaks["kv_cache"] += (6 * LONG * 16 * h + 4 * self.layer
                                          + pieces * (24 * c.heads * LONG**2 + 64 * width * LONG))
            if self.text:
                tokens = self.calibration
                # Scratch tables are interleaved on disk. Each worker can hold two factors,
                # a matrix under search and two pending results for each projection.
                worker = PROCESS + 24 * max(self.width, inner)**2 + 32 * self.expert
                peaks["calibration"] = (base + keep + n * worker + 9 * bank + 4 * self.layer
                                        + 4 * tokens * (4 * h + chosen * inner) + 12 * self.width**2)
                if self.kv_cache:
                    peaks["calibration"] += peaks["kv_cache"] - base - keep
                if self.auto_output:
                    peaks["calibration"] += 4 * TOKENS * h
        if not self.checking:
            return peaks
        # The reader expands block scales to FLOAT32. It can hold several signatures
        # during the checkpoint comparison, then one set for products and one for ranges.
        expanded = 2 * self.scales
        base += keep + 2 * graph + 2 * expanded
        # A file row comparison expands 256 rows at once. A text comparison retains
        # per-row statistics and one source matrix per worker, even for FP8.
        errors = len(c.expert_layers) * experts * (2 * inner + h) * 16 if self.text else 0
        row_work = min(matrix, 256 * max(self.width, inner))
        peaks["weights"] = base + len(self.lengths) * expanded + errors + n * (12 * self.expert + 48 * row_work)
        t = min(opened(c.cache), self.prompt + 200)
        kv = c.kv_heads * c.head_dim
        states = 8 * kv * t * c.layers
        if c.linear_heads:
            states += 8 * len(c.conv_layers) * c.linear_heads * c.linear_value * self.key_width()
        if c.mamba_heads:
            states += 8 * len(c.conv_layers) * c.mamba_heads * c.mamba_width * c.state_size
        attention = 24 * c.heads * t**2
        scores = 4 * v * (len(self.lengths) * 2 + 6)
        cache = 8 * kv * opened(c.cache) * (2 * len(self.lengths) + 4)
        peaks["logits"] = (base + CHILD + 2 * graph + len(self.lengths) * expanded + 3 * states + cache + scores + attention
                           + 64 * width * t + n * (12 * self.expert + 8 * 512 * self.width))
        held = 16 * self.rows + 16 * len(c.expert_layers) * experts * h
        products = (32 * experts + 217 * chosen) * (inner * 24 + h * 8)
        row_work = min(matrix, tile.rows(self.width) * self.width)
        peaks["agreement"] = (base + held + products + 24 * c.heads * 217**2
                              + n * (20 * self.expert + 40 * row_work))
        if self.mixed:
            batch = min(v, 2048, max(1, size // (4 * width)))
            peaks["range"] = (base + held + 4 * batch * (16 * width + 10 * experts + chosen * h)
                              + n * (16 * self.expert + 8 * 512 * self.width))
        if self.text or self.sums or self.kv_cache:
            count = tile.text
            state = count * (32 * h + 8 * kv + 32 * experts + chosen * (12 * inner + 8 * h) + 400)
            worker = 16 * c.heads * 400**2 + 32 * width * 400 + 8 * self.expert
            peaks["texts"] = base + held + 4 * self.layer + state + n * worker
            peaks["scores"] = (base + held + 8 * h * count + 12 * min(v, tile.rows(h)) * h
                               + n * 12 * min(v, tile.rows(h)) * tile.tokens)
        return peaks

    def key_width(self):
        if self.c.parts:
            return self.c.linear_width
        return self.c.linear_value if getattr(self.c, "hybrid", None) else self.c.key_width

    def fit(self, threads, free):
        best = None
        for size in (8 * MIB, 2 * MIB, MIB // 2, MIB // 8, MIB // 32):
            for workers in range(threads, 0, -1):
                tile = tiles.Tiles(size, workers)
                stages = self.peaks(tile)
                peak = max(stages.values())
                if free is None or peak <= free:
                    return tile, dict(peak_bytes=peak, available_bytes=free, threads=workers, tile_bytes=size,
                                      text_tokens=tile.text, stages=stages, scale_bytes=self.scales,
                                      bank_bytes=self.bank, bank_tile_bytes=min(size, self.bank))
                best = (peak, max(stages, key=stages.get))
        peak, stage = best
        raise NotFinished(f"One CPU worker with the smallest pieces needs about {ceil(peak / 1e6) / 1000:.3f} GB"
                          f" for {stage}. Only {free / 1e9:.3f} GB is available", again=False)


def install(plan, threads):
    tile, result = plan.fit(threads, parallel.available())
    tiles.current.set(tile)
    estimate = result["peak_bytes"] / 1e9
    progress.say(f"memory    estimated CPU peak {estimate:.3f} GB with {tile.workers} workers and {tile.bytes:,} byte pieces")
    return result


def build(c, lengths, args, report, tied, calibration=0):
    from .text_inputs import LONG, PIECES

    plan = Plan(c, lengths, bits=args.bits, scales=args.scales, table=args.table, output=args.output_bits, tied=tied,
                auto_output=getattr(args, "auto_output", False), kv_cache=getattr(args, "kv_cache", None),
                checking=not args.no_test, text=args.rounding == "text", sums=args.bits == 4 and not args.no_sums,
                mixed=any("products.fp16" in name for name in args.form),
                calibration=calibration or (LONG if args.text else LONG * PIECES))
    result = report["cpu_memory"] = install(plan, args.threads)
    args.threads = result["threads"]


@contextmanager
def checking(c, lengths, threads, text, sums, mixed, *, kv_cache=False):
    current = tiles.current.get()
    if current.workers:
        yield min(threads, current.workers)
        return
    plan = Plan(c, lengths, writing=False, text=text, sums=sums, mixed=mixed, kv_cache=kv_cache)
    token = tiles.current.set(current)
    try:
        yield install(plan, threads)["threads"]
    finally:
        tiles.current.reset(token)


class LookCalibration(Plan):
    """The language reader shares one unpacked layer across all pieces."""

    def __init__(self, c, layer, pieces, length):
        super().__init__(c, (), writing=False, checking=False, calibration=pieces * length)
        self.pieces, self.length = pieces, length
        # The look-ahead matrices stay in memory while the table is fitted.
        self.look = sum(prod(s) for name, s in dimensions(layer).items() if name.startswith("0.") and len(s) == 2)
        self.look += 4 * c.hidden**2 + c.heads * c.head_dim * c.hidden
        self.work = self.look
        for model in (c, layer):
            for name, shape in dimensions(model).items():
                if len(shape) == 3 and ".expert_" in name:
                    self.work += prod(shape[1:]) * model.mixture.chosen
                elif model is c and len(shape) == 2 and "." in name:
                    self.work += prod(shape)

    def peaks(self, tile):
        from .look_ahead import COLUMNS
        from .small_table import BATCH

        c, t, n = self.c, self.length, min(tile.workers, self.pieces)
        h, v, tokens = c.hidden, c.vocab, self.calibration
        batch = min(v, BATCH)
        base = PROCESS + self.vectors + 4 * self.look + 3 * self.bank + 16 * tokens * h
        # While decoder generators are suspended they retain the piece's state.
        state = self.pieces * 4 * c.linear_heads * c.linear_value * self.key_width()
        worker = 24 * c.heads * t**2 + 64 * self.width * t + 16 * self.expert
        return dict(calibration=base + 4 * self.layer + state + n * worker,
                    moments=base + 8 * tokens * h + 32 * h**2 + min(n, 4) * (24 * batch * h + 16 * h**2),
                    factors=base + 64 * h**2 + 4 * COLUMNS * (v + h),
                    held_out=base + 4 * COLUMNS * (v + h) + min(n, 4) * 4 * batch * (tokens // 4 + h))


def look_ahead(old, drafter, threads):
    from dataclasses import replace
    from . import check_memory, draft_experts, small_table, text_inputs

    c = old.config
    if old.experts and not c.mixture:
        part = next(iter(old.experts.parts["decode"].values()))
        c = replace(c, mixture=draft_experts.mixture(part, old.experts.routing))
    plan = LookCalibration(c, drafter.config, small_table.PIECES, text_inputs.LONG)
    tile, result = plan.fit(threads, parallel.available())
    tokens = plan.calibration
    workers = "worker" if tile.workers == 1 else "workers"
    progress.say(f"memory    estimated CPU peak for calibration {result['peak_bytes'] / 1e9:.3f} GB with {tile.workers} {workers}")
    work = tokens * plan.work + c.vocab * c.hidden * (c.hidden + tokens // 4)
    seconds = check_memory.estimate_time(work, tile.workers, tokens, "fitting the look-ahead table")
    return result | dict(pieces=plan.pieces, calibration_tokens=tokens, estimated_seconds=seconds)
