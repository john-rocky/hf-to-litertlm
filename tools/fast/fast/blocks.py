"""How many weights of a 4-bit matrix share one scale.

Fewer scales make a smaller file and, as a rule, larger errors of rounding. With --rounding text the layers take one scale for 128 weights.

The output matrix and the token table take one for 32, whatever the layers have, unless --output-scales says another number. In SmolLM3-3B
both are one matrix. A file with one scale for 128 weights in every matrix scored 0.08 to 0.22 a token lower in all five kinds of text than
one with 32 in this one matrix (100 pieces, one set, in the plain decoder of this tool). Rounded one by one, the weights of this matrix leave
2.6 times the squared error with 128 as with 32. The finer scales cost about one percent of the file, two where the token table is a matrix of
its own.

--scales fit chooses matrix by matrix, for the large GPU of a Mac. For one new token the GPU kernel of LiteRT-LM lets several threads share
the inputs of a row. Each takes one block of weights that share a scale, and where there are more blocks than threads, they go round again. A
matrix with 2,048 inputs and one scale for 128 weights has 16 blocks for 64 threads, so 48 of them have nothing to do. The rule takes it that
the memory gives the weights at its full speed only while enough threads ask for some at the same time. So a matrix counts with its bytes, and
with more than that for each round in which too few threads are at work. It keeps one scale for 128 weights unless one for 64 or 32 counts for
five percent less.

This was fitted to the replies of 11 files on one Mac, an M5 Max with 40 cores: MiniCPM5-2B, which is 2,048 wide, Granite 4.2 3B (2,560),
Ministral 3 3B (3,072) and K2 Horizon 7B (4,096). The files of one model have the same graph and differ in how many weights share a scale; the two
of K2 Horizon 7B also have token tables of 4 and of 8 bits, from which a token reads one row. Two numbers, the time for a byte and BUSY, tell the
seven differences between them, 0.19 to 0.83 ms a token, with an error of 0.05 ms (root mean square; the largest is 0.06). Numbers fitted without
one of these models miss its differences by up to 0.15 ms. On a GPU with fewer cores each core has more of the threads, so smaller blocks should
bring less there, or nothing; that was not timed, and phones were not. The numbers of threads were read in the source of LiteRT-LM 0.21.0 for
WebGPU, which is what it uses on a Mac (ML Drift, ml_drift/common/kernels/fully_connected.cc, GetWorkGroupSize and the loop over src_groups)."""
import math

from .errors import Refused, Unusable
from .quantize import FINE, KEPT, check_width, weights_per_scale

SIZES = 128, 64, 32
CORES = 40  # of the largest GPU of a Mac laptop
BUSY = 18.5  # so many groups of 32 threads have to be at work in each core, or the memory of that Mac waits
CHEAPER = 0.95  # what a smaller block has to come to, beside the larger one: a near tie would hang on the last digit of BUSY
FINEST = 32  # the output matrix and the token table


def finer_block(c):
    return largest(math.gcd(c.hidden, c.mixture.width), 64)


def expert_block(c, bits, scales, text=False, *, by_role=False):
    if bits == 8:
        return 0
    # A role override can leave the shared branch with a different block from the experts.
    if by_role or text or scales == "fit" or getattr(c, "blocks", ()) or c.mixture.gate and c.mixture.bias:
        block = (scales if isinstance(scales, dict) else by_matrix(scales, None, c, plain=not text))["expert_gate"]
        for columns in (c.hidden, c.mixture.width):
            check_width(columns, block)
        return block
    if isinstance(scales, dict):
        scales = scales["expert_gate"]
    if str(scales) not in ("32", "64", "128"):
        raise Refused("With 4-bit experts, use --scales 32, 64 or 128.")
    block = int(scales)
    for columns in (c.hidden, c.mixture.width, c.shared_width):
        check_width(columns, block, "Use a smaller --scales value that divides the width, or use --bits 8.")
    return block


def threads_a_row(rows, columns, cores=CORES):
    """How many threads share the inputs of one row of a matrix with 4-bit weights."""
    outputs, inputs = -(-rows // 4), -(-columns // 4)  # the kernel works on four numbers at once
    group, times = (256, 4) if cores >= 24 else (128, 2) if cores >= 12 else (64, 1)
    y = next(n for least, n in ((8192, 1), (4096, 2), (1024, 4), (768, 8), (0, 16)) if outputs >= least) * times
    x = group // y
    if outputs <= 64:
        x, y = 1, 64
    while y > inputs and y > 1 and x < outputs:
        x, y = 2 * x, y // 2
    while (x > outputs or outputs // x < cores and 2 * y <= inputs) and x > 1 and 2 * y <= group:
        x, y = x // 2, 2 * y
    return y


def rounds(rows, columns, block):
    """[(the part of the blocks that a round takes, how many groups of 32 threads are at work in a core)]. Every four rows have threads of their own."""
    blocks, threads = -(-columns // block), threads_a_row(rows, columns)
    taken = [min(threads, blocks - first) for first in range(0, blocks, threads)]
    return [(n / blocks, -(-rows // 4) * n / 32 / CORES) for n in taken]


def cost(rows, columns, block):
    """The bits of a row, 4 for each weight and 16 for each scale, and more for each round in which the memory waits."""
    return columns * (4 + 16 / block) * sum(part * max(1, BUSY / busy) for part, busy in rounds(rows, columns, block))


def largest(columns, limit=SIZES[0]):
    """The largest block up to `limit` that divides a width. 0 where none does: then one scale serves the whole row."""
    return next((n for n in SIZES if n <= limit and not columns % n), 0)


def weights_a_scale(rows, columns):
    """What `fit` takes for one matrix."""
    best = largest(columns)
    for n in SIZES:
        if n < best and not columns % n and cost(rows, columns, n) < CHEAPER * cost(rows, columns, best):
            best = n
    return best


def scale_options(value):
    word, *parts = value.split(",")
    if word not in ("128", "64", "32", "fit", "row", "mixed"):
        raise Unusable(f"The first word of --scales must be 128, 64, 32, fit, row or mixed (got {word!r}).")
    overrides = {}
    for part in parts:
        role, colon, size = part.partition(":")
        if not role or not colon:
            raise Unusable(f"Give each --scales exception as ROLE:N (got {part!r}).")
        if role in ("head", "embed"):
            raise Unusable(f"Use --output-scales to set scales for {role}.")
        if role in overrides:
            raise Unusable(f"Give the role {role!r} only once in --scales.")
        if size not in ("128", "64", "32", "row"):
            raise Unusable(f"Use 128, 64, 32 or row for a --scales exception (got {part!r}).")
        overrides[role] = weights_per_scale(size, role)
    return word, overrides


def common_widths(c):
    """{role: the width that one setting for its scales has to divide}: the heads of all layers behind `o`; the dense and the shared layers behind `down`."""
    found = {"o": math.gcd(*(n * c.head_dim for n in c.heads_per_layer or (c.heads,)))}
    if getattr(c, "latent", None):
        found["o"] = c.heads * c.latent.rank
    dense = c.ffn if len(getattr(c, "expert_layers", ())) < c.layers else 0
    shared = (c.shared_width or c.ffn) if getattr(c, "shared_layers", ()) else 0
    return found | ({"down": math.gcd(dense, shared)} if dense or shared else {})


def by_matrix(scales, output, c, *, plain=False, overrides=None):
    """{role: weights a scale} for a decoder whose q, k and v lie in one matrix and gate and up in another, as this tool writes them.
    `scales` is the word behind --scales: fit, row, mixed, or a number that each layer takes as far as its widths allow; or spread, for --spread alone.
    `output` is the word for the output matrix and the token table: a number, or row."""
    linear, widths = c.linear_heads * c.linear_value if c.linear_heads else 0, common_widths(c)  # `linear`: the width of what a linear attention gives to `o`
    whole = {"q k v channel_gate": ((c.heads + 2 * c.kv_heads) * c.head_dim, c.hidden), "gate up": (2 * c.ffn, c.hidden), "o": (c.hidden, math.gcd(widths["o"], linear)), "down": (c.hidden, widths.get("down", c.ffn))}
    if getattr(c, "latent", None):
        del whole["q k v channel_gate"]
        whole["kv qa"] = c.head_dim, c.hidden
        whole["q"] = c.heads * c.head_dim, c.latent.query or c.hidden
    if getattr(c, "blocks", ()):
        width = c.shared_width if "E" in c.blocks else c.ffn
        if "-" in c.blocks:
            width = math.gcd(width, c.ffn)
        whole = {"up": (width, c.hidden), "down": (c.hidden, width)}
        widths = []
        if "*" in c.blocks:
            whole["q k v"] = c.joined, c.hidden
            widths.append(c.heads * c.head_dim)
        if c.mamba_heads:
            widths.append(c.mamba_heads * c.mamba_width)
            whole["channels z dt"] = widths[-1] + c.channels + c.mamba_heads, c.hidden
        if widths:
            whole["o"] = c.hidden, math.gcd(*widths)
    elif getattr(c, "mamba_heads", 0):
        width = c.mamba_heads * c.mamba_width
        whole["mamba"] = width + c.channels + c.mamba_heads, c.hidden
        whole["o"] = c.hidden, math.gcd(width, widths["o"])
    elif c.linear_heads:
        whole["channels z"] = c.channels, c.hidden
        if c.query_rank:
            del whole["channels z"]
            whole.update(output_gate=(linear, c.hidden), qa=(c.query_rank, c.hidden), kva=(c.kv_rank + c.turned, c.hidden),
                         qb=(c.heads * c.head_dim, c.query_rank), forget=(linear, c.hidden), o=(c.hidden, math.gcd(c.heads * c.kv_rank, linear)))
    elif c.conv_layers:
        whole["abc"] = 3 * c.hidden, c.hidden
    if getattr(c, "parts", ()):
        from .condition import matrix_sizes
        whole = matrix_sizes(c)
    experts = "expert_gate expert_up expert_down"
    groups = (*whole, experts) if getattr(c, "mixture", None) else tuple(whole)
    selected = checked_overrides(overrides, groups, c) if overrides else {}
    number = lambda role, shape: weights_a_scale(*shape) if scales in ("fit", "spread") else largest(shape[1], int(scales)) if scales not in ("row", "mixed") else weights_per_scale(scales, role)
    made = {role: number(role, shape) for names, shape in whole.items() for role in names.split() if role != "channel_gate" or c.channel_gates}
    if getattr(c, "mixture", None):
        width = math.gcd(c.hidden, c.mixture.width)
        if scales == "fit" and plain:
            for columns in (c.hidden, c.mixture.width):
                check_width(columns, FINEST)
            block = largest(width)
        else:
            block = 0 if scales in ("fit", "row", "mixed", "spread") else largest(width, int(scales))
        made |= dict.fromkeys(experts.split(), block)
    if scales == "spread":  # a spread hidden state needs one scale a row alone in what reads it, see spread.py
        made |= {role: 0 for role in made if role not in ("o", "down")}
    made.update((role, block) for role, block in selected.items() if role in made)
    return made | dict.fromkeys(("head", "embed"), 0 if output == "row" else largest(c.hidden, int(output or FINEST)))


def checked_overrides(overrides, groups, c):
    from .read_hf import shapes

    # Joined roles can be absent, and one role can have different widths across layers.
    grouped = {role: group for group in map(str.split, groups) for role in group}
    widths = {}
    for name, shape in shapes(c).items():
        role = name.rpartition(".")[2]
        if role in grouped:
            widths.setdefault(role, set()).add(shape[-1])
    selected = {}
    for role, block in overrides.items():
        if role not in widths:
            names = ", ".join(sorted(widths))
            raise Unusable(f"The --scales role {role!r} is unknown for this model, which has {names}.")
        group = grouped[role]
        if role in selected and block != selected[role]:
            joined = ", ".join(part for part in group if part in widths)
            raise Unusable(f"The --scales roles {joined} share one matrix and need the same scale size.")
        selected.update(dict.fromkeys(group, block))
    for role, block in overrides.items():
        for width in sorted({width for part in grouped[role] for width in widths.get(part, ())}):
            if block and width % block:
                raise Unusable(f"The --scales exception {role}:{block} does not divide the matrix width of {width}.")
    return selected


def scale_bytes(shapes, scales):
    total = 0
    for name, (rows, width) in shapes.items():
        block = weights_per_scale(scales, name)
        total += rows * (2 * (width // block) if block and block != width else 4)
    return total


def check_size(c, shapes, passes, tied, a, *, automatic=False):
    """Only distinct four-bit matrices. Signatures, repeated layers and a tied table share their scales."""
    if getattr(c, "latent", None):
        from .latent_weights import sources, stored
        shapes = {name: shape for name, shape in shapes.items() if name.rpartition(".")[2] not in sources(c)}
        shapes |= {f"{i}.{role}": shape for i in range(c.layers) for role, shape in stored(c).items()}
    if getattr(c, "query_rank", 0):
        from .bailing import stored_shapes
        shapes = stored_shapes(c, shapes)
    matrices = {}
    for name, shape in shapes.items():
        layer, _, role = name.rpartition(".")
        if len(shape) != 2 or role in (*KEPT, *FINE, "filter", "back", "position") or layer and int(layer) >= c.layers // passes:
            continue
        if name == "embed" and (a.table != 4 or tied) or name == "head" and a.output_bits != 4:
            continue
        matrices[name] = shape
    scales = by_matrix(a.scales, a.output_scales, c) if automatic and a.output_scales else a.scales
    size = scale_bytes(matrices, scales)
    limit = 2**31 - 2**24  # the operators of the graphs need some room beside the scales
    if size < limit:
        return
    reason = f"The scales alone need {size:,} bytes. The graph cannot exceed 2 GiB."
    # Keep the finer output scales as long as the graph has room.
    choices = [("64", a.output_scales)] if automatic else []
    choices.append(("128", a.output_scales))
    if automatic and not a.output_scales:
        choices.append(("128", "64"))
    choices.extend([("128", "128"), ("128", "row"), ("row", a.output_scales), ("row", "row")])
    for choice, output in choices:
        text = "--rounding text " if "row" in (choice, output) else ""
        proposed = matrices
        if text and not tied and getattr(a, "table_for_text", a.table) == 4:
            proposed = matrices | {"embed": shapes["embed"]}
        if output != a.output_scales and not ("head" in proposed or "embed" in proposed):
            continue
        if scale_bytes(proposed, by_matrix(choice, output, c)) < limit:
            ends = f" --output-scales {output}" if output != a.output_scales else ""
            if automatic and not text and (not a.output_scales or not ends):
                # Expert scales lie outside the graph and can keep their finer blocks.
                if getattr(c, "mixture", None):
                    choice = a.scale_value = f"{choice},expert_up:32"
                    _, a.scale_overrides = scale_options(choice)
                print(f"scales    Using --scales {choice}{ends} because the default scales exceed the graph limit.", flush=True)
                a.scales, a.output_scales = choice, output
                return
            raise Refused(f"{reason} Try {text}--scales {choice}{ends}.")
    raise Refused(f"{reason} Even one scale per row is too many. Choose a smaller model.")


def in_words(scales, table=4, output=4, overrides=()):
    """The number that most matrices take, and those that take another. A token table or an output matrix of 8 bits has a scale a row."""
    roles = [role for role in scales if not role.startswith("expert_") and {"embed": table, "head": output}.get(role, 4) == 4]
    names = {"head": "output matrix", "embed": "token table"}
    most = max(roles, key=lambda role: ([scales[r] for r in roles].count(scales[role]), scales[role]))
    name = lambda n: f"one 16-bit scale for {n} weights" if n else "one 32-bit scale a row"
    shown = {scales[role] for role in roles if role in overrides or scales[role] != scales[most]}
    others = [f"{', '.join(names.get(r, r) for r in roles if scales[r] == n)}: {n or 'one 32-bit scale a row'}" for n in SIZES + (0,) if n in shown]
    if any(role.startswith("expert_") for role in overrides):
        experts = [role for role in scales if role.startswith("expert_")]
        others.append(f"{', '.join(experts)}: {scales[experts[0]] or 'one 16-bit scale a row'}")
    return name(scales[most]).removeprefix("one ") + (f" ({', '.join(others)})" if others else "")
