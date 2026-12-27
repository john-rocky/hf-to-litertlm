"""How many weights of a 4-bit matrix share one scale.

Fewer scales make a smaller file and, as a rule, larger errors of rounding. With --rounding text the layers take one scale for 128 weights.

The output matrix and the token table take one for 32, whatever the layers have, unless --output-scales says another number. In SmolLM3-3B
both are one matrix. A file with one scale for 128 weights in every matrix scored 0.08 to 0.22 a token lower in all five kinds of text than
one with 32 in this one matrix (100 pieces, one set, in the plain decoder of this tool). Rounded one by one, the weights of this matrix leave
2.6 times the squared error with 128 as with 32. The finer scales cost about one percent of the file, two where the token table is a matrix of
its own.

--scales fit chooses matrix by matrix, for the large GPU of a Mac. For one new token the GPU kernel of LiteRT-LM lets several threads share
the inputs of a row, and each takes whole blocks of weights that share a scale. A matrix with 2,048 inputs and one scale for 128 weights has
16 blocks for 64 threads. The other 48 have nothing to do, and on the Mac below such a matrix took more than twice as long as with one scale
for 32. Where three quarters of the threads had work nothing was lost. So a matrix counts with its bytes, and with more than that where less than 0.7 of
the threads have work. It keeps one scale for 128 weights unless one for 64 or 32 counts for five percent less.

This was fitted to MiniCPM5-2B, which is 2,048 wide, on one Mac, an M5 Max with 40 cores. Five files were timed: four with the same numbers and
the scales written more or less often, and the one that the command `file` writes from MiniCPM5-2B_int4_gptq_v0200 of its page. Then a sixth with
the same numbers, which keeps half of the threads at work (one scale for 64 in the four matrices of the attention): its reply was 4 percent slower
than with one for 32, and 11 percent faster than with one for 128. On a GPU with fewer cores fewer threads share a row, so smaller blocks should
bring less there, or nothing; that was not timed, and phones were not. The numbers of threads were read in the source of LiteRT-LM 0.21.0 for WebGPU,
which is what it uses on a Mac (ML Drift, ml_drift/common/kernels/fully_connected.cc, GetWorkGroupSize and the loop over src_groups)."""

SIZES = 128, 64, 32
CORES = 40  # of the largest GPU of a Mac laptop
ENOUGH = 0.7  # of the threads: with three quarters at work nothing was lost on that Mac
CHEAPER = 0.95  # what a smaller block has to come to, beside the larger one: 0.7 is one point of one model, and a near tie would hang on it
FINEST = 32  # the output matrix and the token table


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


def at_work(rows, columns, block):
    """The part of the threads of a row that has blocks to read, on average until the last thread is done."""
    blocks, threads = -(-columns // block), threads_a_row(rows, columns)
    return blocks / (threads * -(-blocks // threads))


def cost(rows, columns, block):
    """The bits of a row, 4 for each weight and 16 for each scale, and more where threads wait."""
    return columns * (4 + 16 / block) * max(1, ENOUGH / at_work(rows, columns, block))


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


def by_matrix(scales, output, c):
    """{role: weights a scale} for a decoder whose q, k and v lie in one matrix and gate and up in another, as this tool writes them.
    `scales` is the word behind --scales: fit, or a number that each layer takes as far as its widths allow. `output` is the number for the
    output matrix and the token table."""
    whole = {"qkv": ((c.heads + 2 * c.kv_heads) * c.head_dim, c.hidden), "gate up": (2 * c.ffn, c.hidden), "o": (c.hidden, c.heads * c.head_dim), "down": (c.hidden, c.ffn)}
    made = {role: weights_a_scale(*shape) if scales == "fit" else largest(shape[1], int(scales)) for names, shape in whole.items() for role in (names if names == "qkv" else names.split())}
    return made | dict.fromkeys(("head", "embed"), largest(c.hidden, int(output or FINEST)))


def in_words(scales, table=4):
    """The number that most matrices take, and those that take another. A token table of 8 bits has a scale a row."""
    roles = [role for role in scales if role != "embed" or table == 4]
    names = {"head": "output matrix", "embed": "token table"}
    most = max(roles, key=lambda role: ([scales[r] for r in roles].count(scales[role]), scales[role]))
    name = lambda n: f"one 16-bit scale for {n} weights" if n else "one 32-bit scale a row"
    others = "; ".join(f"{', '.join(names.get(r, r) for r in roles if scales[r] == n)}: {n or 'one 32-bit scale a row'}" for n in SIZES + (0,) if n != scales[most] and n in map(scales.get, roles))
    return name(scales[most]).removeprefix("one ") + (f" ({others})" if others else "")
