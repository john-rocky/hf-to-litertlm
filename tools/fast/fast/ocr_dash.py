"""One page of DASH inference. All positions are zero based."""
from dataclasses import dataclass

import numpy as np

from .errors import Refused
from .graph import BOOL, INT32, OP, filled, tfl
from .ocr import require, fixed
from .operators import HIDDEN_16, cache_update, rms_norm, runtime_bmm
from .record import ExpertConfig


@dataclass(frozen=True)
class Dash(ExpertConfig):
    dash = True
    page_id: int = 128827
    decode_causal: bool = False
    prefill_causal: bool = False

    @property
    def place_ports(self):
        return f"kv_cache_k_{self.layers}", f"kv_cache_v_{self.layers}"


def validate(sp, sizes):
    layers, width = sizes["layers"], sizes["hidden"] // sizes["heads"]
    require(width >= 16, "sparse_index_dim")
    image, page = sp.get("image_token_id"), sp.get("page_token_id")
    require(all(type(i) is int and 1 < i < sizes["vocab"] for i in (image, page)) and image != page, "page and image tokens")
    if sizes["hidden"] == 1280:
        require((image, page) == (128815, 128827), "image_token_id and page_token_id")
    expected = dict(
        dash_floor_per_layer=[.0001]*layers, dash_image_only=True, dash_prior_floor=.0001, dash_query_chunk=2048,
        dash_router="entmax_topk_perlayer", dash_scale_per_layer=[128.]*layers, dash_scaling_factor=128.,
        dash_sigma=1., dash_stage0="head_cls", dash_topk_blocks=12, dash_use_triton=True, image_bucket_constraint=True,
        image_token_id=image, kl_chunk_size=1024, kl_log_interval=1, kl_loss_weight=1., page_token_id=page,
        per_page_image_tokens=273, sparse_attention_freq=[1]*layers, sparse_block_size=32, sparse_index_dim=width,
        sparse_init_block=1, sparse_local_block=4, sparse_main_rope_mode="page2d", sparse_main_rope_tok_freq_mode="resample",
        sparse_num_index_heads=1, sparse_rope_mode="page2d", sparse_rope_page_mod=2, sparse_rope_page_pairs=1,
        sparse_rope_page_span=0, sparse_rope_page_theta=256., sparse_rope_theta=500000., sparse_rope_tok_freq_mode="resample",
        sparse_rope_tok_theta=10000., sparse_topk_blocks=16, training_stage="dash", use_flex_attention=False,
        use_kl_loss=False, use_sparse_attention=True, use_xformers=False)
    if different := sp.keys() ^ expected.keys():
        require(False, "sparse_attention_config." + min(different))
    fixed(sp, **expected)


def check_scores(c, weights):
    """RMS normalization gives length at most sqrt(d), before the unit-offset
    gain. Clipping, rotation and a convex mean of keys cannot increase that
    bound. Cauchy-Schwarz and the two scales cancel d. A gap above two
    puts -10000 below even the lowest possible entmax threshold (max-2)."""
    def gain(layer, side):
        offset = weights[f"{layer}.idx_{side}n"].rows(0, 1)
        return np.abs(1 + offset.astype("f8")).max()

    largest = 0.
    for layer in range(c.layers):
        bound = 128 * gain(layer, "q") * gain(layer, "k")
        if not np.isfinite(bound) or bound >= 9998:
            raise Refused(f"Use smaller DASH router norm gains in layer {layer} so masked blocks cannot displace page blocks.")
        largest = max(largest, bound)
    return largest


def reduce(g, x, axis, op=OP.SUM):
    shape = g.shapes[x].copy()
    shape[axis] = 1
    return g.op(op, [x, g.integers([axis])], shape, options=filled(tfl.ReducerOptionsT(), keepDims=True))


def bound(g, x, lo, hi):
    lower = g.op(OP.MAXIMUM, [x, g.number(lo)], g.shapes[x])
    return g.op(OP.MINIMUM, [lower, g.number(hi)], g.shapes[x])


def marker(call):
    """The first decode reads the last question token. Only a response marker
    restarts the running count at the number of prompt rows on page one."""
    g, c, t = call.g, call.c, call.t
    shape = [1, 1, t, 4]
    line = g.cast(g.reshape(call.input_pos, [1, 1, t, 1]))
    zero = g.op(OP.MUL, [line, g.constant([0]*4, [1, 1, 1, 4])], shape)
    if call.decode:
        if "tokens" not in call.inputs:
            raise ValueError("DASH needs token numbers to detect the response page mark")
        mark = g.op(OP.EQUAL, [call.inputs["tokens"], g.constant([c.page_id], [1, 1], INT32)], [1, 1], BOOL)
        flag = g.add(zero, g.cast(g.reshape(mark, [1]*4)))
    else:
        flag = g.add(zero, g.number(0))
    call.starts = call.first_places(False)
    k, v = c.place_ports
    a, b = call.port(k, [1, 1, c.cache, 4]), call.port(v, [1, 1, 4, c.cache])
    tags, values = cache_update(g, zero, flag, call.live, a, b, *call.starts, padded=True)
    call.result(k, tags)
    call.result(v, values)
    if not call.decode:
        return None
    size = [1, 1, 1, c.cache]
    slot = g.constant(np.arange(c.cache), size, INT32)
    used = g.op(OP.LESS_EQUAL, [slot, g.reshape(call.input_pos, [1]*4)], size, BOOL)
    # Count the marks and locate the single response mark in one product.
    # Centering the slot numbers keeps even a malformed stream of repeated
    # marks inside FP16. With no unique page, use the open candidate set.
    visible = g.cast(used)
    weights = g.concat([visible, g.multiply(visible, g.constant(np.arange(c.cache)-256, size))], 2)
    rows = runtime_bmm(g, weights, values, call.live, values=True)
    count = g.slice(rows, [0]*4, [1]*4)
    place = g.slice(rows, [0, 0, 1, 0], [1]*4)
    call.page_count = count
    single = g.op(OP.EQUAL, [count, g.number(1)], [1]*4, BOOL)
    # An extra mark resets the page offset but has no matching picture.
    # Only EOS can be chosen from this last row.
    call.single = single
    start = g.cast(g.select(single, g.add(place, g.number(256)), g.number(0)), INT32)
    extra = g.op(OP.GREATER, [count, g.number(1)], [1]*4, BOOL)
    return g.select(extra, g.reshape(call.input_pos, [1]*4), start)


def guard(call, logits):
    """Only one reply mark permits a free choice. The prompt mark never counts."""
    g, c = call.g, call.c
    allowed = g.constant(np.arange(c.vocab) != 1, [1, 1, c.vocab], BOOL)
    if call.decode:
        eos = g.constant(np.arange(c.vocab) == 1, [1, 1, c.vocab], BOOL)
        count = g.reshape(call.page_count, [1]*3)
        opened = g.op(OP.GREATER, [count, g.number(0)], [1]*3, BOOL)
        extra = g.op(OP.GREATER, [count, g.number(1)], [1]*3, BOOL)
        allowed = g.op(OP.LOGICAL_OR, [allowed, opened], g.shapes[eos], BOOL)
        allowed = g.select(extra, eos, allowed)
    return g.select(allowed, logits, g.number(-np.inf))


def waves(call, start):
    """Both the main heads and the index use the same resampled frequencies.
    BOS and the question share bucket zero. The first page mark and image
    occupy offsets 0..273 of bucket one. The answer continues that bucket."""
    g, c, t = call.g, call.c, call.t
    p = np.arange(c.cache)
    page = (p >= 1) & (p < 275)
    tok = np.where(page, p-1, np.maximum(p-274, 0))
    at = call.input_pos
    if start is not None:
        # Append a table for the answer at offsets 274, 275, ...
        answer = g.subtract(g.add(g.reshape(at, [1]*4), g.constant([c.cache], [1]*4, INT32)), start)
        at = g.select(g.reshape(call.reply, [1]), g.reshape(answer, [1]), at)
        tok, page = np.r_[tok, p+274], np.r_[page, np.ones(c.cache)]
    n = c.head_dim//2-1
    angle = np.column_stack((tok[:, None]*10000.**(-np.arange(n)/n), page))
    table = np.concatenate((np.cos(angle), np.sin(angle)), axis=1)
    rows = g.reshape(g.gather(g.constant(table, table.shape), at), [1, 1, t, c.head_dim])
    return tuple(g.concat([g.slice(rows, [0, 0, 0, i], [1, 1, t, n+1])]*2, 3) for i in (0, n+1))


def begin(call):
    g, c, t = call.g, call.c, call.t
    if call.form.cache != "operator" or call.form.mask != "bool" or not 288 <= c.cache <= 512:
        raise ValueError("DASH needs a boolean mask and a fixed cache of 288 to 512 slots")
    call.padded_cache = True
    start = marker(call)
    if start is not None:
        # A marker can occupy slot zero.
        call.reply = g.op(OP.GREATER, [call.page_count, g.number(0)], [1]*4, BOOL)
    call.waves[True] = waves(call, start)
    # A query in block j scores blocks 0..j-4. Image rows 2..274 touch
    # precisely blocks 0..8. Once the reply has its page, at most nine
    # blocks match. Before that, the no-page fallback admits all remote
    # blocks. Even at slot 511 there are only 12 (15-4+1). check_scores
    # excludes masked blocks from both support and selection.
    n = call.blocks = max(9, (c.cache-1)//32-3)
    at = g.reshape(call.input_pos, [1, 1, t, 1])
    limit = g.constant((4+np.arange(n))*32, [1, 1, 1, n], INT32)
    candidates = g.op(OP.GREATER_EQUAL, [at, limit], [1, 1, t, n], BOOL)
    slots = g.constant(np.arange(c.cache), [1, 1, 1, c.cache], INT32)
    distance = g.op(OP.SUB, [at, slots], g.shapes[call.mask], INT32)
    local = g.op(OP.LESS, [distance, g.constant([128], [1]*4, INT32)], g.shapes[call.mask], BOOL)
    visible = call.mask
    if start is not None:
        candidates = g.select(call.single, g.op(OP.LOGICAL_AND, [candidates, g.constant(np.arange(n)<9, [1, 1, 1, n], BOOL)],
                                                g.shapes[candidates], BOOL), candidates)
        image = g.op(OP.LESS, [slots, g.constant([288], [1]*4, INT32)], g.shapes[slots], BOOL)
        page = g.op(OP.LOGICAL_OR, [local, image], g.shapes[local], BOOL)
        visible = g.select(call.single, g.op(OP.LOGICAL_AND, [visible, page], g.shapes[visible], BOOL), visible)
    call.remote, call.candidates, call.visible = g.op(OP.LOGICAL_NOT, [local], g.shapes[local], BOOL), candidates, visible


def entmax(g, x):
    """Solve sum(max(x-tau, 0)^2) = 1. Its left side decreases, so a
    candidate is above tau iff substitution gives less than one. This
    finds the support even with ties, without sorting. After subtracting
    the maximum, tau >= -1. Clip distant scores before squaring in FP16."""
    shape = g.shapes[x]
    t, n = shape[2:]
    col, row = g.reshape(x, [1, t, n, 1]), g.reshape(x, [1, t, 1, n])
    diff = g.op(OP.SUB, [row, col], [1, t, n, n])
    mass = reduce(g, g.each(OP.SQUARE, g.op(OP.MAXIMUM, [diff, g.number(0)], g.shapes[diff])), 3)
    active = g.cast(g.op(OP.LESS, [g.reshape(mass, shape), g.number(1)], shape, BOOL))
    count = reduce(g, active, 3)
    mean = g.op(OP.DIV, [reduce(g, g.multiply(active, x), 3), count], g.shapes[count])
    spread = reduce(g, g.multiply(active, g.each(OP.SQUARE, g.subtract(x, mean))), 3)
    left = g.op(OP.SUB, [g.number(1), spread], g.shapes[count])
    radius = g.each(OP.SQRT, g.op(OP.DIV, [bound(g, left, 0, 1), count], g.shapes[count]))
    return g.each(OP.SQUARE, bound(g, g.subtract(x, g.subtract(mean, radius)), 0, 1))


def index(call, x, name):
    g, c = call.g, call.c
    y = call.linear(x, name, c.head_dim)
    # The router stores the offset from a unit gain.
    y = rms_norm(g, y, g.constant(np.ones(c.head_dim), [c.head_dim]), c)
    y = g.add(y, g.multiply(y, g.weight(name+"n", [c.head_dim])))
    return call.turn(g.reshape(bound(g, y, -10000, 10000), [1, 1, call.t, c.head_dim]))


def cache(call, layer, keys):
    """Store the rotated index key in both layouts. The first product
    scores each key against head_cls, the second pools the same keys."""
    g, c = call.g, call.c
    a, b = f"kv_cache_k_idx_{layer}", f"kv_cache_v_idx_{layer}"
    k = call.port(a, [1, 1, c.cache, c.head_dim])
    v = call.port(b, [1, 1, c.head_dim, c.cache])
    # The cache kernel requires distinct inputs even for identical rows.
    k, v = cache_update(g, keys, g.add(keys, g.number(0)), call.live, k, v, *call.starts, padded=True)
    call.result(a, k)
    call.result(b, v)
    return k, v


def bias(call, query, keys, name):
    g, c, n = call.g, call.c, call.blocks
    # By the time a block can be remote its 32 keys are complete, even
    # for the mixed image/text block. Local tokens win on partial overlap.
    cls = g.weight(name+"head_cls", [1, 1, 1, c.head_dim])
    logits = runtime_bmm(g, cls, keys[0], call.live, values=False)
    first = g.slice(logits, [0]*4, [1, 1, 1, n*32])
    scores = call.scaled(g.reshape(first, [1, 1, n, 32]), c.head_dim**-.5)
    weights = g.softmax(bound(g, scores, -10000, 10000))
    masks = np.arange(c.cache)//32 == np.arange(n)[:, None]
    repeated = g.concat([weights]*((c.cache+31)//32), 3)
    rows = g.slice(repeated, [0]*4, [1, 1, n, c.cache])
    pooled = g.multiply(rows, g.constant(masks, [1, 1, n, c.cache]))
    means = runtime_bmm(g, pooled, keys[1], call.live, values=True)
    scores = g.product(query, means)
    # Center before applying the second scale to stay in half range.
    # After division by two a gap of one excludes a candidate.
    scores = bound(g, call.scaled(scores, c.head_dim**-.5), -10000, 10000)
    best = reduce(g, g.select(call.candidates, scores, g.number(-10000)), 3, OP.REDUCE_MAX)
    shifted = bound(g, g.subtract(scores, best), -c.head_dim**.5/32, 0.)
    x = call.scaled(shifted, 64*c.head_dim**-.5)
    # Invalid blocks cannot enter the support. With no valid block the
    # row is constant, and the final validity mask zeros the entire bias.
    prior = entmax(g, g.select(call.candidates, x, g.number(-2)))
    logp = g.each(OP.LOG, g.op(OP.MAXIMUM, [prior, g.number(.0001)], g.shapes[prior]))
    valid = g.cast(call.candidates)
    count = reduce(g, valid, 3)
    total = reduce(g, g.multiply(valid, logp), 3)
    average = g.op(OP.DIV, [total, g.op(OP.MAXIMUM, [count, g.number(1)], g.shapes[count])], g.shapes[count])
    centered = g.multiply(valid, g.subtract(logp, average))
    blocks = g.op(OP.MUL, [g.reshape(centered, [1, call.t, n, 1]), g.constant(np.ones(32), [1, 1, 1, 32])], [1, call.t, n, 32])
    flat = g.reshape(blocks, [1, 1, call.t, n*32])
    if n*32 < c.cache:
        pads = g.constant([[0, 0]]*3 + [[0, c.cache-n*32]], [4, 2], INT32)
        flat = g.op(OP.PAD, [flat, pads], g.shapes[call.remote])
    return g.select(call.remote, flat, g.number(0))


def attention(call, layer, x, last):
    g, c, name = call.g, call.c, f"{layer}."
    call.stretched = True
    call.turns_rows = False
    q, k, v = call.project(x, name, with_q=not last)
    k, v = call.remember(layer, k, v)
    keys = cache(call, layer, index(call, x, name+"idx_k"))
    if last:
        return None
    offset = bias(call, index(call, x, name+"idx_q"), keys, name)
    # sdpa_transposed takes a boolean mask and cannot add a score.
    # Keep both cache products and add the router bias before softmax.
    scores = runtime_bmm(g, q if call.q_has_scale else call.scaled(q, c.q_scale), k, call.live, values=False)
    scores = g.select(call.visible, g.add(scores, offset), g.number(HIDDEN_16))
    y = runtime_bmm(g, g.softmax(scores), v, call.live, values=True)
    return g.reshape(g.transpose(y, [0, 2, 1, 3]), [1, call.t, c.hidden])
