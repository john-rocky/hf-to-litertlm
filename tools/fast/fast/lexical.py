"""Exact lookup of two or three tokens. Each key has two candidate slots.

Store the digits separately. At most three integers below 2**21 are added
in fp32. Reduction modulo a power of two is exact. A slot carries the whole
key and its one-based row, so an absent key always returns zero.
"""
from dataclasses import replace

import numpy as np

from . import convolutions
from .errors import Refused
from .graph import BOOL, INT32, OP, tfl
from .operators import rms_norm
from .small_hybrids import Array


def capacity(n):
    return 1 << (3 * n - 1).bit_length()


def indexes(word, keys, vocab, order):
    if keys[0] < 0 or keys[-1] >= vocab ** order or np.any(keys[1:] < keys[:-1]):
        raise Refused(f"Check the sorted {word} keys and their vocabulary.")
    unique, first = np.unique(keys, return_index=True)
    digits = np.stack([(unique // vocab ** i) % vocab for i in range(order)], axis=1)
    size = capacity(len(keys))
    rng = np.random.default_rng(order)
    for _ in range(32):
        tables = rng.integers(size, size=(order, vocab, 2))
        choices = sum(table[ids] for table, ids in zip(tables, digits.T)) % size
        slots = np.full(size, -1)
        for row in range(len(first)):
            at = choices[row, 0]
            for _ in range(128):
                slots[at], row = row, slots[at]
                if row < 0:
                    break
                a, b = choices[row]
                at = b if a == at else a
            else:
                break
        else:
            used = slots >= 0
            bank = np.zeros((size, 4), "f4")
            bank[used, :order] = digits[slots[used]]
            bank[used, 3] = first[slots[used]] + 1
            index = Array(bank)
            index.keys = keys
            return {word + "_index": index} | {word + str(i): Array(t) for i, t in enumerate(tables)}
    raise Refused(f"The {word} keys could not be placed in two tries per lookup.")


def reduce_last(g, op, x):
    return g.op(op, [x, g.integers([len(g.shapes[x]) - 1])], g.shapes[x][:-1], options=tfl.ReducerOptionsT())


def lookup(call, word, ids):
    c, t, g = call.c, call.t, call.g
    order = len(ids)
    size = capacity(c.lexical[order - 2])
    for i, digit in enumerate(ids):
        x = g.gather(g.weight(word + str(i), [c.vocab, 2]), g.cast(digit, INT32))
        total = g.add(total, x) if i else x
    quotient = g.each(OP.FLOOR, call.scaled(total, 1 / size))
    choices = g.cast(g.reshape(g.subtract(total, call.scaled(quotient, size)), [2 * t]), INT32)
    rows = g.reshape(g.gather(g.weight(word + "_index", [size, 4]), choices), [t, 2, 4])
    query = g.concat([g.reshape(x, [t, 1, 1]) for x in ids], 2)
    diff = g.subtract(g.slice(rows, [0, 0, 0], [t, 2, order]), query)
    distance = reduce_last(g, OP.SUM, g.each(OP.ABS, diff))
    equal = g.op(OP.EQUAL, [distance, g.number(0)], [t, 2], BOOL)
    candidates = g.reshape(g.slice(rows, [0, 0, 3], [t, 2, 1]), [t, 2])
    index = reduce_last(g, OP.REDUCE_MAX, g.select(equal, candidates, g.number(0)))
    width = c.lookup_width
    table = g.weight(word, [c.lexical[order - 2] + 1, width])
    vectors = g.op(OP.EMBEDDING_LOOKUP, [g.cast(index, INT32), table], [t, width])
    return g.reshape(vectors, [1, t, width]), g.reshape(index, [1, t, 1])


def timeline(call):
    """The first convolution carries four extra channels. Two hold token and document start.
    The two unused lanes keep projections aligned in groups of four."""
    g, t, c = call.g, call.t, call.c
    before = call.port(c.states(0)[0], [1, 3, c.channels + 4])
    call.previous = g.slice(before, [0, 0, 0], [1, 3, c.channels])
    past = g.slice(before, [0, 0, c.channels], [1, 3, 4])
    now = g.cast(g.reshape(call.inputs["tokens"], [t]))
    history = g.concat([g.reshape(g.slice(past, [0, 1, 0], [1, 2, 1]), [2]), now], 0)
    older, prev = (g.slice(history, [at], [t]) for at in (0, 1))
    pos = g.cast(call.input_pos)
    last = g.reshape(g.slice(past, [0, 2, 1], [1, 1, 1]), [1])
    reset = g.op(OP.EQUAL, [prev, g.number(c.eos)], [t], BOOL)
    start = g.select(reset, pos, last)
    # Parallel prefix maximum of the reset positions.
    for i in range((t - 1).bit_length()):
        lag = 1 << i
        shift = g.concat([g.constant(np.zeros(lag), [lag]), g.slice(start, [0], [t - lag])], 0)
        start = g.op(OP.MAXIMUM, [start, shift], [t])
    local = g.subtract(pos, start)
    if c.erase:
        call.positions = g.reshape(g.cast(local, INT32), [1, t])
    slots = g.constant(np.arange(c.cache), [1, 1, 1, c.cache])
    valid = g.op(OP.GREATER_EQUAL, [slots, g.reshape(start, [1, 1, t, 1])], [1, 1, t, c.cache], BOOL)
    call.mask = g.op(OP.LOGICAL_AND, [call.mask, valid], g.shapes[valid], BOOL)
    call.taps = [g.cast(g.op(OP.GREATER_EQUAL, [local, g.number(n)], [t], BOOL)) for n in (1, 2, 3)]
    added = g.concat([g.reshape(x, [1, t, 1]) for x in (now, start, now, start)], 2)
    call.past = convolutions.last_rows(g, g.concat([past, added], 1), 3, call.count)
    return now, g.multiply(prev, call.taps[0]), g.multiply(older, call.taps[1])


def memory(call, embedding):
    c, t, g = call.c, call.t, call.g
    digits = timeline(call)
    width = c.lookup_width
    if c.erase:
        def factor(i):
            x = embedding
            if i:
                rows = call.token_rows(g.cast(digits[i], INT32), t)
                x = g.reshape(rows, [1, t, c.hidden])
            return call.linear(x, f"factor{2-i}", width)

        pair = g.multiply(factor(0), factor(1))
        factors = [g.weight("absorb", [width]), factor(2)]
        scales = g.weight("miss_scale", [2])
    outputs = []
    for i, word in enumerate(("bigram", "trigram")):
        x, row = lookup(call, word, digits[:i + 2])
        if c.erase:
            miss = g.op(OP.EQUAL, [row, g.number(0)], [1, t, 1], BOOL)
            y = rms_norm(g, g.multiply(pair, factors[i]), g.constant(np.ones(width), [width]), replace(c, norm_eps=1e-6))
            # A constant slice alone cannot run on the GPU. Select both scales by a two-column product.
            both = g.op(OP.MUL, [g.cast(miss), scales], [1, t, 2])
            x = g.add(x, g.multiply(y, g.slice(both, [0, 0, i], [1, t, 1])))
            x = g.multiply(x, g.reshape(call.taps[i], [1, t, 1]))
        outputs.append(call.linear(x, f"out{i + 2}", c.hidden))
    return g.add(*outputs)
