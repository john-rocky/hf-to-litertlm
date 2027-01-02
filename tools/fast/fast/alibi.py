"""The bias depends only on the key slot. Subtracting the query position would shift a whole softmax row equally."""
import numpy as np

from .quantize import to_bfloat16


def rows(c, slots):
    """One row per query head, shared by every layer and every real query, including those after a padded call."""
    power = 1 << (c.heads.bit_length() - 1)

    def series(n, exponents):
        return np.power(np.float32(2 ** (-8 / n)), exponents, dtype=np.float32)

    slopes = np.concatenate((series(power, np.arange(1, power + 1)),
                             series(2 * power, np.arange(1, 2 * (c.heads - power), 2))))
    indices = np.asarray(slots, dtype=np.float32)
    if c.alibi == "falcon":
        # Falcon builds its table in bfloat16 and scales the bias along with the dot product.
        product = to_bfloat16(to_bfloat16(slopes)[:, None] * to_bfloat16(indices))
        return product / np.float32(np.sqrt(c.head_dim))
    return slopes[:, None] * indices


def add(call, scores):
    """Unfold the queries sharing a key before broadcasting the table over tokens."""
    g, c = call.g, call.c
    original = g.shapes[scores]
    shape = [1, c.heads, call.t, c.cache]
    if c.heads != c.kv_heads:
        scores = g.reshape(scores, shape)
    result = g.add(scores, call.position_bias)
    return result if c.heads == c.kv_heads else g.reshape(result, original)
