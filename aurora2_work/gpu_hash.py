"""Aurora2's 31-bit n-gram hash using int32 arithmetic and small XOR lookups."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch

from tfl_ops import custom_op_with_fake, tfl_gather, torch_tfl


@custom_op_with_fake("aurora::int_div")
def int_div(x: torch.Tensor, divisor: torch.Tensor) -> torch.Tensor:
    return torch.div(x, divisor, rounding_mode="trunc")


# aten.div with truncation normally lowers through float32. Keep the TFLite
# result type int32 as well as both operands.
torch_tfl._lowerings.lower(torch.ops.aurora.int_div.default)(torch_tfl._lowerings._tfl_div_lowering)


def quotient(x, shift):
    return int_div(x, torch.tensor(1 << shift, dtype=torch.int32))


def remainder(x, shift):
    return x - quotient(x, shift) * (1 << shift)


def xor13(x, y, table):
    # Split two 13-bit limbs into their low seven and high six bits.
    lo = remainder(x, 7) * 128 + remainder(y, 7)
    hi = quotient(x, 7) * 128 + quotient(y, 7)
    return tfl_gather(table, lo, 0) + tfl_gather(table, hi, 0) * 128


def hash_rows(joined, width, length, order, seed, table):
    # Base 8192 aligns the limbs with h >> 13. The three limbs hold 13, 13
    # and 5 bits. 1000003 = 122 * 8192 + 579.
    h = seed + 7919 * order
    a, b, c = h % 8192, h // 8192, 0
    for offset in range(order):
        token = joined[width - offset:width - offset + length]
        low = token + (a * 579 + 1)
        mid = quotient(low, 13) + (a * 122 + b * 579)
        high = remainder(quotient(mid, 13) + (b * 122 + c * 579), 5)
        mid = remainder(mid, 13)
        a = xor13(remainder(low, 13), mid, table)
        b = xor13(mid, high, table)
        c = high
    # Only bits 4..17 affect the table index. Reduce the high contribution
    # before adding so even the largest product fits in signed int32.
    product = a * 40503 + remainder(b * (40503 % 32), 5) * 8192
    return remainder(quotient(product, 4), 14)
