"""Whether a kernel for odml.rms_norm computes what the operators in its body do.

The kernels of LiteRT take a norm as a whole, from its attribute and its inputs, and never read the body. For a GPU that is
ml_drift_delegate/tflite/model_builder.cc (CompositeRmsNormParser) with common/kernels/mean_stddev_normalization.cc of ML Drift
(GetRMSNormalizationCode), for a CPU tflite/delegates/xnnpack/xnnpack_delegate.cc (VisitRmsNormCompositeNode):

    x [1, ..., N]      gain [N], a constant        result = x / sqrt(mean of x * x over the last axis + epsilon) * gain

`kernel` is this definition. It is compared with the body on random numbers, in 64 bits; what the parsers demand is checked first."""
import functools

import numpy as np

from .errors import Refused
from .gated_delta import compute
from .old_graph import constant
from .precision import LARGEST
from .simulate import COMPUTE

NAME = "odml.rms_norm"
SIZES = np.array([0, 0.1, 1, 10, 1e3, 1e6])  # of the numbers in a row, in roots of epsilon: it counts in some rows and not in others
GAP = 1e-9  # of the largest number in a row: all is computed in 64 bits, from the same constants


def fits_gain(numbers):
    """The GPU keeps the gain in half precision, even when it sums in single precision."""
    return (np.abs(numbers) <= LARGEST).all()


def check(folded):
    """Raises Refused where a kernel would refuse the operator, or compute something else than its body."""
    body, epsilon = folded.body, folded.attributes.get("epsilon")
    if set(folded.attributes) != {"epsilon"} or not isinstance(epsilon, float) or not 0 < epsilon < 1:
        raise wrong(f"its attributes are {dict(folded.attributes)}, and this tool knows epsilon alone, between 0 and 1")
    if (len(body.inputs), len(body.outputs)) != (2, 1) or any(t.type != "FLOAT32" for t in (*body.inputs, *body.outputs)):
        raise wrong("it does not have two inputs and one result, all of 32-bit numbers")
    (x, gain), (y,) = body.inputs, body.outputs
    if len(x.shape) not in (3, 4) or x.shape[0] != 1 or y.shape != x.shape or gain.shape != x.shape[-1:]:
        raise Refused(f"{NAME} has incompatible input, gain or output shapes. Use a rank-3 or rank-4 input with leading size 1, an output of the same shape, and a one-dimensional gain matching the last axis.")
    if folded.constants[0] is not None or folded.constants[1] is None or 0 in folded.unread:
        raise Refused(f"{NAME} has an invalid gain or data input. Use a constant gain and a nonconstant data input that the body reads.")
    if not fits_gain(folded.constants[1]):
        raise wrong("its gain does not fit in 16 bits")
    if others := {o.kind for o in body.operators} - COMPUTE.keys():
        raise wrong(f"its body holds {min(others)}, which this tool does not know")
    rows, gains = int(np.prod(x.shape[:-1])), folded.constants[1].astype("f8")
    for first in range(0, len(SIZES), rows):
        numbers = random(rows, x.shape[-1]) * (epsilon**0.5 * SIZES[(first + np.arange(rows)) % len(SIZES)])[:, None]
        have = compute(body, [numbers.reshape(x.shape), gains])[0].reshape(numbers.shape)
        want = kernel(numbers, gains, epsilon)
        if not (np.abs(have - want).max(-1) <= GAP * np.abs(want).max(-1)).all():
            raise wrong("its body and its kernel disagree about the result")
    if 1 in folded.unread:
        # A gain with the old shape stays in the body as a constant. The formula check has a tolerance, but the bytes must agree.
        inside = [t for t in body.operators[-1].inputs if constant(body, t)]
        if len(inside) != 1 or folded.constants[1].tobytes() != inside[0].values().tobytes():
            raise wrong("its gain differs from the constant in its body")


def kernel(x, gain, epsilon):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + epsilon) * gain


@functools.lru_cache(maxsize=1)
def random(rows, width):
    """The same numbers for all norms of a graph."""
    return np.random.default_rng(0).standard_normal((rows, width))


def wrong(why):
    return Refused(f"A kernel for {NAME} would not compute what the operators in its place did: {why}.")
