"""Apply the SPLADE checkpoint's canonical vocabulary IDs after graph inference."""
import numpy as np


def fold_vocab(vector, index):
    """Take the maximum within each group, retaining the original vocabulary axis."""
    vector = np.asarray(vector)
    index = np.asarray(index)
    if index.shape != (vector.shape[-1],) or index.min() < 0 or index.max() >= index.size:
        raise ValueError("fold index must map every vocabulary ID into the same vocabulary")
    result = np.zeros_like(vector)
    for src, dst in zip(vector.reshape(-1, index.size), result.reshape(-1, index.size)):
        np.maximum.at(dst, index, src)
    return result
