"""The two small models that the runtime asks for beside a language model with drafts.

tf_lite_mtp_drafter   The runtime calls it once for every draft and takes the token with the largest score. Here the drafts are ready when `verify` or the look-ahead `decode` ends (drafted.py), so this model only hands
                      them out: it reads the first two numbers of the row that it is given, and moves the others forward for its next call.
tf_lite_embedder      The runtime looks up the vector of the last token for a draft model that wants it. Only the prompts of a picture file need the real vectors.
"""
import numpy as np

from .drafted import width
from .drafter_weights import DIGIT
from .graph import FLOAT32, INT32, OP, Model

DRAFTER, EMBEDDER = "tf_lite_mtp_drafter", "tf_lite_embedder"


def hand_out(vocab, drafts, config=None):
    """The draft gets the score 0 and every other token a lower one."""
    model, wide = Model(), width(drafts, config)
    g = model.graph("serving_default")
    row, at = g.tensor([1, 1, 2 * wide], FLOAT32, "activations"), g.tensor([1], INT32, "input_pos")  # in front: the vector of the last token, which nobody reads
    ids = np.arange(vocab)
    far = [g.each(OP.ABS, g.op(OP.SUB, [g.slice(row, [0, 0, wide + i], [1, 1, 1]), g.constant(numbers, [1, 1, vocab])], [1, 1, vocab])) for i, numbers in enumerate((ids // DIGIT, ids % DIGIT))]
    scores = g.subtract(g.multiply(far[0], g.number(-1)), far[1])
    rest = g.concat([g.slice(row, [0, 0, wide + 2], [1, 1, wide - 2]), g.slice(row, [0, 0, wide], [1, 1, 2])], 2) if wide > 2 else g.slice(row, [0, 0, wide], [1, 1, 2])
    model.signature(g, {"activations": row, "input_pos": at}, {"logits": scores, "projected_activations": rest})
    return model.serialize()


def no_vectors(drafts):
    model = Model()
    g = model.graph("serving_default")
    tokens = g.tensor([1, 1], INT32, "tokens")
    model.signature(g, {"tokens": tokens}, {"embeddings": g.constant(np.zeros(width(drafts)), [1, 1, width(drafts)])})
    return model.serialize()


def sections(vocab, drafts, config=None):
    """As pack.write_file takes them."""
    table = [] if config and config.prefill_input == "embeddings" else [("TFLiteModel", {"model_type": EMBEDDER}, no_vectors(drafts))]
    return table + [("TFLiteModel", {"model_type": DRAFTER}, hand_out(vocab, drafts, config))]
