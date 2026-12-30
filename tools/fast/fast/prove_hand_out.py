"""Run the two small models of hand_out.py together and check the entire distance table."""
import numpy as np

from .container import Source
from .errors import Refused
from .hand_out import DRAFTER, EMBEDDER
from .old_graph import Model
from .simulate import run


def call(model, **given):
    s = model.signature("serving_default")
    if set(given) != s.inputs.keys():
        raise Refused("A small model of the drafts has the wrong inputs.")
    inputs = {t: np.asarray(given[k]).reshape(t.shape) for k, t in s.inputs.items()}
    results = run(s.graph, [inputs[t] for t in s.graph.inputs], lambda t: None)
    out = dict(zip(s.graph.outputs, results))
    return {k: out[t] for k, t in s.outputs.items()}


def prove(models, vocab, drafts):
    table, hand = models[EMBEDDER], models[DRAFTER]
    width = 1 << (2 * drafts - 1).bit_length()
    ids = np.arange(vocab)
    tokens = (vocab // 2 + np.arange(drafts)) % vocab
    pending = np.zeros(width)
    pending[:2 * drafts:2], pending[1:2 * drafts:2] = divmod(tokens, 512)
    for i, token in enumerate(tokens):
        vector = call(table, tokens=[[token]])["embeddings"]
        if vector.shape != (1, 1, width) or np.any(vector):
            raise Refused("The draft token table returned a wrong vector.")
        row = np.concatenate([vector.ravel(), pending])
        result = call(hand, activations=row, input_pos=[i])
        expected = -abs(ids // 512 - token // 512) - abs(ids % 512 - token % 512)
        pending = result["projected_activations"]
        if pending.shape != (1, 1, width) or not np.array_equal(result["logits"], expected[None, None]):
            raise Refused(f"The hand-off returned wrong scores for draft {i + 1}.")
        pending = pending.ravel()


def built(sections, vocab, drafts):
    models = {notes["model_type"]: Model(Source(data)) for _, notes, data in sections}
    if models.keys() != {EMBEDDER, DRAFTER}:
        raise Refused("One of the two small models of the drafts is missing.")
    prove(models, vocab, drafts)


def packed(file, vocab, drafts):
    small = [g for g in file.helpers if g.model_type in (EMBEDDER, DRAFTER)]
    if len(small) != 2 or len({g.model_type for g in small}) != 2:
        raise Refused("Expected one draft token table and one hand-off.")
    prove({g.model_type: Model(Source(file.path), g.begin) for g in small}, vocab, drafts)
