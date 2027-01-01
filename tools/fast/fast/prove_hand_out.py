"""Run the two small models of hand_out.py together and check the entire distance table."""
from hashlib import sha256

import numpy as np

from .check_file import TYPE
from .container import Container, Source
from .drafted import width as row_width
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


def prove(models, vocab, drafts, vectors=None, *, stride=None):
    table, hand = models.get(EMBEDDER), models[DRAFTER]
    width = vectors or stride or row_width(drafts)
    # The runtime copies two float rows and uses the embedding byte count
    # as the stride, independently of the shape declared by the hand-off.
    signature = hand.signature("serving_default")
    for ports, name, size in ((signature.inputs, "activations", 2 * width),
                              (signature.outputs, "projected_activations", width)):
        row = ports.get(name)
        if row is None or row.type != "FLOAT32" or row.shape != (1, 1, size):
            raise Refused(f"The hand-off needs one row of {size} float32 values for {name}. Rebuild the draft file.")
    ids = np.arange(vocab)
    # Alternate the ends so that consecutive tokens differ in the high digit too.
    steps = np.arange(drafts)
    tokens = np.where(steps % 2, steps // 2, vocab - 1 - steps // 2) % vocab
    pending = np.zeros(width)
    pending[:2 * drafts:2], pending[1:2 * drafts:2] = divmod(tokens, 512)
    for i, token in enumerate(tokens):
        vector = np.arange(width).reshape(1, 1, width) + token if vectors else call(table, tokens=[[token]])["embeddings"]
        if vector.shape != (1, 1, width) or not vectors and np.any(vector):
            raise Refused("The draft token table returned a wrong vector.")
        row = np.concatenate([vector.ravel(), pending])
        result = call(hand, activations=row, input_pos=[i])
        expected = -abs(ids // 512 - token // 512) - abs(ids % 512 - token % 512)
        pending = result["projected_activations"]
        if pending.shape != (1, 1, width) or not np.array_equal(result["logits"], expected[None, None]):
            raise Refused(f"The hand-off returned wrong scores for draft {i + 1}.")
        pending = pending.ravel()


def built(sections, vocab, drafts, old=None):
    models = {notes["model_type"]: Model(Source(data)) for _, notes, data in sections}
    vectors = None
    if old and old.config.prefill_input == "embeddings":
        vectors = row_width(drafts, old.config)
        tables = [s for s in old.container.sections if s.kind == "TFLiteModel" and s.model_type == EMBEDDER]
        if len(tables) != 1:
            raise Refused("A prompt that takes vectors needs one token embedder.")
        check_width(Model(old.container.source, tables[0].begin), vectors)
    if models.keys() != ({DRAFTER} if vectors else {EMBEDDER, DRAFTER}):
        raise Refused("One of the two small models of the drafts is missing.")
    prove(models, vocab, drafts, vectors)


def check_width(table, width):
    names = list(table.signature_names)
    if len(names) != 1 and "decode_embedder" not in names:
        raise Refused("The token embedder needs one signature, or one that is called decode_embedder.")
    row = table.signature(names[0] if len(names) == 1 else "decode_embedder").outputs.get("embeddings")
    if row is None or row.shape != (1, 1, width):
        raise Refused("The token table and the prompt take different vector widths. Rebuild OLD from the original checkpoint with `model --pictures` and retry `draft`.")


def copied(old, file):
    """The embedder, its table and the picture graphs must survive byte for byte."""
    def helpers(path):
        box = Container(path)
        for s in box.sections:
            if s.model_type and s.model_type != DRAFTER and not s.model_type.endswith("prefill_decode"):
                yield s.kind, s.items, sha256(box.data(s)).digest()

    for before, after in zip(helpers(old.path), helpers(file.path), strict=True):
        if before != after:
            raise Refused(f"The section {before[1]['model_type']} changed.")


def packed(file, vocab, drafts, old=None):
    small = [g for g in file.helpers if g.model_type in (EMBEDDER, DRAFTER)]
    if len(small) != 2 or len({g.model_type for g in small}) != 2:
        raise Refused("Expected one draft token table and one hand-off.")
    models = {g.model_type: Model(Source(file.path), g.begin) for g in small}
    graph = file.decoder
    widths = {int(graph.subgraph(name).tensors[ports["embeddings"]].shape[-1])
              for name in graph.signatures if "embeddings" in (ports := graph.ports(name)[0])}
    vectors = None
    if widths:
        if old is not None:
            copied(old, file)
        if len(widths) != 1:
            raise Refused("The prompts take different vector widths.")
        vectors = widths.pop()
        check_width(models[EMBEDDER], vectors)
    stride = vectors or row_width(drafts)
    for name, count in (("verify", drafts + 1), ("decode", 1)):
        at = graph.ports(name)[1]["activations"]
        row = graph.subgraph(name).tensors[at]
        if not vectors and drafts == 1 and name == "verify" and tuple(row.shape) == (1, 2, 4):
            stride = 4  # Also accept a padded hand-off when both helpers agree.
        if row.type != TYPE.FLOAT32 or tuple(row.shape) != (1, count, stride):
            raise Refused(f"The activations of {name} must be float32 with shape (1, {count}, {stride}). Rebuild the draft file.")
    prove(models, vocab, drafts, vectors, stride=stride)
