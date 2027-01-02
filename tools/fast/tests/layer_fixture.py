"""Small decoder with two embedder graphs and two widths of heads."""
import json
from copy import copy

import numpy as np

from fast import metadata, pack
from fast.decoder import write_graph
from fast.graph import INT32, OP, Model, frequencies
from fast.old_graph import Model as Reader
from fast.container import Source
from fast.record import LayerInputs, Matrix
from tiny_file import _tokenizer

LENGTHS = [8, 4]
APART = dict(projection="apart", rotation="operator", feed_forward="apart", attention="two_products", mask="float")
TEMPLATE = "{#\n  Template: Nemotron updated Gemma4 chat template, reasoning-off suffix ablation\n#}\n{{ messages }}"


def config(cap=0., cache=256, layer_width=16):
    row = frequencies(1e6, 32)
    row[4:] = 0
    return LayerInputs(6, 64, 4, 2, 16, 128, 258, cache, 10000., float(np.float32(1e-6)), q_scale=1.,
                       frequencies=tuple(row.tolist()), frequency_layers=(1, 3, 5), window=12, window_layers=(0, 2, 4),
                       qk_norm="before", activation="gelu_tanh", decode_input="embeddings", decode_causal=False, prefill_causal=False,
                       layer_width=layer_width, full_width=32, owners=(0, 1, 2, 3, 2, 3), projection_scale=.125,
                       group_scale=float(np.float32(.5**.5)), table_scales=(8., float(np.float32(layer_width**.5))), cap=cap,
                       factors=(.75, .625, .75, .5, .875, .75))


class Random(Matrix):
    def __init__(self, rng, shape, table=False):
        if len(shape) == 1:
            self.shape, self.bits, self.scale_bits = (1, *shape), 32, 0
            self.values = rng.uniform(.7, 1.3, self.shape).astype("<f4")
        else:
            self.shape, self.bits = shape, 4
            rows, cols = shape
            self.block = 0 if table or cols < 64 else 32
            self.scale_bits = 16 if self.block else 32
            self.values = rng.integers(0, 256, (rows, cols // 2), "u1")
            size = rows, cols // self.block if self.block else 1
            self.steps = (rng.uniform(.15, .25, size) / cols**.5).astype("<f2" if self.block else "<f4")

    def codes(self, start, count):
        return self.values[start:start + count].tobytes()

    def scales(self, start, count):
        return self.steps[start:start + count].tobytes()


def embedder(c, rng, kind, shape, lengths, copies=False):
    model = Model()
    width = int(np.prod(shape))
    table = Random(rng, (c.vocab, width), True)
    for n in [1, *lengths]:
        name = f"decode_{kind}" if n == 1 else f"prefill_{kind}_{n}"
        g = model.graph(name)
        ids = g.tensor([1, n], INT32)
        row = g.op(OP.EMBEDDING_LOOKUP, [g.reshape(ids, [n]), g.weight("copy" if copies and n == 1 else "embed", [c.vocab, width])], [n, width])
        vectors = g.reshape(g.multiply(row, g.number(shape[-1]**.5)), [1, n, *shape])
        model.signature(g, {"tokens": ids}, {"embeddings": vectors})
    bound = pack.Binder(model.serialize(), {"embed": table, "copy": copy(table)})
    items = {"model_type": "tf_lite_" + kind}
    return [("TFLiteModel", items, b"".join(bound.graph())), ("TFLiteWeights", items, b"".join(bound.weights.pieces()))]


def write(path, template=TEMPLATE, cap=0., generic=False, system=None, copies=False, *, lengths=LENGTHS, asked=None, **sizes):
    c = config(cap, **sizes)
    graph = write_graph(c, dict(prompt=APART, decode=APART), lengths)
    rng = np.random.default_rng(42)
    matrices = {t.name[7:]: Random(rng, t.shape) for t in Reader(Source(graph)).signature("decode").graph.tensors if t.name.startswith("weight:")}
    notes = metadata.LlmMetadata(max_num_tokens=c.cache if asked is None else asked, jinja_prompt_template=template)
    (notes.llm_model_type.generic_model if generic else notes.llm_model_type.gemma4).SetInParent()
    notes.start_token.token_str = "<s>"
    notes.stop_tokens.add().token_ids.ids.append(257)
    parts = [("LlmMetadataProto", {}, notes.SerializeToString()), ("ExecutorMetadataProto", {}, metadata.caches(c).SerializeToString()),
             ("HF_Tokenizer_Zlib", {}, metadata.as_section(json.dumps(_tokenizer()).encode()))]
    parts += embedder(c, rng, "embedder", [c.hidden], lengths)
    parts += embedder(c, rng, "per_layer_embedder", [c.layers, c.layer_width], lengths, copies)
    pack.write_file(path, graph, matrices, parts, system=system)
    return path
