"""Check the products rewrite on a tiny attention graph with the LiteRT CPU interpreter."""

import unittest

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from flatbuffers import flexbuffers

import moe_form as M
from decode_form import BO, OP, S, TT, Body, DoesNotFit, ordered, pack


class Part(Body):
    """Build a small subgraph with named inputs."""

    def __init__(self, model, name, inputs):
        self.model, self.index, self.n = model, len(model.subgraphs), 0
        self.sg = S.SubGraphT()
        self.sg.name = name.encode()
        self.sg.tensors, self.sg.operators, self.sg.outputs = [], [], []
        self.seed = S.TensorT()
        self.sg.inputs = [self.tensor(name, kind, shape) for name, kind, shape in inputs]
        model.subgraphs.append(self.sg)

    def call(self, name, inputs, body, attrs):
        outputs = [self.tensor(f"{name}_{i}", body.sg.tensors[t].type, body.shape(t))
                   for i, t in enumerate(body.sg.outputs)]
        op = self.op(OP.STABLEHLO_COMPOSITE, inputs, outputs)
        op.builtinOptions2Type = S.BuiltinOptions2.StableHLOCompositeOptions
        options = op.builtinOptions2 = S.StableHLOCompositeOptionsT()
        options.name, options.decompositionSubgraphIndex = name.encode(), body.index
        options.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps(attrs)), np.uint8)
        self.sg.operators.append(op)
        return outputs


def graph(group, beta=1.0):
    model = S.ModelT()
    model.version, model.buffers, model.subgraphs, model.operatorCodes = 3, [S.BufferT()], [], []
    model.reserved = set()
    for code in (OP.STABLEHLO_COMPOSITE, OP.DYNAMIC_UPDATE_SLICE, OP.RESHAPE, OP.BATCH_MATMUL,
                 OP.SELECT_V2, OP.SOFTMAX):
        M.add_code(model, code, 1)

    kv, width, slots = 2, 2, 3
    heads = kv * group
    query = ("query", TT.FLOAT32, [1, heads, 1, width])
    keys = ("keys", TT.FLOAT32, [1, kv, slots, width])
    values = ("values", TT.FLOAT32, [1, kv, width, slots])
    new_key = ("new_key", TT.FLOAT32, [1, kv, 1, width])
    new_value = ("new_value", TT.FLOAT32, [1, kv, width, 1])
    mask = ("mask", TT.BOOL, [1, 1, 1, slots])
    live = ("live", TT.INT32, [1, 1, 1, 7])
    decode = Part(model, "decode", [query, keys, values, new_key, new_value, mask, live])
    q, k, v, nk, nv, m, params = decode.sg.inputs

    cache = Part(model, "odml.cache_update.impl", [keys, values, new_key, new_value])
    old_k, old_v, next_k, next_v = cache.sg.inputs
    cache.sg.outputs = [
        cache.put(OP.DYNAMIC_UPDATE_SLICE, [old_k, next_k, cache.ints(0, 0, 1, 0)], keys[2]),
        cache.put(OP.DYNAMIC_UPDATE_SLICE, [old_v, next_v, cache.ints(0, 0, 0, 1)], values[2]),
    ]
    k, v = decode.call("odml.cache_update", [k, v, nk, nv], cache, {})

    body = Part(model, "odml.sdpa_transposed.impl", [query, keys, values, mask, live])
    bq, bk, bv, bm, _ = body.sg.inputs
    rows, scores = [1, kv, group, width], [1, kv, group, slots]
    if group > 1:
        bq = body.reshape(bq, *rows)
    matmul = S.BatchMatMulOptionsT()
    matmul.adjY = True
    score = body.put(OP.BATCH_MATMUL, [bq, bk], scores, BO.BatchMatMulOptions, matmul)
    selected = body.put(OP.SELECT_V2, [bm, score, body.scalar(-10000.0)], scores,
                        BO.SelectV2Options, S.SelectV2OptionsT())
    softmax = S.SoftmaxOptionsT()
    softmax.beta = beta
    prob = body.put(OP.SOFTMAX, [selected], scores, BO.SoftmaxOptions, softmax)
    weighted = body.put(OP.BATCH_MATMUL, [prob, bv], rows, BO.BatchMatMulOptions, matmul)
    body.sg.outputs = [body.reshape(weighted, *query[2]) if group > 1 else weighted]
    attention, = decode.call("odml.sdpa_transposed", [q, k, v, m, params], body, {})
    decode.sg.outputs = [decode.reshape(attention, 1, 1, heads * width)]
    decode.refresh()
    return decode


def interpreter(decode):
    for i in range(len(decode.model.subgraphs)):
        ordered(decode.model, i)
    it = Interpreter(model_content=pack(decode.model), num_threads=1,
                     experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    return it


def compute(it, inputs):
    for detail in it.get_input_details():
        it.set_tensor(detail["index"], inputs[detail["name"]])
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])


class MoeFormProducts(unittest.TestCase):
    def test_same_numbers(self):
        for group in (1, 2):
            with self.subTest(group=group):
                decode = graph(group)
                old = interpreter(decode)
                log = {"minus": 0}
                M.step_products(decode, log)
                self.assertEqual(log["products"], {"layers": 1, "masks": 1})
                kinds = [decode.kind(op) for op in decode.sg.operators]
                self.assertEqual(kinds.count("odml.runtime_bmm"), 2)
                self.assertNotIn("odml.sdpa_transposed", kinds)
                new = interpreter(decode)

                rng = np.random.default_rng(42)
                inputs = {d["name"]: rng.standard_normal(d["shape"], dtype=np.float32)
                          for d in old.get_input_details() if d["dtype"] == np.float32}
                inputs["live"] = np.zeros([1, 1, 1, 7], dtype=np.int32)
                expected = []
                error = 0.0
                for mask in ([True, False, True], [False, True, True]):
                    inputs["mask"] = np.array(mask).reshape(1, 1, 1, 3)
                    before, after = compute(old, inputs), compute(new, inputs)
                    np.testing.assert_allclose(after, before, rtol=1e-6, atol=1e-6)
                    expected.append(before)
                    error = max(error, float(np.max(np.abs(after - before))))
                self.assertGreater(float(np.max(np.abs(expected[0] - expected[1]))), 1e-2)
                print(f"group {group}: largest absolute difference {error:.1e}", flush=True)

    def test_other_softmax_scale_is_refused(self):
        decode = graph(group=2, beta=0.5)
        with self.assertRaisesRegex(DoesNotFit, "softmax, product at scale 1"):
            M.step_products(decode, {"minus": 0})


if __name__ == "__main__":
    unittest.main()
