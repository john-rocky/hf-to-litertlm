"""Check the SPLADE weight codec and per-signature coverage."""
from itertools import permutations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from ai_edge_litert import schema_py_generated as fb
from ai_edge_litert.tools import flatbuffer_utils

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sparse_int8 import COLUMN_SCALES, audit_sparse_weights, encode_weights, pack_sparse_weights, store


def sparse_model(second_body_name):
    """Two signatures with a tied lookup/decoder and a shared dense head."""
    model = fb.ModelT()
    model.version, model.buffers = 3, [fb.BufferT()]
    builtins = fb.BuiltinOperator
    model.operatorCodes = []
    for builtin in (builtins.EMBEDDING_LOOKUP, builtins.FULLY_CONNECTED,
                    builtins.MUL, builtins.ADD, builtins.RESHAPE, builtins.GELU):
        code = fb.OperatorCodeT()
        code.builtinCode = builtin
        code.deprecatedBuiltinCode = min(builtin, 127)
        model.operatorCodes.append(code)

    table = store(model, np.ones((7, 12), np.float32))
    attention = store(model, np.ones((36, 12), np.float32))
    mlp = store(model, np.ones((12, 36), np.float32))
    head = store(model, np.ones((12, 12), np.float32))
    # A unique second-signature buffer simulates a weight whose exporter name
    # cannot be recovered from another signature.
    second_mlp = mlp if second_body_name == b"ModernBertMLP_mlp" else store(model, np.ones((12, 36), np.float32))
    model.subgraphs, model.signatureDefs = [], []
    for i, (mlp_name, mlp_buf) in enumerate(((b"ModernBertMLP_mlp", mlp), (second_body_name, second_mlp))):
        graph = fb.SubGraphT()
        graph.name = f"embed_{i}"
        graph.inputs, graph.outputs = [0], [10]
        graph.tensors, graph.operators = [], []
        for name, shape, buffer in [
            (b"ids", [1], 0), (b"token_table", [7, 12], table), (b"embeddings", [1, 12], 0),
            (b"ModernBertAttention_attn", [36, 12], attention), (b"attention", [1, 36], 0),
            (mlp_name, [12, 36], mlp_buf), (b"body", [1, 12], 0),
            (b"head_weight", [12, 12], head), (b"head", [1, 12], 0),
            (b"gelu", [1, 12], 0), (b"logits", [1, 7], 0),
        ]:
            t = fb.TensorT()
            t.name, t.shape, t.buffer = name, shape, buffer
            t.type = fb.TensorType.INT32 if name == b"ids" else fb.TensorType.FLOAT32
            graph.tensors.append(t)
        for opcode, inputs, output in [
            (0, [0, 1], 2), (1, [2, 3], 4), (1, [4, 5], 6),
            (1, [6, 7], 8), (5, [8], 9), (1, [9, 1], 10),
        ]:
            op = fb.OperatorT()
            op.opcodeIndex, op.inputs, op.outputs = opcode, inputs, [output]
            graph.operators.append(op)
        model.subgraphs.append(graph)
        signature = fb.SignatureDefT()
        signature.signatureKey, signature.subgraphIndex = graph.name, i
        model.signatureDefs.append(signature)
    return model


class SparseInt8(unittest.TestCase):
    def test_triplet_order_and_ties(self):
        rows = list(permutations((-0.87, 0.04, 0.31)))
        rows += list(permutations((0.01, 0.01, -0.12)))
        rows += [(0., 0., 0.), (-1.25, -1.25, -1.25)]
        weights = np.array(rows, np.float32)
        codes, scales, offsets = encode_weights(weights)
        self.assertEqual(codes.shape, weights.shape)
        self.assertEqual(codes.dtype, np.int8)
        self.assertLess(codes.nbytes + scales.nbytes + offsets.nbytes, weights.nbytes)
        np.testing.assert_allclose(codes * COLUMN_SCALES * scales + offsets, weights,
                                   atol=2e-6, rtol=0)

    def test_unrecognized_body_weight_in_second_signature_fails(self):
        for name, message in ((b"tfl.pseudo_const", "unrecognized weight name"), (None, "weight has no name")):
            with self.subTest(name=name), TemporaryDirectory() as directory:
                src, dst = (Path(directory) / f"{form}.tflite" for form in ("fp32", "int8"))
                flatbuffer_utils.write_model(sparse_model(name), src)
                with self.assertRaisesRegex(ValueError, f"subgraph 1.*{message}"):
                    pack_sparse_weights(src, dst, 7)
                self.assertFalse(dst.exists())

    def test_shared_body_buffers_and_fp32_head_and_lookup(self):
        with TemporaryDirectory() as directory:
            src, dst = (Path(directory) / f"{form}.tflite" for form in ("fp32", "int8"))
            original = sparse_model(b"ModernBertMLP_mlp")
            original.subgraphs[1].tensors[3].name = b"tfl.pseudo_const"
            flatbuffer_utils.write_model(original, src)
            pack_sparse_weights(src, dst, 7)
            counts = audit_sparse_weights(dst, 7)
            self.assertEqual(counts["body_fc_by_subgraph"], [2, 2])
            self.assertEqual((counts["int8_fc"], counts["float_fc"], counts["float_lookup"]), (4, 4, 2))
            self.assertEqual(counts["int8_coefficients"], 2 * 12 * 36)
            packed = flatbuffer_utils.read_model(dst)
            left, right = packed.subgraphs
            self.assertEqual(sum(b.data is not None for b in packed.buffers), 8)
            for left_t, right_t in zip(left.tensors[11:], right.tensors[11:], strict=True):
                self.assertEqual(left_t.buffer, right_t.buffer)
            for graph in packed.subgraphs:
                for i in (1, 7):
                    weight = graph.tensors[i]
                    self.assertEqual(weight.type, fb.TensorType.FLOAT32)
                    original_weight = original.subgraphs[0].tensors[i]
                    np.testing.assert_array_equal(packed.buffers[weight.buffer].data,
                                                  original.buffers[original_weight.buffer].data)

            # Reintroduce the bug in a candidate that would pass a majority-only audit.
            graph = packed.subgraphs[1]
            graph.tensors[5].name = b"tfl.pseudo_const"
            graph.tensors[5].buffer = store(packed, np.ones((12, 36), np.float32))
            graph.operators = [op for op in graph.operators if op.outputs[0] != 5]
            flatbuffer_utils.write_model(packed, dst)
            with self.assertRaisesRegex(ValueError, "subgraph 1.*body FC.*was not converted"):
                audit_sparse_weights(dst, 7)
