"""Check the GPU hash against the author's integer arithmetic and audit unused tensors."""
import unittest

import flatbuffers
import torch
from ai_edge_litert import schema_py_generated as fb

from aurora2_5_work.check_gpu import check_model
from aurora2_work.gpu_hash import hash_rows


class AuroraGpuTest(unittest.TestCase):
    def test_hash_rows(self):
        ids = torch.randint(16384, (1024,), generator=torch.Generator().manual_seed(1337))
        ids[:4] = torch.tensor([0, 16383, 0, 16383])
        joined = torch.nn.functional.pad(ids, (3, 0))
        digits = torch.arange(128, dtype=torch.int32)
        table = (digits[:, None] ^ digits).flatten()
        for order in (2, 3, 4):
            with self.subTest(order=order):
                h = torch.full_like(ids, 1337 + 7919 * order)
                for k in range(order):
                    h = (h * 1000003 + joined[3 - k:3 - k + len(ids)] + 1) & 0x7fffffff
                    h = h ^ (h >> 13)
                expected = ((h * 40503) >> 4) % 16384
                actual = hash_rows(joined.int(), 3, len(ids), order, 1337, table)
                torch.testing.assert_close(actual, expected.int(), atol=0, rtol=0)

    def test_unused_tensors_in_second_subgraph(self):
        model = fb.ModelT()
        model.buffers = [fb.BufferT()]
        graph = fb.SubGraphT()
        graph.tensors = []
        for dtype, rank in ((fb.TensorType.INT64, 1), (fb.TensorType.FLOAT32, 5)):
            tensor = fb.TensorT()
            tensor.type = dtype
            tensor.shape = [1] * rank
            graph.tensors.append(tensor)
        model.subgraphs = [fb.SubGraphT(), graph]
        builder = flatbuffers.Builder(256)
        builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
        errors = check_model(fb.Model.GetRootAs(builder.Output()), 0, verbose=False)
        self.assertEqual(len(errors), 2)
        self.assertIn("INT64 rank=1", errors[0])
        self.assertIn("FLOAT32 rank=5", errors[1])
