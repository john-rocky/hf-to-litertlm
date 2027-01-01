"""A table of cosines and sines for a long context is no weight of the model: 32,772 positions with 512 numbers each are more than 2^24 numbers."""
import sys
import tempfile
import unittest
from dataclasses import replace
from math import prod
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fast import graph, simulate
from fast.container import Source
from fast.decoder import write_graph
from fast.errors import Refused
from fast.graph import frequencies
from fast.old_graph import Model
from fast.prove import Weights, prove
from fast.prove_new import stand_in_by_name
from fast.read_hf import shapes
from fast.record import Config


class LongTables(unittest.TestCase):
    def test_wide_table_at_the_last_position(self):
        # A sparse file puts a real nonzero float behind 2**26 numbers without building a 512 MiB array.
        rows, width = 131072, 1024
        model = graph.Model()
        g = model.graph("decode")
        pos = g.tensor([2], graph.INT32, "input_pos")
        table = g.constant([0], [rows, width])
        buf = model.schema.buffers[g.sub.tensors[table].buffer]
        buf.data, buf.offset, buf.size = None, 4096, 4 * rows * width
        lookup = g.op(graph.OP.EMBEDDING_LOOKUP, [pos, table], [2, width])
        model.signature(g, {"input_pos": pos}, {"lookup": lookup, "gather": g.gather(table, pos)})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table.tflite"
            with path.open("wb") as file:
                file.write(model.serialize())
                file.seek(buf.offset + buf.size - 4)
                file.write(np.float32(.75).tobytes())
            call = Model(Source(path)).signature("decode").graph
            for single in (True, False):
                for result in simulate.run(call, [np.array([0, rows - 1])], lambda t: None, single=single):
                    self.assertEqual(result.dtype, np.float32 if single else np.float64)
                    np.testing.assert_array_equal(result[:, -1], [0, .75])
            with self.assertRaisesRegex(Refused, "ends at row"):
                simulate.run(call, [np.array([0, rows])], lambda t: None)
            call.outputs.append(call.tensors[table])
            with self.assertRaisesRegex(Refused, "holds a matrix"):
                simulate.run(call, [np.array([0, rows - 1])], lambda t: None)

    def test_verifier_at_the_real_end(self):
        from tests.test_drafted import DFLASH, LANGUAGE, proved

        for slots in (32768, 131072):
            small = dict(cache=slots, layers=1, heads=1, kv_heads=1, head_dim=8)
            c = replace(LANGUAGE, **small)
            d = replace(DFLASH, config=replace(DFLASH.config, **small), taps=(0,), windows=(48,), causal=(True,))
            with self.subTest(slots=slots):
                self.assertLess(proved(c, d, 2)[1], 1e-11)

    def test_empty_drafts_and_picture_slots_are_zero_in_half_precision(self):
        from tests.test_drafted import DFLASH, LANGUAGE, made

        c = replace(LANGUAGE, cache=131072, places=(4, 2, 2), prefill_input="embeddings")
        d = replace(DFLASH, config=replace(DFLASH.config, cache=c.cache))
        call = Model(Source(made(c, d))).signature("decode")
        update = next(o for o in call.graph.operators if call.outputs[c.place_ports[0]] in o.outputs)
        part = simulate.Part(call, [*update.inputs[:2], call.outputs["activations"]])
        with np.errstate(over="raise", invalid="raise"):
            for result in simulate.run(part, [np.array([c.cache - 1])], lambda t: None, half_width=True):
                np.testing.assert_array_equal(result, 0)

    def test_sink_column_is_zero_at_the_last_position(self):
        from types import SimpleNamespace
        from fast import sinks

        model = graph.Model()
        g = model.graph("decode")
        pos = g.tensor([1], graph.INT32, "input_pos")
        call = SimpleNamespace(g=g, c=SimpleNamespace(cache=131072, heads=2), t=1, form=None, input_pos=pos, layer_name="0.")
        sinks.softmax(call, g.tensor([1, 2, 1, 4]))
        model.signature(g, {"input_pos": pos}, {"zeros": call.sink_zeros})
        signature = Model(Source(model.serialize())).signature("decode")
        part = simulate.Part(signature, [signature.outputs["zeros"]])
        with np.errstate(over="raise", invalid="raise"):
            result, = simulate.run(part, [np.array([call.c.cache - 1])], lambda t: None, half_width=True)
            np.testing.assert_array_equal(result, 0)

    def test_more_than_2_to_the_24_numbers(self):
        c = Config(layers=1, hidden=64, ffn=96, vocab=50, heads=1, kv_heads=1, head_dim=256, cache=45056, theta=1e6, norm_eps=1e-5,
                   frequencies=tuple(frequencies(1e6, 256) / 2), frequency_layers=(0,), decode_input="embeddings", prefill_input="embeddings")
        model = Model(Source(write_graph(c, {"form": "published", "prompt": {"rotation": "fused"}, "decode": {"rotation": "fused"}}, (4,))))
        g = model.signature("decode").graph
        tables = [t for o in g.operators if o.kind == "EMBEDDING_LOOKUP" for t in o.inputs if t.type == "FLOAT32"]
        self.assertGreater(max(prod(t.shape) for t in tables), 1 << 24)
        weights = Weights({name: (1, prod(s)) if len(s) == 1 else s for name, s in shapes(c).items()})
        self.assertLess(prove(model.signature("decode"), c, weights, stand_in_by_name(weights), 3, limit=3e-6), 3e-6)

    def test_a_large_table_that_is_read_whole_too(self):
        """Not only its rows are read, so all of it is taken: between 2**24 and 2**26 numbers."""
        model = graph.Model()
        g = model.graph("decode")
        pos = g.tensor([1], graph.INT32, "input_pos")
        table = g.constant(np.repeat(np.arange((1 << 16) + 1, dtype="f4"), 256), [(1 << 16) + 1, 256])
        row = g.op(graph.OP.EMBEDDING_LOOKUP, [pos, table], [1, 256])
        model.signature(g, {"input_pos": pos}, {"row": row, "all": g.linear(row, table)})
        signature = Model(Source(model.serialize())).signature("decode")
        found = simulate.run(simulate.Part(signature, [signature.outputs[x] for x in ("row", "all")]), [np.array([3])], lambda t: None)
        self.assertEqual([x.ravel()[-1] for x in found], [3, 3 * 256 * (1 << 16)])


if __name__ == "__main__":
    unittest.main()
