#!/usr/bin/env python3
"""Exercise cache_variant on a tiny decode graph with an RMSNorm call."""
import tempfile
import unittest
from pathlib import Path

import cache_variant as cv
from cache_variant import PB, R

fb = PB.fb


def decoder(name="odml.rms_norm", dependent=False):
    m = fb.ModelT()
    m.version, m.buffers, m.operatorCodes = 3, [fb.BufferT()], []
    main, impl = fb.SubGraphT(), fb.SubGraphT()
    m.subgraphs = [main, impl]
    main.name, impl.name = "decode", "odml.rms_norm.impl"
    main.tensors, impl.tensors = [], []
    shape = [1, 1, 8, 4]
    k = R.add_tensor(m, main, "kv_cache_k_0", R.TT.FLOAT32, shape)
    x = R.add_tensor(m, main, "x", R.TT.FLOAT32, shape)
    y = R.add_tensor(m, main, "y", R.TT.FLOAT32, shape)
    main.inputs, main.outputs = [k, x], [k]
    op = R.make_op(m, R.OP.STABLEHLO_COMPOSITE, [], [])
    main.operators = [R.composite_op(m, op, name, 1, {}, [k if dependent else x], [y])]
    # A shape-preserving stand-in for the decomposition.
    impl.inputs = [R.add_tensor(m, impl, "in", R.TT.FLOAT32, shape)]
    impl.outputs = [R.add_tensor(m, impl, "out", R.TT.FLOAT32, shape)]
    impl.operators = [R.make_op(m, R.OP.ABS, impl.inputs, impl.outputs)]
    sig = fb.SignatureDefT()
    sig.signatureKey, sig.subgraphIndex = "decode", 0
    sig.inputs = [fb.TensorMapT(), fb.TensorMapT()]
    for i, tm in enumerate(sig.inputs):
        tm.name, tm.tensorIndex = main.tensors[i].name, i
    sig.outputs = sig.inputs[:1]
    m.signatureDefs = [sig]
    return m


class CacheVariant(unittest.TestCase):
    def test_rms_norm(self):
        with tempfile.TemporaryDirectory() as work:
            src, dst = Path(work) / "src.tflite", Path(work) / "dst.tflite"
            src.write_bytes(R.pack_model(decoder()))
            before = R.load_tflite(src)[0]
            cv.variant(src, dst, 4)
            main, impl = R.load_tflite(dst)[0].subgraphs
            self.assertEqual(PB.shp(main, 0), [1, 1, 4, 4])
            self.assertEqual(PB.shp(main, 1), [1, 1, 8, 4])
            self.assertEqual(PB.SV.composite_ref(main.operators[0]), 1)
            self.assertEqual(PB.SV.sg_bytes(impl), PB.SV.sg_bytes(before.subgraphs[1]))
            for bad in (decoder("odml.cache_update"), decoder(dependent=True)):
                src.write_bytes(R.pack_model(bad))
                with self.assertRaises(PB.CloneError):
                    cv.variant(src, dst, 4)


if __name__ == "__main__":
    unittest.main()
