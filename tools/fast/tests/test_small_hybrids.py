"""Small public model types. No torch, author code or downloaded weights."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from hybrid_fixture import MODELS, TOKENS, settings, write
from fast import contract, hybrid_graph, hybrid_reference, hybrid_proof, pack
from fast.container import Container, Source
from fast.old_graph import Model
from fast.decoder import write_graph
from fast.errors import Differs, Refused
from fast.hf_config import to_config
from fast.lexical import indexes
from fast.precision import why_not
from fast.prove import Weights
from fast.prove_new import prove_graph
from fast.quantize import rounded
from fast.read_hf import read_model
from fast.skim import Skim
from fast.small_hybrids import choose
from fast.record import Config

# First four logits at positions 0, 6, 9, 15 and 36 from each original model in one pass.
AUTHOR = {
    "tinynx": [
        [.16764924, -.08267152, -.04262726, -.77606490],
        [.05941916, .14050490, -.32865626, .43509656],
        [.25902337, -.26112896, -.68005190, -1.0698926],
        [.06765476, -.17070182, .07156687, .47384447],
        [.11029474, .17122182, .39482690, .05945171]],
    "klm": [
        [-.08738795, -.35228770, .77593374, .54287270],
        [.36177540, -.24785684, .32270366, .41456720],
        [.06580446, -.81326540, -.36594844, -.11597351],
        [-.16307159, -.10146454, .02975780, -.00364999],
        [-.15171280, .09886444, .23811403, .41049160]],
    "kestrel": [
        [-.11482702, .00747134, -.16906267, -.54999584],
        [-.01305507, .26165518, -.42038947, -.00379014],
        [-.05639353, .06162591, -.23181014, -.22755209],
        [-.03289538, .31153026, .01648442, -.42404968],
        [-.06024691, .05215851, -.60668254, -.25144112]],
}


def proof(original):
    c = original.config
    graph = write_graph(c, dict(form="max", prompt=dict(end="logits")), [8])
    shapes = {k: v.shape for k, v in (original.weights | original.vectors).items()}
    return prove_graph(graph, c, Weights(shapes, {"head": "embed"}))


class SmallHybrids(unittest.TestCase):
    def model(self, kind):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return read_model(write(Path(tmp.name), kind))

    def test_authors(self):
        for kind in MODELS:
            with self.subTest(kind=kind):
                original = self.model(kind)
                c = original.config
                self.assertEqual(Config.from_dict(json.loads(json.dumps(c.as_dict()))), c)
                y = hybrid_reference.original_scores(original, TOKENS)
                np.testing.assert_allclose(y[[0, 6, 9, 15, 36], :4], AUTHOR[kind], atol=2e-5, rtol=0)
                if c.lexical:
                    suffix = hybrid_reference.original_scores(original, TOKENS[26:])
                    np.testing.assert_allclose(y[26:], suffix, atol=1e-5, rtol=0)

    def test_cache_across_prompts(self):
        for kind in MODELS:
            with self.subTest(kind=kind):
                self.assertLess(proof(self.model(kind)), 1e-4)

    def test_separate_state_buffers(self):
        for kind in MODELS:
            with self.subTest(kind=kind):
                c = self.model(kind).config
                form, _ = choose(c, kind, 8, None, None, [])
                model = Model(Source(write_graph(c, form, [16])))
                for name in model.signature_names:
                    net = contract.Net(model.signature(name))
                    self.assertNotIn("param_tensor", net.inputs)
                    self.assertEqual(list(net.states()), [])
                    self.assertTrue(any(op.kind == "DYNAMIC_UPDATE_SLICE" for op in net.graph.operators))

    def test_padding_past_the_cache_end(self):
        original = self.model("tinynx")
        c = original.config
        form, _ = choose(c, original.kind, 8, None, None, [])
        model = Model(Source(write_graph(c, form, [4])))
        weights = hybrid_reference.numbers(original)
        _, state = hybrid_proof.execute(model, "prefill_4", weights, TOKENS[:4])
        pos = c.cache - 1
        for key, x in state.items():
            if key.startswith(("kv_cache_k_", "kv_cache_v_")):
                x.fill(.125)
        copied = lambda: {k: x.copy() for k, x in state.items()}
        _, single = hybrid_proof.execute(model, "decode", weights, TOKENS[4:5], pos, copied())
        _, after = hybrid_proof.execute(model, "prefill_4", weights, TOKENS[4:5], pos, copied())
        for key, x in after.items():
            if key.startswith("kv_cache_k_"):
                np.testing.assert_array_equal(x[:, :, :pos], .125)
                np.testing.assert_allclose(x[:, :, pos:], single[key][:, :, pos:], atol=1e-5, rtol=0)
                self.assertGreater(np.abs(x[:, :, pos:] - .125).max(), 1e-3)
            if key.startswith("kv_cache_v_"):
                np.testing.assert_array_equal(x[..., :pos], .125)
                np.testing.assert_allclose(x[..., pos:], single[key][..., pos:], atol=1e-5, rtol=0)
                self.assertGreater(np.abs(x[..., pos:] - .125).max(), 1e-3)

    def test_round_trip(self):
        for kind in MODELS:
            original = self.model(kind)
            c = original.config
            for bits in (4, 8):
                with self.subTest(kind=kind, bits=bits), ThreadPoolExecutor(1) as pool:
                    form, _ = choose(c, kind, bits, None, None, [])
                    graph = write_graph(c, form, [4])
                    path = original.folder / f"{bits}.litertlm"
                    matrices = dict(rounded(original.weights, bits, pool, table=bits)) | original.vectors
                    pack.write_file(path, graph, matrices, [], dict(prefer_activation_type="fp32"))
                    model = hybrid_proof.opened(path)

                    section = next(s for s in Container(path).sections if s.kind == "TFLiteModel")
                    self.assertIn("32-bit activations", why_not(section, Skim(model)))
                    bound = hybrid_proof.stored(model, matrices)
                    for key, w in matrices.items():
                        n = w.shape[0]
                        self.assertEqual(bound[key].codes(0, n), w.codes(0, n), key)
                        self.assertEqual(bound[key].scales(0, n), w.scales(0, n), key)
                    weights = {k: hybrid_proof.unpack(v) for k, v in bound.items()}
                    scores, _ = hybrid_reference.decode(c, weights, TOKENS[:4], hybrid_reference.keys_of(original))
                    actual, _ = hybrid_proof.execute(model, "prefill_4", weights, TOKENS[:4])
                    np.testing.assert_allclose(actual.ravel(), scores[-1], atol=2e-5, rtol=0)

    def test_missing_extra_write_is_caught(self):
        update = hybrid_graph.update

        def broken(call, step, q, k, read, v, fade, extra):
            return update(call, step, q, k, read, v, fade, None)

        with patch.object(hybrid_graph, "update", broken), self.assertRaises(Differs):
            proof(self.model("kestrel"))

    def test_keys(self):
        for bad in ([-1], [1, 0], [128**3]):
            with self.assertRaises(Refused):
                indexes("trigram", np.array(bad), 128, 3)
        # Adjacent keys above fp32 precision. Duplicate keys select the first row.
        keys = np.array([0, 2**31, 2**31, 2**31 + 1, 8192**3 - 1])
        bank = indexes("trigram", keys, 8192, 3)["trigram_index"].data
        found = {int(x + 8192*y + 8192**2*z): int(row) for x, y, z, row in bank.astype("i8") if row}
        self.assertEqual(found, {0: 1, 2**31: 2, 2**31+1: 4, 8192**3-1: 5})

    def test_settings(self):
        for kind, change in (
                ("tinynx", dict(gdn_allow_neg_eigval=False)), ("tinynx", dict(shared_layer_indices=[0])),
                ("tinynx", dict(d_model=32)), ("klm", dict(decay_floor=-16)), ("klm", dict(other=True)),
                ("kestrel", dict(write_rank=16)), ("kestrel", dict(repeat=[2, 5])),
                ("kestrel", dict(compose_misses=False))):
            with self.subTest(kind=kind, change=change), self.assertRaises(Refused):
                to_config(settings(kind) | change)


if __name__ == "__main__":
    unittest.main()
