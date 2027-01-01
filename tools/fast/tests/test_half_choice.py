"""Half arithmetic with subnormals flushed after each operation."""
import numpy as np
from fast.errors import Refused
from fast.read_hf import read_model
from tests.laguna_model import checkpoint
from tests.test_original import Folder


def half(x):
    y = x.astype('f2').astype('f4')
    y[np.abs(y) < 2**-14] = 0
    return y


def errors(n, k):
    rng = np.random.default_rng(42)
    wrong = [0, 0]
    for _ in range(100):
        x = half(rng.uniform(0, 1/16, (200, n)))
        best = np.argsort(-x, kind='stable')[:, :k]
        # Check each winning rank. Also count any other expert entering
        # these ranks. Only neighbours of the boundary can enter.
        border = np.take_along_axis(x, best[:, -1:], axis=1)
        batch, i = np.where(x >= border - 2**-14)
        side = np.sign(np.arange(n) - i[:, None]).astype('f4')
        for mode, scale in enumerate((1, 2048)):
            values = half(x * scale)
            d = half(values[batch] - values[batch, i, None])
            # All remaining operations on signs and ranks are exact small integers.
            ranks = i + (np.maximum(np.sign(d * side), 0) * side).sum(1).astype(int)
            keep = ranks < k
            places = np.zeros_like(best)
            np.add.at(places, (batch[keep], ranks[keep]), i[keep])
            wrong[mode] += np.count_nonzero(places != best)
    return wrong


class HalfChoice(Folder):
    def test_places(self):
        for n, k in ((128, 8), (256, 10)):
            before, after = errors(n, k)
            print(n, k, before, after)
            self.assertGreater(before, 0)
            self.assertEqual(after, 0)

    def test_correction_limit(self):
        def alter(c, weights):
            weights['model.layers.1.mlp.experts.e_score_correction_bias'][0] = -8
        checkpoint(self.folder, alter=alter)
        with self.assertRaisesRegex(Refused, 'smaller than 8'):
            read_model(self.folder).vectors["1.expert_bias"].codes(0, 1)

    def test_graph_scales_only_corrected_comparisons(self):
        from fast.choice import ranked
        from fast.container import Source
        from fast.graph import Model
        from fast.old_graph import Model as Reader
        from tests.test_choice import calculate

        scores = np.full(128, .01, "f2")
        scores[:3] = [.03125, .03125 + 2**-15, .03125 + 2**-14]
        for corrected in (False, True):
            model = Model()
            g = model.graph("decode")
            x = g.tensor([1, 1, 128])
            values, ids = ranked(g, x, 128, 8, corrected=corrected)
            model.signature(g, {"scores": x}, {"ids": ids, "values": values})
            graph = Reader(Source(model.serialize())).signature("decode").graph
            first = graph.operators[0]
            self.assertEqual(first.kind, "MUL" if corrected else "RESHAPE")
            if corrected:
                self.assertEqual(first.inputs[1].values().item(), 2048.)
            numbers, shares = calculate(graph, scores)
            order = np.argsort(-scores, kind="stable")[:8]
            np.testing.assert_array_equal(numbers.ravel(), order)
            np.testing.assert_array_equal(shares.ravel(), scores[order])

    def test_public_router_sizes(self):
        from fast.hf_config import to_config
        from tests.corrected_model import settings
        from tests.test_laguna import proof

        for kind in ("glm4_moe", "solar_open", "minimax_m2"):
            c = settings(kind)
            count = "num_local_experts" if kind == "minimax_m2" else "n_routed_experts"
            c.update(num_experts_per_tok=8, num_hidden_layers=2)
            c[count] = 256 if kind == "minimax_m2" else 128
            form = {"form": "max", "decode": {"choice": "by_rank"}}
            with self.subTest(kind=kind):
                self.assertLess(proof(to_config(c, 128), form), 1e-4)
