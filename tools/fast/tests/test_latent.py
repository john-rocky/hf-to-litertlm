"""Checks of the compressed cache against expanded attention."""
import unittest

from fast import check_latent, hf_config
from fast.errors import Refused
from fast.record import Config
from tests.latent_model import CLASSES, settings


class Settings(unittest.TestCase):
    def test_readers(self):
        for kind in CLASSES:
            c = settings(kind)
            x = hf_config.to_config(c, 256)
            y = check_latent.dimensions(c, 256)
            self.assertAlmostEqual(x.q_scale, y.q_scale)
            self.assertEqual(x.as_dict() | {"q_scale": y.q_scale}, y.as_dict())
            self.assertEqual(Config.from_dict(x.as_dict()), x)
            self.assertEqual((x.head_dim, x.kv_heads, x.turned), (24, 1, 8))
            self.assertEqual(x.shared_width, 64 if kind == "deepseek_v3" else 32)

    def test_refusals(self):
        for read in (hf_config.to_config, check_latent.dimensions):
            for kind in CLASSES:
                c = settings(kind)
                for key in ("n_group", "topk_group"):
                    with self.assertRaisesRegex(Refused, "groups"):
                        read(c | {key: 2}, 256)
                with self.assertRaisesRegex(Refused, "disagree"):
                    read(c | dict(mlp_layer_types=["dense"] * 4), 256)
            with self.assertRaisesRegex(Refused, "8,192"):
                read(settings("mistral4") | dict(max_position_embeddings=16384), 8196)


class Matrices(unittest.TestCase):
    def test_head_products(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from fast import read_hf, check_checkpoint, check_rounding
        from tests.latent_model import checkpoint

        for kind in CLASSES:
            with tempfile.TemporaryDirectory() as place:
                folder = Path(place)
                c, w = checkpoint(folder, kind)
                x = read_hf.read_model(folder, 128)
                y = check_checkpoint.original(folder, 128)
                z = check_rounding._original(folder)[0]
                for i in range(4):
                    for role in ("kv", "q", "o"):
                        key = f"{i}.{role}"
                        matrix = x.weights[key]
                        stop = matrix.shape[0]
                        rows = np.vstack([matrix.rows(j, min(7, stop-j)) for j in range(0, stop, 7)])
                        np.testing.assert_array_equal(rows, y.weights[key].rows(0, stop))
                        np.testing.assert_array_equal(rows, z[i, role].floats(0, stop))
