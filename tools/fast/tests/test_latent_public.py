"""Public settings and exact range-encoded header lists. No tensor data is needed."""
import hashlib
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fast import check_checkpoint, hf_config, read_hf
from fast.errors import Refused


PUBLIC = json.loads(Path(__file__).with_name("latent_configs.json").read_text())


def manifest(spec):
    rows = [line.format(*values) for line, *bounds in spec["rows"]
            for values in itertools.product(*(range(*pair) for pair in bounds))]
    assert hashlib.sha256("\n".join(sorted(rows)).encode()).hexdigest() == spec["digest"]
    return {name: (Path("header"), kind, json.loads(shape), 0)
            for name, kind, shape in (row.split("\t") for row in rows)}


class Public(unittest.TestCase):
    def test_formats(self):
        for name, spec in PUBLIC.items():
            c = spec["settings"]
            if "quantization_config" in c:
                for read in (hf_config.language_part, lambda s: check_checkpoint.dimensions(s, 256)):
                    if name == "Mistral-Small-4-119B-2603":
                        self.assertIsNotNone(read(c))
                        continue
                    with self.assertRaisesRegex(Refused, "FP8") as exc:
                        read(c)
                    if c.get("n_group", 1) > 1:
                        self.assertIn("groups", str(exc.exception))

    def test_headers(self):
        for name, spec in PUBLIC.items():
            if not spec["rows"]:
                continue
            c = dict(spec["settings"])
            # read_tensors, which this test stands in for, leaves the stored frequencies of a rotation out.
            raw = {name: place for name, place in manifest(spec).items() if not name.endswith(".rotary_emb.inv_freq")}
            # Keep checking the unquantized layout separately from the published FP8 headers.
            if c.pop("quantization_config", None):
                for key in list(raw):
                    if key.endswith(("scale_inv", "activation_scale")):
                        shape = raw.pop(key)[2]
                        self.assertEqual(shape, ([128] if key.endswith("activation_scale") else [128, 1, 1])
                                         if ".experts." in key else [])
                    elif raw[key][1] == "F8_E4M3":
                        raw[key] = (raw[key][0], "BF16", *raw[key][2:])
            with tempfile.TemporaryDirectory() as place, patch.object(read_hf, "read_tensors", return_value=raw):
                folder = Path(place)
                (folder / "config.json").write_text(json.dumps(c))
                original = read_hf.read_model(folder, 4096)
                checked = check_checkpoint.original(folder, 4096)
                self.assertEqual(original.config.as_dict() | {"q_scale": checked.config.q_scale}, checked.config.as_dict())
                self.assertAlmostEqual(original.config.q_scale, checked.config.q_scale)
                for key in ("weights", "vectors"):
                    def shapes(model):
                        return {k: v.shape for k, v in getattr(model, key).items()}
                    self.assertEqual(shapes(original), shapes(checked))
                if c.get("num_nextn_predict_layers"):
                    self.assertTrue(any("ahead" in note for note in original.notes))
