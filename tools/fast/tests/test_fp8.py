"""Small handcrafted E4M3FN files and the published per-expert scale layout."""
import json
import struct
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, check_rounding, fp8, read_hf
from fast.errors import Refused
from tests.test_latent_public import PUBLIC, manifest
from tests.test_original import Folder


class FloatWeights(Folder):
    def save(self, data):
        head, body = {}, bytearray()
        for key, (kind, x) in data.items():
            head[key] = dict(dtype=kind, shape=x.shape, data_offsets=[len(body), len(body)+x.nbytes])
            body.extend(x.tobytes())
        header = json.dumps(head).encode()
        (self.folder / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + body)

    def test_partial_blocks(self):
        codes = np.resize(np.array([0, 1, 7, 8, 56, 184, 60, 126, 254], "u1"), (135, 131))
        x = np.resize(np.array([0, 1/512, 7/512, 1/64, 1, -1, 1.5, 448, -448], "f4"), codes.shape)
        scales = np.array([[.25, 2], [3, .125]], "f4")
        self.save({"q.weight": ("F8_E4M3", codes), "q.weight_scale_inv": ("F32", scales)})
        expected = x * scales.repeat(128, 0).repeat(128, 1)[:135, :131]
        source = fp8.paired(read_hf.read_tensors(self.folder))["q.weight"]
        weight = read_hf.weight_at("q.weight", source, 0, x.shape, x.shape, 1.)
        checked = check_rounding.mapped_tensor({}, check_checkpoint.tensors_of(self.folder)["q.weight"])
        for start, count in [(0, 135), (122, 12), (129, 3)]:
            for got in (weight.rows(start, count), checked.floats(start, start+count)):
                self.assertEqual(got.dtype, np.float32)
                np.testing.assert_array_equal(got, expected[start:start+count])

    def test_matrix_and_fused_experts(self):
        experts = np.full((2, 8, 5), 56, "u1")
        self.save({"q.weight": ("F8_E4M3", experts[0]), "q.weight_scale_inv": ("F32", np.array(.75, "f4")),
                   "gate_up_proj": ("F8_E4M3", experts),
                   "gate_up_proj_scale_inv": ("BF16", np.array([0x3f00, 0x4000], "<u2").reshape(2, 1, 1))})
        raw = fp8.paired(read_hf.read_tensors(self.folder))
        for name, first, value in (("q.weight", 0, .75), ("gate_up_proj", 4, .5), ("gate_up_proj", 12, 2)):
            w = read_hf.weight_at(name, raw[name], first, tuple(raw[name][2]), (4, 5), 1.)
            np.testing.assert_array_equal(w.rows(1, 3), np.full((3, 5), value))
        from fast.check_expert_weights import CheckpointMatrix, Shards
        path, kind, _, offset = raw["gate_up_proj"]
        matrix = CheckpointMatrix(path, offset+60, kind, 4, 5)
        files = Shards()
        try:
            np.testing.assert_array_equal(matrix.read(files).floats(1, 4), np.full((3, 5), 2.))
        finally:
            files.close()

    def test_missing_or_wrong_scale(self):
        raw = dict(weight=(None, "F8_E4M3", [129, 133], 0))
        for bad in (raw, raw | dict(weight_scale_inv=(None, "F32", [2, 1], 0))):
            with self.assertRaisesRegex(Refused, "weight_scale_inv"):
                fp8.paired(bad)

    def test_published_mistral(self):
        spec = PUBLIC["Mistral-Small-4-119B-2603"]
        raw = manifest(spec)
        (self.folder / "config.json").write_text(json.dumps(spec["settings"]))
        with patch.object(read_hf, "read_tensors", return_value=raw):
            a = read_hf.read_model(self.folder, 4096)
            b = check_checkpoint.original(self.folder, 4096)
        for group in ("weights", "vectors"):
            def shapes(model):
                return {k: v.shape for k, v in getattr(model, group).items()}
            self.assertEqual(shapes(a), shapes(b))
        self.assertAlmostEqual(a.config.q_scale, b.config.q_scale)

    def test_minimax_round_trip(self):
        from fast.check_file import File
        from tests.corrected_model import sample
        from tests.test_original import run_model
        from tests.router_files import checkpoint

        c, w = sample("minimax_m2")
        c["quantization_config"] = dict(quant_method="fp8", weight_block_size=[128, 128], fmt="float8_e4m3fn")
        # Use the same byte vocabulary as the full CPU test, replacing the
        # two float shards with one mixed-format safetensors file.
        checkpoint(self.folder, c, w)
        for file in self.folder.glob("*.safetensors*"):
            file.unlink()
        data = {}
        for name, x in w.items():
            if ".experts." in name or "_proj.weight" in name:
                # The exact codes need only exercise both signs, exponents and scales.
                code = np.clip(np.round(np.abs(x) * 400) + 32, 0, 126).astype("u1")
                code[x < 0] += 128
                data[name] = ("F8_E4M3", code)
                data[name + "_scale_inv"] = ("F32", np.array([[.005]], "f4"))
            else:
                data[name] = ("F32", x)
        self.save(data)
        out = self.folder / "mini.litertlm"
        code, log = run_model(self.folder, out, "--bits", 4, "--context", 128, "--threads", 1)
        self.assertEqual(code, 0, log)
        check = check_rounding.compare_with_original(File(out), self.folder, 1)
        self.assertTrue(check.passed, check.sentence)
