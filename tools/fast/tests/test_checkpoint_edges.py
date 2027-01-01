"""Partial checkpoint reads and comparisons between compressed experts."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from test_original import Folder, write_original
from fast import check_expert_weights as experts
from fast import check_fp8, find_model, fp8, read_hf
from fast.errors import Unusable


class Checkpoint(Folder):
    def test_partial_scales(self):
        path = self.folder / "scales"
        raw = np.full((1, 256), 56, "u1")
        for reader in (fp8.Scales, check_fp8.CheckedScales):
            scales = reader(path, "F32", (1, 2), 0, 0, 1)
            np.array([1., 2.], "<f4").tofile(path)
            np.testing.assert_array_equal(scales.decode(raw, 0), np.repeat([[1., 2.]], 128, axis=1))
            np.array([1.], "<f4").tofile(path)
            with self.assertRaisesRegex(Unusable, "FP8 scales"):
                scales.decode(raw, 0)

    def test_truncated_matrix(self):
        path = self.folder / "weights"
        matrix = read_hf.Weight(path, "up", "BF16", (2, 32), 0)
        path.write_bytes(bytes(126))
        self.assertEqual(matrix.rows(0, 1).shape, (1, 32))
        with self.assertRaisesRegex(Unusable, "ends inside up"):
            matrix.rows(1, 1)

    def test_cut_download(self):
        write_original(self.folder, "llama")
        file = self.folder / read_hf.ONE
        data = file.read_bytes()
        cut = file.with_suffix(".incomplete")
        file.rename(cut)
        cut.write_bytes(data[:-1])
        source = find_model.Source(self.folder, "model", sizes={file.name: len(data)})
        with patch.object(find_model, "download", side_effect=Unusable("cut")) as fetch:
            with self.assertRaises(Unusable):
                source.get_weights(lambda _: None)
            self.assertEqual(source.missing(), [file.name])
            fetch.assert_called_once()
            cut.rename(file)
            with self.assertRaises(Unusable):
                read_hf.read_header(file)
            file.write_bytes(data + b"x")
            with self.assertRaises(Unusable):
                read_hf.read_header(file)

    def test_fp8_row_of_another_expert(self):
        # Codes 54 and 57 are 0.875 and 1.125. The codes themselves reverse the distance test.
        scale = self.folder / "scale"
        np.ones(1, "<f4").tofile(scale)
        file = self.folder / "bank"
        rows, width = 16, 64
        file.write_bytes(bytes([54]) * (rows * width) + bytes([57]) * (rows * width))
        kind = check_fp8.CheckedScales(scale, "F32", (), 0, 0, rows)
        readings = {e: experts.CheckpointMatrix(file, e * rows * width, kind, rows, width) for e in range(2)}
        table = experts.Table.__new__(experts.Table)
        table.width, table.block, table.bits = width, 32, 4
        table.codes = np.full((rows, 2, width // 2), 0x77, "i1")
        table.scales = np.full((rows, 2, 2), .125, "f2")
        table.codes[:, 1], table.scales[:, 1] = 0x66, .1875
        with file.open("rb") as stream, ThreadPoolExecutor(1) as pool:
            def faults():
                return experts._text_part(SimpleNamespace(map=None), {file: stream}, readings, "up",
                                          [("decode", 0, table)], pool, 1, {"up": []})[1]

            self.assertEqual(faults(), [])
            for values in (table.codes, table.scales):
                values[0, 0] = values[0, 1]
            self.assertIn("row 0 of expert 0 nearer to expert 1", " ".join(faults()))
