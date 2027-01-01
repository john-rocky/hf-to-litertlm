"""The draft command's licence notes and reads of a single original tensor."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from huggingface_hub import ModelCardData

from fast.errors import Unusable
from fast.find_model import ask_server, find_model, licence_of
from fast.read_hf import INDEX, ONE, read_index
from tests.test_drafter import write_tensors


class Sources(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_short_licence_on_a_card(self):
        write_tensors(self.folder / ONE, {"row": np.array([3], "<f4")})
        (self.folder / "README.md").write_text("---\nlicense: apache-2.0\n---\n")
        self.assertEqual(find_model(str(self.folder)).licence, "apache-2.0")

    def test_other_licence_with_name_and_link(self):
        link = "https://example.org/terms"
        card = {"license": "other", "license_name": "Model terms", "license_link": link}
        self.assertEqual(licence_of(card), f"Model terms ({link})")

    def test_other_licence_with_a_link_in_the_repository(self):
        place = "https://example.org/repository/blob/revision/"
        card = {"license": "other", "license_name": "Model terms", "license_link": "terms/LICENSE"}
        self.assertEqual(licence_of(card, place), f"Model terms ({place}terms/LICENSE)")

    def test_repository_card_uses_the_revision_in_the_licence_link(self):
        card = ModelCardData(license="other", license_name="Model terms", license_link="LICENSE")
        info = SimpleNamespace(siblings=[], sha="0123456789", last_modified=None, card_data=card)
        with patch("huggingface_hub.HfApi") as api, patch("fast.find_model.download", return_value=self.folder):
            api.return_value.model_info.return_value = info
            source = ask_server("example/model")
        self.assertEqual(source.licence, "Model terms (https://huggingface.co/example/model/blob/0123456789/LICENSE)")

    def test_folder_link(self):
        card = dict(license="other", license_name="Example", license_link="LICENSE.md")
        self.assertEqual(licence_of(card), "Example (LICENSE.md)")
        self.assertEqual(licence_of(dict(license=["mit", "apache-2.0"])), "mit, apache-2.0")

    def test_no_card(self):
        write_tensors(self.folder / ONE, {"row": np.array([3], "<f4")})
        source = find_model(str(self.folder))
        self.assertEqual(source.licence, "")
        self.assertNotIn("licence", source.as_dict())

    def test_short_norm(self):
        path = self.folder / ONE
        write_tensors(path, {"norm": np.ones(64, "<f4")})
        path.write_bytes(path.read_bytes()[:-252])
        with self.assertRaisesRegex(Unusable, r"has \d+ bytes but its header asks for \d+\."):
            find_model(str(self.folder)).one_tensor(ONE, lambda names: "norm")

    def test_one_tensor_from_a_single_file(self):
        row = np.array([1.25, -2.5], "<f4")
        file = self.folder / ONE
        write_tensors(file, {"before": np.array([9], "<f4"), "row": row, "after": np.array([7], "<f4")})
        data = file.read_bytes()
        header_size = int.from_bytes(data[:8], "little")
        header = json.loads(data[8:8 + header_size]) | {"__metadata__": {"note": "a test"}}
        header = json.dumps(header).encode("ascii")
        file.write_bytes(struct.pack("<Q", len(header)) + header + data[8 + header_size:])
        source = find_model(str(self.folder))

        def choose(names):
            self.assertCountEqual(names, ["before", "row", "after"])
            return "row"

        self.assertEqual(source.one_tensor(ONE, choose), ("row", "F32", [2], row.tobytes()))
        self.assertIsNone(source.one_tensor(ONE, lambda names: None))

    def test_one_tensor_from_the_shard_named_in_the_index(self):
        row = np.array([[1, 2], [3, 4]], "<f4")
        first, second = "first.safetensors", "second.safetensors"
        write_tensors(self.folder / first, {"before": np.array([9], "<f4")})
        write_tensors(self.folder / second, {"row": row})
        (self.folder / INDEX).write_text(json.dumps({"weight_map": {"before": first, "row": second}}))
        source = find_model(str(self.folder))
        self.assertCountEqual(source.read, [first, second])
        listed = read_index(self.folder)
        self.assertEqual(source.one_tensor(listed["row"], lambda names: names[0]), ("row", "F32", [2, 2], row.tobytes()))


if __name__ == "__main__":
    unittest.main()
