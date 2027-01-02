"""Invalid nested settings should identify the offending field."""
import json
import unittest

from fast import check_checkpoint, check_rounding, hf_config, read_hf
from fast.errors import Refused
from tests import corrected_model
from tests.test_original import Folder, write_original


class Silent(unittest.TestCase):
    def test_both_readers_know_the_same_names(self):
        """A setting that the writer takes in silence must not stop the check of the finished file."""
        known = check_checkpoint.METADATA | check_checkpoint.OPTIONS | {"architectures"}
        self.assertEqual(hf_config.SILENT - known, set())


class Nulls(Folder):
    def check(self, c, key):
        (self.folder / "config.json").write_text(json.dumps(c))
        for read in (read_hf.read_settings, read_hf.read_model, check_rounding._original,
                     lambda path: check_checkpoint.original(path, 128), lambda path: check_checkpoint.dimensions(c, 128)):
            with self.subTest(reader=read, kind=c["model_type"]), self.assertRaisesRegex(Refused, key):
                read(self.folder)

    def test_text(self):
        for kind in ("llama", "mixtral"):
            write_original(self.folder, kind)
            c = json.loads((self.folder / "config.json").read_text())
            self.check(c | dict(text_config=None), "text_config")
        for value in (None, [], 2, {}):
            c = dict(model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"], text_config=value)
            self.check(c, "text_config")

    def test_depth(self):
        for kind in corrected_model.CLASSES:
            c, _ = corrected_model.checkpoint(self.folder, kind)
            if kind == "minimax_m2":
                c["attn_type_list"] = [1] * 4
            self.check(c | dict(num_hidden_layers=None), "num_hidden_layers")
