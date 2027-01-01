"""The same edits to a small checkpoint must stop both readers."""
import json
import struct
from unittest.mock import patch

from fast import check_checkpoint, check_rounding, read_hf
from fast.errors import Refused, Unusable
from tests.test_original import Folder, write_original


class Damaged(Folder):
    def setUp(self):
        super().setUp()
        self.path = write_original(self.folder, "mixtral") / "model.safetensors"
        data = self.path.read_bytes()
        end = 8 + struct.unpack_from("<Q", data)[0]
        self.header = json.loads(data[8:end])
        self.body = data[end:]

    def save(self):
        text = json.dumps(self.header).encode()
        self.path.write_bytes(struct.pack("<Q", len(text)) + text + self.body)

    def refused(self):
        for read in (read_hf.read_model, check_checkpoint.tensors_of, check_rounding._original,
                     lambda folder: check_checkpoint.original(folder, 256)):
            with self.subTest(reader=read.__name__):
                self.assertRaises((Refused, Unusable), read, self.folder)

    def test_past_end(self):
        self.path.write_bytes(self.path.read_bytes()[:-1])
        self.refused()

    def test_wrong_size(self):
        self.header["model.norm.weight"]["data_offsets"][1] -= 4
        self.save()
        self.refused()

    def test_overlap(self):
        self.header["lm_head.weight"]["data_offsets"] = self.header["model.embed_tokens.weight"]["data_offsets"]
        self.save()
        self.refused()

    def index(self, other):
        self.path.rename(self.folder / "first.safetensors")
        names = dict.fromkeys(self.header, "first.safetensors")
        names["another.weight"] = other
        (self.folder / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=names)))

    def test_duplicate(self):
        (self.folder / "second.safetensors").write_bytes(self.path.read_bytes())
        self.index("second.safetensors")
        self.refused()

    def test_missing_shard(self):
        self.index("absent.safetensors")
        self.refused()


class Inventory(Folder):
    def test_only_the_requested_weights_are_built(self):
        write_original(self.folder, "mixtral")
        with patch.object(check_checkpoint, "Weight", side_effect=AssertionError):
            self.assertIn((0, "expert weights"), check_rounding._original(self.folder)[0])
        with patch.object(check_rounding, "Tensor", side_effect=AssertionError):
            self.assertIn("0.expert_gate", check_checkpoint.original(self.folder, 256).weights)

    def test_duplicate_tied_head(self):
        from tests.test_original import tensors

        data = tensors("mixtral")
        for same in (False, True):
            if same:
                data["lm_head.weight"] = data["model.embed_tokens.weight"]
            write_original(self.folder, "mixtral", data, tie_word_embeddings=True)
            if same:
                weights = check_checkpoint.original(self.folder, 256).weights
                self.assertIs(weights["embed"], weights["head"])
                self.assertTrue(check_rounding._original(self.folder)[-1])
            else:
                self.assertRaisesRegex(Refused, "tied", check_checkpoint.original, self.folder, 256)
                self.assertRaisesRegex(Refused, "tied", check_rounding._original, self.folder)
