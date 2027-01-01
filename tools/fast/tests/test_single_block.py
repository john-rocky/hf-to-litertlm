"""Whole-row INT4 blocks in a legacy file and in a new output matrix."""
from concurrent.futures import ThreadPoolExecutor

from unittest.mock import patch

import numpy as np

from fast import head4, pack
from tests import choice_model
from fast.container import Container
from fast.read_lm import read
from fast.rewrite import Rewrite
from tests.test_original import Folder, write_original
from tests.test_tied_table import tied, tiny_file


class OneBlock(Folder):
    def test_existing_blocks(self):
        old, new = (self.folder / name for name in ("old.litertlm", "new.litertlm"))
        # Simulate the former writer so the input really has single-block INT4 rows.
        with patch.object(pack, "scale_layout", lambda m: (m.block, m.scale_bits)):
            choice_model.write(self.folder, choice_model.config(), {old.name: []})
        plan = Rewrite(old, ["attention.two_products"])
        plan.write(new)
        self.assertTrue(plan.compare(new)["same"])
        a, b = (read(path).matrices["0.down"] for path in (old, new))
        self.assertEqual((a.block, b.block, b.scale_bits), (32, 0, 32))
        self.assertEqual(a.codes(0, 64), b.codes(0, 64))
        np.testing.assert_array_equal(np.frombuffer(a.scales(0, 64), "<f2"), np.frombuffer(b.scales(0, 64), "<f4"))

    def test_replace_tied_head(self):
        old = self.folder / "old.litertlm"
        with tied():
            tiny_file.write_tiny_file(old, hidden=32, vectors=True)
        head = head4.locate(Container(old))[0]
        rows = head.shape[0]
        codes = np.frombuffer(head.codes(0, rows), "i1").reshape(head.shape)
        scales = np.frombuffer(head.scales(0, rows), "<f4")[:, None]
        write_original(self.folder, "llama", {"model.embed_tokens.weight": codes * scales},
                       hidden_size=32, vocab_size=rows, tie_word_embeddings=True)
        with ThreadPoolExecutor(1) as pool:
            change = head4.Change(old, str(self.folder), pool)
            change.write_reference(self.folder)
            details = change.check(change.reference)
            self.assertEqual((details["bits"], details["block"], details["scale_bits"]), (4, 0, 32))
