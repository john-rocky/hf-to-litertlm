"""Files whose graph takes back a factor of the token table. A draft model needs the vectors and the scores as it saw them in training: the factor has to come out of the table,
and out of the output matrix only where that one holds the same rows."""
import json
import shutil
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from copy import copy
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_dflash2 import C, SMALL  # noqa: E402
from test_draft_kinds import arguments  # noqa: E402
from test_drafter import DSPARK, write_drafter  # noqa: E402
from test_original import LAYERS, VOCAB, tensors, write_original  # noqa: E402

from fast import drafting, draft_range, metadata, pack, quantize, read_hf, small_table, text_inputs  # noqa: E402
from fast.decoder import write_graph  # noqa: E402
from fast.drafter import head_factor  # noqa: E402
from fast.drafter_weights import Numbers  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.find_model import find_model  # noqa: E402
from fast.prove_drafts import Plainly  # noqa: E402
from fast.reading import numbers_of  # noqa: E402
from tests.draft_fixture import draft  # noqa: E402

FACTOR = 16


class TableFactor(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        pool = ThreadPoolExecutor(1)
        self.addCleanup(pool.shutdown)
        self.pool = pool
        short = mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4)  # a short sample is enough here
        short.start()
        self.addCleanup(short.stop)

    def original(self, tied=False):
        folder = self.folder / f"original-{tied}"
        if not folder.is_dir():
            folder.mkdir()
            data = tensors("llama")
            if tied:
                del data["lm_head.weight"]
            write_original(folder, "llama", data, tie_word_embeddings=tied)
        return folder

    def language(self, factor, tied=False):
        """The same model with the table of its author, or with one so many times as large behind which the graph divides."""
        folder = self.original(tied)
        original = read_hf.read_model(folder, 256)
        weights, vectors = dict(original.weights), dict(original.vectors)
        weights["embed"] = copy(weights["embed"])
        weights["embed"].factor *= factor
        if tied:
            weights["head"] = weights["embed"]
            vectors["norm"] = Numbers(numbers_of(vectors["norm"], 0, 1) / factor)
        c = replace(original.config, prefill_input="tokens", decode_input="tokens", embed_scale=1 / factor)
        path = self.folder / f"language-{factor}-{tied}.litertlm"
        if path.is_file():
            return path
        matrices = dict(quantize.rounded(weights, 8, self.pool)) | vectors
        pack.write_file(path, write_graph(c, "max", (16,)), matrices, metadata.describe(folder, c)[0], items={"model_type": "tf_lite_prefill_decode"})
        return path

    def drafter(self, kind):
        folder = self.folder / kind
        if folder.is_dir():
            return folder
        settings = SMALL if kind == "dflash2" else DSPARK
        write_drafter(folder, settings | dict(vocab_size=VOCAB), replace(C, vocab=VOCAB))
        return folder

    def both(self, old, kind, tied=False):
        folder = self.drafter(kind)
        both = drafting.Both(arguments(old, folder, self.folder / "new.litertlm", "--original", str(self.original(tied)), "--no-test"), find_model(str(folder)))
        both.prove()
        both.read_weights(self.pool)
        return both

    def words(self, both):
        """What the plain draft model writes behind some places of a text, and its scores."""
        old, d, count = both.plan.old, both.drafter, both.drafts
        tokens = np.random.default_rng(4).integers(0, VOCAB, (1, 40))
        taps = small_table.read_sample(old, tokens, d.taps)[2]
        plain = Plainly(replace(d, state=1, norms=1), count, draft_range.Weights(both.matrices, d), lambda name, x: x)
        context = plain.context(taps)
        return [plain.block(context[:end], int(tokens[0][end])) for end in range(3, 39, 3)]

    def test_the_drafts_do_not_depend_on_the_factor(self):
        for kind, tied, head in (("dflash2", False, 1), ("dflash2", True, FACTOR), ("dspark", False, 1)):
            with self.subTest(kind=kind, tied=tied):
                plain = self.words(self.both(self.language(1, tied), kind, tied))
                old = self.language(FACTOR, tied)
                both = self.both(old, kind, tied)
                self.assertEqual((both.drafter.table_scale, both.drafter.head_scale), (1 / FACTOR, 1 / head))
                found = self.words(both)
                self.assertEqual([w.tolist() for _, w in found], [w.tolist() for _, w in plain])
                for (a, _), (b, _) in zip(found, plain):
                    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)
                if kind == "dflash2":
                    with mock.patch.object(drafting, "head_factor", lambda old, factor: FACTOR + 1 - head):
                        wrong = self.words(self.both(old, kind, tied))
                    self.assertNotEqual([w.tolist() for _, w in wrong], [w.tolist() for _, w in plain])

    def said(self, old, kind, *words):
        told, folder = StringIO(), self.drafter(kind)
        with redirect_stdout(told):
            both = drafting.Both(arguments(old, folder, self.folder / "new.litertlm", *words, "--no-test"), find_model(str(folder)))
        return both, told.getvalue()

    def test_what_the_command_cannot_know_it_says(self):
        plain, scaled = self.language(1), self.language(FACTOR)
        for kind in ("dflash2", "dspark"):
            with self.subTest(kind=kind), self.assertRaisesRegex(Unusable, r"multiplies the token vectors by 0\.0625\. Name the original language model with --original"):
                self.said(scaled, kind)
            both, said = self.said(plain, kind)
            self.assertIn("OLD does not name its original, so its token table is taken to hold the author's numbers. To be sure, name the original with --original.", said)
            self.assertEqual((both.drafter.table_scale, both.drafter.head_scale), (1, 1))
            both, said = self.said(scaled, kind, "--original", str(self.original()))
            self.assertIn("The rows of OLD's token table are 16 times the author's. Its output matrix holds other rows, so it is taken to be the author's.", said)
            self.assertEqual((both.drafter.table_scale, both.drafter.head_scale), (1 / FACTOR, 1))
            _, said = self.said(plain, kind, "--original", str(self.original()))
            self.assertNotIn("token table", said)
        both, said = self.said(self.language(FACTOR, True), "dflash2", "--original", str(self.original(True)))
        self.assertNotIn("look at   The rows", said)
        self.assertEqual(both.drafter.head_scale, 1 / FACTOR)

    def test_another_model_named_as_the_original(self):
        """Its settings would give the table another factor. A few rows more or fewer than in OLD come from the exporter."""
        plain = self.language(1)
        for key, theirs, wrong in (("hidden_size", 128, "its hidden_size is 128, and OLD has 64"), ("vocab_size", VOCAB + 64, f"its vocab_size is {VOCAB + 64}, and OLD has {VOCAB}"),
                                   ("num_hidden_layers", LAYERS + 2, f"it has {LAYERS + 2} layers, and OLD has {LAYERS}"), ("vocab_size", VOCAB + 1, "")):
            folder = shutil.copytree(self.original(), self.folder / f"named-{key}-{theirs}")
            config = json.loads((folder / "config.json").read_text()) | {key: theirs}
            (folder / "config.json").write_text(json.dumps(config))
            with self.subTest(key=key, theirs=theirs):
                if not wrong:
                    both, _ = self.said(plain, "dspark", "--original", str(folder))
                    self.assertEqual(both.drafter.table_scale, 1)
                    continue
                with self.assertRaisesRegex(Unusable, f"is not the original of OLD: {wrong}"):
                    self.said(plain, "dspark", "--original", str(folder))

    def test_scores_that_carry_the_factor_are_refused_where_a_shift_is_added(self):
        with self.assertRaisesRegex(Refused, "carries a factor"):
            self.both(self.language(FACTOR, True), "dspark", True)

    def test_what_the_output_matrix_carries(self):
        from types import SimpleNamespace

        random = np.random.default_rng(2)
        table = random.normal(0, 1, (VOCAB, 64)).astype("f4")
        table[5] = 0
        other = random.normal(0, 1, table.shape).astype("f4")
        with mock.patch("fast.drafter.numbers_of", lambda m, i, n: m[i:i + n]):
            for scale, head, wanted in ((1, other, 12), (.25, other, None), (.25, table, 12), (.25, table * .5, 6), (.25, table * 1.01 + .1 * other, 12), (.25, -table, None),
                                        (.25, 0 * table, None)):
                old = SimpleNamespace(config=replace(C, vocab=VOCAB, embed_scale=scale), matrices=dict(embed=table, head=head))
                self.assertEqual(head_factor(old, 12), wanted)

    def test_whole_files_on_the_released_runtime(self):
        """Random drafts are nearly always wrong, but the same ones have to be right in both files."""
        replies = []
        for factor in (1, FACTOR):
            old, new, report = self.language(factor), self.folder / f"new-{factor}.litertlm", self.folder / f"report-{factor}.json"
            done = draft(self.folder, old, self.drafter("dflash2"), new, "--original", self.original(), "--no-gpu", "--json", report)
            self.assertIn(done.returncode, (0, 1), done.stdout + done.stderr)
            checks = {c["name"]: c for c in json.loads(report.read_text())["test"]["checks"]}
            self.assertTrue(checks["graphs"]["passed"] and checks["numbers"]["passed"] and checks["range"]["passed"], checks)
            drafts = json.loads(report.read_text())["drafts"]
            self.assertEqual((drafts["table_scale"], drafts["head_scale"]), (1 / factor, 1))
            replies.append(checks["replies"]["replies"])
        self.assertEqual(replies[0], replies[1])


if __name__ == "__main__":
    unittest.main()
