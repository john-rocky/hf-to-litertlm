"""Model files with a single block of weights in each row."""
import json
import os
from unittest.mock import patch

import numpy as np

from fast import check_opens, pack
from fast.check_advice import advised
from fast.check_conditions import compare_conditions
from fast.check_file import File, Line
from fast.check_rounding import compare_with_original
from fast.read_lm import read
from tests.draft_fixture import DraftCase, command, drafter_at, original_at
from tests.test_original import tensors
from tests.test_text_original import run
from tests.tiny_file import VOCABULARY, _tokenizer

DRIVER = "/usr/share/vulkan/icd.d/lvp_icd.json"


def narrow(folder):
    weights = tensors("llama")
    random = np.random.default_rng(3)
    for name in list(weights):
        x = weights[name]
        if name.startswith("model.layers.") and not name.startswith("model.layers.0."):
            del weights[name]
        elif x.ndim == 1:
            weights[name] = x[:32]
        else:
            rows = VOCABULARY if not name.startswith("model.layers.") else len(x)
            columns = 32
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                rows, columns = 32, x.shape[1]
            weights[name] = (random.integers(-7, 8, (rows, columns)) * random.uniform(0.01, 0.02, (rows, 1))).astype("<f4")
    source = original_at(folder, "source", weights=weights, num_hidden_layers=1, hidden_size=32, head_dim=16,
                         vocab_size=VOCABULARY, eos_token_id=257)
    (source / "tokenizer.json").write_text(json.dumps(_tokenizer()))
    (source / "chat_template.jinja").write_text("{% for m in messages %}{{ m.role + ': ' + m.content + '</s>' }}{% endfor %}")
    return source


def old_layout():
    return patch.object(pack, "scale_layout", lambda m: (m.block, m.scale_bits))


class Layout(DraftCase):
    def test_grid(self):
        source, new = narrow(self.work), self.work / "new.litertlm"
        self.ended(command(self.work, "model", source, new, "--bits", 4, "--threads", 1, "--context", 256, "--no-gpu"), 0)
        q = read(new).matrices["0.q"]
        self.assertEqual((q.shape[1], q.bits, q.block), (32, 4, 0))
        scale = np.frombuffer(q.scales(0, 1), "<f4") * np.float32(1.01)
        for at, replacement, reason in ((q.scales_at, scale.tobytes(), "single block row"), (q.at, q.codes(1, 1), "steps")):
            data = bytearray(new.read_bytes())
            data[at:at + len(replacement)] = replacement
            wrong = self.work / f"{at}.litertlm"
            wrong.write_bytes(data)
            line = compare_with_original(File(wrong), source, 1)
            self.assertFalse(line.passed)
            self.assertIn(reason, line.sentence)

    def test_rewrite_once(self):
        source, old, new = narrow(self.work), self.work / "old.litertlm", self.work / "new.litertlm"
        with old_layout():
            self.ended(run("model", source, old, "--bits", 4, "--threads", 1, "--context", 256, "--no-test"), 0)
        self.assertEqual(read(old).matrices["0.q"].block, 32)
        with self.subTest("condition"):
            line = advised("kernels", compare_conditions(None, File(old)))
            self.assertIn("a GPU does not open the matrix", line.sentence)
            self.assertIn("because its scales are stored in a layout that the GPU path refuses", line.sentence)
            self.assertEqual(line.details["now"], "write the file anew with this version")
        self.assertTrue(json.loads(run("look", old, "--json").stdout)["changed"])
        self.ended(run("file", old, new, "--threads", 1, "--no-gpu"), 0)
        self.assertEqual(read(new).matrices["0.q"].block, 0)
        again = self.work / "again.litertlm"
        self.assertIn("Nothing was written.", run("file", new, again).stdout)
        self.assertFalse(again.exists())
        with patch.dict(os.environ, VK_ICD_FILENAMES=DRIVER, VK_DRIVER_FILES=DRIVER):
            probe = check_opens._probe(new, new.stat().st_size, 1)
        if "no GPU adapter" in probe.sentence or "ended by SIG" in probe.sentence:
            self.skipTest(probe.sentence)
        self.assertTrue(probe.opened, probe)

    def test_draft_layout(self):
        source = original_at(self.work, "language")
        base = self.build(source, "base.litertlm", "--bits", 8)
        old, new = self.work / "old.litertlm", self.work / "new.litertlm"
        with old_layout(), patch("fast.check_drafts.lines", return_value=[]):
            self.ended(run("draft", base, drafter_at(self.work, "dspark"), old, "--threads", 1, "--no-test"), 0)
        (source / "generation_config.json").write_text(json.dumps(dict(do_sample=True, temperature=0.6)))
        for args in (("look", old), ("file", old, new), ("file", old, new, "--in-place"), ("test", old, old, "--gpu"),
                     ("file", old, new, "--form", "text.original", "--original", source, "--gpu", "--threads", 1)):
            with self.subTest(args=args), patch("fast.check_answers._ask", return_value=(None, "GPU refused", None)):
                done = run(*args)
                self.assertIn("draft.w1 is stored in a layout that a GPU refuses. "
                              "Run draft again on the file without a draft model.", done.stdout + done.stderr)
                self.assertNotIn("may be the machine", done.stdout)

    def test_advice_adds_one_stop(self):
        self.assertIn("refused. Now:", advised("kernels", Line(False, "refused.")).sentence)
