"""Refuse impossible requests before opening any checkpoint weights."""
from types import SimpleNamespace
from unittest.mock import patch

from fast import check_half, dflash2_settings, draft_settings, drafting, pack
from fast.check_file import File
from fast.container import Container
from fast.errors import Refused, Unusable
from tests.draft_fixture import DraftCase, LANGUAGE, DSPARK, command, draft, drafter_at, original_at
from tests.test_draft_convolutions import pair
from tests.test_draft_kinds import arguments


class Requests(DraftCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.old, cls.drafter = pair(cls.folder)

    def test_cpu_target(self):
        self.refused("This decoder needs a GPU for drafts. Omit --path cpu or use OLD on the CPU.",
                     "--path", "cpu", drafter=self.work / "missing", code=2)

    def test_gpu_without_checks(self):
        args = arguments(self.old, self.drafter, self.work / "new.litertlm", "--gpu", "--no-test")
        with self.assertRaisesRegex(Unusable, "--no-test"):
            drafting.check_request(args, drafting.RUNTIME)

    def test_old_runtime(self):
        self.refused(f"A file with a draft model needs LiteRT-LM {drafting.RUNTIME} or later, not 0.20.0.",
                     "--runtime", "0.20.0", drafter=self.work / "missing", code=2)

    def test_change_activation_width(self):
        self.refused("Set the activation precision with file first. Use its output as OLD and omit the activation form.",
                     "--form", "activations.fp16", drafter=self.work / "missing", code=2)

    def test_order(self):
        help_text = command(self.work, "draft", "--help")
        self.ended(help_text, 0)
        self.assertNotIn("--form order", help_text.stdout)
        done = draft(self.work, self.old, self.work / "missing", self.work / "new.litertlm", "--form", "order", "--no-test")
        self.ended(done, 2)
        self.assertIn("Run file --form order on the result of draft.", done.stderr)

    def test_already_drafted(self):
        box = Container(self.old)
        parts = []
        for s in box.sections:
            items = dict(s.items)
            if s.kind == "TFLiteModel":
                items["model_drafts"] = "dspark 4 one_operator"
            parts.append((s.number, items, lambda s=s: (bytes(box.data(s)),)))
        old = self.work / "already.litertlm"
        pack.write_sections(old, parts, box.system)
        self.refused("The file holds a draft model already. Take the file that it was made from.",
                     old=old, drafter=self.work / "missing")

    def test_block_limit_before_weights(self):
        args = arguments(self.old, self.drafter, self.work / "new.litertlm", "--drafts", "7")
        with patch.object(drafting.Both, "_factor", side_effect=AssertionError("read weights")):
            with self.assertRaisesRegex(Unusable, "--drafts 7"):
                drafting.Both(args, SimpleNamespace(folder=self.drafter))

    def test_unrepresentable_numbers(self):
        for value in (10**400, 1e60, 1e-49):
            with self.subTest(value=value), self.assertRaisesRegex(Refused, "rms_norm_eps"):
                draft_settings.read(DSPARK | dict(rms_norm_eps=value), LANGUAGE)

    def test_large_integer_theta(self):
        from tests.test_dflash2 import SMALL

        dflash2_settings.settings(SMALL | dict(rope_theta=10**22))
        with self.assertRaisesRegex(Refused, "rope_theta"):
            dflash2_settings.settings(SMALL | dict(rope_theta=10**400))

    def test_half_products_with_experts(self):
        source = original_at(self.work, "language", "lfm2_moe")
        base = self.build(source, "base.litertlm", "--bits", 4, "--prompt-lengths", "16", context=96)
        old = self.work / "full.litertlm"
        box = Container(base)
        parts = [(s.number, s.items | ({"prefer_activation_type": "fp32"} if s.kind == "TFLiteModel" else {}),
                  lambda s=s: [box.data(s)]) for s in box.sections]
        pack.write_sections(old, parts, box.system)
        new, report, _ = self.write(old, drafter_at(self.work, "draft"), "--form", "products.fp16", "--no-gpu")
        self.assertEqual([x["passed"] for x in report["test"]["checks"]], [True, True, True, None, None])
        file = File(new)
        self.assertTrue(file.half_products)
        self.assertEqual(file.activation_note, "fp32")
        abc = next(t for t in file.decoder.subgraph("prefill_16").tensors if t.name.endswith(b".abc"))
        with patch.object(abc, "shape", [1, 1]):
            self.assertIn("short convolution", check_half.fault(file).sentence)

    def test_zero_warning(self):
        both = drafting.Both.__new__(drafting.Both)
        both.plan = SimpleNamespace(old=SimpleNamespace(config=SimpleNamespace(parts=True), legacy=True), lengths=(16,))
        both.drafter = SimpleNamespace(kind="dflash2", taps=(1,), short=0, spark=False, config=SimpleNamespace(layers=1))
        both.look, both.drafts = None, 3
        self.assertIn("token 0 as padding", next(line for line in both.words() if line.startswith("look at")))
