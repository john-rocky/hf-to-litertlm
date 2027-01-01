"""Prompt choices for ordered decoders and Ling blocks."""
import json
from unittest.mock import patch

from test_command_forms import cli
from test_original import Folder, run_model, write_original
from tiny_file import write_tiny_file
from fast import model, check
from fast.check_file import File
from fast.prompt_lengths import BadLengths


class Choices(Folder):
    def setUp(self):
        super().setUp()
        self.a, self.b, self.c = (self.folder / (name + ".litertlm") for name in "abc")
        self.options = "--threads", 1, "--no-gpu", "--no-test"

    def test_order_and_lengths(self):
        write_tiny_file(self.a, cache=256, prompts=(128, 16))
        args = "--form", "order", "--prompt-lengths", "64"
        plan = json.loads(cli("look", self.a, "--json", *args))
        cli("file", self.a, self.b, *args, *self.options)
        self.assertEqual(list(File(self.b).decoder.signatures), ["prefill_64", "decode"])
        self.assertEqual(plan["new_prompt_lengths"], [64])
        self.assertIn("steps", plan)
        result = check.test_report(self.a, self.b, threads=1, no_gpu=True)
        self.assertTrue(result["passed"], result)
        self.assertIn("logits", [r["name"] for r in result["checks"]])

    def test_order_keeps_lengths(self):
        write_original(self.folder, "llama")
        cli("model", self.folder, self.a, "--bits", 8, "--context", 2048, "--prompt-lengths", 256, *self.options)
        cli("file", self.a, self.b, "--form", "order", *self.options)
        cli("file", self.b, self.c, "--form", "attention.two_products", *self.options)
        self.assertEqual(list(File(self.c).decoder.signatures), ["prefill_256", "decode"])

    def test_block(self):
        write_original(self.folder, "bailing_hybrid")
        args = self.folder, self.a, "--bits", 8, "--context", 256, "--threads", 1
        for switch in ("kimi.block", "kimi_prompt.long"):
            with self.subTest(switch=switch), patch.object(model, "write_graph", wraps=model.write_graph) as write:
                with self.assertRaisesRegex(BadLengths, "12.*1, 2, 4, 8, 16, 32, 64, 128, 256"):
                    run_model(*args, "--form", switch, "--prompt-lengths", "32,12")
                write.assert_not_called()
        code, text = run_model(*args, "--form", "kimi_prompt.long", "--why", "--prompt-lengths", 32)
        self.assertEqual(code, 0, text)
        self.assertEqual(list(File(self.a).decoder.signatures), ["prefill_32", "decode"])
        self.assertIn("--prompt-lengths 32", text)
        self.assertNotIn("16, 64 and 256", text)
        code, text = run_model(self.folder, self.b, *args[2:], "--prompt-lengths", "12,1")
        self.assertEqual(code, 0, text)
        self.assertEqual(list(File(self.b).decoder.signatures), ["prefill_12", "prefill_1", "decode"])
