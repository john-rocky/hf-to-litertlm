"""The three forms on small files, including the checks after writing."""
import json
import runpy
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_half_products import BOTH
from test_nemotron import checkpoint, settings
from test_nemotron_experts import EXPERTS, make, proof
import test_original
from test_original import Folder, write_original
from fast import blocks, check_opens, check_original, forms, interrupted, mamba_step, metadata, model, pack, read_lm, rewrite
from fast.arguments import KEEP_FULL
from fast.check_file import File, Line
from fast.errors import Differs, Refused
from fast.hf_config import to_config

CLI = HERE.parent / "fast.py"
SHORT, HALF, DENSE = "steps.short", "products.fp16", "experts.with_dense"


def cli(*args, code=0):
    main = runpy.run_path(str(CLI))["main"]
    words = StringIO()
    with patch.object(sys, "argv", [str(CLI), *map(str, args)]), patch.object(interrupted, "listen"), redirect_stdout(words), redirect_stderr(words):
        status = main()
    if status != code:
        raise AssertionError(f"exit {status}\n{words.getvalue()}")
    return words.getvalue()


class Commands(Folder):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(model, "check_template", return_value=("ok", True, None)))
        self.old = self.folder / "old.litertlm"
        self.new = self.folder / "new file.litertlm"
        self.args = "model", self.folder, self.old, "--context", 256, "--threads", 1, "--bits", 4

    def test_forms_survive(self):
        for schedule, extra in (("MEM*", ()), ("E*E", (DENSE, HALF)), ("MEM*", (DENSE, HALF))):
            with self.subTest(schedule=schedule, extra=extra):
                make(self.folder, schedule)
                flags = [s for form in (SHORT, *extra) for s in ("--form", form)]
                cli(*self.args, *flags, "--no-test")
                look = cli("look", self.old)
                self.assertNotIn("slow ", look)
                for form in (SHORT, *extra):
                    self.assertIn(form, look)
                for more in ([], flags):
                    self.assertIn("in the fast form already", cli("file", self.old, self.new, "--no-test", *more))
                    self.assertFalse(self.new.exists())
                cli("file", self.old, self.new, "--form", "decode:attention.two_products", "--form", KEEP_FULL, "--no-test")
                before = json.loads(cli("look", self.new, "--json"))["form_before"]["decode"]
                for form in (SHORT, *extra):
                    part, value = form.split(".")
                    self.assertEqual(before[part], value)
                self.new.unlink()
                self.old.unlink()

    def test_attention_only(self):
        checkpoint(self.folder, "*-")
        cli(*self.args, "--form", SHORT, "--no-test")
        self.assertIn(SHORT, cli("look", self.old))
        cli("file", self.old, self.new, "--form", "decode:attention.two_products", "--form", KEEP_FULL, "--no-test")
        before = json.loads(cli("look", self.new, "--json"))["form_before"]["decode"]
        self.assertEqual(before["steps"], "short")

    def test_plain_fit(self):
        make(self.folder, "ME")
        words = cli(*self.args, "--scales", "fit", "--no-test")
        self.assertEqual(read_lm.read(self.old).config.mixture.block, 32)
        refused = cli("file", self.old, self.new, "--form", DENSE, "--no-test", code=2)
        self.assertIn("uv run fast.py model MODEL NEW --form experts.with_dense", refused)
        self.assertIn("experts with one 16-bit scale for 32 weights", next(s for s in words.splitlines() if s.startswith("rounding ")))
        c = to_config(settings("ME") | EXPERTS | dict(moe_intermediate_size=48), 256)
        with self.assertRaisesRegex(Refused, "48 columns.*--bits 8"):
            blocks.expert_block(c, 4, "fit")
        self.assertEqual(blocks.expert_block(c, 4, "fit", text=True), 0)
        for hidden, width, block in ((128, 64, 64), (256, 384, 128), (96, 128, 32)):
            c = to_config(settings("ME") | EXPERTS | dict(hidden_size=hidden, moe_intermediate_size=width), 256)
            self.assertEqual(blocks.expert_block(c, 4, "fit"), block)

    def test_read_back(self):
        checkpoint(self.folder, "M")
        from fast.mamba_step import SERIES
        from fast.old_graph import constant

        write, broken = pack.write_file, []

        def changed(path, *args, **kwargs):
            result = write(path, *args, **kwargs)
            old = read_lm.read(path)
            graph = old.decode.graph
            factor = next((x for o in graph.operators if o.kind == "ADD" for x in o.inputs
                           if constant(graph, x) and x.type == "FLOAT32" and x.values().size == 1 and x.values().item() == np.float32(SERIES[0])), None)
            if factor is None:  # the one-layer model of the template check
                return result
            broken.append(path)
            with open(path, "r+b") as file:
                file.seek(factor.place[0])
                file.write(np.float32(3).tobytes())
            return result

        with patch.object(pack, "write_file", changed):
            self.assertIn("differs from the one proved", cli(*self.args, "--no-test", code=1))
        self.assertTrue(broken)
        self.assertTrue(self.old.with_suffix(".failed.litertlm").exists())

        clean = self.folder / "clean.litertlm"
        cli(*self.args[:2], clean, *self.args[3:], "--no-test")
        write = rewrite.write_sections
        with patch.object(rewrite, "write_sections", changed):
            words = cli("file", clean, self.new, "--form", SHORT, "--form", KEEP_FULL, "--no-test", code=1)
        self.assertIn("differs from the one proved", words)
        self.assertTrue(self.new.with_suffix(".failed.litertlm").exists())

    def test_graph_fault_before_agreement(self):
        make(self.folder, "ME")
        cli(*self.args, "--form", HALF, "--no-test")
        for name in ("kernels", "logits"):
            lines = [("kernels", Line(True, "checked"))] if name == "logits" else []
            lines.append((name, Line(False, "wrong mask")))
            with patch.object(check_original, "run_lines", return_value=iter(lines)), patch.object(check_original, "compare_agreement") as agreement:
                words = cli("test", self.folder, self.old, "--no-gpu", code=1)
                self.assertIn(f"{name:9} FAILED", words)
                self.assertNotIn("--bits 8", words)
                agreement.assert_not_called()

    def test_bad_states(self):
        checkpoint(self.folder, "MM")
        cli(*self.args, "--no-test")
        for fault in ("exchange", "missing", "unread"):
            with self.subTest(fault=fault):
                file = File(self.old)
                graph = file.decoder
                sub = graph.subgraph("decode")
                updates = [op for op in sub.operators if graph.model.operatorCodes[op.opcodeIndex].customCode == b"gated_delta_update"]
                data = bytearray(file.bytes)

                def change(array):
                    return np.frombuffer(data, array.dtype, array.size, array.ctypes.data - file.bytes.ctypes.data)

                if fault == "missing":
                    i = graph.ports("decode")[0]["kv_cache_mr_0"]
                    change(sub.inputs)[list(sub.inputs).index(i)] = sub.inputs[0]
                else:
                    a, b = [change(op.inputs) for op in updates]
                    a[5], b[5] = b[5], a[5] if fault == "exchange" else b[5]
                self.new.write_bytes(data)
                for old in (self.old, self.folder):
                    words = cli("test", old, self.new, "--no-gpu", code=1)
                    self.assertIn("Mamba", words)
                    self.assertNotIn("Traceback", words)
                    self.assertEqual(len(words.splitlines()), 1)

    def test_small_error(self):
        c = to_config(settings("M-"), 256)
        scales = mamba_step.scales

        def wrong(g):
            up, _ = scales(g)
            return up, g.number(1.00001 * 2.**-60)

        with patch.object(mamba_step, "scales", wrong), self.assertRaises(Differs) as caught:
            proof(c, BOTH, (8,))
        self.assertLess(caught.exception.difference, .01)

    def test_only_hardware_counts(self):
        for software in (True, False, None):
            checks = [dict(opened=True, software=software), dict(backend="cpu")]
            self.assertEqual(check_opens.ran_on_gpu(checks), software is False)
        self.assertTrue(check_opens.ran_on_gpu([dict(gpu=True)]))

    def test_no_adapter(self):
        make(self.folder, "M*E")
        with patch.object(check_opens, "_probe", return_value=check_opens.Probe(None, "No adapter.")):
            words = cli(*self.args, "--form", HALF, code=1)
            pending = self.old.with_suffix(".unchecked.litertlm")
            self.assertTrue(pending.exists())
            self.assertIn(f"{pending} --gpu", words.splitlines()[-1])
            self.assertIn("2^-11", words)
            self.assertIn("The text reached", words)
            self.assertLess(words.index("kernels   ok"), words.index("logits    ok"))
            self.assertLess(words.index("logits    ok"), words.index("agreement ok"))
            words = cli("file", pending, self.new, "--form", SHORT, "--threads", 1, code=1)
            self.assertTrue(self.new.with_suffix(".unchecked.litertlm").exists())
            self.assertIn("No GPU has run", words.splitlines()[-1])

    def test_gpu_skipped(self):
        make(self.folder, "ME")
        words = cli(*self.args, "--form", HALF, "--no-test")
        self.assertIn("No GPU has run", words.splitlines()[-1])
        self.assertTrue(words.strip().endswith(f"{self.old} --gpu"))
        words = cli("file", self.old, self.new, "--form", SHORT, "--no-test")
        self.assertTrue(words.strip().endswith(f"'{self.new}' --gpu"))
        self.assertTrue(self.new.exists())
        self.new.write_bytes(self.new.read_bytes().replace(b"backend_constraint", b"removed_constraint"))
        self.assertIn("GPU-only", cli("file", self.new, self.folder / "bad.litertlm", "--form", SHORT, "--no-test", code=2))

    def test_inner_stop(self):
        write_original(self.folder, "llama")
        tokenizer = metadata.Tokenizer(self.folder, 128)
        path = self.folder / "config.json"
        path.write_text(json.dumps(dict(text_config=dict(eos_token_id=[7, 2, 7, 9]))))
        chat = SimpleNamespace(answer_end="<|end|>", text_content=None)
        notes = []
        ids = metadata.stop_tokens(self.folder, dict(eos_token_id=9), tokenizer, chat, notes)
        self.assertEqual(ids, [9, 7, 2])
        self.assertEqual(len(notes), 1)
        self.assertIn("token 7 'word4'", notes[0])
        self.assertIn("text_config.eos_token_id", notes[0])
        test_original.PartOfAWhole.write(self, False)
        config = json.loads(path.read_text())
        config["text_config"]["eos_token_id"] = 7
        path.write_text(json.dumps(config))
        words = cli(*self.args, "--no-test")
        self.assertRegex(words, r"look at +.*text_config.eos_token_id.*token 7 'word4'")

    def test_words(self):
        with self.assertRaisesRegex(Refused, "norm_topk_prob is false"):
            to_config(settings("ME") | EXPERTS | dict(norm_topk_prob=False), 256)
        with self.assertRaisesRegex(forms.LedgerError, "no experts"):
            forms.choose(to_config(settings("M"), 256), "", 4, switches=[DENSE])
        with self.assertRaisesRegex(forms.LedgerError, "model MODEL NEW --form experts.with_dense"):
            forms.pack_dense(to_config(settings("ME") | EXPERTS, 256), copying=True)
        page = HERE.parent / "EXPERTS.md"
        if page.exists():
            rows = page.read_text(encoding="utf-8")
            for name in (SHORT, HALF, DENSE, "mamba_input.joined"):
                self.assertEqual(rows.count(f"| `{name}` |"), 1)
