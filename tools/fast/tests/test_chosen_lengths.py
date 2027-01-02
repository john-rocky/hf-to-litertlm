"""Choose prompt graphs on small local checkpoints and finished files."""
import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file
from draft_fixture import drafter_at
from test_command_forms import cli
from test_experts import write as write_experts
from test_file import Folder
from test_front import WIDE, with_picture
from test_mamba import Mamba
from test_nemotron import checkpoint
from test_original import run_model, write_original

from fast import metadata, model, pack, plans, prompt_lengths, read_lm
from fast.check_agreement import asked
from fast.check_file import File
from fast.check_logits import Comparison
from fast.container import Container
from fast.errors import Refused
from fast.passes import needs_ynnpack
from fast.prompt_graphs import sizes_of, tokens_with
from fast.report import describe
from fast.rewrite import Rewrite


class Chosen(Folder):
    def signatures(self, path, lengths, draft=False):
        names = {f"prefill_{n}": n for n in lengths}
        graph = File(path).decoder
        self.assertEqual(list(graph.signatures), [*names, "decode"] + ["verify"] * draft)
        for name, n in names.items():
            ports = graph.ports(name)[0]
            tensors = graph.subgraph(name).tensors
            self.assertEqual(list(tensors[ports["input_pos"]].shape), [n])
            self.assertEqual(tensors[ports["mask"]].shape[-2], n)
        if not draft:
            self.assertEqual(sizes_of(path)[0], names)
            self.assertIn("--prompt-lengths " + ",".join(map(str, lengths)), Container(path).system["made_with"])

    def test_model_and_file(self):
        for kind in ("llama", "lfm2", "lfm3", "qwen3_5_text", "qwen3_5_moe_text", "nemotron_h", "dory2"):
            with self.subTest(kind=kind):
                folder = self.folder / kind
                folder.mkdir()
                if kind == "nemotron_h":
                    checkpoint(folder)
                else:
                    write_original(folder, kind)
                tokens = folder / "tokenizer.json"
                tokens.write_text(json.dumps(json.loads(tokens.read_text()) | {"pre_tokenizer": {"type": "WhitespaceSplit"}}))
                old, new, report = (folder / name for name in ("old.litertlm", "new.litertlm", "model.json"))
                text = cli("model", folder, old, "--bits", 8, "--context", 256, "--threads", 1, "--no-test",
                           "--prompt-lengths", "12,48", "--why", "--json", report)
                self.assertIn("a short question costs as much", text)
                self.assertNotIn(prompt_lengths.FORM, text)
                self.assertEqual(json.loads(report.read_text())["prompt_lengths"], [48, 12])
                self.signatures(old, [48, 12])
                self.prompts(old, "word1 ", (7, 12, 48, 109))
                if kind == "dory2":
                    continue  # the looped graph can only be made from its checkpoint
                length = 12 if "moe" in kind else 32
                text = cli("file", old, new, "--prompt-lengths", length, "--threads", 1, "--no-test", "--why")
                self.assertIn("a long prompt takes many calls", text)
                self.assertNotIn(prompt_lengths.FORM, text)
                self.signatures(new, [length])
                self.prompts(new, "word1 ", (7, length, 2 * length + 5))
                logits, control = Comparison(File(old), File(new), 1).run()
                self.assertTrue(logits.passed and control.passed, (logits, control))
                self.assertEqual({row["graph"] for row in logits.details["questions"]}, {"decode", f"prefill_{length}"})

    def test_model_bytes(self):
        write_original(self.folder, "qwen3_5_text")
        args = "--bits", 4, "--context", 512, "--threads", 1
        with patch.object(model, "LENGTHS", {256: range(1, 1 << 31)}):
            self.assertEqual(run_model(self.folder, self.old, *args)[0], 0)
        self.assertEqual(run_model(self.folder, self.new, *args, "--prompt-lengths", 256)[0], 0)
        self.signatures(self.new, [256])
        self.assertTrue(tiny_file.behind_the_header(self.new) == tiny_file.behind_the_header(self.old))
        self.assertEqual(json.loads(cli("look", self.new, "--json"))["prompt_lengths"], [256])

    def test_replace_all_and_look(self):
        tiny_file.write_tiny_file(self.old, prompts=(128, 32, 8), cache=2048)
        args = "--prompt-lengths", "128,1024"
        look = json.loads(cli("look", self.old, "--json", *args))
        self.assertEqual((look["prompt_lengths"], look["new_prompt_lengths"]), ([128, 32, 8], [1024, 128]))
        text = cli("file", self.old, self.new, *args, "--threads", 1, "--no-gpu", "--json", self.report, "--why")
        self.assertNotIn("gets one for 512", text)
        self.assertIn("not measured", text)
        report = json.loads(self.report.read_text())
        self.assertEqual(report["new_prompt_lengths"], [1024, 128])
        self.assertTrue(report["test"]["passed"])
        self.signatures(self.new, [1024, 128])
        one = self.folder / "one.litertlm"
        cli("file", self.new, one, "--threads", 1, "--no-test", "--prompt-lengths", 256)
        self.signatures(one, [256])
        self.assertEqual(describe(Rewrite(one))["prompt_lengths"], [256])
        same = json.loads(cli("look", one, "--prompt-lengths", 256, "--json"))
        self.assertFalse(same["changed"])

    def prompts(self, path, word, lengths):
        import litert_lm as lm

        with tempfile.TemporaryDirectory() as cache, lm.Engine(
            str(path), backend=lm.Backend.CPU(thread_count=1), cache_dir=cache, enable_benchmark=True, enable_ynnpack=needs_ynnpack(path)
        ) as engine:
            count = tokens_with(engine)
            for n in lengths:
                text = word * (n - count(word) + 1)
                self.assertEqual(count(text), n)
                with engine.create_session(apply_prompt_template=False, max_output_tokens=1) as session:
                    session.run_prefill([text])
                    self.assertEqual(session.get_benchmark_info().last_prefill_token_count, n)
                    self.assertTrue(session.run_decode().texts)

    def test_runtime(self):
        tiny_file.write_tiny_file(self.old, cache=512, prompts=(32, 8))
        for lengths in ([64], [64, 16]):
            with self.subTest(lengths=lengths):
                cli("file", self.old, self.new, "--prompt-lengths", ",".join(map(str, lengths)), "--threads", 1, "--no-test")
                self.prompts(self.new, "a", (7, 16, 64, 145))
                self.new.unlink()

    def test_agreement_near_the_last_slot(self):
        tiny_file.write_tiny_file(self.old, cache=256, prompts=(32, 8))
        before = asked(self.old, 1, 216)
        self.assertGreater(len(before["places"]), 80)
        for n in (128, 192, 256):
            with self.subTest(length=n):
                cli("file", self.old, self.new, "--threads", 1, "--no-test", "--prompt-lengths", n)
                after = asked(self.new, 1, 216)
                self.assertIsInstance(after, dict, after)
                self.assertEqual(after["places"], before["places"])
                self.assertEqual(after["picks"], before["picks"])
                self.new.unlink()

    def test_mamba(self):
        raw = self.folder / "mamba.litertlm"
        with patch.object(tiny_file, "_Decoder", Mamba):
            tiny_file.write_tiny_file(raw, layers=3, hidden=64, cache=64, prompts=(5, 2, 1),
                                      damage="", fault="", parallel=False, gain=True)
        # The runtime needs the names of the two running states of each Mamba layer.
        old = read_lm.read(raw)
        parts = [(s.kind, s.items, lambda s=s: [old.container.data(s)]) for s in old.container.sections]
        parts.append(("ExecutorMetadataProto", {}, lambda: [metadata.caches(old.config).SerializeToString()]))
        pack.write_sections(self.old, parts)
        cli("file", self.old, self.new, "--threads", 1, "--no-test", "--prompt-lengths", "16,4", "--form", "mamba.step")
        self.signatures(self.new, [16, 4])
        self.prompts(self.new, "a", (3, 4, 16, 35))
        for line in Comparison(File(self.old), File(self.new), 1).run():
            self.assertTrue(line.passed, line)

    def test_one_token(self):
        from test_drafter import write_drafter
        from test_pass_drafts import SETTINGS
        from fast.check_drafts import scores_behind
        from fast.read_hf import read_model

        write_original(self.folder, "dory2")
        code, text = run_model(self.folder, self.old, "--bits", 8, "--threads", 1, "--context", 64, "--prompt-lengths", 1)
        self.assertEqual(code, 0, text)
        self.assertNotIn("an empty place by the token 0", text)
        self.signatures(self.old, [1])
        drafter = write_drafter(self.folder / "draft", SETTINGS, read_model(self.folder, 64).config)
        cli("draft", self.old, drafter, self.new, "--threads", 1, "--no-test")
        self.signatures(self.new, [1], draft=True)
        tokens = [4, 0, 7]
        expected = scores_behind(self.old, tokens, 2, 1)
        for path in (self.old, self.new):
            with self.subTest(path=path):
                np.testing.assert_allclose(self.one_at_a_time(path, tokens), expected.ravel(), atol=1e-4, rtol=0)

        for command in (("look", self.new), ("file", self.new, self.folder / "never.litertlm", "--no-test", "--json", self.report)):
            with self.subTest(command=command):
                text = cli(*command, "--prompt-lengths", 16, code=3)
                self.assertIn("model --prompt-lengths", text)
                self.assertIn("then run draft", text)
                if command[0] == "file":
                    self.refused_report("model --prompt-lengths", code=3)
        for old in (self.old, self.folder):
            with self.subTest(old=old):
                text = cli("test", old, self.new, "--no-gpu", "--threads", 1, code=3)
                self.assertNotIn("test CHECKPOINT FILE", text)
                self.assertIn("model --prompt-lengths", text)
                self.assertIn("then run draft", text)

    def one_at_a_time(self, path, tokens):
        from fast.check_conditions import _open
        from fast.draft_range import Product
        from fast.simulate import run
        from fast.stored import StoredMatrix

        decoder = _open(File(path))
        cache = {}
        for at, (name, token) in enumerate(zip(("prefill_1", "prefill_1", "decode"), tokens, strict=True)):
            call = decoder.signature(name)
            graph = call.graph
            slots = call.inputs["mask"].shape[-1]
            given = dict(tokens=[token], input_pos=[at], mask=np.arange(slots) <= at,
                         param_tensor=[at, at + 1, at + 1, 0, 0, 0, 0]) | cache
            inputs = {t: np.reshape(given[key], t.shape) if key in given else np.zeros(t.shape, "f4") for key, t in call.inputs.items()}

            def weight(t):
                if t.type in ("INT4", "INT8") and t.place:
                    return Product(StoredMatrix(graph, t))

            values = run(graph, [inputs[t] for t in graph.inputs], weight, single=True)
            out = dict(zip(graph.outputs, values, strict=True))
            cache = {key: out[t] for key, t in call.outputs.items() if key.startswith("kv_cache_")}
        return out[call.outputs["logits"]].ravel()

    def test_draft(self):
        write_original(self.folder, "llama")
        run_model(self.folder, self.old, "--bits", 8, "--threads", 1, "--context", 512, "--prompt-lengths", 256)
        cli("draft", self.old, drafter_at(self.folder, "drafter"), self.new, "--threads", 1, "--json", self.report, "--no-test")
        self.assertEqual(json.loads(self.report.read_text())["prompt_lengths"], [256])
        self.signatures(self.new, [256], draft=True)

    def test_draft_after_file(self):
        write_original(self.folder, "qwen3_5_text")
        middle = self.folder / "middle.litertlm"
        run_model(self.folder, self.old, "--bits", 8, "--threads", 1, "--context", 512)
        cli("file", self.old, middle, "--threads", 1, "--no-test", "--prompt-lengths", 192)
        cli("draft", middle, drafter_at(self.folder, "drafter"), self.new, "--threads", 1, "--no-test")
        self.signatures(self.new, [192], draft=True)

    def test_lengths_after_in_place(self):
        write_original(self.folder, "llama")
        run_model(self.folder, self.old, "--bits", 8, "--threads", 1, "--context", 256, "--prompt-lengths", 96)
        cli("file", self.old, self.new, "--in-place", "--form", "head.int4", "--original", self.folder, "--threads", 1, "--no-test")
        self.signatures(self.new, [96])
        last = self.folder / "last.litertlm"
        cli("file", self.new, last, "--threads", 1, "--no-test")
        self.signatures(last if last.exists() else self.new, [96])
        self.assertEqual(json.loads(cli("look", self.new, "--json"))["new_prompt_lengths"], [96])

    def test_chosen_lengths_stay(self):
        for kind in ("llama", "qwen3_5_text", "qwen3_5_moe_text"):
            with self.subTest(kind=kind):
                folder = self.folder / kind
                folder.mkdir()
                write_original(folder, kind)
                old, new, back = (folder / name for name in ("old.litertlm", "new.litertlm", "back.litertlm"))
                run_model(folder, old, "--bits", 8, "--threads", 1, "--context", 256, "--prompt-lengths", 48)
                self.assertFalse(json.loads(cli("look", old, "--json"))["changed"])
                self.assertIn("Nothing was written", cli("file", old, new, "--threads", 1, "--no-test"))
                self.assertFalse(new.exists())
                extra = () if kind == "llama" else ("--form", "linear_attention.block")
                for before, after in ((old, new), (new, back)):  # the note lasts longer than one step
                    for name in ("attention.two_products", "attention.one_operator"):
                        if json.loads(cli("look", before, "--json", "--form", name, *extra))["changed"]:
                            break
                    else:
                        self.fail("neither form changes the file")
                    cli("file", before, after, "--threads", 1, "--no-test", "--form", name, *extra)
                    self.signatures(after, [48])
                if "moe" not in kind:
                    look = json.loads(cli("look", old, "--json", "--form", prompt_lengths.FORM, *extra))
                    self.assertEqual(look["new_prompt_lengths"], [128, 48])

    def test_a_file_with_a_draft_model(self):
        write_original(self.folder, "llama")
        run_model(self.folder, self.old, "--bits", 8, "--threads", 1, "--context", 256)
        cli("draft", self.old, drafter_at(self.folder, "drafter"), self.new, "--threads", 1, "--no-test")
        text = cli("file", self.new, self.folder / "never.litertlm", "--prompt-lengths", 48, "--threads", 1, "--no-test", code=2)
        self.assertIn("has a draft model already", text)
        self.assertIn("then run draft", text)
        for old in (self.old, self.folder):
            text = cli("test", old, self.new, "--no-gpu", "--threads", 1, code=3)
            self.assertIn("test compares decoders without one", text)
            self.assertNotIn("FAILED", text)

    def test_look_at_copy_with_chosen_lengths(self):
        source = self.folder / "source.litertlm"
        tiny_file.write_tiny_file(source, cache=64, prompts=(16, 4))
        cli("file", source, self.old, "--threads", 1, "--no-test")
        cli("draft", self.old, "copy", self.new, "--drafts", 3, "--threads", 1, "--no-test")
        self.assertIn("drafts    copy", cli("look", self.new))
        text = cli("look", self.new, "--prompt-lengths", 12, code=2)
        self.assertIn("has a draft model already", text)
        self.assertIn("then run draft", text)

    def test_graph_plan_refuses_in_place_lengths(self):
        with patch.object(plans, "InPlace") as edit:
            with self.assertRaisesRegex(prompt_lengths.BadLengths, "omit --in-place"):
                plans.graph_plan(self.old, [], None, None, False, False, True, [12], for_check=True)
            edit.assert_not_called()

    def test_already_fast_fallback_stays_check_only(self):
        tiny_file.write_tiny_file(self.old)
        found = SimpleNamespace(signs_of_a_switch=[plans.COMPUTED], has_the_form=False, looks_like=lambda names: True)
        finished = SimpleNamespace(has_the_form=True, stays=True)
        with patch.object(plans, "Whole", side_effect=[Refused(plans.HAS_BLOCK), found, finished]) as whole, \
                patch.object(plans, "InPlace", side_effect=Refused("Nothing to edit.")):
            plan = plans.graph_plan(self.old, [], None, None, False, False, False, for_check=True)
        self.assertIs(plan, finished)
        self.assertEqual([call.kwargs.get("for_check") for call in whole.call_args_list], [True, True, True])

    def test_forms_that_copy_graphs(self):
        for what in ("expert routers", "operators in front"):
            with self.subTest(what=what):
                if what == "expert routers":
                    write_experts(self.old, first=True)
                else:
                    with patch.object(tiny_file, "_Decoder", with_picture()):
                        tiny_file.write_tiny_file(self.old, prompts=(8, 4), **WIDE)
                args = "file", self.old, self.new, "--threads", 1, "--no-test", "--json", self.report
                text = cli(*args, "--prompt-lengths", 16, code=2)
                self.assertIn(what, text)
                self.assertIn("Choose from 8", text)
                self.refused_report(what)
                self.assertEqual(self.left(), [self.old.name])
                cli(*args, "--prompt-lengths", 8)
                self.signatures(self.new, [8])
                self.new.unlink()
                self.report.unlink()

    def test_bad_arguments(self):
        parser = argparse.ArgumentParser(exit_on_error=False)
        prompt_lengths.add_to(parser)
        help_text = " ".join(parser.format_help().split())
        for words in ("short question", "many calls", "memory on a phone", "not measured"):
            self.assertIn(words, help_text)
        for word in ("0", "3,0", "4,04", "", "16,", ",32", "1,,2", "-2", "a", "2.0", "257", "2147483648", "9" * 5000):
            with self.subTest(word=word), self.assertRaises(argparse.ArgumentError):
                parser.parse_args(["--prompt-lengths", word])
        with self.assertRaises(argparse.ArgumentError):
            parser.parse_args(["--prompt-lengths", "4", "--prompt-lengths", "16"])
        self.assertEqual(parser.parse_args(["--prompt-lengths", "1, 7, 128,90"]).prompt_lengths, [128, 90, 7, 1])

    def refused_report(self, reason, code=2):
        report = json.loads(self.report.read_text())
        self.assertEqual(report["exit"], code)
        self.assertFalse(report["changed"])
        self.assertIn(reason, report["why_not"])
        self.report.unlink()

    def test_attention_size(self):
        from types import SimpleNamespace

        config = SimpleNamespace(cache=65536, heads=16, conv_layers=(), layers=4, blocks=(), parts=(), parallel_attention=False)
        prompt_lengths.check([2047], config)
        for length in (2048, 4096):
            with self.assertRaisesRegex(prompt_lengths.BadLengths, "attention.*2,047"):
                prompt_lengths.check([length], config)
        config.blocks = "M-M"
        prompt_lengths.check([4096], config)

        # Four heads and four times as many slots give the same bound on a small checkpoint.
        write_original(self.folder, "llama", max_position_embeddings=262144)
        before = self.left()
        with patch.object(model, "write_graph", side_effect=AssertionError):
            text = cli("model", self.folder, self.new, "--bits", 8, "--threads", 1, "--context", 262144, "--path", "cpu",
                       "--prompt-lengths", 4096, "--json", self.report, "--no-test", code=2)
        self.assertIn("2,047", text)
        self.refused_report("2,047")
        self.assertEqual(self.left(), before)

    def test_a_length_that_nobody_asked_for(self):
        """One that does not fit is left out. The other graphs of a file and of a new model are written all the same."""
        from types import SimpleNamespace

        config = SimpleNamespace(cache=65536, heads=64, conv_layers=(), layers=4, blocks=(), parts=(), parallel_attention=False)
        old = SimpleNamespace(lengths=[128], config=config, experts=(), front=())
        added = lambda: prompt_lengths.defaults(old, {"prompt": {"prompt": "lengths"}}, [], 2048)
        self.assertEqual(added(), [128])
        config.heads = 32
        self.assertEqual(added(), [512, 128])
        config.heads, old.lengths = 64, [1024, 128, 64, 16]  # a graph that the file has already stays
        self.assertEqual(added(), old.lengths)
        config.blocks, config.cache, old.lengths = "M-M", 1 << 22, [128]  # no attention, but a mask
        self.assertEqual(added(), [128])

        write_original(self.folder, "llama", max_position_embeddings=524288)
        with patch.object(model, "write_graph", side_effect=model.Refused("Stopped here.")) as graph:
            cli("model", self.folder, self.new, "--bits", 8, "--threads", 1, "--context", 524288, "--path", "cpu", "--no-test", code=3)
        self.assertIn([128], [*graph.call_args.args, *graph.call_args.kwargs.values()])

    def test_bad_sizes(self):
        from types import SimpleNamespace

        with self.assertRaisesRegex(prompt_lengths.BadLengths, "runtime limit"):
            prompt_lengths.check([2048], SimpleNamespace(cache=1048576))
        mamba = SimpleNamespace(cache=4096, conv_layers=(0,), blocks=(), linear_heads=0, mamba_heads=8)
        with self.assertRaisesRegex(prompt_lengths.BadLengths, "Mamba"):
            prompt_lengths.check([2050], mamba)
        mamba.blocks = "M-M"
        prompt_lengths.check([4096], mamba)
        for kind, length, reason in (("llama", 516, "cache"), ("qwen3_5_text", 2050, "linear attention"), ("lfm3", 2050, "convolution")):
            write_original(self.folder, kind)
            before = self.left()
            text = cli("model", self.folder, self.new, "--bits", 8, "--context", 512 if kind == "llama" else 4096,
                       "--prompt-lengths", length, "--json", self.report, "--no-test", code=2)
            self.assertIn(reason, text)
            self.refused_report(reason)
            self.assertEqual(self.left(), before)
        tiny_file.write_tiny_file(self.old, cache=257, prompts=(32, 8))
        before = self.left()
        for args, reason in [(("258",), "256 slots"), (("16", "--in-place"), "rewrite"),
                             (("16", "--form", "tokenizer.line_ends"), "rewrite"), (("16", "--form", "text.original"), "rewrite")]:
            text = cli("file", self.old, self.new, "--json", self.report, "--prompt-lengths", *args, "--no-test", code=2)
            self.assertIn(reason, text)
            self.refused_report(reason)
            self.assertEqual(self.left(), before)


if __name__ == "__main__":
    unittest.main()
