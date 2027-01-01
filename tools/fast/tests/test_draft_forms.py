"""Draft models with different token tables, block sizes and graph forms."""

import unittest

from fast.check_file import File
from tests.draft_fixture import DraftCase, drafter_at, model, original_at
from tests.test_original import VOCAB, tensors


class DraftForms(DraftCase):
    def test_executor_attention_before_writing(self):
        from fast import metadata, pack
        from fast.container import Container
        from tests.draft_fixture import draft

        box = Container(self.old)
        drafter = drafter_at(self.work, "drafter")
        for policy in (2, 3, 1):
            old = self.work / f"policy{policy}.litertlm"
            parts = []
            for section in box.sections:
                data = bytes(box.data(section))
                if section.kind == "ExecutorMetadataProto":
                    meta = metadata.ExecutorMetadata.FromString(data)
                    meta.llm_executor_metadata.attention_mask_settings.attention_mask_type = policy
                    data = meta.SerializeToString()
                parts.append((section.number, section.items, lambda d=data: (d,)))
            pack.write_sections(old, parts, box.system)
            if policy == 1:
                self.write(old, drafter, "--no-test")
                continue
            for option in ("--no-test", "--no-gpu"):
                with self.subTest(policy=policy, option=option):
                    before = set(self.work.iterdir())
                    done = draft(self.work, old, drafter, self.work / "new.litertlm", option)
                    self.ended(done, 3)
                    self.assertIn("causal attention", done.stderr)
                    self.assertEqual(set(self.work.iterdir()), before)

    def test_local_attention_before_writing(self):
        from fast import drafting, metadata, pack
        from fast.container import Container
        from fast.errors import Refused
        from tests.test_draft_kinds import arguments

        box = Container(self.old)
        for global_policy, local in ((0, 2), (0, 3), (1, 2), (3, 1), (0, 1), (1, 1)):
            path = self.work / f"policy-{global_policy}-{local}.litertlm"
            parts = []
            for section in box.sections:
                data = bytes(box.data(section))
                if section.kind == "ExecutorMetadataProto":
                    meta = metadata.ExecutorMetadata.FromString(data)
                    masks = meta.llm_executor_metadata.attention_mask_settings
                    masks.attention_mask_type, masks.local_attention_mask_type = global_policy, local
                    data = meta.SerializeToString()
                parts.append((section.number, section.items, lambda d=data: (d,)))
            pack.write_sections(path, parts, box.system)
            both = drafting.Both.__new__(drafting.Both)
            both.a = arguments(path, self.work, self.work / "new.litertlm")
            with self.subTest(global_policy=global_policy, local=local):
                if max(global_policy, local) <= 1:
                    self.assertTrue(both._plan().is_fast)
                else:
                    with self.assertRaisesRegex(Refused, "causal attention"):
                        both._plan()

    def test_one_key_head(self):
        from fast import drafting, rewrite
        from tests.test_draft_kinds import arguments
        from tests.tiny_file import write_tiny_file

        raw, old = self.work / "raw.litertlm", self.work / "one.litertlm"
        write_tiny_file(raw, heads=2, kv_heads=1, hidden=64)
        rewrite.Rewrite(raw).write(old)
        for option in ((), ("--path", "webgpu")):
            with self.subTest(option=option):
                both = drafting.Both.__new__(drafting.Both)
                both.a = arguments(old, self.work, self.work / "new.litertlm", *option)
                self.assertEqual(both._plan().form["decode"]["attention"], "one_operator")

    def test_two_products_by_name_and_by_default(self):
        from fast import drafting, rewrite
        from tests.test_draft_kinds import arguments
        from tests.tiny_file import write_tiny_file

        raw = self.work / "raw.litertlm"
        write_tiny_file(raw, heads=4, kv_heads=1, hidden=64)
        for name, careful in ((None, False), ("decode:attention.two_products", True), ("attention.two_products", True), ("prompt:attention.two_products", False)):
            words = [name] if name else []
            old = self.work / f"{(name or 'default').replace(':', '_')}.litertlm"
            rewrite.Rewrite(raw, words).write(old, {"made_with": " ".join(["file", *(f"--form {x}" for x in words)])})
            for option in ((), ("--path", "metal")):
                with self.subTest(name=name, option=option):
                    both = drafting.Both.__new__(drafting.Both)
                    both.a = arguments(old, self.work, self.work / "new.litertlm", *option)
                    plan = both._plan()
                    self.assertEqual(plan.form["decode"]["attention"], "two_products")
                    self.assertEqual(plan.low_scores, careful)

    def test_low_scores_only_in_the_last_layer(self):
        from unittest.mock import patch
        import numpy as np
        from fast import rewrite
        from fast.check_limits import Limits
        from fast.check_logits import Question, Text, ask
        from fast.check_run import Program
        from tests import tiny_file
        from tests.draft_fixture import draft
        from tests.test_drafter import DFLASH, write_drafter

        far = tiny_file._far_scores

        def last(weights, sizes):
            far(weights, sizes)
            for name in ("q", "k", "in_norm"):
                a, b = "0." + name, "1." + name
                weights[a], weights[b] = weights[b], weights[a]
            for name in ("0.o", "0.down"):
                weights[name][0][:] = 0

        def faults(path, signature):
            graph = File(path).decoder
            program = Program(graph, signature)
            limits = Limits(lambda i: ("vocabulary", 199), Program(graph, "decode"))
            ask([Question(program, 0, program.count)], Text(np.full(program.count, 199)), 1, lambda *args: None, on_attention=limits.look)
            return limits.faults

        raw, rows, old = (self.work / name for name in ("raw.litertlm", "rows.litertlm", "products.litertlm"))
        with patch.object(tiny_file, "_far_scores", last):
            tiny_file.write_tiny_file(raw, hidden=64, far=-10500, far_for_all=True)
        note = {"made_with": "file --form decode:attention.rows"}
        rewrite.Rewrite(raw, ["decode:attention.rows"]).write(rows, note)
        self.assertFalse(faults(rows, "prefill_32"))
        self.assertTrue(faults(rows, "decode"))
        rewrite.Rewrite(raw, ["decode:attention.two_products"]).write(old, note)
        self.assertFalse(faults(old, "decode"))
        drafter = write_drafter(self.work / "dflash", DFLASH)
        for option in ((), ("--path", "metal")):
            new = self.work / ("pairs.litertlm" if option else "whole.litertlm")
            self.ended(draft(self.work, old, drafter, new, "--no-test", *option), 0)
            for signature in ("verify", "prefill_32"):
                with self.subTest(option=option, signature=signature):
                    self.assertFalse(faults(new, signature))

    def test_model_second_round(self):
        from unittest.mock import patch
        from fast import drafting
        from fast.container import Container
        from fast.errors import Refused
        from tests.test_draft_kinds import arguments
        from tests.test_original import run_model

        original = original_at(self.work, "language")
        old = self.work / "second.litertlm"
        with patch("fast.model.test", side_effect=[False, True]), patch("fast.model.low_scores", return_value={"faults": [{"part": "decode"}]}):
            code, said = run_model(original, old, "--bits", 8, "--threads", 1, "--context", 80, "--form", "attention.one_operator")
        self.assertEqual(code, 0, said)
        self.assertIn("again ", said)
        self.assertNotIn("two_products", Container(old).system["made_with"])
        _, report, _ = self.write(old, drafter_at(self.work, "dflash", "dflash"), "--no-test")
        self.assertEqual([report["form"][p]["attention"] for p in ("prompt", "decode")], ["one_operator", "two_products"])
        both = drafting.Both.__new__(drafting.Both)
        both.a = arguments(old, original, self.work / "wrong.litertlm", "--form", "rotation.written")
        with self.assertRaisesRegex(Refused, "not in the form"):
            both._plan()

    def test_cpu_attention_and_help(self):
        from argparse import ArgumentParser
        from fast import contract, drafting
        from fast.container import Source
        from fast.old_graph import Model
        from tests.test_draft_kinds import arguments

        old = self.build(original_at(self.work, "language"), "cpu.litertlm", "--bits", 8, "--path", "cpu", context=80)
        source = drafter_at(self.work, "dflash", "dflash")
        both = drafting.Both(arguments(old, source, self.work / "new.litertlm", "--no-test"), drafting.find_model(str(source)))
        self.assertFalse(contract.newer_library(both.plan.old.model))
        self.assertTrue(contract.newer_library(Model(Source(both.graph))))
        for place in ("prompt", "decode"):
            self.assertEqual(both.plan.form[place]["attention"], "two_products")
        parser = ArgumentParser()
        drafting.add_forms(parser)
        self.assertIn("different CPU library", " ".join(parser.format_help().split()))

    def test_far_scores_in_verify(self):
        import numpy as np
        from fast.check_limits import Limits, compare_limits
        from fast.check_logits import Question, Text, ask
        from fast.check_run import Program
        from tests.draft_fixture import command
        from tests.test_drafter import DFLASH, write_drafter
        from tests.tiny_file import write_tiny_file

        token = 199
        raw, old = self.work / "raw.litertlm", self.work / "products.litertlm"
        write_tiny_file(raw, hidden=64, far=-10500, far_for_all=True, far_tokens=[token])
        self.ended(command(self.work, "file", raw, old, "--form", "attention.two_products", "--no-test", "--threads", 1), 0)
        new, _, _ = self.write(old, write_drafter(self.work / "dflash", DFLASH), "--no-test")

        def limits(path, signature):
            graph = File(path).decoder
            program = Program(graph, signature)
            checked = Limits(lambda i: ("vocabulary", token), Program(graph, "decode"))
            text = Text(np.full(program.count, token))

            def look(question, op, causal, values, pool):
                end = int(values[op.inputs[4]].ravel()[1])
                self.assertEqual(end, 10)
                checked.look(Question(program, question.start, end - question.start), op, causal, values, pool)

            ask([Question(program, 0, program.count)], text, 1, lambda *args: None, on_attention=look)
            return checked

        before = limits(old, "prefill_32")
        after = limits(new, "verify")
        self.assertFalse(before.faults)
        self.assertTrue(after.lowest)
        result = compare_limits(before, after)
        self.assertTrue(result.passed, result.sentence)

        automatic = self.work / "automatic.litertlm"
        done = command(self.work, "file", raw, automatic, "--no-gpu", "--threads", 1)
        self.ended(done, 0)
        self.assertIn("again ", done.stdout)
        from tests.draft_fixture import draft

        paired = self.work / "paired.litertlm"
        self.ended(draft(self.work, automatic, self.work / "dflash", paired, "--no-test", "--path", "metal"), 0)
        checked = limits(paired, "verify")
        self.assertTrue(checked.lowest)
        result = compare_limits(limits(automatic, "prefill_32"), checked)
        self.assertTrue(result.passed, result.sentence)
        self.assertAlmostEqual(min(checked.lowest.values()), min(after.lowest.values()), places=5)

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        weights = tensors("llama")
        del weights["lm_head.weight"]
        original = original_at(cls.folder, "tied", weights=weights, tie_word_embeddings=True)
        cls.old = cls.folder / "tied.litertlm"
        done = model(cls.folder, original, cls.old, "--bits", 8, context=80)
        if done.returncode:
            raise RuntimeError(done.stdout + done.stderr)

    def test_tied_table_and_short_dspark_list_with_one_draft(self):
        drafter = drafter_at(self.work, "short-dspark", short=True)
        output, report, done = self.write(self.old, drafter, "--drafts", 1, "--no-test")
        self.check_results(report, done, None)
        self.assertEqual(report["drafts"]["kind"], "dspark")
        self.assertEqual(report["drafts"]["tokens_known"], 64)
        self.assertEqual(report["drafts"]["for_each_pass"], 1)
        for path in (self.old, output):
            decoder = File(path).decoder
            sub = decoder.subgraph("decode")
            table = next(t for t in sub.tensors if t.name == b"embed")
            head = next(t for t in sub.tensors if t.name == b"head")
            self.assertEqual(decoder.place(table), decoder.place(head))

    def test_dflash_with_six_drafts_uses_rows_for_metal(self):
        drafter = drafter_at(self.work, "full-dflash", "dflash")
        output, report, done = self.write(self.old, drafter, "--drafts", 6, "--path", "metal", "--no-test")
        self.check_results(report, done, None)
        self.assertEqual(report["meant_for"], {"path": "metal", "oldest_runtime": "0.21.0"})
        self.assertEqual(report["drafts"], {
            "kind": "dflash", "for_each_pass": 6, "layers": 2, "reads_layers": [1], "tokens_known": VOCAB,
            "check": "rows", "table_scale": 1.0, "head_scale": 1.0, "spread": False,
        })
        graph = File(output).decoder
        sub = graph.subgraph("verify")
        ops = [op for op in sub.operators if graph.name(op) == "odml.sdpa_transposed"]
        self.assertEqual(len(ops), 6)
        for op, slots in zip(ops, [80] * 4 + [88] * 2, strict=True):
            self.assertEqual(tuple(sub.tensors[op.inputs[0]].shape), (1, 2, 14, 16))
            self.assertEqual(tuple(sub.tensors[op.inputs[3]].shape), (1, 2, 14, slots))

    def test_replacing_drafts(self):
        import json
        from unittest.mock import patch
        from fast.check import test_report
        from fast.check_file import Line
        from tests.draft_fixture import command, draft

        drafter = drafter_at(self.work, "dflash", "dflash")
        old = self.old
        for method, path in (("pairs", "metal"), ("rows", "webgpu"), ("pairs", "metal")):
            name = self.work / f"{old.stem}-{method}.litertlm"
            self.ended(draft(self.work, old, drafter, name, "--drafts", 6, "--path", path, "--form", f"verify:attention.{method}", "--no-test"), 0)
            graph = File(name).decoder
            sub = graph.subgraph("verify")
            rows = [sub.tensors[op.inputs[0]].shape[-2] for op in sub.operators if graph.name(op) == "odml.sdpa_transposed"]
            self.assertEqual(rows, ([2, 2, 2, 1] if method == "pairs" else [14]) * 6)
            look = command(self.work, "look", name, "--json")
            self.ended(look, 0)
            self.assertEqual(json.loads(look.stdout)["drafts"]["check"], method)
            self.ended(command(self.work, "file", name, self.work / f"copy-{name.name}", "--no-test", "--threads", 1), 0)
            # Random weights cannot answer the questions. Exercise the independent file comparison.
            with patch("fast.check._answer_lines", return_value=[]), patch("fast.check_drafts.cpu_replies", return_value=Line(True, "answers")):
                report = test_report(str(old), str(name), threads=1, no_gpu=True, tell=lambda text: None)
            self.assertTrue(report["passed"], report)
            self.assertIn("numbers", [line["name"] for line in report["checks"]])
            old = name
        # Another kind in the place of these drafts, and then the comparison with the file that had them.
        name = self.work / "copied.litertlm"
        self.ended(draft(self.work, old, "copy", name, "--drafts", 3, "--no-test"), 0)
        with patch("fast.check_drafts.cpu_replies", return_value=Line(True, "answers")):
            report = test_report(str(old), str(name), threads=1, no_gpu=True, tell=lambda text: None)
        self.assertTrue(report["passed"], report)
        self.assertIn("proof", [line["name"] for line in report["checks"]])

    def test_granite_and_a_dflash_with_its_own_table_and_short_list(self):
        original = original_at(self.work, "scaled-language", "granite")
        old = self.build(original, "scaled.litertlm", "--bits", 8, context=80)
        table = tensors("granite")["model.embed_tokens.weight"]
        drafter = drafter_at(self.work, "short-dflash", "dflash", short=True, **{"embed_tokens.weight": table})
        _, report, done = self.write(old, drafter, "--no-test")
        self.check_results(report, done, None)
        self.assertEqual(report["drafts"]["kind"], "dflash")
        self.assertEqual(report["drafts"]["tokens_known"], 64)
        self.assertAlmostEqual(report["drafts"]["table_scale"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
