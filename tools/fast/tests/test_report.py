"""The report for programs: the map of the weights, checked here with a few lines that know nothing about graphs, and the fields a script goes by.

    python -m unittest tests.test_report        or        python tests/test_report.py"""
import copy
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
import wrong_files  # noqa: E402
from test_file import Folder, fast  # noqa: E402
from test_inplace import OddDecoder, weights_inside  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata  # noqa: E402

from fast import attention_scores, contract  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.pack import write_sections  # noqa: E402
from fast.plans import graph_plan, plan_for  # noqa: E402
from fast.report import in_words  # noqa: E402
from fast.rewrite import kinds  # noqa: E402
from fast.weight_map import joined  # noqa: E402

OPEN = """import sys, litert_lm as lm
lm.set_min_log_severity(lm.LogSeverity.VERBOSE)
with lm.Engine(sys.argv[1], backend=lm.Backend.CPU(thread_count=2), cache_dir=":nocache") as engine, engine.create_session():
    pass"""


def faults(old, new, where):
    """What a script finds that reads the ranges of both files (bytes)."""
    take = lambda data, places: b"".join(data[at : at + count] for at, count in places)
    sha = lambda data: hashlib.sha256(data).hexdigest()
    for e in where["weights"]:
        if not sha(take(old, e["input"])) == sha(take(new, e["output"])) == e["sha256"]:
            yield f"{e['names'][0]} {e['what']}"
    for s in where["sections"]:
        if s["copied"] and take(old, [s["input"]]) != take(new, [s["output"]]):
            yield f"section {s['kind']}"
    names = {what: {n for e in where["weights"] if e["what"] == what for n in e["names"]} for what in ("numbers", "scales")}
    for e in where["weights"]:
        if e["what"] == "numbers" and e["bits"] in (4, 8) and not set(e["names"]) <= names["scales"]:
            yield f"{e['names'][0]} without scales"
    covered = joined(place for e in where["weights"] for place in e["output"])
    for s in where["sections"]:
        if s["kind"] == "TFLiteWeights" and s["output"] and not s["copied"]:
            at, end = s["output"][0], sum(s["output"])
            for a, b in [(a, b) for a, b in covered if a < end and b > at] + [(end, end)]:
                if any(new[at:a]):
                    yield f"numbers between {at} and {a} that no entry names"
                at = max(at, b)


class Map(Folder):
    def test_whole(self):
        for sizes in (dict(bits=8), dict(bits=4), dict(bits=8, vectors=True), dict(bits=4, values_like_keys=True), dict(bits=8, between="norm")):
            with self.subTest(**sizes):
                write_tiny_file(self.old, **sizes)
                code, text, report = self.write("--no-test")
                self.assertEqual((code, report["test"]), (0, "not run"), text)
                old, new, where = self.old.read_bytes(), self.new.read_bytes(), report["where"]
                self.assertEqual(list(faults(old, new, where)), [])
                named = {n for e in where["weights"] if e["what"] == "numbers" for n in e["names"]}
                self.assertEqual(len(named), report["same_weights"]["before"]["matrices"])
                self.assertFalse([c for c in where["not_carried"] if "weight" in c["name"]], where["not_carried"])
                self.new.unlink(), self.report.unlink()

    def test_a_wrong_file_is_seen(self):
        write_tiny_file(self.old)
        _, _, report = self.write("--no-test")
        old, new, where = self.old.read_bytes(), bytearray(self.new.read_bytes()), report["where"]
        for e in (where["weights"][0], where["weights"][-1]):
            at = e["output"][-1][0]
            new[at] ^= 1
            self.assertIn(f"{e['names'][0]} {e['what']}", list(faults(old, new, where)))
            new[at] ^= 1
        where = copy.deepcopy(where)
        for s in where["sections"]:
            s["copied"] = s["copied"] and s["kind"] != "TFLiteWeights"  # the matrices of so small a file may lie in the old order
        self.assertEqual(list(faults(old, new, where)), [])
        some = next(e for e in where["weights"] if e["bytes"] > 1024 and e["what"] == "numbers" and len(e["names"]) == 1)
        for what in ("numbers", "scales"):
            less = copy.deepcopy(where)
            less["weights"] = [e for e in where["weights"] if (e["names"], e["what"]) != (some["names"], what)]
            self.assertEqual(len(list(faults(old, new, less))), 1, what)


class Edited(Folder):
    def test_a_graph_that_is_only_edited(self):
        """A model with a layer that nobody knows; the scores of its prompts are cut away, and with them a matrix that only they read."""
        for inside in (False, True):
            with self.subTest(weights_inside_the_graph=inside):
                with mock.patch.object(tiny_file, "_Decoder", OddDecoder):
                    write_tiny_file(self.old, cache=64, prompts=(16, 4))
                if inside:
                    weights_inside(self.old, other := self.folder / "inside.litertlm")
                    other.replace(self.old)
                code, text, report = self.write("--no-test")
                self.assertEqual((code, report["rewrite"]), (0, "in_place"), text)
                old, new, where = self.old.read_bytes(), self.new.read_bytes(), report["where"]
                self.assertEqual(list(faults(old, new, where)), [])
                self.assertGreater(len(where["weights"]), 10)
                self.assertGreater(sum(e["what"] == "scales" for e in where["weights"]), 10)
                self.assertEqual({c["name"].split("/")[-1] for c in where["not_carried"]}, {"prompt_head"}, where["not_carried"])
                self.new.unlink(), self.report.unlink()


class Fields(Folder):
    def test_adjustable_cache(self):
        write_tiny_file(self.old, cache=4099, asked=512, prompts=(32, 8))
        code, text = fast("look", self.old)
        self.assertEqual(code, 0, text)
        self.assertIn("512 tokens by default", text)
        self.assertIn("8 to 4,096 tokens in multiples of four", text)
        self.assertNotIn("a cache of 4096", text)

    def test_rotation_limits_context(self):
        from tests.test_computed_waves import THETA

        write_tiny_file(self.old, cache=4099, theta=THETA)
        code, text = fast("look", self.old)
        self.assertEqual(code, 0, text)
        self.assertIn("context expansion in the new file ends at the last row of its rotation table", text)
        self.assertNotIn("--allow_context_length_expansion", text)

    def test_check_only_report(self):
        from test_experts import write as write_experts

        write_tiny_file(self.old, cache=128, prompts=(48, 12))
        experts = self.folder / "experts.litertlm"
        write_experts(experts, first=True)
        for path, lengths, expected in ((self.old, [32], [32]), (experts, None, None)):
            with self.subTest(path=path):
                plan = graph_plan(path, [], None, None, False, False, False, lengths, for_check=True)
                report = plan.report()
                self.assertEqual(report["graph_checks"], {"passed": None})
                self.assertEqual(report["requested_prompt_lengths"] if lengths else report["new_prompt_lengths"],
                                 expected if lengths else plan.old.lengths)
                with self.assertRaisesRegex(Refused, "has not been proved"):
                    plan.write(self.new)
                self.assertFalse(self.new.exists())

    def test_look_and_file(self):
        write_tiny_file(self.old)
        code, text = fast("look", self.old, "--json")
        look = json.loads(text)
        _, _, report = self.write("--no-test", "--form", "decode:attention.two_products")
        self.assertEqual(code, 0)
        for r in (look, report):
            self.assertEqual((r["bits"]["0.q"], r["heads_per_key_head"], r["model_type"], len(r["tool"]["sha256"])), (8, 2, "generic_model", 64))
            self.assertIn("0.21.0", r["versions"].values())
        self.assertEqual(look["form_before"]["decode"], {"projection": None, "rotation": "written", "feed_forward": None, "cache": None, "attention": None})
        self.assertEqual((look["asked_for"], report["asked_for"]), ([], ["decode:attention.two_products"]))
        self.assertEqual(report["asked_for_outside_its_limits"], ["attention.two_products"])
        self.assertIn(["webgpu", "0.21.0"], look["proven_on"]["cache.operator"])

    def test_language_matrix_with_one_block_per_row(self):
        from fast.check_file import File
        from fast.check_rounding import compare_with_original
        from fast.read_lm import read
        from test_original import run_model, write_original

        write_original(self.folder, "llama")
        code, text = run_model(self.folder, self.new, "--bits", 4, "--scales", 64, "--output-scales", 64,
                               "--context", 128, "--threads", 1, "--json", self.report)
        self.assertEqual(code, 0, text)
        result = json.loads(self.report.read_text())
        self.assertEqual(result["scale_bits"], 32)
        self.assertEqual(result["weights"]["0.q"], "4 bits, a scale a row")
        matrices = read(self.new).matrices
        for key in ("0.q", "head"):
            self.assertEqual((matrices[key].block, matrices[key].scale_bits), (0, 32))
        self.assertEqual((matrices["0.down"].block, matrices["0.down"].scale_bits), (32, 16))
        line = compare_with_original(File(self.new), self.folder, 1)
        self.assertTrue(line.passed, line)

    def test_the_new_file_has_the_forms(self):
        write_tiny_file(self.old)
        self.write("--no-test")
        _, text = fast("look", self.new, "--json")
        look = json.loads(text)
        self.assertEqual((look["changed"], look["form_before"]), (False, look["form"]))


class HiddenSlots(Folder):
    def test_what_the_new_file_does(self):
        """On a GPU the operator for a whole prompt hides slots with a number, as some old graphs do. Two products hide them whatever the scores are."""
        write_tiny_file(self.old)
        for forms, words in (([], "on a GPU the operator for a prompt has such a number, too"), (["attention.two_products"], "whatever the scores are, and is the more exact one there")):
            with self.subTest(forms=forms):
                report = plan_for(str(self.old), forms).report() | {"old_graph_hides_with": -10000.0}
                (line,) = [line for line in in_words(report) if "hidden slot" in line]
                self.assertIn(words, line)


class LibraryOnACpu(Folder):
    """On a CPU the runtime takes one of two libraries by the operators of a file, so a new form can change it, and the report says so."""

    def said(self, file, *forms, **made_for):
        facts = plan_for(str(file), forms, **made_for).report()["facts"]
        return [text for text in facts if "runs the new file with another library" in text]

    def as_gemma(self):
        c, path = Container(self.old), self.folder / "gemma.litertlm"
        notes = LlmMetadata.FromString(bytes(next(c.data(s) for s in c.sections if s.kind == "LlmMetadataProto")))
        notes.llm_model_type.gemma3.SetInParent()
        write_sections(path, [(s.number, s.items, lambda s=s: [notes.SerializeToString() if s.kind == "LlmMetadataProto" else c.data(s)]) for s in c.sections], c.system, c.version)
        return path

    def test_when_the_report_says_it(self):
        write_tiny_file(self.old)
        (text,) = self.said(self.old)
        self.assertTrue(text.endswith("--form attention.two_products writes a file that stays with the library of the old one."), text)
        self.assertIn(f"fact      {text}\n", fast("look", self.old)[1])
        _, printed, report = self.write("--no-test")
        self.assertIn(f"fact      {text}\n", printed)
        self.assertIn(text, report["facts"])
        half = self.folder / "half.litertlm"  # it has the operator already, and something else can change
        fast("file", self.old, half, "--no-test", "--form", "rotation.operator")
        self.assertFalse(plan_for(str(half)).is_fast)
        with mock.patch.object(tiny_file, "_Decoder", OddDecoder):
            write_tiny_file(odd := self.folder / "odd.litertlm", cache=64, prompts=(16, 4))
        self.assertEqual(plan_for(str(odd)).report()["rewrite"], "in_place")
        for what, file, forms, made_for, often in (
            ("a prompt still has the operator", self.old, ["decode:attention.two_products"], {}, 1),
            ("made for a CPU", self.old, [], {"path": "cpu"}, 0),
            ("made for a CPU, but with the operator in one place", self.old, ["prompt:attention.one_operator"], {"path": "cpu"}, 1),
            ("made for a GPU", self.old, [], {"path": "webgpu"}, 0),
            ("made for a runtime with one library", self.old, [], {"runtime": "0.20.0"}, 0),
            ("written with the switch", self.old, ["attention.two_products"], {}, 0),
            ("the new file", self.new, [], {}, 0),
            ("the operator was there before", half, [], {}, 0),
            ("an edit in place", odd, [], {}, 0),
            ("a Gemma", self.as_gemma(), [], {}, 0),
        ):
            with self.subTest(what=what):
                self.assertEqual(len(self.said(file, *forms, **made_for)), often)

    def test_which_computer_a_file_for_a_cpu_is_for(self):
        """The older library computes the whole cache for every token. On an x86 computer that was the slow choice, on phones it can be the fast one."""
        write_tiny_file(self.old)
        slower = "can write its replies much slower than one written without --path"
        for made_for, often in (({"path": "cpu"}, 1), ({}, 0), ({"path": "webgpu"}, 0), ({"path": "cpu", "runtime": "0.20.0"}, 0)):
            with self.subTest(**made_for):
                self.assertEqual(sum(slower in text for text in plan_for(str(self.old), **made_for).facts()), often)
        self.assertFalse(any(slower in text for text in plan_for(str(self.as_gemma()), path="cpu").facts()))
        self.assertIn(slower, fast("file", self.old, self.folder / "cpu.litertlm", "--no-test", "--path", "cpu")[1])
        fast("file", self.old, whole := self.folder / "whole.litertlm", "--no-test", "--form", "attention.one_operator")
        self.assertFalse(any(slower in text for text in plan_for(str(whole), path="cpu").facts()))
        # A low score moves the prompts to two products only where they would have the one operator: not a word of it about a file for --path cpu.
        whole_prompts = lambda c, form, switches, lengths: form["prompt"]["attention"] == "one_operator"
        with mock.patch.object(attention_scores, "candidate", whole_prompts), mock.patch.object(attention_scores, "warning", return_value="a low score"):
            self.assertIn("a low score", plan_for(str(self.old)).facts())
            told = plan_for(str(self.old), path="cpu").facts()
            self.assertNotIn("a low score", told)
            self.assertTrue(any(slower in text for text in told))
        # Without --path this one has two products everywhere too, so both files run with the same library.
        both = ["attention.two_products"]
        self.assertFalse(any(slower in text for text in plan_for(str(self.old), both, path="cpu").facts()))

    def test_made_for_a_cpu(self):
        """Two products in every graph, however many query heads share a key head. By default the prompt graphs have the one operator."""
        for kv_heads in (1, 2, 4):
            write_tiny_file(self.old, kv_heads=kv_heads)
            for made_for, everywhere in (({}, False), ({"path": "cpu"}, True)):
                with self.subTest(kv_heads=kv_heads, **made_for):
                    plan = plan_for(str(self.old), **made_for)
                    self.assertEqual({plan.form[place]["attention"] for place in ("decode", "prompt")} == {"two_products"}, everywhere)
                    self.assertEqual(contract.newer_library(plan.new), not everywhere)
            fast("file", self.old, whole := self.folder / "whole.litertlm", "--no-test", "--form", "attention.one_operator", "--form", "rotation.operator")
            for forms, attention in (((), "one_operator"), (("attention.two_products",), "two_products")):
                plan = plan_for(str(whole), forms, path="cpu")
                self.assertEqual({parts["attention"] for parts in plan.form.values()}, {attention})
                self.assertEqual(sum(f"attention.{attention} for a CPU" in text for text in plan.reasons), 1, plan.reasons)
                self.assertEqual(any(text.startswith("asked for: attention.one_operator") for text in plan.reasons), False, plan.reasons)
            file = wrong_files.File(whole)  # the same file with the older spelling of that operator
            for op in (op for g in file.model.subgraphs for op in g.operators if op.builtinOptions2 is not None and op.builtinOptions2.name == contract.ATTENTION.encode()):
                op.builtinOptions2.name = b"odml.scaled_dot_product_attention"
            whole.unlink()
            file.write(whole)
            plan = plan_for(str(whole), path="cpu")
            self.assertFalse(kinds(plan.old.model)[contract.ATTENTION])
            self.assertEqual({parts["attention"] for parts in plan.form.values()}, {"one_operator"})
            self.assertTrue(contract.newer_library(plan.old.model) and contract.newer_library(plan.new))
            whole.unlink()
            self.old.unlink()

    @unittest.skipUnless(sys.platform == "linux" and importlib.util.find_spec("litert_lm"), "the runtime is asked on Linux")
    def test_the_runtime_does_it(self):
        write_tiny_file(self.old)
        self.write("--no-test")
        fast("file", self.old, products := self.folder / "products.litertlm", "--no-test", "--form", "attention.two_products")
        fast("file", self.old, for_a_cpu := self.folder / "cpu.litertlm", "--no-test", "--path", "cpu")
        for path, newer in ((self.old, False), (self.new, True), (products, False), (for_a_cpu, False)):
            done = subprocess.run([sys.executable, "-c", OPEN, str(path)], capture_output=True, text=True)
            took = set(re.findall(r"node\(s\) with delegate \((\w+)\)", done.stderr))
            with self.subTest(file=path.name):
                self.assertTrue(took, done.stderr[-2000:])
                self.assertEqual(any("YNN" in name for name in took), newer, took)


class LengthOfTheCache(unittest.TestCase):
    def test_in_words(self):
        """4,099 and 32,771 stand for the length that an app asks for; 4,096 is the length."""
        from types import SimpleNamespace

        from fast.rewrite import Rewrite

        for cache, said in ((4096, "a full cache of 4,096 tokens"), (32771, "a full cache of the length that you open it with")):
            plan = SimpleNamespace(old=SimpleNamespace(config=SimpleNamespace(cache=cache)))
            self.assertEqual(Rewrite._full_cache(plan), said)


if __name__ == "__main__":
    unittest.main()
