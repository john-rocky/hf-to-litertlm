"""The ledger of forms: what it chooses, and that it refuses a ledger that breaks its own rules. No model, no download."""
import argparse
import copy
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fast import forms  # noqa: E402
from fast.arguments import form_name  # noqa: E402
from fast.record import Config  # noqa: E402

EIGHT = Config(layers=2, hidden=2048, heads=16, kv_heads=2, head_dim=128, ffn=6144, vocab=1000, cache=4099, theta=5e6, norm_eps=1e-6)
TWO = Config(layers=2, hidden=1024, heads=16, kv_heads=8, head_dim=64, ffn=3072, vocab=1000, cache=4099, theta=1e6, norm_eps=1e-6)
RELEASE = {"runtime": "0.21.0", "machine": "Mac", "must_gain": ["webgpu"], "must_not_lose": ["opencl"]}
MODELS = {"few heads": {"heads_per_key_head": 2}, "many heads": {"heads_per_key_head": 8}}
ONE, PRODUCTS, ROWS, FUSED = "attention.one_operator", "attention.two_products", "attention.rows", "rotation.fused"


def line(changes, path, before, after, model="many heads", **other):
    return dict(changes=changes, timed="decode", model=model, bits=4, device="Mac M4 Max", path=path, runtime="0.21.0", before=before, after=after,
                unit="tok/s", mark="measured", recounted=True, source_kind="own_timing", source="a timing run", date="2026-12-23") | other


def entry(id_, status, evidence=(), where="decode", **applies):
    return dict(id=id_, where=where, does="something", status=status, applies=applies, why="fewer kernels", evidence=list(evidence), pitfalls=[], proofs=[])


FORMS = [
    entry(ONE, "default", [line([ONE], "webgpu", 100, 104, "few heads")], heads_per_key_head=[1, 7]),
    entry(PRODUCTS, "default", [line([PRODUCTS], "webgpu", 163.8, 201.3), line([PRODUCTS], "webgpu", 408, 300, "few heads"), line([PRODUCTS], "metal", 110, 100),
                                line([PRODUCTS], "opencl", 100, 99)], heads_per_key_head=[8, 1024]),
    entry(ONE, "default", [line([ONE], "webgpu", 3000, 3300, timed="prompt")], where="prompt"),
    entry(ROWS, "switch", [line([ROWS], "webgpu", 163.8, 202.6)], paths=["webgpu"]),
    entry("projection.split_v", "rejected", [line(["projection.split_v"], "webgpu", 5, 10, unit="ms")]),
]


def changed(at, line_at=0, **new):
    """The ledger of this test with one line of evidence changed."""
    other = copy.deepcopy(FORMS)
    other[at]["evidence"][line_at].update(new)
    return other


class Forms(unittest.TestCase):
    def test_measured_scale_powers(self):
        entry = next(e for e in forms.load()["forms"] if e["id"] == "activations.fp16")
        text = " ".join(entry["pitfalls"])
        self.assertIn("Qwen3.5-9B has 271 such rows and needs k = 17", text)
        self.assertIn("the matrix products of most models needed k = 1 or 2, those of G9v3-3B k = 5", text)
        self.assertIn("Where a product needs exactly 32 and has one scale a row, the tool raises only the small row scales", text)

    def load(self, entries, release=RELEASE, models=MODELS):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "forms.json"
            p.write_text(json.dumps(dict(release=release, models=models, forms=entries)))
            return forms.load(p)

    def refused(self, words, entries, release=RELEASE, models=MODELS):
        with self.assertRaisesRegex(forms.LedgerError, words):
            self.load(entries, release, models)

    def test_the_model_decides_between_two_defaults(self):
        ledger = self.load(FORMS)
        for config, want in ((EIGHT, "two_products"), (TWO, "one_operator")):
            form, reasons = forms.choose(config, "llama", 4, ledger=ledger)
            self.assertEqual(form, {"decode": {"attention": want}, "prompt": {"attention": "one_operator"}})
            self.assertTrue(any(want in r and "measured" in r for r in reasons))

    def test_a_name_replaces_the_default(self):
        ledger = self.load(FORMS)
        for name in (ONE, ROWS):
            form, reasons = forms.choose(EIGHT, "llama", 4, path="webgpu", switches=[name], ledger=ledger)
            self.assertEqual(form["decode"]["attention"], name.split(".")[1])
            self.assertEqual(form["prompt"]["attention"], "one_operator")
            self.assertTrue(reasons[-1].startswith(f"asked for: {name} instead of {PRODUCTS} (many heads") and "163.8 to 201.3" in reasons[-1], reasons)
        self.assertFalse([r for r in forms.choose(EIGHT, "llama", 4, switches=[PRODUCTS], ledger=ledger)[1] if r.startswith("asked for")])

    def test_a_name_for_one_place(self):
        ledger = self.load(FORMS + [entry(PRODUCTS, "switch", where="prompt")])
        for name, decode, prompt in ((PRODUCTS, PRODUCTS, PRODUCTS), ("prompt:" + PRODUCTS, ONE, PRODUCTS), ("decode:" + PRODUCTS, PRODUCTS, ONE)):
            form, reasons = forms.choose(TWO, "llama", 4, switches=[name], ledger=ledger)
            self.assertEqual([form["decode"]["attention"], form["prompt"]["attention"]], [decode.split(".")[1], prompt.split(".")[1]])
        for name, words in (("prefill:" + ROWS, "in front of the name"), ("prompt:" + ROWS, "is not a form of the prompt")):
            with self.assertRaisesRegex(forms.LedgerError, words):
                forms.choose(EIGHT, "llama", 4, switches=[name], ledger=ledger)

    def test_names_that_can_not_be_used(self):
        ledger = self.load(FORMS)
        for name, path, words in ((ROWS, "metal", "not meant"), ("projection.split_v", None, "not written any more"), ("attention.none", None, "there is no form")):
            with self.assertRaisesRegex(forms.LedgerError, words):
                forms.choose(EIGHT, "llama", 4, path=path, switches=[name], ledger=ledger)

    def test_a_model_part_needs_proofs_and_no_limits(self):
        part = entry("attention.window", "model", where="both") | {"proofs": ["weights"]}
        self.assertEqual(self.load([part])["forms"], [part])
        self.refused(r"attention\.window: leave applies empty for a model part\.$", [part | {"applies": {"bits": [4]}}])
        self.refused(r"attention\.window: list the proofs for this model part\.$", [part | {"proofs": []}])

    def test_a_model_part_is_not_chosen_or_suggested(self):
        part = entry("attention.window", "model", where="both") | {"proofs": ["weights"]}
        ledger = self.load([*FORMS, part])
        self.assertEqual(forms.choose(EIGHT, "", 4, ledger=ledger), forms.choose(EIGHT, "", 4, ledger=self.load(FORMS)))
        for name in ("attention.window", "prompt:attention.window", "decode:attention.window"):
            with self.subTest(name=name), self.assertRaisesRegex(forms.LedgerError, r"attention\.window is a model part and cannot be selected with --form\.$"):
                forms.choose(EIGHT, "", 4, switches=[name], ledger=ledger)
        with self.assertRaises(forms.LedgerError) as error:
            forms.choose(EIGHT, "", 4, switches=["attention.none"], ledger=ledger)
        self.assertNotIn(part["id"], str(error.exception))
        with self.assertRaisesRegex(forms.LedgerError, r"name one of attention\.one_operator$"):
            forms.choose(EIGHT, "", 4, ledger=self.load([FORMS[0], part]))

    def test_the_form_argument_refuses_model_parts(self):
        for name in ("attention.window", "prompt:attention.window", "decode:rotation.by_layer"):
            with self.subTest(name=name), self.assertRaisesRegex(argparse.ArgumentTypeError, r"is a model part and cannot be selected with --form\.$"):
                form_name(name)
        with self.assertRaises(argparse.ArgumentTypeError) as error:
            form_name("zzz")
        for name in ("attention.window", "rotation.by_layer"):
            self.assertNotIn(name, str(error.exception))
        self.assertEqual(form_name(ONE), ONE)

    def test_a_limit_on_the_length_of_the_cache(self):
        fused = entry(FUSED, "default", [line([FUSED], "webgpu", 100, 120)])
        written = entry("rotation.written", "switch", cache_places=[1, 2048])
        ledger = self.load([fused, written])
        for cache in (2048, 2053):
            form, _ = forms.choose(replace(EIGHT, cache=cache), "", 4, switches=["rotation.written"], ledger=ledger)
            self.assertEqual(form["decode"]["rotation"], "written")
        with self.assertRaisesRegex(forms.LedgerError, "rotation.written is only for up to 2,048 places in the cache, and this model has 4,096"):
            forms.choose(EIGHT, "", 4, switches=["rotation.written"], ledger=ledger)
        for wrong in ([2048], [0, 2048], [2048, 1], [1, None], "2048"):
            with self.subTest(wrong):
                self.refused("rotation.written: cache_places is written as", [fused, entry("rotation.written", "switch", cache_places=wrong)])
        with self.assertRaisesRegex(forms.LedgerError, "attention.two_products is only for 8 to 1,024 query heads on a key head, and this model has 2"):
            forms.choose(TWO, "", 4, switches=[PRODUCTS], ledger=self.load([FORMS[0], entry(PRODUCTS, "switch", heads_per_key_head=[8, 1024])]))
        for low, count in ((2049, 1), (2048, 0)):  # two defaults of one part may stand side by side when no cache has a length of both
            other = entry("rotation.written", "default", [line(["rotation.written"], "webgpu", 100, 120)], cache_places=[1, 2048])
            long = entry(FUSED, "default", [line([FUSED], "webgpu", 100, 120)], cache_places=[low, 1 << 20])
            self.load([other, long]) if count else self.refused("are both the default", [other, long])

    def test_a_default_without_a_gain_is_named(self):
        self.refused(f"{ONE}: a default needs a measured gain on metal", FORMS, dict(RELEASE, must_gain=["metal"]))
        self.refused(f"{ONE}: a default needs a measured gain on webgpu with 0.22.0 on a Mac", FORMS, dict(RELEASE, runtime="0.22.0"))
        for new in (dict(before=201.3, after=163.8), dict(after=164.0), dict(mark="calculated"), dict(recounted=False), dict(date="unverified"),
                    dict(model="few heads"), dict(runtime="0.20.1"), dict(changes=[ROWS]), dict(timed="prompt"), dict(device="a PC")):
            with self.subTest(new):
                self.refused(f"{PRODUCTS}: a default needs a measured gain on webgpu", changed(1, **new))

    def test_a_default_must_not_lose(self):
        self.refused(f"{PRODUCTS}: a default must not lose on opencl", changed(1, 3, after=90))
        elsewhere = changed(1, 3, after=90)
        elsewhere[1]["applies"]["paths"] = ["webgpu"]  # where it is not the default, a loss says nothing against it
        self.load(elsewhere)
        self.refused(f"{PRODUCTS}: a default must not lose on webgpu", changed(1, 1, model="many heads"))
        self.refused(f"{PRODUCTS}: a default must not lose on webgpu", changed(1, 1, model="many heads", runtime="0.21"))
        later = changed(1, 1, model="many heads", runtime="0.22.0")  # slower with a later version: the limits have to say so
        self.refused(f"{PRODUCTS}: a default must not lose on webgpu, but many heads did with 0.22.0", later)
        later[1]["applies"]["runtime"] = ["0.20.0", "0.22.0"]
        self.load(later)

    def test_two_defaults_for_the_same_model(self):
        both = copy.deepcopy(FORMS)
        both[1]["applies"]["heads_per_key_head"] = [7, 1024]
        self.refused("both the default", both)

    def test_a_default_for_one_path(self):
        """Without a name the path and the runtime of the head count. A default for another path needs its gain there."""
        fast_on_metal = line([ONE], "metal", 100, 110, runtime="0.22.0")
        two = [entry(PRODUCTS, "default", [line([PRODUCTS], "webgpu", 100, 120)], paths=["webgpu", "opencl"]), entry(ONE, "default", [fast_on_metal], paths=["metal"])]
        ledger = self.load(two)
        for path, want in ((None, "two_products"), ("webgpu", "two_products"), ("opencl", "two_products"), ("metal", "one_operator"), ("cpu", "two_products")):
            self.assertEqual(forms.choose(EIGHT, "llama", 4, path=path, ledger=ledger)[0]["decode"], {"attention": want})
        with self.assertRaisesRegex(forms.LedgerError, "no form of attention is the default for the decode on metal with 0.21.0: name one of attention.two_products"):
            forms.choose(EIGHT, "llama", 4, path="metal", ledger=self.load(two[:1]))
        self.refused(f"{ONE}: a default needs a measured gain on metal, more", [two[0], entry(ONE, "default", [line([ONE], "webgpu", 100, 120)], paths=["metal"])])

    def test_one_form_for_two_kinds_of_models(self):
        """The same form may stand twice when nothing can lie inside the limits of both; asked for by name, the entry for this model gives the reason."""
        few, metal = line([ONE], "webgpu", 100, 104, "few heads"), line([ONE], "metal", 100, 110, runtime="0.22.0")
        both = [entry(ONE, "default", [few], heads_per_key_head=[1, 7]), entry(ONE, "default", [metal], heads_per_key_head=[8, 1024], paths=["metal"]),
                entry(PRODUCTS, "default", [line([PRODUCTS], "webgpu", 163.8, 201.3)], heads_per_key_head=[8, 1024], paths=["webgpu", "opencl"])]
        ledger = self.load(both)
        for config, path, want, words in ((EIGHT, None, "two_products", "163.8"), (EIGHT, "metal", "one_operator", "100 to 110"), (TWO, "metal", "one_operator", "100 to 104")):
            form, reasons = forms.choose(config, "", 4, path=path, ledger=ledger)
            self.assertEqual(form["decode"], {"attention": want})
            self.assertIn(words, reasons[0])
        self.assertIn("100 to 104", forms.choose(TWO, "", 4, switches=[ONE], ledger=ledger)[1][0])
        self.assertIn("100 to 110", forms.choose(EIGHT, "", 4, path="metal", switches=[ONE], ledger=ledger)[1][0])

    def test_a_default_from_a_later_version(self):
        old, new = {"runtime": ["0.20.0", "0.22.0"]}, {"runtime": ["0.22.0", None]}
        two = [entry(PRODUCTS, "default", [line([PRODUCTS], "webgpu", 100, 120)], **old), entry(ONE, "default", [line([ONE], "webgpu", 100, 120, runtime="0.22.1")], **new)]
        for runtime, want in ((None, "two_products"), ("0.20.1", "two_products"), ("0.22.0", "one_operator")):
            self.assertEqual(forms.choose(EIGHT, "llama", 4, runtime=runtime, ledger=self.load(two))[0]["decode"], {"attention": want})
        self.refused(f"{ONE}: a default needs a measured gain on webgpu, more", [two[0], entry(ONE, "default", [line([ONE], "webgpu", 100, 120)], **new)])

    def test_the_reason_names_what_was_changed_with_it(self):
        both, other = line([FUSED, ONE], "webgpu", 100, 150, date="2026-12-24"), entry(ONE, "switch")
        for lines, words in (([both], f"decode: 100 to 150 tok/s, together with {ONE}; measured"), ([both, line([FUSED], "webgpu", 109, 117)], "109 to 117 tok/s; measured"),
                             ([both, line([FUSED], "webgpu", 109, 110)], f"together with {ONE}; alone 109 to 110 tok/s on many heads"),
                             ([both, line([FUSED], "metal", 100, 190)], "100 to 150 tok/s, together with"), ([both, both | {"bits": 8, "before": 90}], "90 to 150")):
            _, reasons = forms.choose(EIGHT, "llama", 8, ledger=self.load([entry(FUSED, "default", lines), other]))
            self.assertIn(words, reasons[0])

    def test_what_was_not_timed_on_a_phone(self):
        ledger = self.load(FORMS)
        self.assertEqual(forms.choose(EIGHT, "llama", 4, ledger=ledger)[1][-1], f"not timed on opencl for the prompt so far: {ONE}")
        self.assertFalse([r for r in forms.choose(EIGHT, "llama", 4, path="webgpu", ledger=ledger)[1] if "not timed" in r])
        decode_only = self.load([entry(FUSED, "default", [line([FUSED], "webgpu", 100, 120)], where="both")])
        self.assertIn(f"not timed on webgpu for the prompt so far: {FUSED}", forms.choose(EIGHT, "llama", 4, ledger=decode_only)[1])

    def test_other_faults(self):
        lacks = copy.deepcopy(FORMS)
        del lacks[0]["evidence"][0]["date"]
        self.refused("a line of evidence", lacks)
        self.refused("unknown path, unit, mark or timed", changed(1, unit="s"))
        self.refused("above zero", changed(1, before=0))
        self.refused("above zero", changed(1, before="100"))
        self.refused("above zero", changed(1, before=True))
        self.refused("the runtime of a line", changed(1, runtime="today"))
        self.refused("is written as", changed(1, date="3 weeks ago"))
        self.refused("names forms that the ledger does not have", changed(1, changes=[PRODUCTS, "cache.none"]))
        self.refused("does not know the model", FORMS, models={"few heads": MODELS["few heads"]})
        self.refused("twice", FORMS + [FORMS[3]])
        self.refused("release", FORMS, {"runtime": "0.21.0"})

    def test_a_part_that_not_every_model_has(self):
        """A model with linear attention gets the default form of it. No other model hears of it, unless somebody names it."""
        block = "linear_attention.block"
        ledger = self.load([*FORMS, entry(block, "default", [line([block], "webgpu", 300, 400, timed=place) for place in ("decode", "prompt")], where="both")])
        self.assertEqual(forms.choose(EIGHT, "", 4, ledger=ledger), forms.choose(EIGHT, "", 4, ledger=self.load(FORMS)))
        with_it = SimpleNamespace(**vars(EIGHT) | dict(linear_heads=16))
        for form in forms.choose(with_it, "", 4, ledger=ledger)[0], forms.choose(EIGHT, "", 4, switches=[block], ledger=ledger)[0]:
            self.assertEqual({parts["linear_attention"] for parts in form.values()}, {"block"})
        with self.assertRaisesRegex(forms.LedgerError, "no form of linear_attention is the default for the decode on opencl"):
            forms.choose(with_it, "", 4, path="opencl", switches=[ONE], ledger=self.load([*FORMS, entry(block, "default", [line([block], "webgpu", 300, 400)], paths=["webgpu"])]))

    def test_versions(self):
        self.assertLess(forms.version("0.21.0"), forms.version("0.22.0.dev1"))
        self.assertLess(forms.version("0.22.0.dev1"), forms.version("0.22.0"))
        self.assertTrue(forms.apart(dict(runtime=["0.20.0", "0.22.0"]), dict(runtime=["0.22.0", None])))
        self.assertFalse(forms.apart(dict(runtime=["0.20.0", None]), dict(runtime=["0.22.0", None])))
        for runtime, words in (("banana", "banana is not a version"), ("0.17.0", "need LiteRT-LM 0.20.0 or later, not 0.17.0")):
            with self.assertRaisesRegex(forms.LedgerError, words):
                forms.choose(EIGHT, "llama", 4, runtime=runtime, ledger=self.load(FORMS))
        self.assertIn("webgpu with 0.21.0, decode: 163.8 to 201.3", forms.choose(EIGHT, "llama", 4, runtime="0.20.1", ledger=self.load(FORMS))[1][0])

    def test_no_gate(self):
        config = replace(TWO, ungated=True, activation="gelu_tanh")
        form, reasons = forms.choose(config, "", 8)
        for parts in form.values():
            self.assertNotIn("feed_forward", parts)
        self.assertFalse(any(line.startswith("feed_forward.joined:") for line in reasons))
        self.assertIn("without a gate", " ".join(reasons))

    def test_gate_width(self):
        from fast import contract
        from fast.container import Source
        from fast.decoder import write_graph
        from fast.old_graph import Model

        for width in (96, 98):
            config = replace(TWO, ffn=width, cache=256)
            for path in (None, *forms.PATHS):
                with self.subTest(width=width, path=path):
                    form, reasons = forms.choose(config, "", 8, path=path)
                    self.assertEqual({parts["feed_forward"] for parts in form.values()}, {"apart" if width == 98 else "joined"})
                    if width == 98:
                        choices = [line for line in reasons if line.startswith("feed_forward.")]
                        self.assertEqual(len(choices), 1)
                        self.assertRegex(choices[0], r"^feed_forward\.apart:.*divisible by 4.*98")
                    self.assertEqual(contract.broken(Model(Source(write_graph(config, form, [8])))), [])

    def test_joined_by_name(self):
        from fast.record import ExpertConfig

        for name in ("feed_forward.joined", "prompt:feed_forward.joined", "decode:feed_forward.joined"):
            for config in (replace(TWO, ffn=98), ExpertConfig(**vars(TWO), shared_width=98)):
                with self.subTest(name=name, width=config.ffn):
                    with self.assertRaisesRegex(forms.LedgerError, r"feed_forward\.joined.*divisible by 4.*98"):
                        forms.choose(config, "", 8, switches=[name])
                    form, _ = forms.choose(config, "", 8)
                    self.assertEqual({parts["feed_forward"] for parts in form.values()}, {"apart"})
            form, _ = forms.choose(replace(TWO, ffn=96), "", 8, switches=[name])
            self.assertEqual({parts["feed_forward"] for parts in form.values()}, {"joined"})

    def test_the_ledger_of_this_folder(self):
        for config in (EIGHT, TWO):
            for bits in (4, 8):
                form, reasons = forms.choose(config, "llama", bits)
                self.assertEqual(set(form["prompt"]) - set(form["decode"]), {"end", "prompt"})
                self.assertEqual(set(form["decode"]) - set(form["prompt"]), set())
                self.assertTrue(reasons)
        dates = [x["date"] for e in forms.load()["forms"] for x in e["evidence"] if x["date"] != "unverified"]
        self.assertLessEqual(max(dates), (date.today() + timedelta(days=1)).isoformat())  # it may still be yesterday where the test runs


if __name__ == "__main__":
    unittest.main()
