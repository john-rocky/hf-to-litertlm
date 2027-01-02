"""The second file of `model`: who gets one, what is said, and that nothing there changes how `model` ends. The Hub and `draft` are replaced."""
import contextlib
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import second_file
from fast.choosing import AGAIN, SCALES, settings
from fast.errors import Refused, Unusable

LOOKS, CARD = second_file.looks_ahead, second_file.card


def row(name, own=True, reason="", kind="DFlash 2"):
    return SimpleNamespace(item=SimpleNamespace(name=name, reference=name + "@" + "a" * 40, revision="a" * 40, licence="apache-2.0", maker=name.split("/")[0]),
                           own=own, reason=reason, kind=kind, settings={"block_size": 8})


STATES = SimpleNamespace(conv_layers=(0, 1), parts=())  # a decoder whose states go back when a guess is refused runs on a GPU only


class SecondFile(unittest.TestCase):
    def setUp(self):
        place = self.enterContext(tempfile.TemporaryDirectory())
        self.a = SimpleNamespace(model="Maker/Model-3B", new=Path(place, "small.litertlm"), no_draft_file=False, threads=2, path=None, runtime=None,
                                 kv_cache=None, no_test=False, json=None, report={"test": {"checks": [{"name": "opens", "passed": True, "software": False, "opened": True}]}})
        self.a.new.write_bytes(b"1")
        self.asked = []
        self.code, self.second = 0, {"test": {"passed": True}}
        self.rows = []
        self.enterContext(patch.object(second_file, "looks_ahead", lambda model: None))
        self.enterContext(patch.object(second_file, "Container")).return_value.system = {"made_from": "Maker/Model-3B@" + "b" * 40}
        self.enterContext(patch.object(second_file.draft_auto, "language_of", return_value=(None, False)))

        def public(name, revision):
            return second_file.draft_hub.card(dict(id=name, sha=revision, private=False, gated=False, tags=["license:modified-mit"]))

        self.enterContext(patch.object(second_file, "card", side_effect=public))
        self.search = self.enterContext(patch.object(second_file.draft_search, "search", side_effect=lambda *a: (None, self.rows)))

    def parse(self, words):
        self.asked.append(words)
        self.parsed = SimpleNamespace(new=words[3], report=self.second, run=lambda b: self.code)
        return self.parsed

    def said(self):
        with redirect_stdout(StringIO()) as out:
            second_file.write(self.a, self.parse)
        return out.getvalue()

    def test_same_maker(self):
        self.rows = [row("Else/Model-3B-DSpark", own=False), row("Maker/Model-3B-DFlash2")]
        said = self.said()
        second = str(self.a.new.with_name("small-drafts.litertlm"))
        self.assertEqual(self.asked, [["draft", str(self.a.new), "Maker/Model-3B-DFlash2@" + "a" * 40, second, "--original", "Maker/Model-3B@" + "b" * 40,
                                       "--threads", "2", "--gpu"]])
        for part in ("from the same account", "licence modified-mit", second_file.OPTION, "stays as it is", "which one"):
            self.assertIn(part, said)

    def test_somebody_else(self):
        """Its licence and quality are for the reader to judge: the command is printed and nothing is fetched."""
        self.rows = [row("Else/Model-3B-DSpark", own=False, kind="DSpark"), row("Maker/Model-3B-DFlash2", reason="Too many layers.")]
        said = self.said()
        self.assertFalse(self.asked)
        self.assertIn("uv run fast.py draft", said)
        self.assertIn("Else/Model-3B-DSpark@" + "a" * 40, said)
        self.assertIn("from another account (Else), licence modified-mit", said)
        self.a.path, self.a.runtime = "metal", "0.21.0"
        self.assertIn(" --original Maker/Model-3B@" + "b" * 40 + " --path metal --runtime 0.21.0", self.said())

    def test_a_folder_is_not_looked_up(self):
        """Its settings can name a repository that nobody meant to tell. Only the command that would ask is printed."""
        self.a.model, self.rows = str(self.a.new.parent), [row("Maker/Model-3B-DFlash2")]
        asked = AssertionError("asked Hugging Face about a folder")
        for named, original in ((("Team/private", None), str(self.a.new.parent)), (None, "OWNER/MODEL")):
            with self.subTest(named=named), patch.object(second_file.draft_auto, "supplied", return_value=named), \
                    patch.object(second_file.draft_hub, "fetch", side_effect=asked), patch.object(second_file, "card", side_effect=asked):
                said = self.said()
                self.assertIn("the original is a folder, so nothing was looked for on Hugging Face", said)
                self.assertIn(f"uv run fast.py draft {self.a.new} auto --original {original}", said)
                self.assertNotIn("Team/private", said)
        self.search.assert_not_called()
        self.assertFalse(self.asked)

    def test_only_a_gpu_that_opened_the_first_file_is_asked(self):
        """A processor answers for a file that runs on both. A driver that is there and refused the first file is no GPU to test on."""
        self.rows = [row("Maker/Model-3B-DFlash2")]
        opens = dict(name="opens", passed=True, software=False)
        for check in (None, opens | dict(opened=True, software=True), opens | dict(passed=None), opens | dict(opened=False), opens | dict(opened=None)):
            with self.subTest(check=check):
                self.a.report = {"test": {"checks": [check] if check else []}}
                self.assertIn("which one", self.said())
                self.assertEqual(self.asked[-1][-1], "--no-gpu")

    def test_the_comparison_can_have_run_the_file_on_the_gpu(self):
        """The short open check leaves a large file out. The file that won the comparison has answered there all the same."""
        self.rows = [row("Maker/Model-3B-DFlash2")]
        forms = [{"form": "careful", "ran_on_gpu": True}, {"form": "row"}, {"form": "down", "ran_on_gpu": True}]
        for selected, last in (("row", "--no-gpu"), ("down", "--gpu"), ("eight", "--gpu")):
            choice = dict(selected=selected, forms=forms, eight=dict(form="eight", ran_on_gpu=True))
            self.a.report = {"test": {"checks": [dict(name="opens", passed=True, opened=None, software=None)]}, "choice": choice}
            self.assertIn("which one", self.said())
            self.assertEqual(self.asked[-1][-1], last)
        self.assertEqual(self.parsed.auto_settings, {"block_size": 8})

    def test_no_name_goes_to_another_server(self):
        self.rows = [row("Maker/Model-3B-DFlash2")]
        with patch.dict(second_file.os.environ, HF_ENDPOINT="http://127.0.0.1:8080"):
            self.assertIn("HF_ENDPOINT", self.said())
        second_file.Container.return_value.system = {"made_from": "a folder"}
        self.assertIn("not here now", self.said())
        self.search.assert_not_called()
        self.assertFalse(self.asked)

    def test_no_file_whose_replies_nobody_saw(self):
        """It would get its final name without having answered once."""
        self.rows = [row("Maker/Model-3B-DFlash2")]
        names = patch.object(second_file.draft_auto, "language_of", return_value=(STATES, False))
        opens = dict(name="opens", passed=True, software=False)
        with names:
            for check in (None, opens | dict(opened=True, software=True), opens | dict(opened=False)):
                with self.subTest(check=check):
                    self.a.report = {"test": {"checks": [check] if check else []}}
                    said = self.said()
                    self.assertIn("only a GPU can run", said)
                    self.assertIn("licence modified-mit", said)
                    self.assertRegex(said, r"uv run fast\.py draft \S+ Maker/Model-3B-DFlash2@a{40} \S+small-drafts\.litertlm .*--gpu\n")
            self.assertFalse(self.asked)
            self.a.report = {"test": {"checks": [opens | dict(opened=True)]}}
            self.assertIn("which one", self.said())
            self.assertEqual(self.asked[-1][-1], "--gpu")
        self.asked.clear()
        self.a.no_test = True
        said = self.said()
        self.assertIn("--no-test", said)
        self.assertIn("uv run fast.py draft", said)
        self.assertFalse(self.asked)

    def test_a_file_for_gpus_by_its_own_note(self):
        self.rows, self.a.report = [row("Maker/Model-3B-DFlash2")], {}
        section = SimpleNamespace(kind="TFLiteModel", items={"backend_constraint": "gpu"})
        second_file.Container.return_value.sections = [section]
        self.assertIn("only a GPU can run", self.said())
        self.assertFalse(self.asked)
        section.items["backend_constraint"] = "cpu,gpu"
        self.assertIn("which one", self.said())

    def test_revision_of_the_public_card(self):
        name = "Maker/Model-3B-DFlash2"
        self.rows = [row(name)]
        detail = dict(id=name, private=False, gated=False, sha="c" * 40)
        with patch.object(second_file, "card", CARD), patch.object(second_file.draft_hub, "fetch", return_value=detail):
            for revision in ("", "a" * 40):
                self.rows[0].item = second_file.draft_hub.card(dict(id=name, sha=revision))
                self.said()
                self.assertEqual(self.asked.pop()[2], name + "@" + detail["sha"])
            self.a.no_test = True
            self.assertIn(name + "@" + detail["sha"], self.said())
            self.a.no_test = False
            with patch.dict(detail, id="Else/Model-3B-DFlash2"):
                self.said()
                self.assertFalse(self.asked)
            detail.pop("sha")
            self.said()
            self.assertFalse(self.asked)

    def test_only_what_is_public(self):
        """The login of the person who runs this can open more than other people get."""
        self.rows = [row("Maker/Model-3B-DFlash2")]
        private = second_file.draft_hub.card(dict(id=self.rows[0].item.name, sha="a" * 40, private=True))
        with patch.object(second_file, "card", return_value=private) as asked:
            said = self.said()
        asked.assert_called_once_with("Maker/Model-3B-DFlash2", "a" * 40)
        self.assertIn("is private or asks for consent", said)
        self.assertIn("licence unknown", said)
        self.assertIn("uv run fast.py draft", said)
        self.assertFalse(self.asked)

    def test_what_the_second_file_is_good_for(self):
        self.rows = [row("Maker/Model-3B-DFlash2")]
        self.second = {"test": {"passed": True}, "range": {"acceptance": {"random_level": True}}}
        self.assertIn("no better than chance", self.said())
        self.code, self.second = 1, {"test": {"passed": None}}
        said = self.said()
        self.assertIn("small-drafts.unchecked.litertlm. No check has found a fault", said)
        self.second = {"test": {"passed": False}}
        self.assertIn("did not pass its checks and is called " + str(self.a.new.with_name("small-drafts.failed.litertlm")), self.said())

    def test_look_ahead_layer(self):
        with patch.object(second_file, "looks_ahead", lambda model: second_file.Found(model, "the look-ahead layer of the original weights")):
            self.assertIn("look-ahead layer", self.said())
        self.assertEqual(self.asked[0][2], "Maker/Model-3B@" + "b" * 40)
        self.search.assert_not_called()

    def test_names_of_the_weights(self):
        """A small original is one file without an index."""
        import json

        with tempfile.TemporaryDirectory() as place:
            place = Path(place)
            self.assertFalse(list(second_file.names(place)))
            head = json.dumps({"mtp.norm.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode()
            (place / "model.safetensors").write_bytes(len(head).to_bytes(8, "little") + head + bytes(2))
            self.assertEqual(list(second_file.names(place)), ["mtp.norm.weight"])
            (place / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "b"}}))
            self.assertEqual(list(second_file.names(place)), ["a"])

    def test_the_layer_of_the_parent(self):
        """A model trained further can name the layer in its settings and have lost it."""
        import json

        layer = {"model_type": "qwen3_5", "text_config": {"mtp_num_hidden_layers": 1}}
        with tempfile.TemporaryDirectory() as place:
            place = Path(place)
            for name in ("child", "parent"):
                (place / name).mkdir()
                (place / name / "config.json").write_text(json.dumps(layer))
            index = place / "child" / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"lm_head.weight": "x"}}))
            sha, old = "c" * 40, self.a.model + "@" + "b" * 40
            sources = {self.a.model: "child", old: "child", "Top/Parent@" + sha: "parent"}  # a name without the revision that was looked at is a fault
            found = lambda model, small: SimpleNamespace(folder=place / sources[model], licence="apache-2.0")
            tags = ["base_model:Top/Parent", "base_model:finetune:Top/Parent"]
            parent = {"id": "Top/Parent", "tags": [], "sha": sha, "private": False, "gated": False}
            answers = {f"/api/models/{self.a.model}": {"id": self.a.model, "tags": ["base_model:finetune:Evil/Other"]},  # the card of today
                       f"/api/models/{self.a.model}/revision/{'b' * 40}": {"id": self.a.model, "tags": tags}, "/api/models/Top/Parent": parent}
            with patch.object(second_file, "find_model", found), patch.object(second_file, "card", CARD), \
                    patch.object(second_file.draft_hub, "fetch", side_effect=lambda path: answers[path]) as fetch:
                layer_of = LOOKS(old)
                self.assertEqual((layer_of.drafter, layer_of.why), ("Top/Parent@" + sha, ""))
                self.assertIn("licence apache-2.0", layer_of.said)
                for change in (dict(private=True), dict(gated="manual"), dict(gated="auto"), dict(private=None)):
                    with self.subTest(change=change), patch.dict(parent, change):
                        self.assertIn("is private or asks for consent", LOOKS(old).why)
                with patch.dict(parent, sha=None):
                    self.assertIsNone(LOOKS(old))  # nobody knows which revision was looked at
                tags.append("base_model:finetune:Other/Parent")  # two parents: nobody knows whose layer fits
                self.assertIsNone(LOOKS(old))
                fetch.reset_mock()
                index.write_text(json.dumps({"weight_map": {"mtp.norm.weight": "x"}}))
                self.assertEqual(LOOKS(old).drafter, old)
                self.assertIn("licence apache-2.0", LOOKS(old).said)
                fetch.assert_not_called()
                (place / "child" / "config.json").write_text(json.dumps({"model_type": "llama"}))
                self.assertIsNone(LOOKS(old))

    def test_the_layer_of_a_folder(self):
        """A folder names the model that it was trained from, and the card of that one names a parent of its own. Neither is known to fit."""
        import json

        place = self.a.new.parent
        (place / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "_name_or_path": "Maker/Model-3B", "text_config": {"mtp_num_hidden_layers": 1}}))
        (place / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"lm_head.weight": "x"}}))
        with patch.object(second_file, "find_model", lambda model, small: SimpleNamespace(folder=place, licence="apache-2.0")), \
                patch.object(second_file.draft_hub, "fetch", side_effect=AssertionError("asked for a card")):
            self.assertIsNone(LOOKS(str(place)))
            (place / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"mtp.norm.weight": "x"}}))
            self.assertEqual(LOOKS(str(place)).drafter, str(place))

    def test_a_file_that_holds_all(self):
        """Inkling takes every weight of the language model from the file, and `draft` refuses --original for it."""
        self.rows = [row("Maker/Model-3B-DFlash2")]
        with patch.object(second_file.draft_auto, "language_of", return_value=(None, True)):
            self.said()
        self.assertNotIn("--original", self.asked[0])

    def test_a_name_with_a_dash(self):
        self.a.new, self.a.json = Path("-a.litertlm"), Path("-r.json")
        self.assertIn("./-r-drafts.json", second_file.switches(self.a))
        self.assertEqual(second_file.words(self.a, "M", "D")[1:4], ["./-a.litertlm", "D", "./-a-drafts.litertlm"])

    def test_a_folder_called_like_a_word_of_the_command(self):
        """`copy` and `auto` mean something else to `draft`."""
        place = self.a.new.parent
        self.enterContext(contextlib.chdir(place))
        for name in ("copy", "auto", "-x"):
            (place / name).mkdir()
            with patch.object(second_file, "looks_ahead", lambda model: second_file.Found(model, "the look-ahead layer of the original weights")):
                self.a.model = name
                self.said()
            self.assertEqual((self.asked[-1][2], self.asked[-1][5]), ("./" + name, "./" + name))
        for name in ("./copy", "../x", str(place / "copy"), "Maker/Model-3B@" + "b" * 40):
            self.assertEqual(second_file.words(self.a, name, name)[2], name)

    def test_choose_asks_for_one_file(self):
        """`choose` starts `model` for every trial."""
        a = SimpleNamespace(threads=2, kv_cache=None, cpu=False)
        for name in ("careful", "fit", AGAIN, next(iter(SCALES))):
            self.assertIn(second_file.OPTION, settings(a, name))

    def test_the_lines_of_the_second_part(self):
        """A script that looks for the line `written` or `result` of the first file finds no second one."""
        self.rows = [row("Maker/Model-3B-DFlash2")]

        def run(b):
            print("working", end="")
            print(" on it\n\nwritten   small-drafts.litertlm", flush=True)
            return 0

        with patch.object(self, "parse", lambda words: SimpleNamespace(new=words[3], report={"test": {"passed": True, "not_run": ["replies"]}}, run=run)):
            said = self.said()
        self.assertIn("drafts  | working on it\n\ndrafts  | written   small-drafts.litertlm\nwhich one", said)
        self.assertIn("Its replies were not checked here", said)
        self.assertFalse([x for x in said.splitlines() if x.startswith(("written", "result", "working"))])

    def test_the_last_word_is_about_the_first_file(self):
        self.a.last_word = "gpu       No GPU has run this file."
        self.assertEqual(self.said().splitlines()[-1], self.a.last_word)
        self.a.no_draft_file = True
        self.assertEqual(self.said(), "")

    def test_nothing_found(self):
        self.assertIn("no draft model that fits was found for Maker/Model-3B", self.said())
        self.assertFalse(self.asked)

    def test_not_looked_for(self):
        for change, part in ((dict(no_draft_file=True), ""), (dict(kv_cache="int8"), "8-bit cache"), (dict(path="cpu"), "timed on GPUs only")):
            with self.subTest(change=change), patch.multiple(self.a, **change):
                said = self.said()
                self.assertEqual(bool(said), bool(part))
                self.assertIn(part, said)
        self.a.json = self.a.new.with_name("report.json")
        self.a.new.with_name("report-drafts.json").write_bytes(b"1")
        self.assertIn("report-drafts.json is there already", self.said())
        self.a.json = None
        self.a.new.with_name("small-drafts.litertlm").write_bytes(b"1")
        self.assertIn("there already, and it may belong to an earlier file", self.said())
        self.search.assert_not_called()
        self.assertFalse(self.asked)

    def test_the_first_file_stays(self):
        """A refusal, a lost connection or a failed check of the second file is said, and `model` ends as it would have."""
        self.rows = [row("Maker/Model-3B-DFlash2")]
        for fault in (Refused("no form"), Unusable("no such model"), OSError("no connection")):
            with self.subTest(fault=fault), patch.object(self, "parse", side_effect=fault):
                said = self.said()
                self.assertIn(str(fault), said)
                self.assertIn("is finished and not touched", said)
        for fault in (AssertionError("a fault of the tool"), MemoryError(), IndexError("list index")):
            with self.subTest(fault=fault), patch.object(self, "parse", side_effect=fault), redirect_stderr(StringIO()) as errors:
                self.assertIn("is finished and not touched", self.said())
                self.assertIn("This is a fault of the tool", errors.getvalue())

    def test_stopped_from_outside(self):
        self.rows = [row("Maker/Model-3B-DFlash2")]

        def run(b):
            Path(second_file.beside(self.a.new)).with_name("small-drafts.unchecked.litertlm").write_bytes(b"1")
            raise KeyboardInterrupt

        made = SimpleNamespace(command="draft", new=str(second_file.beside(self.a.new)), run=run)
        with patch.object(self, "parse", return_value=made), redirect_stdout(StringIO()) as out, self.assertRaises(KeyboardInterrupt):
            second_file.write(self.a, self.parse)
        self.assertRegex(out.getvalue(), r"small\.litertlm is finished\. The second file: Stopped; .*small-drafts\.unchecked\.litertlm is written, but")

    def test_words(self):
        self.a.path, self.a.runtime, self.a.no_test, self.a.json, self.a.report = "metal", "0.21.0", True, Path("r.json"), {}
        self.assertEqual(second_file.words(self.a, "M", "D")[4:], ["--original", "M", "--path", "metal", "--runtime", "0.21.0"])
        self.assertEqual(second_file.switches(self.a), ["--threads", "2", "--json", "r-drafts.json", "--no-gpu", "--no-test"])


if __name__ == "__main__":
    unittest.main()
