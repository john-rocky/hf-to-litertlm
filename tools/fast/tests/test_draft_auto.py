"""Both forms of auto on a small file, with the Hub replaced by local data."""
import json
from argparse import ArgumentParser
from contextlib import chdir, redirect_stdout
from io import StringIO
from unittest.mock import patch

from fast import draft_auto, draft_command, draft_hub, drafting, pack
from fast.container import Container
from fast.errors import Refused, Unusable
from fast.find_model import find_model
from tests.draft_fixture import LocalDraftCase, command, drafter_at, size_and_hash
from tests.test_draft_search import MODEL, TAG, entry

DRAFT = "Other/Model3-4B-DSpark"


def args(old, *words):
    parser = ArgumentParser()
    drafting.add_draft_command(parser.add_subparsers())
    return parser.parse_args(["draft", str(old), *map(str, words), "--threads", "1"])


class Auto(LocalDraftCase):
    context = 80

    def setUp(self):
        super().setUp()
        self.new = self.work / "new.litertlm"
        self.report = self.work / "new.json"
        self.config = json.loads((self.drafter / "config.json").read_text())
        self.base = entry(MODEL, tags=["license:mit"])
        self.choice = entry(DRAFT, tags=[TAG, "license:apache-2.0"], gated="auto", sha="a"*40)
        self.words = self.enterContext(redirect_stdout(StringIO()))
        self.fetch = self.enterContext(patch.object(draft_hub, "fetch"))
        self.fetch.side_effect = [[self.choice], [self.base], [], [], [], self.config]

    def test_only_an_answer_that_says_so_is_public(self):
        """A login can open more than other people get, and an answer without the two words says nothing."""
        row = dict(id="Maker/Draft", sha="a" * 40, private=False, gated=False, cardData=dict(license="other", license_name="own", license_link="LICENSE"))
        card = draft_hub.card(row)
        self.assertTrue(card.public)
        self.assertEqual(card.licence, f"own (https://huggingface.co/Maker/Draft/blob/{'a' * 40}/LICENSE)")
        for change in (dict(private=True), dict(private=None), dict(gated="auto"), dict(gated="manual"), dict(gated=True), dict(gated=None)):
            self.assertFalse(draft_hub.card(row | change).public, change)

    def test_a_gpu_that_refused_is_no_gpu_to_test_on(self):
        opens = dict(name="opens", passed=True, software=False, opened=True)
        self.assertTrue(draft_command.opened_on_gpu([opens]))
        for change in (dict(opened=False), dict(opened=None), dict(software=True), dict(passed=None)):
            self.assertFalse(draft_command.opened_on_gpu([opens | change]), change)
        self.assertTrue(draft_command.opened_on_gpu([dict(name="answers", passed=True, gpu=True)]))

    def test_listing_from_renewed_file(self):
        old = self.work / "old file.litertlm"
        box = Container(self.old)
        parts = [(s.number, s.items, lambda s=s: [box.data(s)]) for s in box.sections]
        pack.write_sections(old, parts, box.system | dict(old_made_from=MODEL + "@commit"))
        own = entry(MODEL + "-DFlash", downloads=1)
        self.fetch.side_effect = [[self.choice], [self.base, own], [], [own], [self.choice],
                                  self.config, self.config | dict(num_target_layers=500)]
        with (chdir(self.work), patch.object(drafting, "find_model") as download,
              patch.object(drafting, "check_names") as output):
            before = list(self.work.iterdir())
            self.assertEqual(drafting.run(args(old.name, "auto")), 0)
            self.assertEqual(list(self.work.iterdir()), before)
            output.assert_not_called()
            download.assert_not_called()
        lines = self.words.getvalue().splitlines()
        self.assertIn(MODEL, lines[0])
        for part in (DRAFT, "DSpark", "third party", "10 downloads", "2026-10-25", "gated",
                     "licence apache-2.0", "differs from mit", "Accepted"):
            self.assertIn(part, lines[1])
        self.assertIn("same maker", lines[2])
        self.assertIn("num_target_layers", lines[2])
        self.assertEqual(lines[-1], f"uv run fast.py draft 'old file.litertlm' {DRAFT}@" + "a"*40 + " NEW.litertlm")
        self.assertEqual(len(lines), 4)
        self.assertEqual(self.fetch.call_count, 7)

    def test_automatic_write_runs_the_normal_checks(self):
        def local(name, **options):
            source = find_model(str(self.original if name == MODEL else self.drafter), **options)
            source.name, _, source.revision = name.partition("@")
            return source

        a = args(self.old, "auto", self.new, "--original", MODEL, "--json", self.report, "--no-test")
        with patch.object(drafting, "find_model", side_effect=local) as download:
            self.assertEqual(drafting.run(a), 0)
        self.assertEqual(download.call_args_list[0].args[0], DRAFT + "@" + "a"*40)
        first = self.words.getvalue().splitlines()[0]
        for word in ("Third party", "no compatible draft", DRAFT, "apache-2.0", "gated"):
            self.assertIn(word, first)
        result = json.loads(self.report.read_text())
        self.assertFalse(result["search"]["same_maker"])
        self.assertEqual(result["drafter"]["name"], DRAFT)
        self.assertEqual(Container(self.new).system["drafter"], DRAFT + "@" + "a"*40)
        self.assertEqual(result["drafts"]["kind"], "dspark")
        self.assertEqual([x["name"] for x in result["test"]["checks"] if x["passed"]], ["graphs", "numbers"])

    def test_file_name_and_original(self):
        a = args(self.old, "auto")
        with self.assertRaisesRegex(Unusable, "--original OWNER/MODEL"):
            drafting.run(a)
        self.fetch.assert_not_called()
        for key, value in (("made_from", MODEL + "@r1"), ("made_with", "file --original " + MODEL + "@r1")):
            box = Container(self.old)
            box.system.update({key: value})
            self.assertEqual(draft_auto.original(a, box), (MODEL, "r1"))
            with self.assertRaisesRegex(Refused, "disagrees"):
                draft_auto.original(args(self.old, "auto", "--original", MODEL + "-SFT"), box)

    def test_listing_without_a_match(self):
        self.fetch.side_effect = [[], [self.base], [], [], []]
        self.assertEqual(drafting.run(args(self.old, "auto", "--original", MODEL)), 0)
        lines = self.words.getvalue().splitlines()
        self.assertIn("No compatible draft", lines[-2])
        self.assertIn("DRAFTER NEW.litertlm", lines[-1])

    def test_listing_from_an_original_folder(self):
        folder = self.work / "source"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"_name_or_path": MODEL}))
        a = args(self.old, "auto", "--original", folder)
        self.assertEqual(draft_auto.original(a, Container(self.old)), (MODEL, None))
        self.assertEqual(drafting.run(a), 0)
        self.assertIn("--original " + str(folder), self.words.getvalue().splitlines()[-1])

    def test_report_must_belong_to_old(self):
        old = self.work / "language.litertlm"
        old.write_bytes(self.old_bytes)
        a = args(old, "auto")
        doc = dict(input=dict(name=MODEL, revision="commit"), output=size_and_hash(old))
        report = old.with_suffix(".json")
        report.write_text(json.dumps(doc))
        self.assertEqual(draft_auto.original(a, Container(old)), (MODEL, "commit"))
        doc["output"]["sha256"] = "0"*64
        report.write_text(json.dumps(doc))
        with self.assertRaisesRegex(Unusable, "--original"):
            draft_auto.original(args(old, "auto"), Container(old))

    def test_without_network(self):
        done = command(self.work, "draft", self.old, "auto", "--original", MODEL, "--threads", "1")
        self.ended(done, 2)
        self.assertIn("HF_HUB_OFFLINE", done.stderr)
        self.assertIn(f"uv run fast.py draft {self.old} DRAFTER NEW.litertlm --original {MODEL}", done.stderr)

    def test_failure_and_no_match_leave_no_output(self):
        a = args(self.old, "auto", self.new, "--original", MODEL)
        for failure in ("busy", "private", "incomplete"):
            self.fetch.side_effect = draft_hub.SearchError(failure)
            with self.assertRaisesRegex(Unusable, failure + r"\nuv run fast.py draft .* DRAFTER "):
                drafting.run(a)
        self.fetch.side_effect = [[], [self.base], [], [], []]
        with self.assertRaisesRegex(Refused, "No compatible draft"):
            drafting.run(a)
        self.assertFalse(self.new.exists())

    def test_listing_and_missing_output(self):
        for words in (("copy",), ("owner/auto",), ("./auto",), ("auto", "--json", self.report)):
            with self.subTest(words=words), self.assertRaisesRegex(Unusable, "NEW"):
                drafting.run(args(self.old, *words))
        self.fetch.assert_not_called()
        self.assertFalse(self.report.exists())

    def test_explicit_auto_does_not_search(self):
        for name in ("./auto", "owner/auto", "owner/auto@commit"):
            with (self.subTest(name=name), patch.object(drafting, "find_model", side_effect=Unusable("explicit")) as find,
                  self.assertRaisesRegex(Unusable, "explicit")):
                drafting.run(args(self.old, name, self.new))
            self.assertEqual(find.call_args.args[0], name)
            self.fetch.assert_not_called()

    def test_recheck_before_weights(self):
        changed = drafter_at(self.work, "changed", "dflash")
        with (patch.object(drafting, "find_model", return_value=find_model(str(changed))),
              patch.object(drafting.Both, "_factor") as weights, self.assertRaisesRegex(Refused, "settings changed")):
            drafting.run(args(self.old, "auto", self.new, "--original", MODEL))
        weights.assert_not_called()
        self.assertFalse(self.new.exists())

    def test_conflicting_token_ids_stop_auto_before_weights(self):
        folder = drafter_at(self.work, "moved")
        tokens = json.loads((self.original / "tokenizer.json").read_text())
        words = tokens["model"]["vocab"]
        words["word0"], words["word1"] = words["word1"], words["word0"]
        (folder / "tokenizer.json").write_text(json.dumps(tokens))
        with (patch.object(drafting, "find_model", return_value=find_model(str(folder))),
              patch.object(drafting.Both, "_factor") as weights, self.assertRaisesRegex(Refused, "tokenizer")):
            drafting.run(args(self.old, "auto", self.new, "--original", MODEL))
        weights.assert_not_called()
        self.assertFalse(self.new.exists())
