"""Settings, parent evidence and counts before reading any weights."""
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import draft_parent, draft_settings, drafter, drafting, metadata
from fast.errors import Refused, Unusable
from tests.test_draft_kinds import arguments
from tests.test_drafter import DFLASH, DSPARK, LIBRARY, LANGUAGE


class Settings(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = SimpleNamespace(folder=self.folder)

    def test_duplicates(self):
        self.assertEqual(arguments("base", "draft", "out", "--drafts", "4", "--drafts=4").drafts, 4)
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as caught:
            arguments("base", "draft", "out", "--drafts", "2", "--drafts=4")
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("choose one count", err.getvalue())

    def test_before_plan(self):
        args = arguments("base", self.folder, "out", "--drafts", "4")
        with patch("fast.container.Container", return_value=SimpleNamespace(sections=[])), patch.object(drafting.Both, "_plan") as plan:
            for data, error, why in (
                (DSPARK | dict(block_size=3), Unusable, "--drafts 4"),
                (DFLASH | dict(block_size=4), Unusable, "--drafts 4"),
                (DSPARK | dict(prediction_tokens=True), Refused, "prediction_tokens"),
                (LIBRARY | dict(rms_norm_eps=-1), Refused, "rms_norm_eps"),
                (DSPARK | dict(attention_bias=True), Refused, "biases"),
            ):
                (self.folder / "config.json").write_text(json.dumps(data))
                with self.subTest(why=why), self.assertRaisesRegex(error, why):
                    drafting.Both(args, self.source)
            plan.assert_not_called()

    def test_early_target_and_default_horizon(self):
        args = arguments("base", self.folder, "out")
        settings = DSPARK | dict(prediction_tokens=2)
        (self.folder / "config.json").write_text(json.dumps(settings))
        with patch("fast.container.Container"), patch.object(drafting.Both, "_plan") as plan:
            with patch.object(draft_settings, "decoder_header", return_value=(False, False, (100, 50), 2)):
                with self.assertRaisesRegex(Refused, "hidden_size and vocab_size"):
                    drafting.Both(args, self.source)
            plan.assert_not_called()
            with patch.object(draft_settings, "decoder_header", return_value=(False, False, None, 2)), redirect_stdout(StringIO()) as out:
                draft_settings.preflight(args, self.folder, drafting.MOST, drafting.DRAFTS)
            self.assertIn("Requested 4 drafts with prediction_tokens=2", out.getvalue())

    def test_room_before_table(self):
        args = arguments("base", self.folder, "out", "--drafts", "4")
        (self.folder / "config.json").write_text(json.dumps(DSPARK))
        meta = metadata.LlmMetadata(jinja_prompt_template="hello").SerializeToString()
        box = SimpleNamespace(sections=[SimpleNamespace(kind=k) for k in ("HF_Tokenizer_Zlib", "LlmMetadataProto")], data=lambda s: meta)
        old = SimpleNamespace(config=LANGUAGE, container=box, section=SimpleNamespace(items={}))
        plan = SimpleNamespace(old=old, lengths=[LANGUAGE.cache], gpu_only=False)
        with patch("fast.container.Container", return_value=box), patch.object(drafting.Both, "_plan", return_value=plan), \
                patch.object(drafting.Both, "_factor") as weights, self.assertRaisesRegex(Unusable, "No room.*--no-test"):
            drafting.Both(args, self.source)
        weights.assert_not_called()

    def test_horizon(self):
        library = LIBRARY | dict(speculators_model_type="dspark", sample_from_anchor=True, markov_rank=16)
        for settings, limit in ((DSPARK, 5), (DFLASH, 5), (LIBRARY, 5), (library, 6)):
            where = settings.get("transformer_layer_config")
            span = dict(prediction_tokens=2, verified_anchor_tokens=1)
            raw = settings | (dict(transformer_layer_config=where | span) if where else span)
            s = draft_settings.read(raw, LANGUAGE)
            d = drafter.configured(s, LANGUAGE)
            self.assertEqual(d.most, limit)
            self.assertEqual(list(draft_settings.horizon(s, d, 2)), [])
            self.assertIn("prediction_tokens=2", next(draft_settings.horizon(s, d, 4)))

    def test_alias_digest_and_token_numbers(self):
        def data(a, b):
            return json.dumps(dict(model=dict(vocab={"cat": a, "dog": b}), added_tokens=[dict(content="!", id=2)])).encode()

        box = SimpleNamespace(system=dict(made_from="a/base@a", checkpoint_sha256="b"*64), data=lambda _: metadata.as_section(data(0, 1)))
        old, packed = SimpleNamespace(container=box), SimpleNamespace(kind="HF_Tokenizer_Zlib")
        settings = dict(speculators_config=dict(verifier=dict(name_or_path="another/name", sha256="b"*64)))
        for ids, status in (((0, 1), "digest match"), ((1, 0), "conflict")):
            (self.folder / "tokenizer.json").write_bytes(data(*ids))
            with redirect_stdout(StringIO()) as said:
                report = draft_parent.compare(settings, self.source, old, packed, None, False)
            self.assertEqual(report["status"], status)
            self.assertIn("another/name", said.getvalue())
            self.assertEqual(report["tokens"]["moved"], ids[0]*2)
        with redirect_stdout(StringIO()) as said:
            report = draft_parent.compare(dict(target_checkpoint_sha256="a"*64), self.source, old, packed, None, False)
        self.assertEqual(report["digests"]["target_checkpoint_sha256"], "different")
        self.assertIn("digest", said.getvalue())
