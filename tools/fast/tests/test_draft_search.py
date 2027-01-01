"""Small catalogues and settings. Nothing is read from the network."""
import http.client
import unittest
import urllib.error
from io import BytesIO
from unittest.mock import patch

from fast import draft_hub, draft_search
from fast.errors import Refused
from tests.test_drafter import DFLASH, DSPARK, LANGUAGE, LIBRARY

SECOND = LIBRARY | dict(speculators_model_type="dflash2", conv_kernel_size=2, conv_group_size=16,
                        selector_rank=256, selector_top_k=16)
MODEL = "Maker/Model3-4B"
TAG = "base_model:drafter:" + MODEL


def entry(name, downloads=10, tags=(), **kw):
    return dict(id=name, tags=list(tags), downloads=downloads, createdAt="2026-10-25T01:02:03.000Z",
                siblings=[{"rfilename": "config.json"}, {"rfilename": "model.safetensors"}]) | kw


def inspect(items, settings, asked=None):
    cards = {r["id"].lower(): draft_hub.card(r) for r in items}

    def read(card):
        if card.name not in settings:
            raise AssertionError(f"Unexpected settings request for {card.name}")
        return settings[card.name]

    with (patch.object(draft_hub, "catalogue", return_value=cards),
          patch.object(draft_hub.Card, "settings", read)):
        return draft_search.search(MODEL, "r1", LANGUAGE, asked, 4)[1]


class Catalogues(unittest.TestCase):
    def test_publisher_prefix_and_tag_without_kind(self):
        names = [MODEL + "-Fast", "Other/auto", MODEL + "-Plain"]
        rows = [entry(names[0]), entry(names[1], 500, [TAG]), entry(names[2])]
        first, second = inspect(rows, dict(zip(names, [DFLASH, DSPARK, {"model_type": "llama"}])))
        self.assertEqual((first.item.name, first.kind, first.reason), (names[0], "DFlash", ""))
        self.assertEqual((second.item.name, second.kind, second.reason), (names[1], "DSpark", ""))

    def test_fallback_from_incompatible_maker(self):
        names = [MODEL + "-DSpark", "Other/Model3-4B-DFlash", "Copy/Model3-4B-DSpark"]
        rows = [entry(names[0], tags=[TAG]), entry(names[1]), entry(names[2], 500)]
        settings = [DSPARK | dict(vocab_size=500), DFLASH | dict(target_model=MODEL), DSPARK]
        first, second, last = inspect(rows, dict(zip(names, settings)))
        self.assertEqual(first.item.name, names[1])
        self.assertTrue(first.explicit)
        self.assertFalse(second.explicit)
        self.assertIn("vocab_size", last.reason)

    def test_older_kind_from_another_maker_can_win(self):
        names = ["First/Model3-4B-DFlash", "Next/Model3-4B-DSpark", "Next/Model3-4B-DFlash"]
        rows = [entry(n, count, [TAG]) for n, count in zip(names, (100, 8, 84))]
        found = inspect(rows, dict(zip(names, [DFLASH, DSPARK, DFLASH])))
        self.assertEqual([r.item.name for r in found], names)

    def test_order_and_kind_come_from_the_reader(self):
        entries = [
            entry("Other/Model3-4B-DFlash", 90000),
            entry("Another/Model3-4B-DSpark", 5, [TAG]),
            entry("Verifier/Model3-4B-DFlash", 10),
            entry("Maker/Model3-4B-DFlash", 100),
            entry("Maker/Model3-4B-DFlash-b8", 1),
            entry("Maker/Model3-4B-DSpark", 3),
        ]
        configs = [DFLASH, DSPARK, LIBRARY | dict(speculators_config=dict(verifier=dict(name_or_path=MODEL))),
                   DFLASH, SECOND, DSPARK]
        names = [e["id"] for e in entries]
        for order in (entries, entries[::-1]):
            result = inspect(order, dict(zip(names, configs)))
            self.assertEqual([r.item.name for r in result], [names[i] for i in (5, 4, 3, 2, 1, 0)])
            self.assertEqual(result[1].kind, "DFlash 2")
            self.assertTrue(all(not r.reason for r in result))

    def test_wrong_parent_beats_a_matching_tag(self):
        name = "Maker/Model3-4B-DFlash"
        for settings in (
            dict(target_model="Maker/Model3.5-4B"),
            dict(base_model_name_or_path="Other/Model3-4B"),
            dict(speculators_config=dict(verifier=dict(name_or_path=MODEL + "-SFT"))),
            dict(target_model=MODEL + "@r2"),
            dict(target_revision="r2"),
            dict(native_model_kwargs=dict(target_model=MODEL + "0")),
        ):
            with self.subTest(settings=settings):
                row, = inspect([entry(name, tags=[TAG])], {name: DFLASH | settings})
                self.assertTrue(row.reason)

    def test_wrong_names_and_conversions_need_no_settings(self):
        for leaf in ("Model3-14B", "Model3-4B0", "Model3.5-4B", "Model4-4B", "Model3-4B-SFT", "Model3-4B-Instruct", "Model3-4B-2507"):
            row, = inspect([entry(f"Other/{leaf}-DFlash", tags=[TAG])], {})
            self.assertTrue(row.reason)
        for word in ("GGUF", "NPU2", "MLX", "NVFP4", "FP8", "W4A16"):
            row, = inspect([entry(f"Other/Model3-4B-DFlash-{word}")], {})
            self.assertIn(word, row.reason)
        for tags in ([TAG + "-Chat"], [TAG, "base_model:finetune:" + MODEL + "-Chat"]):
            row, = inspect([entry("Other/Model3-4B-DSpark", tags=tags)], {})
            self.assertIn("target", row.reason)

    def test_sizes_taps_and_count(self):
        name = "Maker/Model3-4B-DSpark"
        for settings, reason in (
            (DSPARK | dict(vocab_size=512), "vocab_size"),
            (DSPARK | dict(hidden_size=128), "hidden_size"),
            (DSPARK | dict(target_vocab_size=259), "target_vocab_size"),
            (DSPARK | dict(target_hidden_size=63), "target_hidden_size"),
            (LIBRARY | dict(num_target_layers=3), "num_target_layers"),
            (DSPARK | dict(target_layer_ids=[0, 0]), "distinct"),
            (LIBRARY | dict(aux_hidden_state_layer_ids=[3]), "layers"),
            (DSPARK | dict(target_layer_ids=[-1]), "distinct layers after the embedding"),
            (DSPARK | dict(block_size=2), "--drafts"),
            (LIBRARY | dict(speculators_model_type="eagle3"), "eagle3"),
            (SECOND | dict(selector_rank=1), "selector_rank"),
        ):
            with self.subTest(reason=reason):
                row, = inspect([entry(name)], {name: settings}, 3)
                self.assertIn(reason, row.reason)

    def test_shards_gating_and_private_settings(self):
        names = ["Maker/Model3-4B-DSpark", "Other/Model3-4B-DFlash"]
        rows = [entry(names[0], gated="manual"), entry(names[1], siblings=["config.json", "model.safetensors.index.json"])]
        with patch.object(draft_hub, "fetch", side_effect=[rows, [], [], [], [], draft_hub.Unreadable("Private."), DFLASH]):
            base, candidates = draft_search.search(MODEL, None, LANGUAGE, None, 4)
        self.assertFalse(base)
        self.assertEqual([r.item.name for r in candidates], names[::-1])
        self.assertTrue(candidates[1].item.gated)
        self.assertEqual(candidates[1].reason, "Private.")


class Reply(BytesIO):
    status = 200
    headers = {}


@patch.dict("os.environ", HF_HUB_OFFLINE="0", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
class Replies(unittest.TestCase):
    def test_bad_answers(self):
        short = Reply(b"[]")
        short.headers = {"Content-Length": "52"}
        for fault in (short, Reply(b"["), Reply(b'{"error":"x"}'), Reply(b"[null]"), Reply(b"[{}]"),
                      Reply(b"\xff"), http.client.IncompleteRead(b"[")):
            with (self.subTest(fault=fault), patch("urllib.request.urlopen", side_effect=[fault]),
                  self.assertRaisesRegex(draft_hub.SearchError, "incomplete")):
                draft_hub.catalogue(MODEL)

    def test_duplicate_settings_and_revision(self):
        card = draft_hub.card(entry("Other/auto", sha="a"*40))
        with (patch("urllib.request.urlopen", return_value=Reply(b'{"x":true,"x":1}')) as fetch,
              self.assertRaisesRegex(Refused, "two values for x")):
            card.settings()
        self.assertIn("/resolve/" + "a"*40 + "/config.json", fetch.call_args.args[0].full_url)
        self.assertGreater(fetch.call_args.kwargs["timeout"], 0)

    def test_network_messages(self):
        for code, reason in ((429, "busy"), (503, "busy"), (401, "private"), (403, "private"), (404, "private"), (0, "network")):
            error = urllib.error.HTTPError("", code, "", {}, None) if code else urllib.error.URLError("offline")
            with (self.subTest(code=code), patch("urllib.request.urlopen", side_effect=error),
                  self.assertRaisesRegex(draft_hub.SearchError, reason)):
                draft_hub.catalogue(MODEL)
