"""Move only the reply lookup when a trained draft still needs vector prompts."""
import io
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from fast import decoder, drafting, embedder, media, metadata, origin, pack, places, quantize, read_hf, small_table
from fast.check_file import File
from fast.container import Container
from fast.errors import Refused
from fast.plans import plan_for
from fast.reading import numbers_of
from tests.draft_fixture import DraftCase
from tests.test_dflash2 import SMALL
from tests.test_draft_kinds import arguments
from tests.test_drafter import DFLASH, DSPARK, LANGUAGE, write_drafter
from tests.test_media import GIVEN, through
from tests.test_original import write_original
from tests.test_table_lift import make


def vectors(folder, kinds, bits, tied):
    original = read_hf.read_model(write_original(folder, "llama"), 64)
    c = replace(original.config, layers=2, prefill_input="embeddings", decode_input="embeddings",
                places=(3, 3, 2) if "picture" in kinds else ())
    through(folder / "eye.tflite", "images", [1, 4, 4, 3], [1, 7, 24])
    through(folder / "adapter.tflite", "features", [1, 7, 24], [1, 9, places.width(c)])
    through(folder / "ear.tflite", "audio", [1, 30, 160], [1, 5, places.width(c)])
    parts = folder / "parts.json"
    parts.write_text(json.dumps({k: GIVEN[k] for k in kinds}))
    helpers = media.Media(parts)
    plan = SimpleNamespace(config=c, graph=decoder.write_graph(c, "max", (16,)),
                           sections=metadata.describe(folder, c, media=helpers)[0], oldest_runtime=pack.OLDEST_RUNTIME)
    old = folder / "old.litertlm"
    with ThreadPoolExecutor(1) as pool:
        weights = dict(quantize.rounded(original.weights, bits, pool, table=bits)) | original.vectors
        if tied:
            weights["head"] = weights["embed"]
        helpers.write(old, plan, weights, None, SimpleNamespace(no_test=True, origin={}))
    return old, c


def add(old, folder, new, *options):
    report = {}
    args = arguments(old, folder, new, "--drafts", "2", "--no-test", *options)
    with redirect_stdout(io.StringIO()) as out, patch.object(small_table, "tokenize", return_value=[list(range(64))]):
        code = drafting.draft(args, report)
    if code:
        raise AssertionError(out.getvalue())
    return out.getvalue(), report


class Media(DraftCase):
    def test_together(self):
        old, c = vectors(self.work, ("picture", "sound"), 4, True)
        drafter = write_drafter(self.work / "draft", DFLASH | dict(vocab_size=c.vocab), c)
        base, one, two = (self.work / f"{name}.litertlm" for name in ("base", "one", "two"))
        plan = plan_for(old, ["input.tokens"])
        plan.write(base, origin.notes(old.name, "file", "--form", "input.tokens"))
        self.assertTrue(plan.compare(base)["same"])
        add(base, drafter, two)
        text, report = add(old, drafter, one)
        self.assertIn("Prompts keep their vectors", text)
        self.assertEqual(report["form"]["decode"]["input"], "tokens")
        self.assertTrue(one.read_bytes()[pack.PAGE:] == two.read_bytes()[pack.PAGE:])
        sections = lambda path: [(s.kind, s.items, s.begin, s.end) for s in Container(path).sections]
        self.assertEqual(sections(one), sections(two))
        graph = File(one).decoder
        table, head = [graph.place(t) for t in graph.subgraph("decode").tensors if t.name in (b"embed", b"head")]
        self.assertEqual(table, head)
        for name in graph.signatures:
            self.assertIn("embeddings" if name.startswith("prefill") else "tokens", graph.ports(name)[0])

    def test_small_scales(self):
        raw, old, new = (self.work / f"{name}.litertlm" for name in ("raw", "old", "new"))
        audio = self.work / "ear.tflite"
        through(audio, "audio", [1, 30, 160], [1, 5, 64])

        def source(**options):
            make(raw, gain=2, **options)
            box = Container(raw)
            parts = [(s.number, s.items, lambda s=s: [box.data(s)]) for s in box.sections]
            parts.append(("TFLiteModel", {"model_type": "tf_lite_audio_encoder_hw"}, lambda: [audio.read_bytes()]))
            pack.write_sections(old, parts)

        source(minimum=2.**-24)
        table = embedder.table_of(Container(old), LANGUAGE)
        drafter = write_drafter(self.work / "draft", SMALL, **{"embed_tokens.weight": numbers_of(table, 0, LANGUAGE.vocab)})
        _, report = add(old, drafter, new, "--form", "attention.two_products")
        self.assertEqual(report["form"]["decode"]["attention"], "two_products")
        self.assertEqual(File(new).processor_table.lookup_power, 10)
        old.unlink()
        source(tied=True)
        with self.assertRaisesRegex(Refused, "share a buffer") as why:
            plan_for(old, ["input.tokens"])
        with self.assertRaises(Refused) as refused:
            add(old, drafter, self.work / "bad.litertlm")
        self.assertEqual(str(refused.exception), str(why.exception))

    def test_wrong_reply_factor(self):
        old, c = vectors(self.work, ("sound",), 8, False)
        drafter = write_drafter(self.work / "draft", DSPARK | dict(vocab_size=c.vocab), c)
        new = self.work / "new.litertlm"
        original = decoder.Call.token_rows

        def wrong(call, *args, **kwargs):
            rows = original(call, *args, **kwargs)
            return call.scaled(rows, 2.) if call.decode else rows

        with patch.object(decoder.Call, "token_rows", wrong), self.assertRaisesRegex(Refused, "does not pass its own proof"):
            add(old, drafter, new)
        self.assertFalse(new.exists())
