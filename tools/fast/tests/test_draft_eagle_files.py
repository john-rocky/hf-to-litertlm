"""Both EAGLE 3 checkpoint layouts, including a zip served in ranges."""
import io
import json
import os
import struct
import unittest
import zipfile
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import check_draft_range, copy_file, draft_hub, draft_search, eagle_weights, spread, torch_zip
from fast.check_conditions import _open
from fast.check_file import File
from fast.drafter import Checkpoint
from fast.errors import Refused
from fast.find_model import Source
from fast.rotation import OF_DRAFTS
from tests.draft_fixture import LocalDraftCase, command
from tests.test_draft_eagle import C, FLAT, SPEC, model
from tests.test_drafter import Folder, stored, write_drafter
from tests.test_original import VOCAB, tensors

BASE = replace(C, vocab=VOCAB)
AUTHOR = FLAT | dict(vocab_size=VOCAB)
LIBRARY = SPEC | {"transformer_layer_config": SPEC["transformer_layer_config"] | dict(vocab_size=VOCAB)}
FILE = torch_zip.FILE


def archive(items, extra=b""):
    def word(s):
        return b"X" + struct.pack("<I", len(s)) + s.encode()

    def number(n):
        return b"J" + struct.pack("<i", n)

    def shape(s):
        return b"(" + b"".join(map(number, s)) + b"t"

    result = io.BytesIO()
    with zipfile.ZipFile(result, "w") as z:
        records = bytearray(b"\x80\x02ccollections\nOrderedDict\n)R(" + extra)
        z.writestr("archive/byteorder", "little")
        for i, (name, x) in enumerate(items.items()):
            name = name.replace("layers.0.", "midlayer.")
            kind = {"float32": "Float", "int64": "Long", "bool": "Bool"}[x.dtype.name]
            records += word(name) + b"ctorch._utils\n_rebuild_tensor_v2\n((" + word("storage")
            records += b"ctorch\n" + kind.encode() + b"Storage\n" + word(str(i)) + word("cpu") + number(x.size) + b"tQ"
            records += number(0) + shape(x.shape) + shape([n // x.itemsize for n in x.strides])
            records += b"\x89ccollections\nOrderedDict\n)RtR"
            z.writestr("archive/data/" + str(i), x.tobytes())
        z.writestr("archive/data.pkl", records + b"u.")
    return result.getvalue()


class Reading(Folder):
    def test_ranges(self):
        items = stored(write_drafter(self.folder, AUTHOR, BASE))
        data = archive(items)
        ranges = []

        class Remote(io.BytesIO):
            def read(self, size=-1):
                ranges.append((self.tell(), size))
                return super().read(size)

        source = Source(self.folder, "maker/draft", "revision", sizes={FILE: len(data)})
        with patch.object(source, "open_weight", return_value=Remote(data)):
            check = torch_zip.checkpoint(source, model(AUTHOR, BASE), lambda _: None)
        self.addCleanup(check.temporary.cleanup)
        self.assertTrue(all(0 < n < len(data) for _, n in ranges))
        np.testing.assert_array_equal(check("0.q").rows(0, 64), items["layers.0.self_attn.q_proj.weight"])
        np.testing.assert_array_equal(check.tokens(), np.flatnonzero(items["t2d"]))

    def test_unknown_pickle_and_old_format(self):
        for data in (archive({}, b"cunknown\ncall\n)R"), archive({}, b"\x82\x01"), b"plain pickle"):
            with self.assertRaises(Refused):
                torch_zip.read_checked(lambda i, n: data[i:i+n], len(data), self.folder / FILE, model(AUTHOR, BASE))

    def test_search(self):
        name = "maker/Model-eagle3"
        card = draft_hub.Card(name, (), {"config.json", FILE}, "", 50, "", False, "")
        with patch.object(draft_hub, "catalogue", return_value={name.lower(): card}), patch.object(draft_hub.Card, "settings", return_value=AUTHOR):
            row, = draft_search.search("maker/Model", None, BASE, None, 4)[1]
        self.assertEqual((row.kind, row.reason), ("EAGLE 3", ""))


class Packed(LocalDraftCase):
    context = 96

    def test_a_norm_before_fc(self):
        """Its gains go into fc, also when the target holds its states in turned coordinates."""
        n = BASE.hidden
        for more, names, said in ((dict(norm_before_fc=True), ["input_norm.weight"], "over all three states"),
                                  (dict(fc_norm=True), [f"fc_norm.{i}.weight" for i in range(3)], "over each state")):
            with self.subTest(names=names):
                folder = write_drafter(self.work / said, LIBRARY | more, BASE)
                items = stored(folder)
                fc = items["fc.weight"] * np.concatenate([items[name] for name in names])
                check = Checkpoint(folder, model(LIBRARY | more, BASE))
                for turned in (False, True):
                    wanted = spread.spread(fc.reshape(3 * n, n), 1).reshape(fc.shape) if turned else fc
                    made = eagle_weights.rounded(check, None, 1, turned)["draft.fc"].weights.rows(0, n)
                    np.testing.assert_allclose(made, wanted, atol=1e-6)
                new, report, done = self.write(self.old, folder, "--no-test")
                self.check_results(report, done, None)
                self.assertEqual(copy_file.description(new)["drafts"]["norm_before_fc"], said)
                new.unlink()
                (self.work / "report.json").unlink()
        folder = write_drafter(self.work / "not declared", LIBRARY, BASE, **{"input_norm.weight": np.ones(3 * n, "f4")})
        self.assertRaisesRegex(Refused, "input_norm", Checkpoint, folder, model(LIBRARY, BASE))

    def test_library(self):
        table = tensors("llama")["model.embed_tokens.weight"]
        folder = write_drafter(self.work / "draft", LIBRARY, BASE, **{"embed_tokens.weight": table})
        new, report, done = self.write(self.old, folder, "--no-test")
        self.check_results(report, done, None)
        info = copy_file.description(new)["drafts"]
        self.assertEqual((info["kind"], info["bits"], info["for_each_pass"]), ("eagle3", 4, 3))
        self.assertEqual(info["reads_layers"], [2, 0, 1])
        result = check_draft_range.compare(File(new), np.arange(96), report["range"], 1)
        self.assertTrue(result.passed, result)
        result = command(self.work, "look", new, "--json")
        self.ended(result, 0)
        self.assertEqual(json.loads(result.stdout)["drafts"], info)
        if os.environ.get("EAGLE_PROBE"):
            from fast.check_opens import _probe
            probe = _probe(new, new.stat().st_size, 1)
            self.assertTrue(probe.opened and not probe.broken, probe.sentence)

    def test_rows_of_heads(self):
        """The form of verify for Metal, which also WebGPU can take."""
        folder = write_drafter(self.work / "draft", LIBRARY, BASE)
        new, report, done = self.write(self.old, folder, "--no-test", "--form", "verify:attention.rows")
        self.check_results(report, done, None)
        self.assertRegex(done.stdout, "(?m)^verify +attention in rows$")
        self.assertEqual(copy_file.description(new)["drafts"]["check"], "rows")
        done = command(self.work, "test", self.old, new, "--no-gpu", "--threads", 2)
        for name in ("proof", "graphs", "numbers", "range"):
            self.assertRegex(done.stdout, rf"(?m)^{name} +ok ")

    def test_author(self):
        items = stored(write_drafter(self.work / "original", AUTHOR, BASE))
        folder = self.work / "draft"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(AUTHOR))
        (folder / FILE).write_bytes(archive(items))
        new, report, done = self.write(self.old, folder, "--draft-bits", 8, "--no-test")
        self.check_results(report, done, None)
        self.assertEqual(report["drafts"]["bits"], 8)
        self.assertEqual(copy_file.description(new)["drafts"]["embedding"], "target")


class Long(LocalDraftCase):
    context = 2112

    def test_a_table_of_turns_in_a_finished_file(self):
        """`test` finds the draft weights by their names, and the table that turns the heads is none of them."""
        yarn = dict(rope_type="yarn", factor=8.0, original_max_position_embeddings=32, rope_theta=10000.0)
        layer = {k: v for k, v in LIBRARY["transformer_layer_config"].items() if k not in ("rope_parameters", "rope_scaling", "rope_theta")}
        folder = write_drafter(self.work / "draft", LIBRARY | {"transformer_layer_config": layer | dict(rope_theta=10000.0, rope_parameters=yarn)}, BASE)
        new, report, done = self.write(self.old, folder, "--no-test")
        self.check_results(report, done, None)
        self.assertTrue(any(t.name == OF_DRAFTS for t in _open(File(new)).signature("verify").graph.tensors))
        done = command(self.work, "test", self.old, new, "--no-gpu", "--threads", 2)
        # Random draft weights guess too little for the line "replies". What the table could break comes before it.
        for name in ("proof", "graphs", "numbers", "range"):
            self.assertRegex(done.stdout, rf"(?m)^{name} +ok ")
