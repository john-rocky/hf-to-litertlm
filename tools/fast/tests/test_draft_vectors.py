"""Move a text embedder into the language graphs and check the result in LiteRT-LM."""
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tests.test_draft_kinds import arguments
from tests.test_drafter import DFLASH, Folder, write_drafter
from tests.test_tied_table import WEIGHTS, packed_weights, tied, tiny_file

from fast import check_draft_source, check_drafts, drafting, read_lm
from fast.check_file import File
from fast.container import Container
from fast.errors import Refused, Unusable
from fast.hand_out import EMBEDDER, no_vectors
from fast.rewrite import Rewrite


def predictable(*args):
    """Keep the sign of the first column through both models. Only the wrong mask has a negative sign."""
    weights = WEIGHTS(*args)
    weights["embed"][0][:, 0] = 127
    weights["embed"][0][8, 0] = -127
    weights["head"][0][:] = 0
    weights["head"][0][65, 0] = 7
    for name, pair in weights.items():
        if "." in name and isinstance(pair, tuple):
            pair[1][:] *= .01
    return weights


class Inputs(Folder):
    def setUp(self):
        super().setUp()
        self.old = self.folder / "vectors.litertlm"
        self.new = self.folder / "tokens.litertlm"

    def write(self, drafter, *options, status=0):
        report = {}
        with redirect_stdout(io.StringIO()) as out:
            code = drafting.draft(arguments(self.old, drafter, self.new, *options), report)
        self.assertEqual(code, status, out.getvalue())
        return out.getvalue(), report

    def test_mask_and_cpu_replies(self):
        with patch.object(tiny_file, "_random_weights", predictable):
            tiny_file.write_tiny_file(self.old, hidden=64, vectors=True, bits=4)
        residuals = {f"layers.{i}.{name}.weight": np.zeros((64, width), "<f4") for i in range(2)
                     for name, width in (("self_attn.o_proj", 64), ("mlp.down_proj", 96))}
        folder = write_drafter(self.folder / "draft", DFLASH, **residuals)
        settings = DFLASH | dict(dflash_config=dict(target_layer_ids=[1]))
        (folder / "config.json").write_text(json.dumps(settings))
        ask = check_drafts.ask
        before, why, _ = ask(self.old, "cpu", 1, "off")
        self.assertIsNone(why)
        seen = []

        def replies(path, backend, threads, mode):
            result = ask(path, backend, threads, mode)
            self.assertIsNone(result[1])
            seen.append(mode)
            for old, new in zip(before, result[0], strict=True):
                for key in ("text", "tokens", "stop"):
                    self.assertEqual(old[key], new[key])
            return result

        with patch.object(check_drafts, "ask", replies):
            text, report = self.write(folder, "--mask-token", "8", "--no-gpu", status=1)
            self.assertIn("1 token per speculative pass", text)
            self.assertIn("Too few tokens per pass", text)
            self.assertIn("mask_token_id", report["test"]["checks"][-1]["sentence"])
            self.assertTrue(report["output"]["path"].endswith(".failed.litertlm"))
            text, report = self.write(folder, "--mask-token", "7", "--no-gpu")
            self.assertIn("Using mask_token_id 7", text)
            self.assertIn("MiB of extra GPU memory", text)
            self.assertEqual(report["drafts"]["mask_token_id"], 7)
        self.assertEqual(seen, ["off", "on"] * 2)
        self.assertIn("--mask-token 7", Container(self.new).system["made_with"])
        new = File(self.new)
        self.assertEqual(sum(g.model_type.lower() == EMBEDDER for g in new.helpers), 1)
        for name in new.decoder.signatures:
            ports, _ = new.decoder.ports(name)
            self.assertIn("tokens", ports)
            self.assertNotIn("embeddings", ports)
        # A wrong code must also fail the independent check against the original helper.
        layer = new.decoder.subgraph("decode")
        table = next(t for t in layer.tensors if t.name == b"embed")
        old, language = File(self.old), read_lm.read(self.old)
        q = table.quantization
        for obj, field, value, why in (
            (q, "quantizedDimension", 1, "wrong scale axis"),
            (q, "zeroPoint", np.ones_like(q.scale, dtype="<i8"), "wrong zero points"),
            (q, "scale", q.scale * 2, "embed scales differ"),
            (table, "shape", table.shape[::-1], "embed changed shape"),
        ):
            with self.subTest(field), patch.object(obj, field, value), self.assertRaisesRegex(Refused, why):
                check_draft_source.compare_weights(old, new, language)
        codes = new.decoder.stored(table)
        offset = codes.ctypes.data - new.bytes.ctypes.data + codes.size - 1
        with self.new.open("r+b") as f:
            f.seek(offset)
            f.write(bytes([codes[-1] ^ 1]))
        with self.assertRaisesRegex(Refused, "embed codes differ"):
            check_draft_source.compare_weights(File(self.old), File(self.new), read_lm.read(self.old))

    def test_inline_shared_table(self):
        def shared(*args):
            weights = WEIGHTS(*args)
            return weights | {"embed": weights["head"]}

        with patch.object(tiny_file, "_random_weights", shared), packed_weights(inline=True):
            tiny_file.write_tiny_file(self.old, vectors=True, bits=4)
        self.check_shared_table()

    def test_head_stored_with_the_embedder(self):
        with tied(), packed_weights(deduplicate=True):
            tiny_file.write_tiny_file(self.old, vectors=True)
        self.assertEqual(read_lm.read(self.old).matrices["head"].section.model_type, EMBEDDER)
        self.check_shared_table()

    def check_shared_table(self):
        text, report = self.write("copy", "--no-test")
        self.assertIn("no extra table memory", text)
        # The runtime still requires a small zero-output graph. No original table may remain here.
        box = Container(self.new)
        helper, = [s for s in box.sections if s.model_type == EMBEDDER]
        self.assertEqual(helper.kind, "TFLiteModel")
        self.assertEqual(bytes(box.data(helper)), no_vectors(report["drafts"]["for_each_pass"]))
        graph = File(self.new).decoder
        places = [graph.place(t) for t in graph.subgraph("decode").tensors if t.name in (b"embed", b"head")]
        self.assertEqual(len(places), 2)
        self.assertEqual(places[0], places[1])

    def test_shared_codes_with_incompatible_scales(self):
        for change in (dict(scale_row=-1), dict(other_blocks=True)):
            with self.subTest(**change), tied(**change), packed_weights(deduplicate=True):
                tiny_file.write_tiny_file(self.old, vectors=True)
                with self.assertRaisesRegex(Refused, "share a storage address but differ in layout or scales"):
                    self.write("copy", "--no-test")
                self.assertFalse(self.new.exists())

    def test_bad_lookup_or_scale(self):
        lookup = tiny_file._Graph.look_up

        def doubles(g, *args):
            return g.mul(lookup(g, *args), g.floats([2], [1]))

        with patch.object(tiny_file._Graph, "look_up", doubles):
            tiny_file.write_tiny_file(self.old, vectors=True)
        with self.assertRaisesRegex(Refused, "does more"):
            self.write("copy", "--no-test")
        with tied(tiny_row=11):
            tiny_file.write_tiny_file(self.old, vectors=True)
        with self.assertRaisesRegex(Refused, r"2\^-14"):
            self.write("copy", "--no-test")
        with self.assertRaisesRegex(Unusable, "Omit --mask-token"):
            self.write("copy", "--mask-token", "0")
        self.assertFalse(self.new.exists())

    def test_four_bit_table_and_stored_rotation(self):
        def four_bit(*args):
            weights = WEIGHTS(*args)
            weights["embed"] = WEIGHTS(args[0], 4, np.random.default_rng(42))["head"]
            return weights

        def tables(call, width, base):
            g = call.g
            row = np.float32(base ** (-2 * np.arange(width // 2) / width))
            angle = np.outer(np.arange(call.s["cache"]), np.tile(row, 2))
            for f in (np.cos, np.sin):
                table = g.floats(f(angle), angle.shape)
                found = g.add(tiny_file.OP.GATHER, [table, call.positions], [call.t, width], options="GatherOptions")
                yield g.reshape(found, 1, call.t, width)

        matrix = tiny_file._Graph.matrix

        def unnamed(g, name):
            i = matrix(g, name)
            g.sub.tensors[i].name = f"tensor_{i}"
            return i

        with (patch.object(tiny_file, "_random_weights", four_bit), patch.object(tiny_file._Decoder, "waves", tables),
              patch.object(tiny_file._Graph, "matrix", unnamed)):
            tiny_file.write_tiny_file(self.old, vectors=True, bits=4)
        self.assertTrue(read_lm.read(self.old).config.tables)
        text, _ = self.write("copy", "--no-test")
        self.assertIn("Compared 23 language weights", text)

    def test_vector_prompts_for_media(self):
        builder = tiny_file.litertlm_builder.LitertLmFileBuilder
        add = builder.add_llm_metadata
        for flag in ("image_enabled", "audio_enabled"):
            def media(self, path):
                p = Path(path)
                p.write_text(p.read_text().replace("generic_model {}", f"generic_model {{ {flag}: true }}"))
                return add(self, path)

            with self.subTest(flag), patch.object(builder, "add_llm_metadata", media):
                tiny_file.write_tiny_file(self.old, vectors=True, hidden=64)
                with self.assertRaisesRegex(Refused, "need vector prompts"):
                    self.write("copy", "--no-test")
                self.assertFalse(self.new.exists())
        # A supported media file already takes tokens for replies. Its prompt embedder must survive byte for byte.
        mixed = self.folder / "media.litertlm"
        Rewrite(self.old, ["input.tokens"]).write(mixed)
        self.old = mixed
        text, _ = self.write(write_drafter(self.folder / "draft", DFLASH), "--no-test")
        self.assertNotIn("extra GPU memory", text)
        decoder = File(self.new).decoder
        for name in decoder.signatures:
            self.assertIn("embeddings" if name.startswith("prefill") else "tokens", decoder.ports(name)[0])
