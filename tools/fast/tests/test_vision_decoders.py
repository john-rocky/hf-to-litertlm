"""Check both checkpoint readers and the logits after writing and reopening each decoder."""
from argparse import Namespace
from dataclasses import replace

import numpy as np

from fast import check_checkpoint, check_rounding, contract, docling_graph, minicpm_eye, minicpm_graph, phi3_eye, pixtral, read_hf, read_lm
from fast import metadata
from fast.check_file import File
from fast.check_model import AgainstTheOriginal
from fast.container import Source
from fast.old_graph import Model
from fast.errors import Refused, Unusable
from tests.test_docling_pictures import read
from tests.test_granite import execute
from tests.test_original import Folder, run_model
from tests.vision_decoders import MINI, PHI, checkpoint, logits, published, sparse, write


class VisionDecoders(Folder):
    def test_published(self):
        for name, kind in zip(MINI+PHI, ("llama", "qwen2", "phi3", "phi3")):
            with self.subTest(name=name):
                folder = self.folder/name
                folder.mkdir()
                sparse(folder, name)
                original = read_hf.read_model(folder)
                outer = read(folder, "config")
                self.assertEqual(original.kind, kind)
                self.assertEqual(check_checkpoint.decoder(outer)["model_type"], kind)
                found, extra, _, _, tied = check_rounding._original(folder)
                self.assertFalse(extra or tied)
                c = original.config
                self.assertEqual(found[0, "q k v" if name in PHI else "q"].data.shape,
                                 ((c.heads + (2*c.kv_heads if name in PHI else 0))*c.head_dim, c.hidden))
                if kind == "llama":
                    self.assertEqual((c.head_dim, c.rope_gain), (128, 1.))
                options = Namespace(picture_forms=frozenset(), picture_bits=8, automatic_cells=True, picture_cells=(196,))
                eye = phi3_eye if name in PHI else minicpm_eye
                v = eye.settings(folder, c, options, outer)
                weights = pixtral.Weights(v, read_hf.read_tensors(folder))
                if name in MINI:
                    self.assertEqual((v.layers, v.queries, v.cells), (27, 64, 64))
                else:
                    self.assertEqual((v.layers, v.depth, v.cells), (23, 24, 144))
                    self.assertEqual(v.grid, (2, 2) if name == PHI[0] else (4, 3))
                    self.assertEqual(v.slots, 757 if name == PHI[0] else 1933)
                    self.assertLess(v.slots, c.cache)
                    graph = docling_graph.build(v, weights, {})
                    self.assertLessEqual(minicpm_graph.statistics(graph.model.schema)[0]["largest_bytes"], 256 << 20)
                    outputs = (graph.shapes[i] for op in graph.sub.operators for i in op.outputs)
                    self.assertLessEqual(max(map(contract.batch_width, outputs)), contract.WIDEST//2)
                    model = Model(Source(graph.model.serialize()))
                    faults = contract.gpu_inputs([(model, "picture ")])
                    self.assertEqual([f for f in faults if f.effect in (contract.REFUSED, contract.WRONG)], [])
                    self.assertRaises(Unusable, read_hf.read_settings, folder, 8192)

    def test_stops(self):
        for name in MINI+PHI:
            with self.subTest(name=name):
                c, _ = checkpoint(self.folder, name)
                vocab = read(self.folder, "tokenizer")["model"]["vocab"]
                if name in MINI:
                    # Neither the template nor the settings supply the second terminator.
                    write(self.folder, "config", c | dict(eos_token_id=vocab["<|im_end|>"]))
                    expected = ["<|im_end|>", "</s>" if name == MINI[0] else "<|endoftext|>"]
                else:
                    expected = ["</s>", "<|end|>", "<|endoftext|>"]
                sections, _, _ = metadata.describe(self.folder, read_hf.read_settings(self.folder)[2])
                meta = metadata.LlmMetadata.FromString(sections[0][2])
                ids = [i for stop in meta.stop_tokens for i in stop.token_ids.ids]
                self.assertCountEqual(ids, [vocab[word] for word in expected])

    def test_phi_defaults(self):
        for name in PHI:
            outer = published(self.folder, name)
            with self.subTest(name=name, setting="window"):
                write(self.folder, "config", dict(outer, sliding_window=256, use_sliding_window=False))
                self.assertRaisesRegex(Unusable, "256 positions", read_hf.read_settings, self.folder, 1024)
                self.assertEqual(read_hf.read_settings(self.folder, 256)[2].cache, 256)
            with self.subTest(name=name, setting="heads"):
                write(self.folder, "config", dict(outer, num_key_value_heads=None))
                c = read_hf.read_settings(self.folder)[2]
                self.assertEqual(c.kv_heads, c.heads)

    def test_settings(self):
        for name in MINI+PHI:
            outer = published(self.folder, name)
            cases = [dict(unknown_decoder="other"), dict(scale_emb=2), dict(head_dim=0), dict(num_key_value_heads=False)]
            if name in MINI:
                cases.extend([dict(version=3), dict(text_model_type="qwen3"), dict(batch_3d_resampler=True)])
            else:
                cases.extend([dict(partial_rotary_factor=.5), dict(head_dim=128), dict(auto_map={"AutoConfig": "other"})])
            if rope := outer.get("rope_scaling"):
                changes = [dict(long_factor=[]), dict(short_factor=[0]*len(rope["short_factor"])), dict(unknown=0)]
                changes += [dict(factor=-1)] if name in MINI else [dict(type="yarn"), dict(factor=2.)]
                cases.extend(dict(rope_scaling=rope | change) for change in changes)
            for change in cases:
                write(self.folder, "config", outer | change)
                with self.subTest(name=name, change=change), self.assertRaises(Refused):
                    read_hf.read_settings(self.folder)

    def build(self, name):
        c, w = checkpoint(self.folder, name)
        out = self.folder/"new.litertlm"
        code, log = run_model(self.folder, out, "--bits", 8, "--context", 256, "--prompt-lengths", "64,8", "--threads", 1)
        self.assertEqual(code, 0, log)
        packed = read_lm.read(out)
        packed.prove()
        ids = np.random.default_rng(59).integers(3, 128, 73)
        target = logits(c, w, ids)
        for length in (64, 8):
            for n in (1, 5, 70):
                actual = list(execute(packed.model, ids, n, length))
                np.testing.assert_allclose(actual, target[n-1:n+2], atol=1e-6, rtol=1e-6)
        self.out, self.packed, self.ids, self.want = out, packed, ids, target[69:72]

    def damage(self, name):
        t = next(t for t in self.packed.decode.graph.tensors if t.name == name)
        at, size, _ = t.place
        data = bytearray(self.out.read_bytes())
        rows = np.frombuffer(data, np.uint8, count=size, offset=at)
        if name.endswith("bias"):
            rows.fill(0)
        else:
            rows[:] = np.roll(rows, size//2)
        path = self.folder/"wrong.litertlm"
        path.write_bytes(data)
        self.assertFalse(check_rounding.compare_with_original(File(path), self.folder, 1).passed)
        wrong = list(execute(read_lm.read(path).model, self.ids, 70, 8))
        self.assertGreater(np.max(abs(wrong-self.want)), 1e-4)

    def test_4(self):
        self.build(MINI[0])
        original = read_hf.read_model(self.folder, 256)
        wrong = replace(original, config=replace(original.config, rope_gain=1.5))
        self.assertFalse(AgainstTheOriginal(File(self.out), wrong, 1).run()[0].passed)

    def test_26(self):
        self.build(MINI[1])
        self.damage("0.qkv_bias")

    def test_phi(self):
        self.build(PHI[0])
        self.damage("0.gu")
        self.damage("0.qkv")
        shifted = list(execute(self.packed.model, self.ids, 70, 64, shift=1))
        self.assertGreater(np.max(abs(shifted-self.want)), 1e-4)
        original = read_hf.read_model(self.folder, 256)
        parallel = replace(original, config=replace(original.config, parallel_mlp=True))
        self.assertFalse(AgainstTheOriginal(File(self.out), parallel, 1).run()[0].passed)

    def test_first_phi(self):
        self.build(PHI[1])
