"""The looped decoder, from original tensors to the interpreter."""
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from fast import by_inputs, pack, pass_checks, text_inputs
from fast.check_agreement import next_scores
from fast.check_file import File
from fast.check_model import AgainstTheOriginal
from fast.check_rounding import compare_with_original
from fast.decoder import write_graph
from fast.errors import Refused, Unusable
from fast.hf_config import to_config
from fast.read_hf import read_model
from pass_shapes import descriptions, digest
from test_original import Folder, run_model, tensors, write_original

# The CPU bodies, including the unrolled updates, contribute to each digest.
PUBLISHED = {
    "prefill_128": "7ef161727c32c29d062e02c9439db2178860324888cd1bae625f0d4eb2b99576",
    "prefill_1024": "a3e110adf0eeda1afcd091f10e39d1d99e08f6b0ed57181cbbc742998286aca3",
    "decode": "aa47e144452e5df4ae869ba20949ea465753c2c5fb929a2c254daabbf27139e1",
}
PARTS = "LFLFLAFLFLFLAFLFLFLAFLFLFLAFLFLFLAFLFLFLFLAFLFLFLFLF"  # linear attention, feed-forward, attention
SETTINGS = dict(  # config.json of Dory 2.0 4B
    architectures=["Dory2ForCausalLM"], model_type="dory2", vocab_size=131072, hidden_size=3072, tie_word_embeddings=False, rms_norm_eps=1e-5,
    max_position_embeddings=262144, num_hidden_layers=52, num_attention_heads=24, num_key_value_heads=8, head_dim=128, intermediate_size=12288, hidden_act="relu2",
    linear_num_value_heads=96, linear_value_head_dim=32, linear_num_key_heads=8, linear_key_head_dim=64, linear_conv_kernel_dim=4, linear_num_householder=3,
    n_input_layers=14, n_recurrent_layers=24, n_output_layers=14, n_recurrent_loops=4, loop_conditioning_hidden_size=256, loop_conditioning_max_loops=4,
    loop_adapter_rank=256, loop_input_mixing=True, layer_types=[dict(L="linear_attention", F="mlp", A="full_attention")[part] for part in PARTS],
)  # fmt: skip


class Visits(Folder):
    def test_graph(self):
        c = to_config(SETTINGS)
        self.assertEqual((c.layers, c.passes), (76, 2))
        graph = write_graph(c, lengths=[128, 1024])
        expected = PUBLISHED | {
            "prefill_128": "b7c0df3b49f156e526b89c89d0c28c9fef9d5bd4f2d5efd8a12e4b236339157e",
            "prefill_1024": "dac365d975f0b85fa3ae16746a600097e1cc486697a28a551adcbfd90741a241",
        }
        self.assertEqual({name: digest(lines) for name, lines in descriptions(graph)}, expected)
        from fast.pass_graph import write
        graph = write(c, [128, 1024], legacy=True)
        self.assertEqual({name: digest(lines) for name, lines in descriptions(graph)}, PUBLISHED)

    def test_cache_of_a_pass(self):
        more = SETTINGS | dict(initializer_range=.0162, recurrent_kv_cache_mode="per_loop")
        self.assertEqual(to_config(more), to_config(SETTINGS))
        for mode in ("last_loop", "other", None, 1, ["per_loop"]):
            with self.subTest(mode=mode), self.assertRaisesRegex(Refused, "a cache for each pass"):
                to_config(more | dict(recurrent_kv_cache_mode=mode))

    def test_scores(self):
        # The author's PyTorch equations with the sizes and stack boundaries of this fixture.
        scores = [
            [.044560146, -.71802640, -.087004207, .41690066, 1.0046327, .44274342],
            [.026658345, -.70235205, -.04595694, .37543249, .95884728, .41922787],
            [.036534056, -.67112076, -.02728797, .37919068, .90304035, .43105122],
        ]
        write_original(self.folder, "dory2")
        for k, wanted in enumerate(scores, 1):
            original = read_model(self.folder, 256, k)
            actual = next_scores(original, [1, 5, 9, 13, 12], 1)
            np.testing.assert_allclose(actual[-1, :6], wanted, atol=2e-6)

    def test_sharing(self):
        write_original(self.folder, "dory2")
        original = read_model(self.folder, 256, 3)
        for role in ("reduce", "expand", "ab", "vkq", "out"):
            self.assertIs(original.weights["1." + role], original.weights["7." + role])
        self.assertIs(original.weights["3.update"], original.weights["9.update"])
        self.assertNotEqual(original.vectors["1.in_norm"].codes(0, 1), original.vectors["7.in_norm"].codes(0, 1))

    def test_pass_count(self):
        path = self.folder / "two.litertlm"
        run_model(write_original(self.folder, "dory2"), path, "--bits", "4", "--context", "64", "--threads", "2")
        data = bytearray(path.read_bytes())
        header = pack.header.LiteRTLMMetaDataT.InitFromPackedBuf(data, 32)
        item = next(x for s in header.sectionMetadata.objects for x in s.items or [] if x.key == b"model_passes")
        item.value.value = b"3"
        changed = pack.packed(header)
        data[32:32 + len(changed)] = changed
        path.write_bytes(data)
        with self.assertRaisesRegex(Refused, "passes"):
            File(path)

    def test_visit_states(self):
        path = self.folder / "two.litertlm"
        code, text = run_model(write_original(self.folder, "dory2"), path, "--bits", "4", "--context", "64", "--threads", "2")
        self.assertEqual(code, 0, text)
        self.assertIn("7 layers (10 visits)", text)
        self.assertEqual(File(path).activation_note, "fp16")  # the graph keeps its logarithms in range for 16 bits, and a GPU is faster with them
        for side in ("inputs", "outputs"):
            file = File(path)
            ports = getattr(file.decoder.signatures["prefill_16"], side)
            a, b = [p for p in ports if p.name in (b"kv_cache_mc_1", b"kv_cache_mc_4")]
            a.tensorIndex, b.tensorIndex = b.tensorIndex, a.tensorIndex
            with self.subTest(side=side):
                result = compare_with_original(file, self.folder, 1)
                self.assertFalse(result.passed)
                self.assertIn("states", result.sentence)

    def test_another_processor(self):
        # Sums and exponentials in 32 bits can end differently there. A copied row can not, and a changed gain is still refused.
        path = self.folder / "two.litertlm"
        run_model(write_original(self.folder, "dory2"), path, "--bits", "4", "--context", "64", "--threads", "2")
        for name, change, right in [
            ("1.in_norm", 4e-6, True), ("1.fade", 4e-6, True), ("1.expand_bias", 4e-6, True),
            ("1.in_norm", 1e-3, False), ("1.fade", 1e-3, False), ("1.expand_bias", 1e-3, False), ("1.out_norm", 4e-6, False), ("norm", 4e-6, False),
        ]:  # fmt: skip
            original = read_model(self.folder, 64)
            x = original.vectors[name].x
            x[0, 1] += change * np.sqrt(np.mean(x * x))
            with self.subTest(name=name, change=change):
                result = pass_checks.compare(File(path), original, 2, False)
                self.assertEqual(result.passed, right, result.sentence)

    def test_projection_groups(self):
        original = read_model(write_original(self.folder, "dory2"), 64)
        with ThreadPoolExecutor(2) as pool:
            found = text_inputs.Reading(original, [[3, 4, 5, 6]], pool, lambda text: None)
            names = {f"{j}.{role}" if j is not None else role for j, role, _ in found}
        shared = {f"{j}.{role}" for j in original.config.conv_layers for role in ("ab", "z")}
        self.assertEqual(names, original.weights.keys() - shared - {"embed"})

    def test_sums(self):
        weights = tensors("dory2")
        weights["model.embed_tokens.weight"][7] *= 100
        original = read_model(write_original(self.folder, "dory2", weights), 64, 4)
        pieces = [[1, 2, 3, 7, 5, 6], [1, 8, 9, 10, 11, 12]]
        expected, found, clipped = {}, {}, set()

        def observe(name, start, rows, x, product):
            self.assertEqual(start, 0)
            x = x.astype(float)
            size = np.sqrt((x * x).mean(1))
            usual = np.median(size)
            if size[1:].max() > 3 * usual:
                clipped.add(name)
            x[0] *= 32**.5 * usual / size[0]
            x[1:] /= np.maximum(1, size[1:] / (3 * usual))[:, None]
            w = original.weights[name]
            expected[w] = expected.get(w, 0) + x.T @ x

        for piece in pieces:
            next_scores(original, piece, 1, mock.Mock(config=original.config, add=observe))
        self.assertIn("3.update", clipped)

        class Inputs:
            def __init__(self, total, block, *args):
                self.total, self.block = total.whole(), block

        def collect(matrices, inputs, *args, **kwargs):
            for w in matrices:
                found[w] = inputs.total
                yield np.zeros((1, 1), "u1"), np.ones(1, "f4"), {}

        with ThreadPoolExecutor(1) as pool, mock.patch.multiple(by_inputs, Inputs=Inputs, round_group=collect):
            by_inputs.rounded_by_inputs(original, pieces, pool, self.folder, lambda text: None)
            for name in ("1.ab", "1.z"):
                self.assertIs(found[original.weights[name]], found[original.weights["1.vkq"]])
        self.assertEqual(found.keys(), expected.keys())
        for w, total in found.items():
            np.testing.assert_allclose(total, expected[w], atol=2e-5, rtol=2e-5, err_msg=w.name)

    def test_rounding(self):
        write_original(self.folder, "dory2")
        for k, word in enumerate(("32", "128", "64", "fit", "row", "mixed"), 1):
            visits = (k-1) % 3 + 1
            path = self.folder / f"{word}.litertlm"
            with self.subTest(scales=word), mock.patch.multiple(text_inputs, LONG=32, FEWEST=4, PIECES=8):
                mode = ("--rounding", "text") if k > 3 else ()
                code, text = run_model(self.folder, path, "--bits", "4", "--context", "128", "--threads", "2",
                                       "--passes", str(visits), "--scales", word, *mode)
                self.assertEqual(code, 0, text)
                file = File(path)
                self.assertTrue(compare_with_original(file, self.folder, 2).passed)
                original = read_model(self.folder, 128, visits)
                logits, control = AgainstTheOriginal(file, original, 2).run()
                self.assertTrue(logits.passed and control.passed, (logits, control))

    def test_refusals(self):
        for key, x in dict(hidden_act="relu", linear_num_householder=4, n_input_layers=1, unexpected=False,
                           layer_types=["other", *SETTINGS["layer_types"][1:]]).items():
            with self.subTest(key=key), self.assertRaises(Refused):
                to_config(SETTINGS | {key: x})
        for passes in (0, 5):
            self.assertRaisesRegex(Unusable, "--passes", to_config, SETTINGS, None, passes)
        new = self.folder / "new.litertlm"
        self.assertRaisesRegex(Unusable, "--passes", run_model, write_original(self.folder, "llama"), new, "--bits", "8", "--passes", "1")
        self.assertRaisesRegex(Refused, "each pass", run_model, write_original(self.folder, "dory2"), new, "--bits", "4", "--rounding", "text", "--spread")


if __name__ == "__main__":
    unittest.main()
