"""The number of weights a scale: how the GPU kernel shares a row among its threads, and what is chosen for models of several widths."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fast import blocks  # noqa: E402


def model(hidden, heads, kv_heads, head_dim, ffn, vocab=131072):
    return SimpleNamespace(hidden=hidden, heads=heads, kv_heads=kv_heads, head_dim=head_dim, ffn=ffn, vocab=vocab, layers=1, heads_per_layer=(), linear_heads=0, conv_layers=(), channel_gates=False)


class BlocksTest(unittest.TestCase):
    def test_the_threads_of_a_row(self):
        """Worked out by hand from GetWorkGroupSize: rows, inputs and cores, then the threads that share a row."""
        for rows, columns, cores, threads in ((2048, 2048, 40, 64), (2560, 2048, 40, 64), (12288, 2048, 40, 16), (2048, 6144, 40, 64), (131072, 2048, 40, 4), (4096, 4096, 40, 16), (3072, 3072, 40, 32),
                                              (2048, 2048, 16, 32), (2048, 2048, 10, 16), (200, 4096, 40, 64), (64, 64, 40, 16)):
            self.assertEqual(blocks.threads_a_row(rows, columns, cores), threads, (rows, columns, cores))

    def test_few_threads_wait(self):
        """Worked out by hand: 512 times four rows, with 64 threads each. A narrow model takes small blocks where most threads of a row would have
        none, a wide one takes large blocks everywhere."""
        self.assertEqual([blocks.rounds(2048, 2048, n) for n in (128, 64, 32)], [[(1, 6.4)], [(1, 12.8)], [(1, 25.6)]])
        self.assertEqual(blocks.rounds(3072, 9216, 128), [(32 / 72, 19.2), (32 / 72, 19.2), (8 / 72, 4.8)])
        self.assertEqual(blocks.cost(2048, 6144, 128), 6144 * (4 + 16 / 128))  # 48 of 64 threads are enough
        self.assertAlmostEqual(blocks.cost(2048, 2048, 128), 2048 * (4 + 16 / 128) * blocks.BUSY / 6.4)
        narrow, wide = blocks.by_matrix("fit", None, model(2048, 32, 4, 64, 6144)), blocks.by_matrix("fit", None, model(4096, 32, 8, 128, 12288))
        self.assertEqual(narrow, dict(q=32, k=32, v=32, o=32, down=128, gate=128, up=128, head=32, embed=32))
        self.assertEqual({role for role, n in wide.items() if n != 128}, {"head", "embed"})

    def test_a_near_tie_keeps_the_larger_block(self):
        """With 12,800 inputs `down` counts 4 percent less with 64 than with 128, which is no reason. Where 64 is not enough, 32 still has its turn."""
        shape = 4096, 12800
        self.assertGreater(blocks.cost(*shape, 64), blocks.CHEAPER * blocks.cost(*shape, 128))
        self.assertLess(blocks.cost(*shape, 64), blocks.cost(*shape, 128))
        self.assertEqual(blocks.weights_a_scale(*shape), 128)
        with mock.patch.object(blocks, "cost", lambda rows, columns, n: {128: 100, 64: 96, 32: 94}[n]):
            self.assertEqual(blocks.weights_a_scale(2560, 2560), 32)

    def test_what_was_timed(self):
        """The widths of Granite 4.2 3B and Ministral 3 3B: these scales were faster there than one for 128 weights almost everywhere."""
        few = lambda found: {role: n for role, n in found.items() if n != 128 and role not in ("head", "embed")}
        self.assertEqual(few(blocks.by_matrix("fit", None, model(2560, 40, 8, 64, 8192))), dict(q=32, k=32, v=32, o=64, gate=64, up=64))
        self.assertEqual(few(blocks.by_matrix("fit", None, model(3072, 32, 8, 128, 9216))), dict(q=64, k=64, v=64, down=64))

    def test_a_spread_hidden_state(self):
        """One scale a row for what reads the hidden state; the two matrices that write into it get what fit gives them."""
        self.assertEqual(blocks.by_matrix("spread", None, model(2048, 32, 4, 64, 6144)), dict(q=0, k=0, v=0, gate=0, up=0, o=32, down=128, head=32, embed=32))
        self.assertEqual(blocks.by_matrix("spread", "64", model(3072, 32, 8, 128, 9216)), dict(q=0, k=0, v=0, gate=0, up=0, o=128, down=64, head=64, embed=64))

    def test_a_number_and_the_output_matrix(self):
        """A number holds for the layers as far as their widths allow; the output matrix and the token table have their own."""
        c = model(2560, 40, 8, 64, 8224)
        self.assertEqual(blocks.by_matrix("128", None, c), dict(q=128, k=128, v=128, o=128, down=32, gate=128, up=128, head=32, embed=32))
        self.assertEqual(set(blocks.by_matrix("128", "128", model(2560, 40, 8, 64, 8192)).values()), {128})
        self.assertEqual(blocks.by_matrix("32", "64", c)["head"], 64)
        layers, table = ("q", "k", "v", "o", "down", "gate", "up"), dict(head=32, embed=32)
        self.assertEqual(blocks.by_matrix("row", None, c), dict.fromkeys(layers, 0) | table)  # the output matrix keeps its small blocks
        self.assertEqual(blocks.by_matrix("mixed", None, c), dict.fromkeys(layers, 0) | dict(gate=32, up=32) | table)
        self.assertEqual(set(blocks.by_matrix("row", "row", c).values()), {0})
        self.assertEqual(blocks.by_matrix("128", "row", c)["embed"], 0)

    def test_widths_that_take_no_block(self):
        self.assertEqual(blocks.weights_a_scale(1000, 100), 0)
        self.assertEqual(blocks.weights_a_scale(1000, 96), 32)
        for scales in ("fit", "128"):
            found = blocks.by_matrix(scales, None, model(576, 9, 3, 64, 1536, 49152))
            self.assertTrue(all(found[role] and not width % found[role] for role, width in dict(q=576, gate=576, o=576, down=1536, head=576).items()), found)

    def test_graph_limit_before_weights(self):
        import tempfile
        from test_original import run_model, write_original
        from fast import find_model, read_hf
        from fast.errors import Refused

        with tempfile.TemporaryDirectory() as path, mock.patch.object(find_model.Source, "get_weights", side_effect=AssertionError):
            folder = Path(path)
            new = folder / "large.litertlm"
            for layers, advice in ((80, "--scales 128"), (180, "--rounding text --scales row")):
                write_original(folder, "llama", num_hidden_layers=layers, hidden_size=8192, num_attention_heads=64,
                               num_key_value_heads=8, intermediate_size=28672, vocab_size=128256)
                c = read_hf.read_settings(folder, 256)[2]
                matrices = {k: s for k, s in read_hf.shapes(c).items() if "." in k and len(s) == 2}
                self.assertEqual(blocks.scale_bytes(matrices, "32"), 4278190080 * layers // 80)
                with self.assertRaisesRegex(Refused, "2 GiB.*" + advice):
                    run_model(folder, new, "--bits", 4, "--context", 256, "--scales", 32)
                self.assertFalse(new.exists())

    def test_readme_scale_fallbacks(self):
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
        careful = next(line for line in readme.splitlines() if line.startswith("With `--bits 4`, `model`"))
        for size in (32, 64, 128):
            self.assertIn(str(size), careful)
        self.assertIn("2 GiB", careful)

    def test_large_defaults(self):
        import json
        import tempfile
        from fast.errors import Refused
        from test_original import run_model, write_original
        from three_checkpoints import published, SEED

        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            cases = ((SEED, 1, 64, 32), ("qwen3_moe", 80, 64, 32), ("llama", 80, 128, 32), ("llama", 156, 128, 64))
            for kind, layers, size, output in cases:
                write_original(folder, kind, num_hidden_layers=layers, hidden_size=8192, num_attention_heads=64,
                               num_key_value_heads=8, intermediate_size=28672, vocab_size=128256)
                if kind == SEED:
                    (folder / "config.json").write_text(json.dumps(published(SEED)))
                with (self.subTest(kind=kind, layers=layers), mock.patch("fast.model.cpu_budget.build", side_effect=StopIteration) as build,
                      mock.patch("builtins.print") as told):
                    with self.assertRaises(StopIteration):
                        run_model(folder, folder / "new.litertlm", "--bits", 4, "--context", 256)
                    a = build.call_args.args[2]
                    self.assertEqual(a.scales["q"], size)
                    self.assertEqual(a.scales["head"], output)
                    if kind == "qwen3_moe":
                        self.assertEqual(a.scales["expert_gate"], 32)
                    self.assertIn(f"--scales {size}", a.origin["made_with"])
                    self.assertEqual(sum(f"--scales {size}" in str(call) for call in told.call_args_list), 1)
            with self.assertRaisesRegex(Refused, "2 GiB"):
                run_model(folder, folder / "new.litertlm", "--bits", 4, "--context", 256, "--output-scales", 32)

    def test_try_size_advice(self):
        import tempfile
        from test_original import run_model, write_original
        from fast.errors import Refused

        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            args = folder, folder / "new.litertlm", "--bits", 4, "--context", 256
            for layers, vocab, choice in ((160, 2100000, "row"), (155, 800000, "128")):
                write_original(folder, "llama", num_hidden_layers=layers, hidden_size=8192, num_attention_heads=64,
                               num_key_value_heads=8, intermediate_size=28672, vocab_size=vocab)
                with self.assertRaises(Refused) as refused:
                    run_model(*args)
                words = str(refused.exception).split("Try ")[1].rstrip(".").split()
                self.assertEqual(words, ["--rounding", "text", "--scales", choice, "--output-scales", "row"])
                # Stop just after the second size check, before building the large graph. This machine's memory plays no part.
                with (mock.patch("fast.parallel.available", return_value=None),
                      mock.patch("fast.model.metadata.describe", side_effect=StopIteration), self.assertRaises(StopIteration)):
                    run_model(*args, *words)
            write_original(folder, "llama", vocab_size=600000000)
            with self.assertRaisesRegex(Refused, "Choose a smaller model"):
                run_model(*args)

    def test_shared_scales(self):
        from fast.errors import Refused

        c = model(8192, 64, 8, 128, 28672)
        c.layers = 2
        a = SimpleNamespace(table=4, output_bits=4, scales="32", output_scales=None)
        shapes = dict.fromkeys(("embed", "head", "0.q", "1.q"), (1500000, 8192))
        blocks.check_size(c, shapes, 2, True, a)
        with self.assertRaisesRegex(Refused, "--scales 128"):
            blocks.check_size(c, shapes, 1, True, a)
        with self.assertRaisesRegex(Refused, "--scales 128"):
            blocks.check_size(c, shapes, 2, False, a)

    def test_builder_limit(self):
        import numpy as np
        from flatbuffers.builder import Builder
        from fast import pack
        from fast.errors import Refused

        data = pack.tfl.BufferT()
        data.data = np.zeros(1 << 20, "u1")
        with mock.patch.object(Builder, "MAX_BUFFER_SIZE", 1 << 20), self.assertRaisesRegex(Refused, "2 GiB"):
            pack.packed(data)

    def test_first_builder_limit(self):
        import tempfile
        from flatbuffers.builder import Builder
        from test_original import Rotation, run_model, write_original
        from fast.errors import Refused

        with tempfile.TemporaryDirectory() as path, mock.patch.object(Builder, "MAX_BUFFER_SIZE", 1 << 20):
            folder = Path(path)
            write_original(folder, "llama", head_dim=64, rope_scaling=Rotation.LLAMA3, rope_theta=500000., max_position_embeddings=131072)
            with self.assertRaisesRegex(Refused, "graph exceeds the 2 GiB limit"):
                run_model(folder, folder / "large.litertlm", "--bits", 4, "--context", 4096)
            self.assertEqual(list(folder.glob("large*")), [])

    def test_the_words(self):
        self.assertEqual(blocks.in_words(blocks.by_matrix("fit", None, model(4096, 32, 8, 128, 12288))), "16-bit scale for 128 weights (output matrix, token table: 32)")
        self.assertEqual(blocks.in_words(blocks.by_matrix("128", None, model(4096, 32, 8, 128, 12288)), 8), "16-bit scale for 128 weights (output matrix: 32)")
        self.assertEqual(blocks.in_words(blocks.by_matrix("fit", None, model(2048, 32, 4, 64, 6144))), "16-bit scale for 32 weights (gate, up, down: 128)")
        self.assertEqual(blocks.in_words(dict(q=128, o=0, embed=128)), "16-bit scale for 128 weights (o: one 32-bit scale a row)")
        self.assertEqual(blocks.in_words(blocks.by_matrix("row", None, model(4096, 32, 8, 128, 12288))), "32-bit scale a row (output matrix, token table: 32)")


if __name__ == "__main__":
    unittest.main()
