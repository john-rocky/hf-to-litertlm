"""The number of weights a scale: how the GPU kernel shares a row among its threads, and what is chosen for models of several widths."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fast import blocks  # noqa: E402


def model(hidden, heads, kv_heads, head_dim, ffn, vocab=131072):
    return SimpleNamespace(hidden=hidden, heads=heads, kv_heads=kv_heads, head_dim=head_dim, ffn=ffn, vocab=vocab)


class BlocksTest(unittest.TestCase):
    def test_the_threads_of_a_row(self):
        """Worked out by hand from GetWorkGroupSize: rows, inputs and cores, then the threads that share a row."""
        for rows, columns, cores, threads in ((2048, 2048, 40, 64), (2560, 2048, 40, 64), (12288, 2048, 40, 16), (2048, 6144, 40, 64), (131072, 2048, 40, 4), (4096, 4096, 40, 16), (3072, 3072, 40, 32),
                                              (2048, 2048, 16, 32), (2048, 2048, 10, 16), (200, 4096, 40, 64), (64, 64, 40, 16)):
            self.assertEqual(blocks.threads_a_row(rows, columns, cores), threads, (rows, columns, cores))

    def test_few_threads_wait(self):
        """A narrow model takes small blocks where most threads of a row would have none, a wide one takes large blocks everywhere."""
        self.assertEqual([blocks.at_work(2048, 2048, n) for n in (128, 64, 32)], [0.25, 0.5, 1])
        self.assertEqual(blocks.at_work(2048, 6144, 128), 0.75)
        narrow, wide = blocks.by_matrix("fit", None, model(2048, 32, 4, 64, 6144)), blocks.by_matrix("fit", None, model(4096, 32, 8, 128, 12288))
        self.assertEqual(narrow, dict(q=32, k=32, v=32, o=32, down=128, gate=128, up=128, head=32, embed=32))
        self.assertEqual({role for role, n in wide.items() if n != 128}, {"head", "embed"})

    def test_a_near_tie_keeps_the_larger_block(self):
        """With 2,560 inputs q, k and v count 2.6 percent less with 32 than with 128, which is no reason; o counts half with 64. Where 64 is
        not enough, 32 still has its turn."""
        shape = 56 * 64, 2560
        self.assertGreater(blocks.cost(*shape, 32), blocks.CHEAPER * blocks.cost(*shape, 128))
        self.assertLess(blocks.cost(*shape, 32), blocks.cost(*shape, 128))
        found = blocks.by_matrix("fit", None, model(2560, 40, 8, 64, 8192))
        self.assertEqual({role: n for role, n in found.items() if n != 128}, dict(o=64, head=32, embed=32))
        with mock.patch.object(blocks, "cost", lambda rows, columns, n: {128: 100, 64: 96, 32: 94}[n]):
            self.assertEqual(blocks.weights_a_scale(2560, 2560), 32)

    def test_a_number_and_the_output_matrix(self):
        """A number holds for the layers as far as their widths allow; the output matrix and the token table have their own."""
        c = model(2560, 40, 8, 64, 8224)
        self.assertEqual(blocks.by_matrix("128", None, c), dict(q=128, k=128, v=128, o=128, down=32, gate=128, up=128, head=32, embed=32))
        self.assertEqual(set(blocks.by_matrix("128", "128", model(2560, 40, 8, 64, 8192)).values()), {128})
        self.assertEqual(blocks.by_matrix("32", "64", c)["head"], 64)

    def test_widths_that_take_no_block(self):
        self.assertEqual(blocks.weights_a_scale(1000, 100), 0)
        self.assertEqual(blocks.weights_a_scale(1000, 96), 32)
        for scales in ("fit", "128"):
            found = blocks.by_matrix(scales, None, model(576, 9, 3, 64, 1536, 49152))
            self.assertTrue(all(found[role] and not width % found[role] for role, width in dict(q=576, gate=576, o=576, down=1536, head=576).items()), found)

    def test_the_words(self):
        self.assertEqual(blocks.in_words(blocks.by_matrix("fit", None, model(4096, 32, 8, 128, 12288))), "16-bit scale for 128 weights (output matrix, token table: 32)")
        self.assertEqual(blocks.in_words(blocks.by_matrix("128", None, model(4096, 32, 8, 128, 12288)), 8), "16-bit scale for 128 weights (output matrix: 32)")
        self.assertEqual(blocks.in_words(blocks.by_matrix("fit", None, model(2048, 32, 4, 64, 6144))), "16-bit scale for 32 weights (gate, up, down: 128)")
        self.assertEqual(blocks.in_words(dict(q=128, o=0, embed=128)), "16-bit scale for 128 weights (o: one 32-bit scale a row)")


if __name__ == "__main__":
    unittest.main()
