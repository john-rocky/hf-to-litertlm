"""Graphs that look cosine and sine up in a table: the reader finds the frequencies that the table was made from, to the last digit, and
refuses a table that is wrong or too short. No model, no download."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_hidden_slots import parts  # noqa: E402

from fast.decoder import Call  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.graph import OP, frequencies  # noqa: E402
from fast.lengths import short_cache  # noqa: E402
from fast.rewrite import prove_graph  # noqa: E402
from fast.rotation import Tables, both_of, read_tables, waves  # noqa: E402
from fast.tables import check_rows, end_of_table  # noqa: E402

WIDTH = 64


def rows_of_frequencies(count):
    """Plain ones, ones that are stretched from the middle on, and ones that follow no rule."""
    random = np.random.default_rng(7)
    for i in range(count):
        row = np.asarray(frequencies(1e6 if i % 2 else 1e4, WIDTH), "f8")
        if i % 3 == 1:
            row = row / np.where(np.arange(WIDTH // 2) < random.integers(4, 28), 1, random.choice([4, 8, 16]))
        if i % 3 == 2:
            row = np.sort(random.uniform(1e-5, 1, WIDTH // 2))[::-1]
        yield np.float32(row)


def table(row, count=4096, gain=1.0, rounded=True):
    return [x.astype("f4").astype("f8") for x in waves(row, count, gain, rounded)]


class OriginalRotations(unittest.TestCase):
    def config(self, kind, context):
        from test_original import BASE, OWN, TYPES, Rotation
        from fast.hf_config import to_config

        settings = BASE | dict(model_type=kind, architectures=[TYPES[kind].name]) | OWN.get(kind, {})
        if kind == "llama":
            settings.update(head_dim=64, rope_theta=500000., rope_scaling=Rotation.LLAMA3, max_position_embeddings=131072)
        return to_config({k: v for k, v in settings.items() if v is not None}, context)

    def test_written_rotations(self):
        from test_nemotron import proof

        form = dict.fromkeys(("prompt", "decode"), {"rotation": "written"})
        for kind in ("llama", "olmo3", "ministral3"):
            with self.subTest(kind=kind):
                self.assertLess(proof(self.config(kind, 256), form, (64, 16)), 1e-11)

    def test_late_positions(self):
        from fast.reference import rotations
        from fast.rotation import waves_of_slots

        c = self.config("llama", 32768)
        positions = np.array([4095, 16383, 32767])
        tables = waves_of_slots(c, None)
        for ref, table in zip(rotations(c, None, positions, True)[1], tables):
            np.testing.assert_array_equal(ref, table[positions])

    def test_a_text_is_read_with_the_exact_frequencies(self):
        """A rounding with a text writes the same bytes as earlier versions, which did not round these numbers first."""
        from fast.reference import rotations

        c, positions = self.config("ministral3", 1024), np.arange(0, 1024, 7)
        angle = positions[:, None] * np.asarray(c.frequencies, "f8")
        exact = np.cos(angle) * c.rope_gain, np.sin(angle) * c.rope_gain
        for stored in (False, True):
            found = rotations(c, None, positions, stored=stored)[1]
            self.assertEqual([np.array_equal(a, b) for a, b in zip(found, exact)], [not stored] * 2)

    def test_one_wrong_cosine(self):
        from test_nemotron import proof

        c, lookup = self.config("llama", 256), Call.look_up

        def wrong(call, parts):
            parts[0] = parts[0].copy()
            parts[0][137, 1] += .01
            return lookup(call, parts)

        self.assertLess(proof(c, "max", (64, 16)), 1e-11)
        with mock.patch.object(Call, "look_up", wrong), self.assertRaises(Refused):
            proof(c, "max", (64, 16))


class ReadTables(unittest.TestCase):
    def test_to_the_last_digit(self):
        for i, row in enumerate(rows_of_frequencies(12)):
            for rounded in (True, False):
                gain = 1.2079441541679836 if i % 4 == 3 else 1.0
                with self.subTest(row=i, rounded=rounded):
                    found, seen, exact = read_tables(Tables(*table(row, 2048 + 2052 * (i % 2), gain, rounded), (0, 0)), WIDTH)
                    np.testing.assert_array_equal(np.float32(found), row)
                    self.assertAlmostEqual(seen, gain, places=6)
                    self.assertEqual(exact, not rounded)

    def test_a_neighbour_is_another_row(self):
        row = list(rows_of_frequencies(2))[1].copy()
        other = row.copy()
        other[20] = np.nextafter(other[20], np.float32(1))
        found = np.float32(read_tables(Tables(*table(other), (0, 0)), WIDTH)[0])
        self.assertTrue(np.array_equal(found, other) and not np.array_equal(found, row))

    def test_one_wrong_number(self):
        for place, change in (((2000, 5), 1e-5), ((4095, 31), 1e-3)):
            cosine, sine = table(list(rows_of_frequencies(2))[1])
            cosine[place] += change
            with self.subTest(place=place), self.assertRaises(Refused):
                read_tables(Tables(cosine, sine, (0, 0)), WIDTH)

    def test_both_halves(self):
        """A row that holds every pair twice, for the two halves of a head: one other number in the second half is another rotation."""
        row = list(rows_of_frequencies(2))[1]
        cosine, sine = (np.tile(x, 2) for x in table(row))
        found = np.float32(read_tables(Tables(cosine, sine, (0, 0)), WIDTH)[0])
        np.testing.assert_array_equal(found, row)
        for which, place in ((0, (300, WIDTH - 1)), (1, (4095, WIDTH // 2))):
            pair = [cosine.copy(), sine.copy()]
            pair[which][place] += 1e-6
            with self.subTest(which=which, place=place), self.assertRaisesRegex(Refused, "second half"):
                read_tables(Tables(*pair, (0, 0)), WIDTH)

    def test_joined_row(self):
        """The graph writer's table for a joined row: cosine, sine, minus sine, 1, 0, 0, 0."""
        cosine, sine = (x[:, : WIDTH // 2] for x in table(np.float32(frequencies(1e4, WIDTH)), 64))
        joined = np.concatenate([cosine, sine, -sine, np.tile([1.0, 0, 0, 0], (64, 1))], 1)
        found = both_of(joined)
        np.testing.assert_array_equal(found[0], np.tile(cosine, 2))
        np.testing.assert_array_equal(found[1], np.tile(sine, 2))
        joined[5, 2 * (WIDTH // 2) + 3] += 1e-6
        self.assertNotEqual(both_of(joined)[0].shape[1], WIDTH)


class LengthOfTables(unittest.TestCase):
    def test_end_of_table(self):
        for rows, expected in ((None, None), (64, 64), (128, None), (256, None)):
            tables = Tables(range(rows), range(rows), ()) if rows else None
            with self.subTest(rows=rows), mock.patch("fast.tables.table_of", return_value=tables):
                self.assertEqual(end_of_table(mock.sentinel.signature, 128), expected)

    def test_rows(self):
        """4,099 is a placeholder: a runtime that is asked for no length takes 4,096, and replaces every 4,099 that it finds in a shape."""
        for rows, cache, old, right in (
            (4100, 4099, False, True),
            (4096, 4096, False, True),
            (4096, 4099, False, False),  # a new file has a row for every slot
            (4096, 4099, True, True),
            (4095, 4099, True, False),
            (4099, 4099, True, False),
            (4099, 4099, False, False),
            (3840, 4096, True, False),  # no placeholder: the runtime uses all slots
        ):
            with self.subTest(rows=rows, cache=cache, old=old):
                if right:
                    check_rows(rows, cache, old)
                else:
                    self.assertRaises(Refused, check_rows, rows, cache, old)


class LargeTables(unittest.TestCase):
    """4,100 rows for the placeholder 4,099, and heads of 128 numbers: 1,049,600 numbers in one table."""

    CONFIG = dict(layers=2, heads=2, kv_heads=1, head_dim=128, cache=4099, frequencies=tuple(np.float32(frequencies(1e4, 128) / np.where(np.arange(64) < 20, 1, 8)).tolist()))

    def test_a_large_table_is_read(self):
        self.assertLess(prove_graph(*parts("one_operator", **self.CONFIG)), 1e-11)

    def test_a_new_graph_on_a_short_cache(self):
        """The proof gives a long cache fewer slots. The two tables of a new graph keep a row for every position."""
        graph, c, weights = parts("one_operator", heads=8, cache=4096, tables=True)
        self.assertTrue(short_cache(c, 1))
        angles = np.outer(np.arange(c.cache), np.tile(np.float64(frequencies(c.theta, c.head_dim)), 2))
        weights.made |= {"cos": np.cos(angles), "sin": np.sin(angles)}
        self.assertLess(prove_graph(graph, c, weights), 1e-11)

    def test_a_large_matrix_is_not(self):
        """A matrix of 1,049,600 numbers that no part of the model needs, multiplied in front of the last norm."""
        plain = Call.stream_norm

        def longer(call, h, name):
            if name == "norm":
                g, n = call.g, call.c.hidden
                wide = g.op(OP.FULLY_CONNECTED, [h, g.constant(np.zeros((16400, n)), [16400, n])], [1, call.t, 16400])
                h = g.add(h, g.slice(wide, [0, 0, 0], [1, call.t, n]))
            return plain(call, h, name)

        with mock.patch.object(Call, "stream_norm", longer), self.assertRaisesRegex(Refused, "a matrix, .*whose part"):
            prove_graph(*parts("one_operator", heads=8))


if __name__ == "__main__":
    unittest.main()
