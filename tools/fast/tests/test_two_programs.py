"""Two files of one model that two programs have written are compared by their weights alone: check_weights.compare_weights(..., related=False)."""
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import test_recurrent  # noqa: E402

from fast import check_weights  # noqa: E402
from fast.check_file import File  # noqa: E402
from fast.check_weights import compare_weights  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.pack import write_sections  # noqa: E402
from fast.read_lm import read  # noqa: E402
from fast.rewrite import BLOCK, Rewrite  # noqa: E402

N = test_recurrent.N


class TwoPrograms(unittest.TestCase):
    setUp, write = test_recurrent.Recurrent.setUp, test_recurrent.Recurrent.write

    def test_rounded_in_one_file(self):
        """One file has the gates of its linear layers in floats, the other holds them rounded, and their states have other names."""
        files = []
        for prefix in ("l", ""):
            self.write(prefix=prefix, floats=bool(prefix), head_gates="every number")
            files.append(self.old.rename(self.old.with_name(f"by{prefix}.litertlm")))
        for floats, (old, new) in (("old", files), ("new", files[::-1])):
            self.assertFalse(compare_weights(File(old), File(new), 1).passed)
            line = compare_weights(File(old), File(new), 1, related=False)
            self.assertTrue(line.passed, line)
            self.assertRegex(line.sentence, f"in 2 places .* rows are floats in the {floats} file and the same numbers rounded to 8 bits in the")
        gate = next(m for name, m in read(files[0]).matrices.items() if m.bits == 32 and len(m.shape) == 2 and m.shape[1] == N)
        data = bytearray(files[0].read_bytes())
        right = bytes(data[gate.at : gate.at + 4])
        for wrong in (right[:3] + bytes([right[3] ^ 128]), np.float32("nan").tobytes()):  # another sign for one number, and no number at all
            data[gate.at : gate.at + 4] = wrong
            files[0].write_bytes(data)
            self.assertFalse(compare_weights(File(files[1]), File(files[0]), 1, related=False).passed)

    def test_another_note_for_a_gpu(self):
        """One of the two files names 16-bit floats in its header. Between a file and the one made from it, such a change is refused."""
        self.write()
        c, named = Container(self.old), self.old.with_name("named.litertlm")
        notes = lambda s: s.items | ({"prefer_activation_type": "fp16"} if s.kind == "TFLiteModel" else {})
        write_sections(named, [(s.number, notes(s), lambda s=s: [c.data(s)]) for s in c.sections], c.system, c.version)
        line = compare_weights(File(named), File(self.old), 1, related=False)
        self.assertTrue(line.passed, line.sentence)
        self.assertIn("activation note", compare_weights(File(named), File(self.old), 1).sentence)

    def test_matrix_of_a_prompt_graph(self):
        """Two files by two programs: in either of them every prompt graph has to hold the matrices of decode, and all of them up to its own last place."""
        self.write()
        files, right = [File(self.old), File(self.old)], check_weights._by_place
        self.assertTrue(compare_weights(*files, 1, related=False).passed)
        for wrong, whose in zip(files, (" of the old file", "")):
            def places(graph, signature, wrong=wrong):
                found = right(graph, signature)
                if graph is wrong.decoder and signature == "prefill_5":
                    place, n = next((place, n) for place, stack in found.items() for n, m in enumerate(stack) if place != check_weights.TABLE and m.bits == 8)
                    other = copy.copy(found[place][n])
                    other.codes, other.identity = other.codes ^ 1, "another"
                    found[place] = [*found[place][:n], other, *found[place][n + 1 :]]
                return found

            with mock.patch.object(check_weights, "_by_place", places):
                self.assertRegex(compare_weights(*files, 1, related=False).sentence, f"^prefill_5{whose}, .*rows have other numbers")

            for cut, passed in ((0, False), (-1, True)):  # a place in the middle, and everything behind the last keys and values
                def fewer(graph, signature, wrong=wrong, cut=cut):
                    found = right(graph, signature)
                    order = sorted(place for place in found if place != check_weights.TABLE)
                    if graph is wrong.decoder and signature == "prefill_5":
                        del found[order[cut]]
                    return found

                with mock.patch.object(check_weights, "_by_place", fewer):
                    line = compare_weights(*files, 1, related=False)
                    self.assertEqual(line.passed, passed, line.sentence)
                    if not passed:
                        self.assertRegex(line.sentence, f"^prefill_5{whose}, layer 0, .* rows of decode are missing")

    def test_filter_of_a_prompt_graph(self):
        """Two files by two programs: in either of them every prompt graph has to read the filter of decode."""
        self.write(prefix="", custom=True)
        Rewrite(self.old, [BLOCK]).write(self.new)
        files, right = [File(self.new), File(self.new)], check_weights._filters
        self.assertTrue(compare_weights(*files, 1, related=False).passed)
        for wrong in files:
            def filters(graph, signature, seen, wrong=wrong):
                found = right(graph, signature, seen)
                return {name: data[::-1] for name, data in found.items()} if graph is wrong.decoder and signature != "decode" else found

            with mock.patch.object(check_weights, "_filters", filters):
                self.assertRegex(compare_weights(*files, 1, related=False).sentence, "the convolution filter for .* of prefill_[0-9]+ differs from that of decode")


class LeftOut(unittest.TestCase):
    def test_up_to_the_last_cache(self):
        """Two layers. A prompt graph has to hold every matrix up to the last keys and values, and of these a part. What it goes on with has to be whole as well."""
        one = lambda name, rows=4: SimpleNamespace(identity=name, rows=rows)
        decode = {check_weights.TABLE: [one("table")], (0, 1): [one("qkv0", 12)],
                  (1, 1): [one("o0")], (1, 2): [one("up0")], (1, 3): [one("down0")], (1, 4): [one("q1"), one("k1"), one("v1")],
                  (2, 1): [one("o1")], (2, 2): [one("up1")], (2, 3): [one("down1")], (2, -4): [one("basis")], (2, 4): [one("head")]}
        upto = lambda last: {place: stack for place, stack in decode.items() if place in list(decode)[: 1 + list(decode).index(last)]}
        short = {**upto((1, 3)), (1, 4): decode[1, 4][1:]}
        for prompt, wanted in (
            (upto((2, 4)), []),
            (upto((2, 3)), []),  # the change of basis comes behind this place, though its number is lower
            (upto((1, 4)), []),
            (short, []),
            (upto((1, 3)), [((1, 4), 12)]),
            ({place: stack for place, stack in short.items() if place != (1, 2)}, [((1, 2), 4)]),
            ({**upto((2, 1)), (1, 4): decode[1, 4][1:]}, [((1, 4), 4)]),
            ({check_weights.TABLE: decode[check_weights.TABLE]}, []),  # a graph without a product is no prompt graph
        ):
            with self.subTest(list(prompt)[-1]):
                self.assertEqual(check_weights._left_out(prompt, decode), wanted)


class Bias(unittest.TestCase):
    def matrices(self, **more):
        """Two products of one vector, only the second with a bias, and one product that holds both of them and adds zeros to the results of the first."""
        rng = np.random.default_rng(3)
        codes, scales = rng.integers(-127, 128, (8, 6), "i1"), rng.random((8, 1), "f4")
        bias = np.concatenate([np.zeros((4, 1), "f4"), rng.random((4, 1), "f4")])
        rows = lambda start, stop, bias: SimpleNamespace(
            rows=stop - start, columns=6, bits=8, block=0, codes=codes[start:stop], scales=scales[start:stop], bias=bias)
        return [rows(0, 4, None), rows(4, 8, bias[4:])], rows(0, 8, bias + 0)

    def test_zeros_are_no_bias(self):
        two, one = self.matrices()
        for old, new in ((two, [one]), ([one], two)):
            for whole in (True, False):
                reason, found = check_weights._match(old, new, whole)
                self.assertIsNone(reason)
                before, after = map(check_weights._digest, zip(*found))
                self.assertEqual(before, after)
            order = check_weights._by_rows(old, new, True)
            self.assertEqual(sum(stop - start for own, _ in order for _, start, stop in own), 8)

    def test_another_bias(self):
        for row in (0, 5):
            two, one = self.matrices()
            digest = check_weights._digest([[(one, 0, 8)]])
            one.bias[row] += 1
            self.assertNotEqual(digest, check_weights._digest([[(one, 0, 8)]]))
            for old, new in ((two, [one]), ([one], two)):
                self.assertRegex(check_weights._match(old, new, True)[0], "1 of 4 rows have other bias")

    def test_scale_of_zeros(self):
        """A scale does nothing where all numbers are zeros. Only two programs may differ there, and only there."""
        for bits, dtype in ((8, "i1"), (4, "u1")):
            for row, block, zeros, times, passed in ((2, 1, True, 2, True), (6, 0, True, 2, True), (2, 1, False, 2, False), (2, 1, True, np.nan, False)):
                two, one = self.matrices()
                for m in (*two, one):
                    m.bits, m.scales, m.codes = bits, np.repeat(m.scales, 2, axis=1), m.codes.astype(dtype)
                if zeros:
                    part, at = (two[0], row) if row < 4 else (two[1], row - 4)
                    part.codes[at, 3 * block : 3 * block + 3] = one.codes[row, 3 * block : 3 * block + 3] = 0
                one.scales[row, block] *= times
                with self.subTest(bits=bits, row=row, zeros=zeros, times=times):
                    self.assertIn("rows have other scales", check_weights._match(two, [one], True)[0])
                    for whole in (True, False):
                        reason, _, *told = check_weights._match(two, [one], whole, related=False)
                        self.assertEqual((reason is None, bool(told)), (passed, passed), reason)


if __name__ == "__main__":
    unittest.main()
