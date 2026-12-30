"""The fixed questions and the length of a copy prompt."""
import hashlib
import io
import json
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fast import questions as q  # noqa: E402
from fast.errors import Unusable  # noqa: E402

PREFIX_DIGESTS = {
    "sums": "64458dddac15e1e226040564350ff023c3fd3e3f54ca17a4eded9feb84cb107f",
    "only": "38f750c52822b7435efd991829dccede2cfb16eae2c2626d30c739d642a0c541",
}


class Questions(unittest.TestCase):
    def test_full_arithmetic_digests(self):
        for name, digest in (
            ("sums", "b587a2d93f97fa9d0603483d673bb0a3bdf13c32c901dfc8244459d80021b0ab"),
            ("only", "b4b263d2dc36da6f94d5d9c858c16f63ec9dba46066bab0a07afcc76fa4c28da"),
            ("sums2", "ba50d70c6b12e56e57f733313871843e195e6517ed5440ca8799ffc7756361c1"),
            ("only2", "5a79ec9551775eae9a2493adc8a994c1167d70867365caa5996026a5365cfdf9"),
        ):
            rows = q.questions(name)
            self.assertEqual(len(rows), 1000)
            self.assertEqual(q.digest(rows), digest)
            self.assertEqual([row["answer"] for row in rows], q.answers(name, None))
            self.assertEqual(q.questions(name, 401), rows[:401])
            for kind in q.KINDS:
                self.assertEqual(sum(row["kind"] == kind for row in rows), 250)

    def test_first_larger_than_the_machine_limit(self):
        self.assertEqual(q.questions("sums", sys.maxsize + 1), q.questions("sums"))

    def test_first_400_digests(self):
        for name, digest in PREFIX_DIGESTS.items():
            rows = q.questions(name)
            self.assertEqual(q.digest(rows[:400]), digest)
            self.assertEqual(q.questions(name, 400), rows[:400])
            self.assertEqual(q.questions(name, 401), rows[:401])

    def test_sums_in_order(self):
        rows = q.questions(["sums"])
        self.assertEqual(len(rows), q.SIZES["sums"])
        for n, text, answer in ((1, "17 + 25", "42"), (2, "27 + 88", "115"), (201, "35 - 11", "24"),
                                (301, "47 times 6", "282"), (400, "26 times 5", "130")):
            self.assertEqual(rows[n - 1], q.question("sums", n, f"What is {text}? Answer briefly.", answer))
        kinds = [row["kind"] for row in rows]
        expected = [kind for count in (100, 150) for kind in q.KINDS for _ in range(count)]
        self.assertEqual(kinds, expected)
        self.assertEqual([row["kind"] for row in q.questions("only")], kinds)
        for row in rows + q.questions("only"):
            self.assertEqual(q.kind_of({k: row[k] for k in ("set", "id")}), row["kind"])
        old = [{key: value for key, value in row.items() if key != "kind"} for row in rows]
        self.assertEqual(q.digest(rows), q.digest(old))

    def test_distinct_calculations_and_product_coverage(self):
        keys = set()
        for sums, only in zip(q.questions("sums,sums2"), q.questions("only,only2"), strict=True):
            pattern = r"(\d+) (\+|-|times) (\d+)"
            a, op, b = re.search(pattern, sums["question"]).groups()
            self.assertEqual(re.search(pattern, only["question"]).groups(), (a, op, b))
            a, b = int(a), int(b)
            key = (op, *sorted((a, b))) if op == "+" else (op, a, b)
            self.assertNotIn(key, keys)
            keys.add(key)
            if len(keys) == 1000:
                first = keys.copy()
            self.assertEqual(int(sums["answer"]), {"+": a + b, "-": a - b, "times": a * b}[op])
            self.assertEqual(only["answer"], sums["answer"])
        self.assertEqual(len(keys), 2000)
        later = {(a, b) for op, a, b in keys - first if op == "times"}
        self.assertEqual(len(later), 250)
        self.assertTrue(all(12 <= a <= 149 and 3 <= b <= 9 for a, b in later))
        products = {(a, b) for op, a, b in first if op == "times"}
        possible = {(a, b) for a in range(12, 50) for b in range(3, 10)}
        self.assertEqual((len(products), len(possible)), (250, 266))
        self.assertLess(products, possible)

    def test_only_and_first(self):
        only, sums = q.questions(["only", "sums"], 1)
        self.assertEqual(only, q.question("only", 1, "My cat is called Biscuit. What is 17 + 25? Reply with the number only.", 42))
        self.assertEqual(sums["answer"], only["answer"])
        self.assertNotEqual(q.digest([only, sums]), q.digest([sums, only]))

    def test_copies(self):
        def count(text):
            return len(re.findall(r"\d|[A-Za-z]+|[^\w\s]", text))

        rows = q.questions(["copies"], copies=q.copies(count, 4096))
        self.assertEqual(len(rows), 57)
        self.assertEqual(len({r["answer"] for r in rows}), 57)
        self.assertEqual(len({tuple(r["question"].split()[:4]) for r in rows}), 57)
        for i, row in enumerate(rows):
            text, number = row["question"], row["answer"]
            self.assertRegex(number, r"^[0-9]{48}$")
            self.assertIn(f"\n\nSerial number: {number}\n\n", text)
            self.assertTrue(text.endswith(q.COPY_END))
            length = 200 + (q.COPY_ROOM - 400) * (i // 3) // 18
            self.assertLessEqual(count(text), length)
            self.assertGreaterEqual(count(text), length - 9)
        self.assertEqual(q.questions(["copies"], 6, copies=q.copies(count, 4096)), rows[:6])

    def test_copy_targets_stop_growing(self):
        count = lambda text: len(text.split())
        rows = list(q.copies(count, 4096))
        for room in (4032, 32768):
            self.assertEqual(list(q.copies(count, room)), rows)
        self.assertNotEqual(list(q.copies(count, 2048)), rows)
        self.assertEqual(q.digests(rows + q.questions("only"))["set_sha256"],
                         {"copies": q.digest(rows), "only": q.digest(q.questions("only"))})

    def test_incomplete_download(self):
        import http.client

        with (mock.patch("fast.pieces.urllib.request.urlopen") as download, mock.patch("fast.pieces.time.sleep"),
              self.assertRaisesRegex(Unusable, "could not be fetched")):
            download.return_value.read.side_effect = http.client.IncompleteRead(b"part")
            q.questions("problems", 1)
        self.assertEqual(download.call_count, 3)

    def test_the_source_file_is_checked(self):
        data = "\n".join(json.dumps({"question": f"Problem {i}?", "answer": "Work here.\n#### 1,000"}) for i in range(310)).encode()
        source = (*q.SOURCE[:3], hashlib.sha256(data).hexdigest())
        with (mock.patch.object(q, "SOURCE", source),
              mock.patch("fast.pieces.urllib.request.urlopen", return_value=io.BytesIO(data)) as download,
              mock.patch("fast.pieces.time.sleep")):
            rows = q.questions(["problems"])
            self.assertEqual(len(rows), 300)
            self.assertEqual(rows[-1], q.question("problems", 300, "Problem 299?" + q.PROBLEM_END, 1000))
            download.assert_called_once_with("https://raw.githubusercontent.com/" + "/".join(source[:3]), timeout=60)
            download.return_value = io.BytesIO(b"another file")
            with self.assertRaisesRegex(Unusable, "not the file of that commit"):
                q.questions(["problems"], 1)

    def test_steps_can_share_a_target(self):
        copies = list(q.copies(lambda text: len(text.split()), 400))
        self.assertEqual(len(copies), 19 * 3)
        self.assertEqual(len({len(x["question"].split()) for x in copies}), 1)
        self.assertIn("unbroken", q.COPY_END)

    def test_end_alone_can_exceed_the_target(self):
        with self.assertRaises(Unusable):
            q._with_words(["one"], 2, len, "123")
