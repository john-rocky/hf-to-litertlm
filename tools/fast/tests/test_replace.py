"""Read every way a small download can stop and continue with a replacement."""
import hashlib
import io
import json
import runpy
import struct
import sys
import tempfile
import unittest
import zlib
from contextlib import redirect_stderr, redirect_stdout
from functools import lru_cache
from pathlib import Path
from unittest import mock

import flatbuffers
from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder import tflite_schema_py_generated as tfl

from fast import interrupted, replace
from fast.pack import head, write_sections

CLI = Path(__file__).resolve().parent.parent / "fast.py"
PAGE = 16384
KIND = schema.AnySectionDataType
BINARY, GRAPH, WEIGHTS, TOK = KIND.GenericBinaryData, KIND.TFLiteModel, KIND.TFLiteWeights, KIND.HF_Tokenizer_Zlib
MAIN, EYES, ADAPTER = "tf_lite_prefill_decode", "tf_lite_vision_encoder", "tf_lite_vision_adapter"
TYPES = {number: name for name, number in vars(schema.VData).items() if isinstance(number, int)}


def graph(model_type, name):
    tensor = tfl.TensorT(shape=[1], type=tfl.TensorType.FLOAT32, name=b"port", hasRank=True)
    subgraph = tfl.SubGraphT(tensors=[tensor], inputs=[0], outputs=[0], operators=[], name=b"main")
    model = tfl.ModelT(version=3, description=name, buffers=[tfl.BufferT()], subgraphs=[subgraph])
    builder = flatbuffers.Builder()
    builder.Finish(model.Pack(builder), b"TFL3")
    return GRAPH, {"model_type": model_type}, bytes(builder.Output())


def tokenizer(text):
    data = json.dumps({"token": text}).encode()
    return TOK, {}, struct.pack("<Q", len(data)) + zlib.compress(data)


def make_file(path, parts, *, pages=22, end=None, stamp="one", version=(1, 9, 0), order=None):
    raw, table = bytearray(pages * PAGE), []
    for i, (kind, items, data) in enumerate(parts, 1):
        begin = i * PAGE
        raw[begin:begin + len(data)] = data
        table.append((kind, items, begin, begin + len(data)))
    tree = head({"stamp": stamp, "number": ("Int32", -82)}, table if order is None else [table[i] for i in order])
    end = end or 32 + len(tree)
    assert 32 + len(tree) <= end <= PAGE
    raw[:32 + len(tree)] = b"LITERTLM" + struct.pack("<4IQ", *version, 0, end) + tree
    path.write_bytes(raw)
    return table


def read_notes(count, get):
    found = []
    for i in range(count):
        entry = get(i)
        data = entry.Value()
        value = getattr(schema, TYPES[entry.ValueType()])()
        value.Init(data.Bytes, data.Pos)
        found.append((entry.Key(), entry.ValueType(), value.Value()))
    return tuple(found)


@lru_cache(maxsize=32)
def read_header(front):
    if front[:8] != b"LITERTLM":
        return None
    end, root = struct.unpack_from("<QI", front, 24)
    if not 4 <= root <= end - 36 or len(front) != end:
        return None
    data = schema.LiteRTLMMetaData.GetRootAs(front[32:], 0)
    system, table = data.SystemMetadata(), data.SectionMetadata()
    sections = []
    for i in range(table.ObjectsLength()):
        part = table.Objects(i)
        notes = read_notes(part.ItemsLength(), part.Items)
        sections.append((part.DataType(), notes, part.BeginOffset(), part.EndOffset()))
    return struct.unpack_from("<III", front, 8), read_notes(system.EntriesLength(), system.Entries), tuple(sections)


def read_download(old, out, cut):
    def take(begin, end):
        if cut <= begin:
            return out[begin:end]
        if cut >= end:
            return old[begin:end]
        return old[begin:cut] + out[cut:end]

    end, = struct.unpack("<Q", take(24, 32))
    header = read_header(take(0, min(end, len(out))))
    if header is None:
        return None
    version, notes, sections = header
    parts = []
    for kind, items, begin, end in sections:
        if not 0 <= begin <= end <= len(out):
            return None
        if kind == BINARY and any(key == b"note" and value == b"Kept for downloads that began with an earlier file." for key, _, value in items):
            continue
        parts.append((kind, items, take(begin, end)))
    return version, notes, parts


class Replace(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new, self.out, self.report = [Path(folder.name) / n for n in ("old.litertlm", "new.litertlm", "out.litertlm", "report.json")]
        self.main = graph(MAIN, "main")
        self.weights = WEIGHTS, {"model_type": MAIN}, b"weights"
        self.eyes, self.fixed = graph(EYES, "old eyes"), (BINARY, {}, b"same bytes")

    def call(self, status=0):
        main = runpy.run_path(str(CLI))["main"]
        argv = [str(CLI), "replace", *map(str, (self.old, self.new, self.out)), "--json", str(self.report)]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(interrupted, "listen"), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            result = main()
        text = out.getvalue() + err.getvalue()
        self.assertEqual(result, status, text)
        self.assertNotIn("Traceback", text)
        self.assertTrue(self.report.exists())
        report = json.loads(self.report.read_text())
        self.assertEqual(report["exit"], status)
        if status:
            self.assertEqual(set(self.out.parent.iterdir()), {self.old, self.new, self.report})
        if status == 3:
            self.assertTrue(text.endswith("Give the new file another name.\n"), text)
        return report, text

    def assert_aligned(self, path):
        """Every number of eight bytes in the header stands at a multiple of eight, as the runtime demands."""
        raw = path.read_bytes()
        end, = struct.unpack_from("<Q", raw, 24)
        table = schema.LiteRTLMMetaData.GetRootAs(raw[32:end], 0).SectionMetadata()
        for i in range(table.ObjectsLength()):
            part = table.Objects(i)._tab
            for field in (6, 8):
                if part.Offset(field):
                    self.assertEqual((part.Pos + part.Offset(field)) % 8, 0)

    def mixtures(self, old, new, out, report, *, keep_version=False, room=False):
        a, b, c = (path.read_bytes() for path in (old, new, out))
        was, want = read_download(a, a, 0), read_download(b, b, 0)
        self.assertIsNotNone(was)
        self.assertIsNotNone(want)
        if keep_version:
            want = was[0], *want[1:]
        self.assertEqual(read_download(c, c, 0), want)
        self.assert_aligned(out)
        self.assertEqual(c[PAGE:len(a)], a[PAGE:])
        for part in report["appended"]:
            self.assertGreaterEqual(part["begin"], len(a))
            self.assertEqual(part["begin"] % PAGE, 0)
        stops = set(range(report["resume"]["new_up_to"] + 1, report["resume"]["old_from"]))
        self.assertEqual(stops, set() if room else set(range(26, 34)))
        for n in range(len(a) + 1):
            value = read_download(a, c, n)
            if n in stops:
                if value is not None:
                    self.fail(f"The header at cut {n} read successfully.")
            elif value != (want if n < 34 else was):
                self.fail(f"Cut {n} did not read as a whole release.")

    def test_one_changed_picture_graph(self):
        old = [self.main, self.weights, self.eyes]
        new = [self.main, self.weights, graph(EYES, "new eyes")]
        make_file(self.old, old, stamp="old")
        make_file(self.new, new, stamp="new")
        report, text = self.call()
        self.assertEqual(report["reused"], 2)
        self.assertEqual([(i["part"], i["begin"]) for i in report["appended"]], [(3, self.old.stat().st_size)])
        self.assertIn(report["output"]["sha256"], text)
        self.mixtures(self.old, self.new, self.out, report)

    def test_header_with_room(self):
        """No cut is lost where the header of the old file declares room, also not for a file that is replaced twice."""
        first, second, third = ([self.main, self.weights, graph(EYES, f"{name} eyes")] for name in ("old", "new", "third"))
        original = self.old
        make_file(self.old, first, stamp="old", end=PAGE)
        make_file(self.new, second, stamp="new")
        report, text = self.call()
        self.assertNotIn("does not open", text)
        self.assertEqual([i for i, (a, b) in enumerate(zip(self.old.read_bytes()[:64], self.out.read_bytes()[:64])) if a != b], [33])
        self.mixtures(self.old, self.new, self.out, report, room=True)
        self.old, self.out = self.out, self.out.with_name("out-third.litertlm")
        self.report.unlink()
        make_file(self.new, third, stamp="three")
        report, _ = self.call()
        self.mixtures(self.old, self.new, self.out, report, room=True)
        self.mixtures(original, self.new, self.out, report, room=True)

    def test_a_file_without_data_holds_the_room_that_it_declares(self):
        nothing, one = (BINARY, {}, lambda: []), (BINARY, {}, lambda: [b"1"])
        for n, (parts, pages) in enumerate((([], 1), ([nothing], 1), ([one, nothing], 2))):
            path = self.old.with_name(f"empty{n}.litertlm")
            self.assertEqual(write_sections(path, parts)["bytes"], pages * PAGE)
            self.assertEqual(struct.unpack_from("<Q", path.read_bytes(), 24)[0], PAGE)

    def test_going_back_adds_nothing(self):
        make_file(self.old, [self.main, self.weights, self.eyes], stamp="old", end=PAGE)
        make_file(self.new, [self.main, self.weights, graph(EYES, "new eyes")], stamp="new")
        self.call()
        first, self.old, self.new, self.out = self.old, self.out, self.old, self.out.with_name("out-back.litertlm")
        self.report.unlink()
        report, _ = self.call()
        self.assertEqual((report["reused"], report["appended"], report["output"]["bytes"]), (3, [], report["old"]["bytes"]))
        self.mixtures(self.old, first, self.out, report, room=True)

    def test_too_little_room(self):
        make_file(self.old, [self.main, self.weights, self.eyes], end=1024)
        make_file(self.new, [self.main, self.weights, graph(EYES, "new eyes")])
        report, text = self.call()
        self.assertIn("One that stopped after 26 to 33 bytes does not open", text)
        self.mixtures(self.old, self.new, self.out, report)

    def test_table_that_reaches_into_the_room(self):
        make_file(self.old, [self.main, self.weights, self.eyes], end=PAGE)
        make_file(self.new, [self.main, self.weights, graph(EYES, "new eyes")])
        with mock.patch.object(replace, "SLACK", -40):
            _, text = self.call(1)
        self.assertIn("reaches into the room", text)

    def test_two_changed_graphs_with_a_used_part_between(self):
        first = [self.eyes, self.fixed, graph(ADAPTER, "old adapter")]
        next_ = [graph(EYES, "new eyes"), self.fixed, graph(ADAPTER, "new adapter")]
        layout = make_file(self.old, first)
        make_file(self.new, next_)
        report, _ = self.call()
        self.assertEqual(report["reused"], 1)
        raw = self.out.read_bytes()
        end, = struct.unpack_from("<Q", raw, 24)
        parts = read_header(raw[:end])[2]
        self.assertEqual([(kind, begin, end) for kind, _, begin, end in parts[3:]], [(BINARY, *layout[i][2:]) for i in (0, 2)])
        self.mixtures(self.old, self.new, self.out, report)

    def test_changed_tokenizer(self):
        make_file(self.old, [tokenizer("one"), self.main, self.weights])
        make_file(self.new, [tokenizer("two"), self.main, self.weights])
        report, _ = self.call()
        self.assertEqual([i["kind"] for i in report["appended"]], ["HF_Tokenizer_Zlib"])
        self.mixtures(self.old, self.new, self.out, report)

    def test_changed_notes_about_the_model(self):
        """The browser package reads from front to back and wants these notes in front of the graphs."""
        about = lambda text: (KIND.LlmMetadataProto, {}, text)
        make_file(self.old, [about(b"one"), self.main, self.weights])
        make_file(self.new, [about(b"another"), self.main, self.weights])
        _, text = self.call(3)
        self.assertIn("LlmMetadataProto", text)
        self.report.unlink()
        make_file(self.new, [about(b"one"), self.main, self.weights], stamp="new")
        self.call()

    def test_notes_of_zero(self):
        """A builder leaves out a zero, and the note still has its type."""
        note = lambda *value: (BINARY, {"tuned": value}, b"same bytes")
        for value in (("Bool", False), ("Float32", 0.0), ("Double", 0.0), ("Int32", 0), ("Bool", True)):
            with self.subTest(value):
                make_file(self.old, [self.eyes, note(*value)])
                make_file(self.new, [graph(EYES, "new eyes"), note(*value)])
                self.call()
                self.out.unlink()
                self.report.unlink()

    def test_any_length_of_a_note(self):
        """A builder that has to grow in the middle of its padding laid the table at a place that no old header leads to."""
        make_file(self.old, [self.eyes, self.fixed])
        old = replace.File(self.old)
        for length in range(700, 1100, 4):
            make_file(self.new, [self.eyes, self.fixed], stamp="x" * length)
            new = replace.File(self.new)
            table, left, _, _ = replace.places(old, new)
            for root in (12, 16):
                old.root = root
                self.assertEqual(replace.make_front(old, new, table, left)[1] % 8, 0)

    def test_table_at_a_wrong_multiple(self):
        make_file(self.old, [self.eyes, self.fixed])
        make_file(self.new, [graph(EYES, "new eyes"), self.fixed])
        front = replace.make_front
        with mock.patch.object(replace, "make_front", lambda *a: (front(*a)[0], 4)):
            _, text = self.call(1)
        self.assertIn("multiple of 8", text)

    def test_a_graph_that_nothing_names(self):
        make_file(self.old, [(GRAPH, {}, self.main[2]), (WEIGHTS, {}, self.weights[2])])
        make_file(self.new, [(GRAPH, {}, graph(MAIN, "changed")[2]), (WEIGHTS, {}, self.weights[2])])
        _, text = self.call(3)
        self.assertIn("main graph changed", text)

    def test_changed_items_and_order(self):
        make_file(self.old, [self.eyes, self.fixed])
        make_file(self.new, [self.eyes, (BINARY, {"changed": "yes", "typed": ("UInt64", 2**59)}, self.fixed[2])], order=[1, 0])
        report, _ = self.call()
        self.assertEqual(report["reused"], 2)
        self.assertEqual(report["appended"], [])
        self.mixtures(self.old, self.new, self.out, report)

    def test_one_more_part_and_one_less(self):
        first, next_ = [self.eyes], [self.eyes, self.fixed]
        for before, after in ((first, next_), (next_, first)):
            with self.subTest(count=len(after)):
                make_file(self.old, before)
                make_file(self.new, after)
                report, _ = self.call()
                self.mixtures(self.old, self.new, self.out, report)
                self.out.unlink()
                self.report.unlink()

    def test_unnamed_binary_after_two_replacements(self):
        def release(path, data):
            make_file(path, [self.main, (BINARY, {}, data), (BINARY, {"name": "unused part 1"}, b"active")], pages=25, end=PAGE)

        release(self.old, b"old")
        for i, data in enumerate((b"new", b"neu"), 1):
            release(self.new, data)
            self.call()
            before, after = self.old.read_bytes(), self.out.read_bytes()
            self.assertEqual(after[PAGE:len(before)], before[PAGE:])
            parts = read_header(after[:PAGE])[2]
            lookup = {}
            for kind, items, start, end in parts:
                name = next((v for k, _, v in items if k == b"name"), b"")
                lookup[kind, name] = after[start:end]
            self.assertEqual(lookup[BINARY, b""], data)
            self.assertEqual(lookup[BINARY, b"unused part 1"], b"active")
            self.assertEqual(len(lookup), len(parts))
            self.assertEqual(lookup[BINARY, b"unused part 2"], b"old")
            if i == 2:
                self.assertEqual(lookup[BINARY, b"unused part 3"], b"new")
            self.old, self.out = self.out, self.out.with_name("third.litertlm")
            self.report.unlink()

    def test_replace_again_and_skip_a_release(self):
        original = self.old
        make_file(original, [self.eyes, self.fixed], stamp="one")
        make_file(self.new, [graph(EYES, "new eyes"), self.fixed], stamp="two")
        report, _ = self.call()
        self.mixtures(self.old, self.new, self.out, report)
        self.old, self.out = self.out, self.out.with_name("out-third.litertlm")
        self.report.unlink()
        make_file(self.new, [graph(EYES, "third eyes"), self.fixed], stamp="three")
        report, _ = self.call()
        self.mixtures(self.old, self.new, self.out, report)
        self.mixtures(original, self.new, self.out, report)

    def test_keeps_the_other_version_numbers(self):
        make_file(self.old, [self.eyes])
        make_file(self.new, [graph(EYES, "new eyes")], version=(1, 12, 2))
        report, text = self.call()
        self.assertIn("OUT keeps OLD's version 1.9.0.", text)
        self.mixtures(self.old, self.new, self.out, report, keep_version=True)

    def test_refusals(self):
        for why in ("main graph changed", "more than 5 percent", "no room", "first version number", "nonzero bytes before", "nonzero bytes between", "nonzero bytes after"):
            with self.subTest(why=why):
                a = [self.main, self.weights, self.eyes]
                b = [self.main, self.weights, graph(EYES, "new eyes")]
                if why == "main graph changed":
                    b[0] = graph(MAIN, "changed main")
                if why == "more than 5 percent":
                    a.append(graph(ADAPTER, "old adapter"))
                    b.append(graph(ADAPTER, "new adapter"))
                pages = 5 if why == "more than 5 percent" else 22
                layout = make_file(self.old, a, pages=pages, stamp="x" * 15700 if why == "no room" else "one")
                make_file(self.new, b, pages=pages, version=(2, 9, 0) if why == "first version number" else (1, 9, 0))
                if why.startswith("nonzero"):
                    at = {"before": PAGE - 1, "between": layout[0][3], "after": layout[-1][3]}[why.split()[-1]]
                    with self.old.open("r+b") as f:
                        f.seek(at)
                        f.write(b"!")
                _, text = self.call(3)
                self.assertIn(why if not why.startswith("nonzero") else "nonzero bytes outside", text)
                self.report.unlink()

    def test_reused_main_graph_would_follow_reused_weights(self):
        make_file(self.old, [(WEIGHTS, {"model_type": EYES}, self.weights[2]), self.main])
        make_file(self.new, [self.main, self.weights])
        _, text = self.call(3)
        self.assertIn("main graph would follow its weights", text)

    def test_unusable_input(self):
        make_file(self.old, [self.eyes])
        self.new.write_bytes(b"not a model")
        self.call(2)

    def test_new_with_a_wrong_sum(self):
        kind, notes, data = graph(EYES, "new eyes")
        make_file(self.old, [self.eyes])
        for sum_of in (b"other bytes", data):
            with self.subTest(right=sum_of is data):
                make_file(self.new, [(kind, notes | {"sha256": hashlib.sha256(sum_of).hexdigest()}, data)])
                _, text = self.call(0 if sum_of is data else 2)
                if sum_of is not data:
                    self.assertIn("new.litertlm is damaged: section 1 (TFLiteModel) does not have the sha256", text)
                    self.report.unlink()

    def test_hash_notes(self):
        make_file(self.old, [self.eyes, self.fixed])
        kind, notes, data = self.eyes
        digest = hashlib.sha256(data).hexdigest().upper()
        for values in ({"sha256": ""}, {"sha256": "G" * 64}, {"sha256": "a" * 63}, {"sha256": ("Int32", 1)},
                       {"sha257": "a" * 64, "sha256": digest}, {"sha256": digest, "sha257": digest}):
            with self.subTest(values=values):
                make_file(self.new, [(kind, notes | values, data), self.fixed])
                self.new.write_bytes(self.new.read_bytes().replace(b"sha257", b"sha256"))
                with self.assertRaisesRegex(replace.Unusable, "damaged.*sha256"):
                    replace.Container(self.new).check_hashes()
                _, text = self.call(2)
                self.assertIn("sha256", text)
                self.report.unlink()
        make_file(self.new, [(kind, notes | {"sha256": digest}, data), self.fixed])
        _, text = self.call()
        self.assertIn("1 of 2 sections of NEW", text)

    def test_old_byte_changed_before_check(self):
        make_file(self.old, [self.eyes, self.fixed])
        make_file(self.new, [graph(EYES, "new eyes"), self.fixed])
        self.damage_written(1, PAGE, "stay in place from OLD")

    def test_new_part_changed_before_check(self):
        make_file(self.old, [self.eyes, self.fixed])
        make_file(self.new, [graph(EYES, "new eyes"), self.fixed])
        self.damage_written(1, self.old.stat().st_size, "did not come through whole")

    def damage_written(self, status, at, why):
        write = replace.write_layout

        def damaged(file, *args):
            write(file, *args)
            file.seek(at)
            file.write(b"!")

        with mock.patch.object(replace, "write_layout", damaged):
            _, text = self.call(status)
        self.assertIn(why, text)

    def test_unused_part_omitted_before_check(self):
        make_file(self.old, [self.eyes, self.fixed])
        make_file(self.new, [graph(EYES, "new eyes"), self.fixed])
        front = replace.make_front
        with mock.patch.object(replace, "make_front", lambda old, new, table, left: front(old, new, table, left[1:])):  # noqa: E731
            _, text = self.call(1)
        self.assertIn("nonzero bytes outside its parts", text)


if __name__ == "__main__":
    unittest.main()
