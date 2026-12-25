"""Some exporters keep the values in the cache in the order of the keys, [1, heads, slots, width], as in the public file of Nanbeige 4.3. A small
random file of that kind is read like any other and written anew. The new graph has the values by their width first, so the section that
tells the runtime along which axis a cache grows has to follow: the runtime takes the smallest size on these axes for the longest context.
No download; about half a minute.

    python -m unittest tests.test_value_order        or        python tests/test_value_order.py"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from litert_lm_builder.runtime.proto.executor_metadata_pb2 import ExecutorMetadata

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from tiny_file import write_tiny_file  # noqa: E402

from fast.container import Container  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.pack import write_sections  # noqa: E402
from fast.read_lm import read  # noqa: E402
from fast.rewrite import Rewrite, kinds  # noqa: E402


def axes(path):
    """{which cache: the axis along which it grows}, as the file tells the runtime."""
    data = [c.data(s) for c in [Container(str(path))] for s in c.sections if s.kind == "ExecutorMetadataProto"]
    return {b.decode_input_name[:10]: b.sequence_axis for b in ExecutorMetadata.FromString(data[0]).llm_executor_metadata.state_buffers}


class ValueOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.old, cls.usual = Path(cls.folder.name) / "old.litertlm", Path(cls.folder.name) / "usual.litertlm"
        write_tiny_file(cls.old, values_like_keys=True)
        write_tiny_file(cls.usual)

    def test_read(self):
        old = read(self.old)
        self.assertEqual(old.config, read(self.usual).config)
        self.assertLess(old.prove(), 1e-10)

    def test_added_operators_do_not_count(self):
        self.assertEqual(kinds(read(self.old).model), kinds(read(self.usual).model))

    def test_order_that_can_not_be_told(self):
        """As many slots as a head has numbers: the sizes do not tell the two orders apart, and the wrong one is seen by the proof."""
        path = Path(self.folder.name) / "square.litertlm"
        write_tiny_file(path, values_like_keys=True, cache=16, prompts=(8,))
        with self.assertRaises(Refused):
            read(path).prove()

    def test_command(self):
        new = Path(self.folder.name) / "new.litertlm"
        done = subprocess.run([sys.executable, str(HERE.parent / "fast.py"), "file", str(self.old), str(new), "--threads", "2", "--no-gpu"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(axes(self.old), {"kv_cache_k": 2, "kv_cache_v": 2})
        self.assertEqual(axes(new), {"kv_cache_k": 2, "kv_cache_v": 3})

    def altered(self, name, change):
        """The old file with other sections: change(section, its data) gives [(notes, data)]."""
        c, path = Container(str(self.old)), Path(self.folder.name) / name
        parts = [(s.number, notes, lambda data=data: [data]) for s in c.sections for notes, data in change(s, bytes(c.data(s)))]
        write_sections(path, parts, c.system, c.version)
        return path

    def test_another_reader_of_the_cache(self):
        """A second graph, such as one that guesses the next tokens, would read the values in the order of the old file."""
        twice = lambda s, data: [(s.items, data)] + ([(s.items | {"model_type": "tf_lite_guess"}, data.replace(b"decode", b"guess_"))] if s.kind == "TFLiteModel" else [])
        plan = Rewrite(self.altered("twice.litertlm", twice))
        self.assertRaisesRegex(Refused, "reads the cache", plan.write, Path(self.folder.name) / "never.litertlm")

    def test_damaged_notes(self):
        noise = lambda s, data: [(s.items, b"\xff\xff\xff\xff\x07 no message" if s.kind == "ExecutorMetadataProto" else data)]
        plan = Rewrite(self.altered("noise.litertlm", noise))
        self.assertRaisesRegex(Unusable, "is damaged", plan.write, Path(self.folder.name) / "never.litertlm")


if __name__ == "__main__":
    unittest.main()
