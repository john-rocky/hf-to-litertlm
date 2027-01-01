"""Draft from range requests, without a connection to the Hub."""
import hashlib
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO, StringIO
from pathlib import Path
from threading import Barrier, Thread
from unittest.mock import patch

import httpx2
import numpy as np

from huggingface_hub import HfFileSystem

from fast import read_hf
from fast.container import Container
from fast.errors import Refused, Unusable
from fast.find_model import Source
from fast.look_ahead_weights import selected
from tests.test_draft_kinds import arguments, checkpoint, old_file
from tests.test_drafter import write_tensors

TABLE = "model.embed_tokens.weight"
LAYER, TOKENS = "a.safetensors", "b.safetensors"
SHAPE = 1024, 64


def encode(head, body):
    text = json.dumps(head).encode()
    return len(text).to_bytes(8, "little") + text + body


class Downloads(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.root / "snapshot"
        self.folder.mkdir()
        self.enterContext(patch("huggingface_hub.constants.HF_HOME", str(self.root)))
        self.fs = self.enterContext(patch("huggingface_hub.HfFileSystem")).return_value
        self.fs.open.side_effect = self.open
        self.reads, self.words = [], []
        self.fail = self.url = None
        self.whole = self.enterContext(patch("fast.find_model.download", side_effect=self.download))
        x = np.arange(64, dtype="f4")
        self.table = np.arange(65536, dtype="f4").reshape(SHAPE)
        self.shards({LAYER: {"mtp.a": x, "gap": x, "mtp.b": x + 1, "unused": self.table},
                     TOKENS: {TABLE: self.table, "other": x}})

    def shards(self, parts):
        self.data, self.index = {}, {}
        for file, tensors in parts.items():
            write_tensors(self.root / file, tensors)
            self.data[file] = (self.root / file).read_bytes()
            self.index.update(dict.fromkeys(tensors, file))
        self.save_index()

    def save_index(self):
        (self.folder / read_hf.INDEX).write_text(json.dumps({"weight_map": self.index}))

    def source(self, revision="abc"):
        sizes = {file: len(data) for file, data in self.data.items()}
        if (index := self.folder / read_hf.INDEX).is_file():
            sizes[index.name] = index.stat().st_size
        return Source(self.folder, "org/model", revision, sizes=sizes)

    def open(self, path, mode, revision, cache_type):
        file = Path(path).name
        self.assertEqual((path, mode, cache_type), (f"org/model/{file}", "rb", "none"))

        class Remote(BytesIO):
            def read(stream, count):
                self.reads.append((revision, file, stream.tell(), count))
                if self.fail == "ignore":
                    return self.data[file]
                if len(self.reads) == self.fail:
                    return stream.read1(count // 2)
                return stream.read1(count)

        remote = Remote(self.data[file])
        if self.url:
            remote.url = lambda: self.url + "/" + file
        return remote

    def download(self, name, revision, files):
        for file in files:
            (self.folder / file).write_bytes(self.data[file])
        return self.folder

    def select(self, source=None):
        return selected(source or self.source(), self.words.append, SHAPE)

    def test_ranges_and_reuse(self):
        source = self.source()
        with patch("shutil.disk_usage") as disk:
            disk.return_value.free = 20000
            found = self.select(source)
        self.assertEqual(set(found), {"mtp.a", "mtp.b", TABLE})
        self.assertIn("the look-ahead layer", self.words[0])
        self.assertIn(" GB of ", self.words[0])
        self.assertEqual([n for _, file, _, n in self.reads if file == LAYER][2:], [768])
        rows = np.linspace(0, 1023, 64).astype(int)
        start = read_hf.read_header(self.root / TOKENS)[TABLE][2]
        self.assertEqual([(i, n) for _, file, i, n in self.reads if file == TOKENS][2:], [(start + 256 * i, 256) for i in rows])
        self.assertEqual(source.extract["table_rows"], rows.tolist())
        self.assertFalse(source.extract["cached"])
        self.assertFalse(list(self.folder.glob("*.safetensors")))
        self.assertFalse(source.weights())
        self.assertEqual(source.missing(), [LAYER, TOKENS])
        self.reads.clear()
        self.assertEqual(self.select(source), found)
        self.assertTrue(source.extract["cached"])
        self.assertEqual(self.reads, [])
        different = self.select(self.source("def"))
        self.assertNotEqual(found[TABLE][0], different[TABLE][0])
        self.assertEqual({rev for rev, *_ in self.reads}, {"def"})
        self.whole.assert_not_called()

    def test_local_and_remote(self):
        for local, name in [(LAYER, "mtp.a"), (TOKENS, TABLE)]:
            with self.subTest(local=local):
                path = self.folder / local
                path.write_bytes(self.data[local])
                self.reads.clear()
                source = self.source()
                found = self.select(source)
                self.assertEqual(found[name][0], path)
                self.assertNotIn(name, source.extract["tensors"])
                self.assertEqual({file for _, file, *_ in self.reads}, set(self.data) - {local})
                path.unlink()

    def test_damaged_cache_is_replaced(self):
        source = self.source()
        path, _, _, at = self.select(source)["mtp.a"]
        good = path.read_bytes()
        for offset in (0, at):
            damaged = bytearray(good)
            damaged[offset] ^= 1
            path.write_bytes(damaged)
            self.reads.clear()
            self.select(source)
            self.assertFalse(source.extract["cached"])
            self.assertTrue(self.reads)
            self.assertEqual(path.read_bytes(), good)
            self.assertEqual(source.extract["file_sha256"], hashlib.sha256(good).hexdigest())

    def test_missing_indexed_layer_locally_and_on_fallback(self):
        self.index["mtp.ghost"] = LAYER
        self.save_index()
        self.fail = "ignore"
        for where in ("fallback", "local"):
            with self.subTest(where), self.assertRaisesRegex(Refused, "mtp.ghost"):
                self.select()
        self.assertEqual(self.whole.call_count, 2)

    def test_wrong_http_ranges_do_not_fetch_shards(self):
        from contextlib import nullcontext

        self.url = "https://example.invalid"
        for status in (416, 206):
            response = httpx2.Response(status, headers={"Content-Range": "bytes 1-8/9"}, request=httpx2.Request("GET", self.url))
            with patch("huggingface_hub.utils.http_stream_backoff", return_value=nullcontext(response)):
                with self.assertRaisesRegex(Unusable, "size and revision"):
                    self.select()
            self.whole.assert_not_called()

    def test_space_before_payload(self):
        with patch("shutil.disk_usage") as disk:
            disk.return_value.free = 1
            with self.assertRaisesRegex(Unusable, "17,120 bytes.*1 byte free.*HF_HOME"):
                self.select()
        self.assertEqual(len(self.reads), 4)
        self.whole.assert_not_called()

    def test_interrupted_then_retry(self):
        self.fail = 7
        with self.assertRaisesRegex(Unusable, r"wrong number of bytes from the server \(128 of 256\)\. Download it again\."):
            self.select()
        self.assertFalse(list((self.root / "fast").rglob("*.safetensors")))
        self.assertFalse(list(self.root.rglob("partial")))
        self.whole.assert_not_called()
        self.assertIn(TABLE, self.select())

    def test_whole_reply(self):
        self.fail = "ignore"
        self.assertIn(TABLE, self.select())
        self.assertIn("whole", self.words[0])
        self.assertEqual(len(self.reads), 1)
        self.assertEqual(self.whole.call_count, 2)

    def test_two_runs(self):
        together = Barrier(2)

        def get():
            source = self.source()
            together.wait()
            self.select(source)
            return source.extract

        with ThreadPoolExecutor(2) as pool:
            a, b = [job.result() for job in [pool.submit(get), pool.submit(get)]]
        self.assertEqual(a["path"], b["path"])
        self.assertEqual(a["sha256"], b["sha256"])
        self.assertNotEqual(a["cached"], b["cached"])
        self.assertEqual(len(self.reads), 2 + 2 + 1 + 64)

    def test_bad_header(self):
        data = self.data[LAYER]
        start = 8 + int.from_bytes(data[:8], "little")
        self.data[LAYER] = b"\xff" * 8 + data[8:]
        with self.assertRaisesRegex(Unusable, "header length"):
            self.select()
        self.assertEqual(len(self.reads), 1)
        for change in (dict(data_offsets=[4, 260]), dict(data_offsets=[2**40, 2**40 + 256]),
                       dict(shape=[2**63]), dict(shape=[False]), dict(shape=[12]), dict(dtype="F16"), dict(dtype="X")):
            with self.subTest(change=change):
                head = json.loads(data[8:start])
                head["mtp.b"].update(change)
                self.data[LAYER] = encode(head, data[start:])
                self.reads.clear()
                with self.assertRaises(Unusable):
                    self.select()
                self.assertEqual(len(self.reads), 2)
        self.whole.assert_not_called()

    def test_index_that_contradicts_a_shard(self):
        for name in ("mtp.b", "unused", "mtp.absent"):
            before = self.index.get(name)
            self.index[name] = LAYER if before is None else TOKENS
            self.save_index()
            with self.assertRaisesRegex(Refused, "index"):
                self.select()
            self.index[name] = before
            if before is None:
                del self.index[name]
        self.whole.assert_not_called()

    def test_index_that_names_more_than_the_shard_holds(self):
        """An output matrix that is the token table can be in the list alone. Nothing here reads it."""
        self.index["lm_head.weight"] = LAYER
        self.save_index()
        self.assertNotIn("lm_head.weight", self.select())
        self.whole.assert_not_called()

    def test_single_file(self):
        (self.folder / read_hf.INDEX).unlink()
        self.data = {read_hf.ONE: self.data[LAYER]}
        self.assertEqual(set(self.select()), {"mtp.a", "mtp.b"})

    def test_huge_header_or_payload(self):
        (self.folder / read_hf.INDEX).unlink()
        self.data = {read_hf.ONE: (1 << 30).to_bytes(8, "little")}
        source = self.source()
        source.sizes[read_hf.ONE] = 1 << 40
        with self.assertRaisesRegex(Unusable, "header length"):
            self.select(source)
        self.assertEqual(len(self.reads), 1)
        head = {"mtp.a": dict(dtype="BF16", shape=[1 << 57, 4], data_offsets=[0, 1 << 60])}
        self.data[read_hf.ONE] = encode(head, b"")
        source.sizes[read_hf.ONE] = len(self.data[read_hf.ONE]) + (1 << 60)
        with self.assertRaisesRegex(Unusable, "HF_HOME"):
            self.select(source)
        self.assertEqual(len(self.reads), 3)

    def test_types_and_blocks(self):
        (self.folder / read_hf.INDEX).unlink()
        head = {"mtp.a": dict(dtype="BF16", shape=[8, 8], data_offsets=[0, 128]),
                "other": dict(dtype="I64", shape=[1], data_offsets=[128, 136]),
                "mtp.b": dict(dtype="F16", shape=[4], data_offsets=[136, 144])}
        self.data = {read_hf.ONE: encode(head, bytes(range(144)))}
        with patch("fast.look_ahead_download.BLOCK", 32):
            found = self.select()
        self.assertEqual([count for *_, count in self.reads][2:], [32, 32, 32, 32, 8])
        self.assertEqual(found["mtp.a"][1:3], ("BF16", [8, 8]))
        self.assertEqual(found["mtp.b"][1:3], ("F16", [4]))
        file = found["mtp.a"][0]
        self.assertEqual(file.read_bytes()[found["mtp.a"][3]:], bytes(range(128)) + bytes(range(136, 144)))

    def test_finished_file_and_report(self):
        data = checkpoint(self.root)
        old = old_file(self.root)
        (self.folder / "config.json").write_bytes((self.root / "config.json").read_bytes())
        self.shards({LAYER: {k: v for k, v in data.items() if k.startswith("mtp.") and k != "mtp.fc.weight"},
                     TOKENS: {k: data[k] for k in (TABLE, "lm_head.weight", "mtp.fc.weight")}})
        files = []
        for mode in ("extract", "whole"):
            if mode == "whole":
                self.download("org/model", "abc", self.data)
            path, report = self.root / (mode + ".litertlm"), self.root / (mode + ".json")
            args = arguments(old, "org/model", path, "--no-gpu", "--json", str(report))
            with patch("fast.find_model.ask_server", return_value=self.source()), redirect_stdout(StringIO()):
                self.assertEqual(args.run(args), 0)
            files.append(path.read_bytes())
            self.assertEqual(Container(path).system["drafter"], "org/model@abc")
            info = json.loads(report.read_text())["drafter"]
            self.assertEqual((info["name"], info["revision"]), ("org/model", "abc"))
            if mode == "extract":
                part = info["extract"]
                self.assertCountEqual(part["tensors"], [k for k in data if k == TABLE or k.startswith("mtp.")])
                body = b"".join((data[k][part["table_rows"]] if k == TABLE else data[k]).tobytes() for k in part["tensors"])
                self.assertEqual(part["sha256"], hashlib.sha256(body).hexdigest())
        self.assertEqual(*files)

    def answer(self, path, header):
        file = path.lstrip("/")
        data = self.data[file]
        span = header.removeprefix("bytes=")
        first, last = map(int, span.split("-"))
        self.reads.append((file, first, last))
        return {"Content-Range": f"bytes {span}/{len(data)}"}, data[first:last + 1]

    def test_http(self):
        fs = HfFileSystem(endpoint="https://example.invalid")
        self.enterContext(patch("huggingface_hub.HfFileSystem", return_value=fs))
        self.enterContext(patch.object(fs, "_repo_and_revision_exist", return_value=(True, None)))
        self.enterContext(patch.object(fs, "isdir", return_value=False))
        self.enterContext(patch.object(fs, "info", side_effect=lambda path, **kw: {"size": len(self.data[Path(path).name])}))
        for status in (206, 200):
            def reply(request):
                self.assertEqual(request.url.host, "example.invalid")
                self.assertTrue(request.url.path.startswith(f"/org/model/resolve/{status}/"))
                headers, body = self.answer(Path(request.url.path).name, request.headers["Range"])
                if status == 200:
                    return httpx2.Response(status, stream=httpx2.ByteStream(self.data[LAYER]))
                return httpx2.Response(status, headers=headers, stream=httpx2.ByteStream(body))

            with httpx2.Client(transport=httpx2.MockTransport(reply)) as client, patch("huggingface_hub.utils._http.get_session", return_value=client):
                self.reads.clear()
                found = self.select(self.source(str(status)))
                self.assertIn(TABLE, found)
                self.assertEqual(self.reads[0], (LAYER, 0, 7))
                self.assertEqual(len(self.reads), 69 if status == 206 else 1)
                self.assertEqual(self.whole.call_count, 0 if status == 206 else 2)

    def test_loopback(self):
        class Server(BaseHTTPRequestHandler):
            def do_GET(handler):
                headers, data = self.answer(handler.path, handler.headers["Range"])
                handler.send_response(206)
                handler.send_header("Content-Range", headers["Content-Range"])
                handler.send_header("Content-Length", str(len(data)))
                handler.end_headers()
                handler.wfile.write(data)

            def log_message(handler, *args):
                pass

        try:
            server = HTTPServer(("127.0.0.1", 0), Server)
        except PermissionError:
            self.skipTest("This machine does not allow a loopback server.")
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.enterContext(patch("huggingface_hub.utils.build_hf_headers", return_value={}))
        self.url = f"http://127.0.0.1:{server.server_port}"
        self.assertIn(TABLE, self.select())
        self.assertEqual(len(self.reads), 69)
