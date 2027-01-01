"""Recovery for a final shard whose size is wrong."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from types import SimpleNamespace
from unittest.mock import patch

import test_original
from fast import find_model, model, read_hf
from fast.errors import Unusable
from test_original import Folder, write_original


class Recovery(Folder):
    def test_short_delivery(self):
        test_original.Download.server(self, 2_500_000_000)
        parser = ArgumentParser()
        model.add_model_command(parser.add_subparsers())
        args = parser.parse_args(["model", "owner/model", str(self.folder / "new.litertlm"), "--bits", "8",
                                  "--threads", "1", "--no-gpu", "--no-test", "--context", "256", "--prompt-lengths", "16"])
        with patch.object(find_model.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)), redirect_stdout(StringIO()) as told:
            with self.assertRaisesRegex(Unusable, "hf download owner/model model.safetensors --revision 0123456789 --force-download"):
                args.run(args)
        self.assertIn("download  model.safetensors, 2.5 GB", told.getvalue())
        self.fetched.assert_called_once()

    def test_range_was_cut(self):
        source = find_model.Source(self.folder, "org/repo", "a branch", sizes={read_hf.ONE: 100})
        with patch.object(source, "open_weight", return_value=BytesIO(b"short")):
            with self.assertRaisesRegex(Unusable, "wrong number of bytes.*--revision 'a branch' --force-download"):
                source.one_tensor(read_hf.ONE, lambda _: None)

    def test_known_sizes_and_header(self):
        file = write_original(self.folder, "llama") / read_hf.ONE
        data = file.read_bytes()
        source = find_model.Source(self.folder, "org/repo", "abc", sizes={file.name: len(data)})
        with patch.object(find_model, "download") as fetch:
            source.get_weights(self.fail)
            for broken in (data[:-1], data + b"x", data[:6]):
                file.write_bytes(broken)
                for size in (None, len(data), len(broken)):
                    source.sizes[file.name] = size
                    with self.assertRaisesRegex(Unusable, "hf download org/repo model.safetensors --revision abc --force-download"):
                        source.get_weights(self.fail)
                    self.assertEqual(file.read_bytes(), broken)
                with self.assertRaisesRegex(Unusable, "REPO_ID.*--local-dir"):
                    read_hf.read_header(file)
                with self.assertRaisesRegex(Unusable, "REPO_ID.*--local-dir"):
                    find_model.Source(self.folder, "local").get_weights(self.fail)
            fetch.assert_not_called()

    def test_fresh_download(self):
        file = write_original(self.folder, "llama") / read_hf.ONE
        data = file.read_bytes()
        file.rename(self.folder / "original")
        source = find_model.Source(self.folder, "org/repo", "branch", sizes={file.name: len(data)})
        with patch.object(find_model, "download", side_effect=lambda *args: file.write_bytes(data[:-1])):
            with self.assertRaisesRegex(Unusable, "server reports.*--revision branch --force-download"):
                source.get_weights(lambda _: None)
        self.assertEqual(file.read_bytes(), data[:-1])
