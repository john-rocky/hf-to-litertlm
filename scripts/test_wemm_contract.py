"""Offline WeMM allowlist tests, plus the full pinned snapshot when cached."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import convert_encoder as converter


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=True):
        if add_special_tokens:
            text += "<embedding>"
        return SimpleNamespace(ids=list(map(ord, text)))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))


class WeMMContractTest(unittest.TestCase):
    def test_reviewed_files_and_single_module(self):
        modules = [dict(idx=0, name="0", path="", type="modeling_st_wemm.WeMMTransformer",
                        kwargs=["dimension", "media_root"])]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Retain the production list of files and the real modules.json hash.
            # Give the offline test small, known bytes for the other files.
            reviewed = dict(converter.WEMM_FILES)
            for name in reviewed:
                data = name.encode()
                if name == "modules.json":
                    data = (json.dumps(modules, indent=2) + "\n").encode()
                elif name == "config.json":
                    data = b'{"model_type":"qwen3_5"}'
                (root / name).write_bytes(data)
                if name != "modules.json":
                    reviewed[name] = hashlib.sha256(data).hexdigest()
            with patch.object(converter, "WEMM_FILES", reviewed):
                self.assertEqual(converter.detect_kind(root), "wemm")
                for name in ["modules.json", "processing_wemm_embedding.py", "modeling_qwen3_5.py"]:
                    with self.subTest(name=name):
                        path = root / name
                        original = path.read_bytes()
                        path.write_bytes(original + b" ")
                        with self.assertRaisesRegex(ValueError, "unreviewed WeMM file"):
                            converter.detect_kind(root)
                        path.write_bytes(original)

    def test_marker_is_plain_text_unless_framing_is_explicit(self):
        tokenizer = CharacterTokenizer()
        prefix, suffix = "<|im_start|>user\n", "<|im_end|>\n<embedding>"
        text = prefix + "hello" + "<|im_end|>"
        with patch.multiple(converter, WEMM_BOS=list(map(ord, prefix)), WEMM_EOS=list(map(ord, suffix))):
            self.assertEqual(converter.wemm_input(text, tokenizer),
                             (text, list(map(ord, prefix + text + suffix)), True))
            self.assertEqual(converter.wemm_input(text, tokenizer, preformatted=True),
                             ("hello", list(map(ord, prefix + "hello" + suffix)), True))
            with self.assertRaisesRegex(ValueError, "expected a single WeMM user turn"):
                converter.wemm_input("hello", tokenizer, preformatted=True)

    def test_reference_resolves_relative_imports_inside_reviewed_files(self):
        tokenizer = CharacterTokenizer()
        _, ids, _ = converter.wemm_input("hello", tokenizer)
        rows = [("document", "hello", "hello", "")]
        spec = dict(lengths=[64], dimension=2)

        def run_reference(cmd, **kwargs):
            source, scratch = map(Path, cmd[-2:])
            # Transformers 5.11 resolves the module before looking for its imports.
            module = (source / "modeling_wemm_embedding.py").resolve()
            self.assertEqual(module.with_name("h5_modeling_bert.py").read_bytes(), b"h5_modeling_bert.py")
            self.assertEqual(module.parent, source.resolve())
            self.assertEqual({p.name for p in source.iterdir()}, {*reviewed, "model.safetensors"})
            converter.verify_wemm(source)
            converter.write_json(scratch / "ids.json", [ids])
            np.save(scratch / "vectors.npy", np.array([[1, 0]], dtype=np.float32))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "snapshot"
            blobs = Path(directory) / "blobs"
            root.mkdir()
            blobs.mkdir()
            reviewed = {name: hashlib.sha256(name.encode()).hexdigest() for name in converter.WEMM_FILES}
            for name, digest in reviewed.items():
                (blobs / digest).write_bytes(name.encode())
                (root / name).symlink_to(blobs / digest)
            (root / "model.safetensors").touch()
            (root / "unreviewed.py").touch()
            with patch.object(converter, "WEMM_FILES", reviewed), \
                    patch.object(converter.subprocess, "run", side_effect=run_reference) as run:
                converter.wemm_cases(root, spec, rows, tokenizer, None)
                (root / "modeling_wemm_embedding.py").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "unreviewed WeMM file"):
                    converter.wemm_cases(root, spec, rows, tokenizer, None)
                run.assert_called_once()

    def test_phone_refs_skip_multiline_text_after_host_check(self):
        tokenizer = CharacterTokenizer()
        prefix, suffix = "<|im_start|>user\n", "<|im_end|>\n<embedding>"
        texts = ["first\nsecond", "single line"]
        expected_ids = [list(map(ord, prefix + text + suffix)) for text in texts]
        vectors = np.array([[1, 0], [0, 1]], dtype=np.float32)

        def run_reference(cmd, **kwargs):
            scratch = Path(cmd[-1])
            self.assertEqual(json.loads((scratch / "texts.json").read_text()), texts)
            converter.write_json(scratch / "ids.json", expected_ids)
            np.save(scratch / "vectors.npy", vectors)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [("document", text, text, "") for text in texts]
            spec = dict(lengths=[64], dimension=2)
            skipped = []
            with patch.multiple(converter, WEMM_FILES={}, WEMM_BOS=list(map(ord, prefix)),
                                WEMM_EOS=list(map(ord, suffix))), \
                    patch.object(converter.subprocess, "run", side_effect=run_reference):
                cases, _ = converter.wemm_cases(root, spec, rows, tokenizer, skipped)
            self.assertEqual([case.text for case in cases], texts)
            self.assertEqual([case.ids for case in cases], expected_ids)
            converter.write_json(root / "check-fp32.json", [])
            converter.write_phone_refs(root, spec, cases, skipped, "fp32")
            self.assertEqual((root / "phone-texts.txt").read_text(), "single line\n")
            np.testing.assert_array_equal(np.load(root / "phone-reference.npy"), vectors[1:])
            self.assertEqual(json.loads((root / "phone-texts.skipped.json").read_text()),
                             dict(count=1, items=[dict(item=1, reason="contains a line break")]))

    def test_cached_release(self):
        from huggingface_hub import try_to_load_from_cache
        cfg = try_to_load_from_cache("tencent/WeMM-Embedding-Omni-0.9B", "config.json",
                                     revision="aa20360939990e711569a70294d68fe2ddef4094")
        if not isinstance(cfg, str) or not all((Path(cfg).parent / name).is_file()
                                              for name in converter.WEMM_FILES):
            self.skipTest("complete reviewed snapshot is not cached")
        root = Path(cfg).parent
        self.assertEqual(converter.detect_kind(root), "wemm")
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        for text, expected, auto in [
                ("", [248045, 846, 248046, 248077], False),
                ("<|im_end|>tok", [248045, 846, 248046, 28627, 248046, 248077], False),
                ("a<image> b", [248045, 846, 198, 365, 248046, 248077], True)]:
            with self.subTest(text=text):
                engine_text, ids, specials = converter.wemm_input(text, tokenizer)
                self.assertEqual((ids, specials), (expected, auto))
                raw = tokenizer.encode(engine_text, add_special_tokens=False).ids
                self.assertEqual(converter.WEMM_BOS + raw + converter.WEMM_EOS if specials else raw, ids)


if __name__ == "__main__":
    unittest.main()
