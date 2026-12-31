"""Every kind of model that `model` writes, as a small file on a GPU: each score beside the plain decoder with the same numbers.

The other checks run copies of a graph on a CPU, and contract.py knows only the conditions that somebody has met. A state in the wrong buffer or a
constant that a kernel reads in another way shows only where a GPU computes. A software driver for Vulkan shows it too: name one with
VK_DRIVER_FILES, such as the vk_swiftshader_icd.json that comes with Chromium. Without that word this module is skipped."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from held import with_numbers_of
from test_nemotron import checkpoint
from test_original import write_original

from fast.check_agreement import next_scores
from fast.hf_config import TYPES

ROOT = Path(__file__).resolve().parent.parent
NEAR = 0.005  # the largest difference of the logarithm of a token's chance, with 32-bit floats in the runtime. Most kinds stay below 0.0005; where two experts are all but tied, one other choice moves a few tokens
LENGTHS = 3, 20, 70, 150  # tokens in front: less than one prompt graph takes, more than one, and many calls
REST = 12


def random_model(kind, folder):
    if kind == "nemotron_h":
        return checkpoint(folder)
    return write_original(folder, kind)


def tool(*words):
    return subprocess.run([sys.executable, "-B", str(ROOT / "fast.py"), *map(str, words)], capture_output=True, text=True, timeout=900)


def written(kind, folder):
    """The pieces as tokens, once the file is written and read."""
    folder.mkdir()
    random_model(kind, folder)
    path = folder / "tokenizer.json"
    settings = json.loads(path.read_text())
    path.write_text(json.dumps(settings | {"pre_tokenizer": {"type": "WhitespaceSplit"}}))
    words = [w for w in settings["model"]["vocab"] if w.isalnum()][:60]
    pieces = [([words[(i * 7 + j) % len(words)] for j in range(n)], [words[(i * 11 + 3 * j) % len(words)] for j in range(REST)]) for i, n in enumerate(LENGTHS)]
    (folder / "pieces.json").write_text(json.dumps([dict(id=str(i), kind="t", given=" ".join(a), rest=" " + " ".join(b)) for i, (a, b) in enumerate(pieces)]))
    done = tool("model", folder, folder / "new.litertlm", "--bits", 8, "--context", 256, "--threads", 1, "--no-test", "--no-gpu")
    if done.returncode:
        raise AssertionError((done.stdout + done.stderr)[-600:])
    done = tool("read", folder / "new.litertlm", folder / "pieces.json", folder / "gpu.json", "--fp32", "--threads", 1)
    if done.returncode:
        raise AssertionError((done.stdout + done.stderr)[-600:])
    return [([settings["model"]["vocab"][w] for w in a + b], len(a)) for a, b in pieces]


def scores(model, tokens, first):
    x = next_scores(model, np.array(tokens), 1).astype("f8")
    x -= x.max(-1, keepdims=True)
    x -= np.log(np.exp(x).sum(-1, keepdims=True))
    return [x[i - 1, tokens[i]] for i in range(first, len(tokens))]


@unittest.skipUnless(os.environ.get("VK_DRIVER_FILES"), "name a Vulkan driver with VK_DRIVER_FILES")
class Path_on_a_GPU(unittest.TestCase):
    def test_every_kind(self):
        kinds = os.environ.get("FAST_KINDS", "").split() or [*TYPES, "nemotron_h"]
        with tempfile.TemporaryDirectory() as root, ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 3)) as pool:
            jobs = {kind: pool.submit(written, kind, Path(root) / kind) for kind in kinds}
            for kind, job in jobs.items():
                with self.subTest(kind):
                    pieces, folder = job.result(), Path(root) / kind
                    model = with_numbers_of(folder, folder / "new.litertlm")
                    found = json.loads((folder / "gpu.json").read_text())["pieces"]
                    apart = max(np.abs(np.subtract(p["scores"], scores(model, tokens, first))).max() for p, (tokens, first) in zip(found, pieces, strict=True))
                    print(f"\n{kind}: {apart:.1e}", end="", flush=True)
                    self.assertLess(apart, NEAR)


if __name__ == "__main__":
    unittest.main()
