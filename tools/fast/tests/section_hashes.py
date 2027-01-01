"""Compare two builds, or save hashes with --save and check another revision with --compare."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fast.container import Container
from fast.hf_config import TYPES
from tests.test_original import write_original, run_model

KINDS = "llama", "mixtral", "qwen3_5_moe_text", "glm4_moe_lite", "deepseek_v3", "mistral4"


def hashes(kind):
    with TemporaryDirectory() as folder:
        path = Path(folder)
        out = path / "new.litertlm"
        rc, log = run_model(write_original(path, kind), out, "--bits", 4, "--context", 256, "--threads", 1)
        if rc:
            raise RuntimeError(log)
        model = Container(out)
        sections = [[s.kind, s.model_type, sha256(model.data(s)).hexdigest()] for s in model.sections]
        return dict(sections=sections, file=sha256(out.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--all", action="store_true", help="check every model type with a checkpoint fixture")
    parser.add_argument("kinds", nargs="*")
    args = parser.parse_args()
    previous = json.loads(args.compare.read_text()) if args.compare else {}
    current = {}
    kinds = TYPES if args.all else args.kinds or KINDS
    for kind in kinds:
        before = previous[kind] if args.compare else hashes(kind)
        after = current[kind] = hashes(kind)
        print(kind, "sections equal", before["sections"] == after["sections"], "whole files equal", before["file"] == after["file"])
    if args.save:
        args.save.write_text(json.dumps(current, indent=2) + "\n")


if __name__ == "__main__":
    main()
