"""Host-side page preparation and decoding for the Android test runner."""
import argparse
import json
from pathlib import Path

from PIL import Image
from tokenizers import Tokenizer

from run import pixels, parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    prepare = tasks.add_parser("prepare")
    prepare.add_argument("image", type=Path)
    prepare.add_argument("output", type=Path)
    decode = tasks.add_parser("decode")
    decode.add_argument("folder", type=Path)
    decode.add_argument("image", type=Path)
    decode.add_argument("result", type=Path)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        if args.task == "prepare":
            pixels(image).astype("<f4", copy=False).tofile(args.output)
            return
        row = json.loads(args.result.read_text())
        tok = Tokenizer.from_file(str(args.folder / "tokenizer.json"))
        layout = tok.decode(row["ids"], skip_special_tokens=True)
        blocks = parse(layout, image.size)
        row.update(layout=layout, blocks=blocks, text="\n".join(b["text"] for b in blocks),
                   eos=row["ids"][-1] == 2)
        print(json.dumps(row, ensure_ascii=False, indent=2))
        if not blocks or not row["eos"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
