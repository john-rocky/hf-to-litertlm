"""Prepare a single host-phonemized segment for the Android executable."""

import argparse
import json
from pathlib import Path


def prepare(phones, vocab):
    if not 1 <= len(phones) <= 510:
        raise ValueError("expected 1 to 510 phonemes")
    ids = [0, *(vocab[p] for p in phones if p in vocab), 0]
    return " ".join(map(str, [len(phones) - 1, *ids])) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("output", type=Path)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--phonemes")
    group.add_argument("--text")
    args = ap.parse_args()
    config = json.loads((args.model / "kokoro.json").read_text())
    phones = args.phonemes
    if phones is None:
        from kokoro import KPipeline

        pipe = KPipeline(lang_code=config["voice"][0], repo_id="hexgrad/Kokoro-82M", model=False)
        segments = list(pipe(args.text))
        if len(segments) != 1:
            ap.error("pass one segment of up to 510 phonemes per input file")
        phones = segments[0].phonemes
    args.output.write_text(prepare(phones, config["vocab"]))
