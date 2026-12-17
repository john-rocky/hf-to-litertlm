"""Read only the 40 selected FLACs and their labels, using soundfile from asr/uv.lock."""
import io
import json
import sys
import tarfile
from pathlib import Path

import soundfile
from check import CASES


def extract(archive, work):
    labels = {}
    found = set()
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if item.name == "LibriSpeech/LICENSE.TXT":
                (work / "LibriSpeech-LICENSE.txt").write_bytes(tar.extractfile(item).read())
            elif item.name.endswith(".trans.txt"):
                for line in tar.extractfile(item).read().decode().splitlines():
                    key, text = line.split(" ", 1)
                    if key in CASES:
                        labels[key] = text
            elif item.name.endswith(".flac") and (key := Path(item.name).stem) in CASES:
                data = io.BytesIO(tar.extractfile(item).read())
                pcm, rate = soundfile.read(data, dtype="int16")
                if pcm.ndim != 1 or not len(pcm) or rate != 16000 or key in found:
                    raise ValueError(f"unexpected audio for {key}")
                pcm.astype("<i2").tofile(work / f"{key}.pcm")
                found.add(key)
    if set(CASES) != found or found != labels.keys():
        raise ValueError("incomplete LibriSpeech test-clean sample")
    (work / "labels.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
