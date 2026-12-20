"""Read pinned Parquet rows in the ASR environment, in original shard order."""

import hashlib
import json
from pathlib import Path
import sys

from .decision import COUNTS, PINS, identity


def extract(tmp):
    import pyarrow.parquet as pq

    paths = json.loads((tmp / "shards.json").read_text())
    rows = []
    for lang, (locale, count) in enumerate(COUNTS.items()):
        path = Path(paths[locale])
        if identity(path)["sha256"] != PINS["fleurs"]["sha256"][locale]:
            raise ValueError(f"{locale} FLEURS test shard hash mismatch")
        batch = next(
            pq.ParquetFile(path).iter_batches(
                count, columns=["id", "audio", "transcription"], use_threads=False
            )
        )
        if batch.num_rows != count:
            raise ValueError(f"too few test rows for {locale}")
        for i, row in enumerate(batch.to_pylist()):
            raw = row["audio"]["bytes"]
            (tmp / f"clip{len(rows)}.wav").write_bytes(raw)
            rows.append(
                dict(
                    id=f"{locale}/{i}",
                    language=locale,
                    lang_id=lang,
                    fleurs_id=row["id"],
                    wav_sha256=hashlib.sha256(raw).hexdigest(),
                    transcript=row["transcription"],
                )
            )
    (tmp / "rows.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    extract(Path(sys.argv[1]))
