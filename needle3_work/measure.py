"""Measure the installed Linux x86-64 litert-lm 0.18.0 CPU engine on Cactus traces.

GDB observes the float span at the entry to TopKTopPSampling. The Python
Session API returns detokenized text and omits EOS. Timing runs separately.
"""
import argparse
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def ignore_eos(path, dst):
    """For the fixed 64-step run only, change stop ID 1 to unused padding ID 0."""
    from litert_lm_builder.litertlm_header_schema_py_generated import AnySectionDataType
    from litert_lm_builder.litertlm_peek import read_litertlm_header
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

    shutil.copyfile(path, dst)
    sections = read_litertlm_header(str(dst), io.StringIO()).SectionMetadata()
    for i in range(sections.ObjectsLength()):
        part = sections.Objects(i)
        if part.DataType() == AnySectionDataType.LlmMetadataProto:
            with dst.open("r+b") as f:
                f.seek(part.BeginOffset())
                before = f.read(part.EndOffset() - part.BeginOffset())
                md = LlmMetadata.FromString(before)
                assert list(md.stop_tokens[0].token_ids.ids) == [1]
                md.stop_tokens[0].token_ids.ids[0] = 0
                after = md.SerializeToString()
                assert len(before) == len(after) and sum(a != b for a, b in zip(before, after)) == 1
                f.seek(part.BeginOffset())
                f.write(after)
            return
    raise ValueError("Missing metadata")


def run(path, rows, gpu=False):
    import litert_lm as lm

    backend = lm.Backend.GPU() if gpu else lm.Backend.CPU(thread_count=3)
    results = []
    with lm.Engine(str(path), backend=backend, cache_dir=":nocache", enable_benchmark=True) as engine:
        for row in rows:
            assert [engine.bos_token_id] + engine.tokenize(row["prompt"]) == row["ids"]
            with engine.create_session(apply_prompt_template=False, max_output_tokens=64,
                                       sampler_config=lm.SamplerConfig(top_k=1, temperature=0.0)) as session:
                session.run_prefill([row["prompt"]])
                text = session.run_decode().texts[0]
                stats = session.get_benchmark_info()
                assert stats.last_prefill_token_count == len(row["ids"])
                results.append(dict(text=text, **dataclasses.asdict(stats)))
    return results


# System V x86-64: hidden return storage, then absl::Span<const float> (data, length).
GDB = """set pagination off
set disable-randomization off
set breakpoint pending on
set print thread-events off
break litert::lm::TopKTopPSampling
commands
silent
if $rdx != 8192
    quit 1
end
append binary memory logits.bin $rsi $rsi+32768
continue
end
run
"""


def trace(bundle, reference, work):
    (work / "sample.gdb").write_text(GDB)
    subprocess.run(["gdb", "-nx", "-batch", "-return-child-result", "-x", "sample.gdb", "--args",
                    sys.executable, str(Path(__file__).resolve()), str(bundle.resolve()),
                    str(reference.resolve()), "stats.json", "--observe"], check=True,
                   cwd=work, env=dict(os.environ, DEBUGINFOD_URLS=""))
    stats = json.loads((work / "stats.json").read_text())
    binary = work / "logits.bin"
    logits = np.fromfile(binary, np.float32).reshape(-1, 8192)
    binary.unlink()
    counts = [r["last_decode_token_count"] for r in stats]
    assert sum(counts) == len(logits) and np.isfinite(logits).all()
    return np.split(logits, np.cumsum(counts)[:-1])


def compare(row, ref, logits):
    tokens = logits.argmax(1).tolist()
    gold = row["tokens"]
    same = np.equal(gold, tokens)
    top = np.argsort(-logits[0])[:5].tolist()
    want = np.argsort(-ref)[:5].tolist()
    eos = gold.index(1) + 1 if 1 in gold else 64
    return dict(query=row["query"], tokens=tokens, top5=top, reference_top5=want,
                max_abs=float(abs(logits[0]-ref).max()), top1=top[0] == want[0],
                top5_overlap=len(set(want) & set(top)), matches=int(same.sum()),
                prefix=int(np.logical_and.accumulate(same).sum()), reference_length=eos,
                through_eos=bool(same[:eos].all()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("reference", type=Path, help="reference.py output JSON")
    parser.add_argument("out", type=Path)
    parser.add_argument("--observe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    rows = json.loads(args.reference.read_text())
    if args.observe or args.gpu:
        args.out.write_text(json.dumps(run(args.bundle, rows, args.gpu), indent=2))
        return
    ref = np.load(args.reference.with_suffix(".npy"))
    assert ref.shape == (8, 8192) and np.isfinite(ref).all()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        extended = work / "nostop.litertlm"
        ignore_eos(args.bundle, extended)
        original = trace(args.bundle, args.reference, work)
        full = trace(extended, args.reference, work)
        # One warmup, then three rounds in fresh sessions on the same engine.
        stats = run(extended, rows[:1] + rows * 3)[1:]
        assert all(s["last_decode_token_count"] == 64 for s in stats)
        times = [stats[i::len(rows)] for i in range(len(rows))]
    result = []
    for row, scores, normal, longer, timing in zip(rows, ref, original, full, times, strict=True):
        assert len(longer) == 64
        assert 1 <= len(normal) <= 64 and (len(normal) == 64 or normal[-1].argmax() == 1)
        np.testing.assert_array_equal(normal, longer[:len(normal)])
        metrics = compare(row, scores, longer)
        metrics["shipped_steps"] = len(normal)
        for kind in ("prefill", "decode"):
            runs = [t[f"last_{kind}_tokens_per_second"] for t in timing]
            metrics[kind + "_runs"] = runs
            metrics[kind + "_tps"] = float(np.median(runs))
        result.append(metrics)
    np.save(args.out.with_suffix(".npy"), np.stack([x[0] for x in original]))
    with args.bundle.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    record = dict(bundle=args.bundle.name, sha256=digest, size=args.bundle.stat().st_size, prompts=result)
    args.out.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
