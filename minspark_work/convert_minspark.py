"""Build an int8 bundle from a vetted min-spark snapshot using only its data files."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import httpx

from minspark_model import load

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "nanbeige_work"))
from convert_nanbeige import export_graph, verify_tokenizer
from klm_work.convert_klm import bundle
from klm_work.minima_int8 import QUANTIZATION, quantize
from gpu_recipe import check_graph_limits
from install_bundle import install_bundle
from remote_code import MINSPARK_PREFILL as PREFILL
from remote_code import MINSPARK_17, author_template, minspark_recipe, verify_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source-id", required=True, help="repo@full_commit_sha to verify against the Hub")
    parser.add_argument("--name", default="min-spark")
    parser.add_argument("--recipe", default="int8", choices=["int8"])
    args = parser.parse_args()
    snap = args.snapshot
    rc = minspark_recipe(args.source_id)
    cfg = json.loads((snap / "config.json").read_text())
    for key, expected in rc.requires.items():
        if cfg.get(key) != expected:
            parser.error(f"unsupported {key} = {cfg.get(key)!r}")
    names = {p.relative_to(snap).as_posix() for p in snap.rglob("*") if p.is_file()}
    try:
        verify_snapshot(snap, names, args.source_id)
    except (ValueError, OSError, httpx.HTTPError) as e:
        parser.error(f"cannot verify snapshot against {args.source_id}: {e}")
    if author_template(names, lambda n: (snap / n).read_text()) is not None:
        parser.error("the measured min-spark checkpoints have no chat template")

    gpu_int8 = args.source_id == MINSPARK_17
    cache = cfg["max_seq_len"]
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / f"{args.name}_{args.recipe}.litertlm"
    with tempfile.TemporaryDirectory(dir=args.out) as work:
        tmp = Path(work)
        model = load(snap)
        export_graph(model, PREFILL, cache, tmp / "float.tflite")
        quantize(tmp / "float.tflite", tmp / "int8.tflite", float_lookup_tables=gpu_int8)
        info = bundle(snap, cfg, model, str(tmp / "int8.tflite"), cache, None, str(tmp / output.name),
                      start_token=cfg["doc_mask_eos"], gpu=gpu_int8)
        # The GPU packer already checks 1.7. Version 1.6 keeps its quantized
        # lookup tables and metadata mask, and needs the same final graph check.
        if not gpu_int8:
            check_graph_limits(tmp / output.name, require_decode=True, prefill_length=PREFILL,
                               vocab_size=rc.requires["vocab_size"])
        verify_tokenizer(tmp / output.name, snap / "tokenizer.json")
        graph = output.with_suffix(".suppressed.tflite" if gpu_int8 else ".tflite")
        Path(info["tflite"]).replace(tmp / graph.name)
        info["tflite"] = str(graph)
        # Only install the quantized graph that the bundle actually uses.
        (tmp / "float.tflite").unlink()
        (tmp / "int8.tflite").unlink(missing_ok=True)
        quantization = QUANTIZATION + (" and float32 embedding lookups" if gpu_int8 else "")
        record = dict(prefill=[PREFILL], cache=cache, quantization=quantization, **info)
        (tmp / "build.json").write_text(json.dumps(record, indent=2) + "\n")
        install_bundle(tmp / output.name, args.out)


if __name__ == "__main__":
    main()
