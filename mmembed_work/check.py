"""Run the exported graphs on the host, recording per-item scores and timings."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from tokenizers import Tokenizer

from host import image_input, text_input

HERE = Path(__file__).resolve().parent
THREADS = 4


def compare(expected, actual):
    expected, actual = (np.asarray(a, np.float64) for a in (expected, actual))
    if expected.shape != actual.shape or not np.isfinite(actual).all():
        raise ValueError("Missing or invalid embeddings")
    norms = np.linalg.norm(actual, axis=1)
    if not np.allclose(norms, 1, atol=1e-5):
        raise ValueError("Expected unit vectors")
    cos = np.sum(expected * actual, axis=1) / (np.linalg.norm(expected, axis=1) * norms)
    return dict(cosine=cos.tolist(), minimum=float(cos.min()), mean=float(cos.mean()))


def ranking(expected, actual):
    result = {}
    for name, axis in (("text_to_image", 1), ("image_to_text", 0)):
        ref, got = (np.argmax(a, axis=axis) for a in (expected, actual))
        result[name] = dict(reference=ref.tolist(), actual=got.tolist(),
                            matches=int(np.sum(ref == got)), count=len(ref))
    return result


def run_graph(path, cases):
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(path), num_threads=THREADS)
    run = interpreter.get_signature_runner()
    run(**cases[0])
    times, vectors = [], []
    for case in cases:
        start = perf_counter()
        output = run(**case)["embedding"]
        times.append((perf_counter() - start) * 1000)
        vectors.append(output[0])
    return np.stack(vectors), dict(ms=times, mean_ms=float(np.mean(times)),
                                   median_ms=float(np.median(times)), bytes=path.stat().st_size)


def check(out, assets, recipe):
    reference = np.load(out / "reference.npz")
    texts = (HERE / "texts.txt").read_text().splitlines()
    tokenizer = Tokenizer.from_file(str(out / "tokenizer.json"))
    tokens = [text_input(tokenizer, t) for t in texts]
    ids = np.concatenate([case["input_ids"] for case in tokens])
    np.testing.assert_array_equal(ids, np.pad(reference["ids"], ((0, 0), (0, 64-reference["ids"].shape[1])),
                                              constant_values=11))
    images = []
    for i in range(8):
        with Image.open(assets / f"images/image_{i:02}.jpg") as image:
            case = image_input(image)
        pixels = reference[f"pixels{i}"].transpose(1, 2, 0)
        h, w, _ = pixels.shape
        np.testing.assert_array_equal(pixels, case["pixel_values"][0, :h, :w])
        images.append(case)

    report = dict(recipe=recipe, threads=THREADS, warmups=1)
    outputs = {}
    for kind, cases in (("text", tokens), ("image", images)):
        vectors, info = run_graph(out / f"{kind}.tflite", cases)
        outputs[kind] = vectors
        report[kind] = {**compare(reference[kind], vectors), **info}
        print(kind, report[kind]["minimum"], report[kind]["mean"], info["mean_ms"], flush=True)

    (out / "texts.json").write_text(json.dumps({"texts": texts}))
    bundle = out / "text.litertlm"
    subprocess.run([sys.executable, HERE.parent / "embedding_engine_work/gate_embedding_engine.py",
                    bundle, out / "texts.json", out / "engine.json", "--no-normalize"], check=True)
    engine = np.array(json.loads((out / "engine.json").read_text())["embeddings"], np.float32)
    outputs["engine"] = engine
    report["engine"] = {**compare(reference["text"], engine), "bytes": bundle.stat().st_size,
                        "vs_graph": compare(outputs["text"], engine)}
    expected = reference["text"] @ reference["image"].T
    actual = outputs["text"] @ outputs["image"].T
    report.update(ranking(expected, actual))
    np.savez(out / "embeddings.npz", **outputs, similarity=actual, reference_similarity=expected)
    np.save(out / "phone-reference.npy", reference["text"])
    np.savez(out / "inputs.npz", input_ids=ids, **{
        k: np.concatenate([case[k] for case in images]) for k in images[0]})
    floor = 0.9999 if recipe == "float32" else 0.95
    report["pass"] = (all(report[k]["minimum"] >= floor for k in outputs)
                      and report["engine"]["vs_graph"]["minimum"] >= 0.9999
                      and all(report[k]["matches"] == report[k]["count"]
                              for k in ("text_to_image", "image_to_text")))
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["pass"]:
        raise ValueError("Check cosine and top-1 differences in comparison.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("recipe", choices=["float32", "int8"])
    args = parser.parse_args()
    check(args.out, args.assets, args.recipe)
