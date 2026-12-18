"""Run both engines on the same single-page inputs and score the raw replies."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from PIL import Image, ImageOps

from score import score
import ocr_check
from unlimited_ocr_route import PROMPT

HERE = Path(__file__).resolve().parent


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def decode(lm, engine, png, row):
    version = ocr_check.installed_reader_version()
    sampler = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=0)
    message = lm.Contents.of(lm.Content.ImageFile(str(png)), row["prompt"])
    ban = lm.NoRepeatNgramConfig(*row["ngram"]) if row["ngram"] else None

    def generate(budget):
        with engine.create_conversation(sampler_config=sampler, max_output_tokens=budget) as conv:
            response = conv.send_message(message, no_repeat_ngram_config=ban)
            stats = conv.get_benchmark_info()
            prompt = stats.last_prefill_token_count
            if prompt != 277:
                raise ValueError(f"unexpected prefill count {prompt}")
            context = ocr_check.runtime_context(conv) if version else None
            reply = dict(text=str(response.contents), tokens=stats.last_decode_token_count,
                         prompt_tokens=prompt, context=context, reader_version=version if context else None)
            # Never reconstruct IDs from the rendered text.
            if response.get("token_ids") is not None:
                reply.update(bundle_ids=response["token_ids"], bundle_ids_from="emitted")
            return reply

    return ocr_check.runtime_reply(generate, row["limit"])


def runtime(bundle, jobs):
    import litert_lm as lm
    cpu = lm.Backend.CPU(thread_count=4)
    with lm.Engine(str(bundle), backend=cpu, vision_backend=cpu, max_num_images=1,
                   cache_dir=":nocache", enable_benchmark=True) as engine:
        if list(engine.eos_token_ids) != [[1]]:
            raise ValueError("runtime stop token IDs differ")
        for row in json.loads(jobs.read_text(encoding="utf-8")):
            if "error" in row:
                continue
            start = time.monotonic()
            try:
                reply = decode(lm, engine, jobs.parent / row["file"], row)
                result = dict(bundle_raw=reply["text"], bundle_finish=reply["finish"],
                              bundle_tokens=reply["tokens"], bundle_seconds=time.monotonic() - start,
                              bundle=reply)
                for key in ("bundle_ids", "bundle_ids_from"):
                    if key in reply:
                        result[key] = reply[key]
            except Exception as exc:
                traceback.print_exc()
                result = dict(error=f"bundle: {exc!r}")
            else:
                ocr_check.log_reply(row["file"], "bundle", reply)
            write(jobs.parent / (row["file"] + ".bundle.json"), result)


def main(src, bundle, python, settings):
    check = bundle.parent / "check"
    check.mkdir(exist_ok=True)
    pixels = src.parent / "pixels"
    pixels.mkdir()
    languages = settings["languages"]
    pages = list(ocr_check.fixtures(languages))
    for page in pages:
        page.update(prompt=PROMPT, limit=settings["max_new_tokens"], ngram=settings["ngram"])
        if "error" in page:
            continue
        path = ocr_check.ROOT / page["file"]
        try:
            png = pixels / path.name
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                ImageOps.pad(image, (1024, 1024), color=(127, 127, 127)).save(png)
            page["pixel_sha256"] = hashlib.sha256(png.read_bytes()).hexdigest()
        except Exception as exc:
            page["error"] = str(exc)
    jobs = pixels / "jobs.json"
    for side, cmd in [
        ("bundle", [sys.executable, HERE / "compare.py", "runtime", bundle, jobs]),
        ("original", [python, HERE / "original.py", src, jobs]),
    ]:
        write(jobs, pages)
        rc = subprocess.run(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1")).returncode
        for page in pages:
            path = pixels / (page["file"] + f".{side}.json")
            if path.exists() and rc == 0:
                page.update(json.loads(path.read_text(encoding="utf-8")))
            elif "error" not in page:
                page["error"] = f"{side} worker failed (exit {rc})"
    result = score(pages, languages)
    result.update(backend="cpu", max_new_tokens=settings["max_new_tokens"],
                  generation_budget=settings["generation_budget"],
                  context=ocr_check.measured_context(pages), context_margin=ocr_check.CONTEXT_MARGIN,
                  stop_ids=settings["stops"], ngram=settings["ngram"],
                  original_threads=6, bundle_threads=4, original_dtype="float32")
    write(check / "ocr_check.json", result)
    ocr_check.log_reply("OCR", result["verdict"], result["edits"], "/", result["characters"])
    return int(not result["passed"])


if __name__ == "__main__":
    if sys.argv[1] == "runtime":
        runtime(*map(Path, sys.argv[2:]))
    else:
        sys.exit(main(*map(Path, sys.argv[1:4]), json.loads(sys.argv[4])))
