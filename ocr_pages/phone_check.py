"""Run the same three OCR conversations and decision on Android or a Linux host."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ocr_check


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# Extracted from the checksum-pinned v0.20.1 archive in build_reader.sh.
LIBRARIES = {
    "linux_x86_64": "1eaa28dce3cb2c7df6d6c779382a7bd82c6ab7d10a7290b1ee674479bdc65268",
    "android_arm64": "82d1dca88a2564247e9808b6e564223b2a2b2985482660ef1b036d62fb7e8b81",
}


def audited_build(binaries, local):
    arch = "linux_x86_64" if local else "android_arm64"
    try:
        record = json.loads((binaries / "build.json").read_text(encoding="utf-8"))
        library = sha256(binaries / "liblitert-lm.so")
        return library == LIBRARIES[arch] and record == dict(
            version=ocr_check.AUDITED_VERSION, arch=arch,
            sha256={"page.c": sha256(Path(__file__).with_name("page.c")),
                    "page": sha256(binaries / "page"), "liblitert-lm.so": library})
    except (OSError, ValueError):
        return False


def inputs(out):
    folder = out / "check/phone"
    refs = json.loads((folder / "references.json").read_text(encoding="utf-8"))
    scores = json.loads((out / "check/ocr_check.json").read_text(encoding="utf-8"))
    report = json.loads((out / "convert_report.json").read_text(encoding="utf-8"))
    if report["status"] != "converted_pass" or not scores["passed"]:
        raise ValueError("run the checked conversion first")
    if any(refs[k] != v for k, v in ocr_check.phone_inputs(scores).items()):
        raise ValueError("phone references differ from the OCR check")
    if refs["context"] != scores["context"]:
        raise ValueError("reader context differs from the checked build")
    model = out / Path(refs["model"]).name
    if not sha256(model) == refs["model_sha256"] == report["bundle_sha256"]:
        raise ValueError("bundle differs from the checked build")
    for row in refs["pages"]:
        if sha256(folder / row["file"]) != row["sha256"]:
            raise ValueError(f"image differs from the checked page: {row['file']}")
    return model, refs


@contextmanager
def reader(args, binaries, model, pages, scratch):
    """Keep requests, files and runtime caches inside one disposable directory."""
    adb = ["adb", "-s", args.serial]
    remote = "/data/local/tmp/ocr-" + secrets.token_hex(12)
    reader_path = binaries / "page"
    requests = []
    for i, page in enumerate(pages):
        image = args.out / "check/phone" / page["file"]
        request = scratch / f"{i}.json"
        request.write_text(json.dumps(dict(role="user", content=[
            dict(type="image", path=str(image) if args.local else f"{remote}/{i}.png"),
            dict(type="text", text=page["prompt"])])), encoding="utf-8", newline="\n")
        requests.append((image, request))

    if args.local:
        yield lambda i, budget: [reader_path, model, args.backend, requests[i][1], str(budget)]
        return

    def push(path, name):
        subprocess.run([*adb, "push", path, remote + "/" + name], check=True, stdout=subprocess.DEVNULL)

    subprocess.run([*adb, "shell", "mkdir", remote], check=True)
    try:
        push(reader_path, "page")
        push(binaries / "liblitert-lm.so", "liblitert-lm.so")
        push(model, "model.litertlm")
        for i, (image, request) in enumerate(requests):
            push(image, f"{i}.png")
            push(request, request.name)
        subprocess.run([*adb, "shell", "chmod", "755", remote + "/page"], check=True)
        yield lambda i, budget: [
            *adb, "shell", "-T", f"cd {remote} && LD_LIBRARY_PATH=. timeout 900 "
            f"./page model.litertlm {args.backend} {i}.json {budget}"]
    finally:
        subprocess.run([*adb, "shell", "rm", "-rf", remote], check=True)


def read(cmd, scratch, log):
    with log.with_suffix(".log").open("wb") as err:
        env = os.environ.copy()
        env.pop("LD_PRELOAD", None)
        env.pop("LD_LIBRARY_PATH", None)
        run = subprocess.run(cmd, cwd=scratch, env=env, stdout=subprocess.PIPE, stderr=err, check=True, timeout=930)
    raw = run.stdout.decode("utf-8")
    log.with_suffix(".json").write_text(raw, encoding="utf-8", newline="\n")
    data = json.loads(raw)
    content = data["response"]["content"]
    text = content if isinstance(content, str) else "".join(c["text"] for c in content if c["type"] == "text")
    rates = {k: data[k] for k in ("prefill_tps", "decode_tps")}
    if data["prefill_count"] <= 0 or not all(math.isfinite(n) and n > 0 for n in rates.values()):
        raise ValueError("missing or invalid benchmark data")
    return dict(text=text, tokens=data["decode_count"], prompt_tokens=data["prefill_count"],
                context=data.get("context") or None, reader_version=data.get("version"), **rates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("serial")
    parser.add_argument("out", type=Path)
    parser.add_argument("backend", nargs="?", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("variant", nargs="?", choices=("f32", "int8", "fp16"), default="f32")
    parser.add_argument("--local", action="store_true", help="use Linux binaries without a phone")
    args = parser.parse_args()
    if not args.serial or not os.getenv("OCR_READER_DIR"):
        parser.error("supply a serial and set OCR_READER_DIR to the reader build directory")
    binaries = Path(os.environ["OCR_READER_DIR"]).resolve()
    for name in ("page", "liblitert-lm.so"):
        if not (binaries / name).is_file():
            parser.error(f"missing {binaries / name}")
    args.out = args.out.resolve()
    try:
        model, refs = inputs(args.out)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    audited = audited_build(binaries, args.local)
    target = "linux" if args.local else "phone"
    tag = f"{args.variant}_{args.backend}"
    logs = args.out / "check" / f"{target}-logs" / tag
    logs.mkdir(parents=True, exist_ok=True)
    output = args.out / "check" / f"{target}_{tag}.json"
    output.unlink(missing_ok=True)
    pages = refs["pages"]
    error = None
    try:
        with TemporaryDirectory() as tmp, reader(args, binaries, model, pages, Path(tmp)) as command:
            for i, page in enumerate(pages):
                def generate(budget):
                    reply = read(command(i, budget), tmp, logs / f"{i}-{budget}")
                    if not audited:
                        reply["reader_version"] = None
                    return reply

                try:
                    page["bundle"] = ocr_check.runtime_reply(generate, refs["max_new_tokens"])
                except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError) as exc:
                    page["error"] = repr(exc)
    except (OSError, subprocess.SubprocessError) as exc:
        error = repr(exc)
    result = ocr_check.decide(pages, refs["page_limit"], refs["pool_limit"], refs["card_languages"])
    result.update(target=target, backend=args.backend, vision_backend="cpu", variant=args.variant,
                  context=ocr_check.measured_context(pages), context_margin=ocr_check.CONTEXT_MARGIN,
                  model_sha256=refs["model_sha256"], max_new_tokens=refs["max_new_tokens"])
    if error:
        result.update(passed=False, verdict="fail", error=error)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(dict(passed=result["passed"], report=str(output))))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    def interrupt(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupt)
    sys.exit(main())
