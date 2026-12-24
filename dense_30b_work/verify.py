"""Compare a rebuilt file with the published size and SHA-256."""
import hashlib
import http.client
import json
import os
import sys
import urllib.request
from pathlib import Path

PUBLISHED = {
    "k2xs": (1_105_969_152, "83afa2182992467f1ad3196b8f2e7ef76feb4a04042838f2402c1efc5407bac6",
             "K2-Horizon-0.9B/resolve/e04d1f24c7eda0633c276d79c6223493006dda38", "1272fbde"),
    "granite": (16_873_160_704, "af93b670be135d220373542999d1d1cdeb94d8f086d62d60486cb13cf4ba9258",
                "granite-4.2-30b/resolve/64d4afa3484d7e6246a641858d5f1516fbd43548", "29a58b93"),
}


def published_header(page, file, count, size):
    local = os.environ.get("PUBLISHED_FILE")
    if local:
        source = Path(local)
        if source.samefile(file):
            raise ValueError("PUBLISHED_FILE must be a separate file")
        with source.open("rb") as stream:
            return stream.read(count)

    url = f"https://huggingface.co/litert-community/{page}/{file.name}"
    request = urllib.request.Request(url, headers={"Range": f"bytes=0-{count - 1}"})
    with urllib.request.urlopen(request, timeout=60) as stream:
        if stream.status != 206 or stream.headers.get("Content-Range") != f"bytes 0-{count - 1}/{size}":
            raise ValueError("The Hub did not return the requested header range")
        return stream.read(count + 1)


def save_prefix(stream, prefix):
    stream.seek(0)
    if stream.write(prefix) != len(prefix):
        raise OSError("Short header write")
    os.fsync(stream.fileno())


def recover(file, backup):
    if backup.exists():
        with file.open("r+b", buffering=0) as stream:
            save_prefix(stream, backup.read_bytes())
        backup.unlink()


def apply_header(file, page, size, expected, count, old):
    if not 32 <= count <= 1 << 20:
        raise ValueError("Unexpected header length")
    prefix = published_header(page, file, count, size)
    if len(prefix) != count or prefix[:8] != b"LITERTLM":
        raise ValueError("Invalid published header")

    # Hash the proposed file before writing. Everything after the header is built locally.
    with file.open("r+b", buffering=0) as stream:
        original = stream.read(count)
        current, candidate = hashlib.sha256(original), hashlib.sha256(prefix)
        while chunk := stream.read(8 << 20):
            current.update(chunk)
            candidate.update(chunk)
        if current.hexdigest() != old:
            raise ValueError("The rebuilt file changed while it was being checked")
        if candidate.hexdigest() != expected:
            return old
        backup = file.with_name(file.name + ".header-backup")
        temp = backup.with_suffix(".header-backup.tmp")
        with temp.open("wb") as saved:
            saved.write(original)
            saved.flush()
            os.fsync(saved.fileno())
        temp.replace(backup)
        try:
            save_prefix(stream, prefix)
        except BaseException:
            recover(file, backup)
            raise
        backup.unlink()
    return expected


def main():
    model, path, tiny = sys.argv[1:]
    file = Path(path)
    size, expected, page, prefix = PUBLISHED[model]
    if tiny != "1":
        recover(file, file.with_name(file.name + ".header-backup"))
    with file.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if tiny == "1":
        print(f"{actual}  {file}")
        print("Random checkpoint trial. This is a different file.")
        return 0
    report = json.loads(file.with_name(file.name + ".audit.json").read_text())
    if actual != expected and file.stat().st_size == size:
        try:
            actual = apply_header(file, page, size, expected, min(s["begin"] for s in report["sections"]), actual)
        except (OSError, ValueError, http.client.HTTPException) as error:
            print(f"Published header check failed. {error}", file=sys.stderr)
    print(f"{actual}  {file}")
    if model == "granite":
        with file.open("rb") as stream:
            check = hashlib.sha256(stream.read(37_148_528)).hexdigest()
        print(f"First 37,148,528 bytes SHA-256 {check} (recorded prefix {prefix})")
    else:
        section = next(s for s in report["sections"]
                       if s["type"] == "TFLiteModel" and s["model_type"].endswith("prefill_decode"))
        print(f"Graph section SHA-256 {section['sha256']} (recorded prefix {prefix})")
    if actual == expected and file.stat().st_size == size:
        print("This is the published file.")
        return 0
    print(f"The file differs from the published file. Expected {size:,} bytes and SHA-256 {expected}.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
