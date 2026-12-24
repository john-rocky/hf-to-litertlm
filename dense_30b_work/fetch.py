"""fetch.py MODEL FOLDER meta|all: files of the pinned Hub revision, checked against the Hub's own sizes and digests
(sha256 for LFS files, git blob sha1 for the others). Anonymous; resumes; no huggingface_hub needed.
meta = everything but the weights; source.py then reads the weights one shard at a time through get()."""
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from common import MODELS


def open_url(url, start=0):
    wait = 20
    for attempt in range(14):
        try:
            headers = {"User-Agent": "python-fetch", **({"Range": f"bytes={start}-"} if start else {})}
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
            after = e.headers.get("Retry-After") or ""
            wait = int(after) if after.isdigit() else wait
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        print(f"retry {attempt + 1} in {wait} s: {url[-80:]}", flush=True)
        time.sleep(wait)
        wait = min(wait * 2, 600)
    raise RuntimeError(f"gave up: {url}")


def hub_files(model):
    """{name: size, digest, kind} at the pinned revision."""
    m = MODELS[model]
    info = json.load(open_url(f"https://huggingface.co/api/models/{m['repo']}/revision/{m['rev']}?blobs=true"))
    assert info["sha"] == m["rev"], info["sha"]
    out = {}
    for s in info["siblings"]:
        name, lfs = s["rfilename"], s.get("lfs")
        if name.startswith("assets/"):
            continue
        assert "/" not in name and ".." not in name, name
        out[name] = dict(size=s["size"], digest=lfs["sha256"] if lfs else s["blobId"], kind="sha256" if lfs else "git-sha1")
    return out


def get(model, name, want, folder):
    """Download one file into folder and check it; a finished file of the right digest is kept."""
    m, path, size = MODELS[model], Path(folder) / name, want["size"]
    for attempt in range(3):
        for _ in range(60):
            have = path.stat().st_size if path.exists() else 0
            if have >= size:
                break
            try:
                with open_url(f"https://huggingface.co/{m['repo']}/resolve/{m['rev']}/{name}", have) as r, \
                        open(path, "ab" if have and r.status == 206 else "wb") as f:
                    while chunk := r.read(4 << 20):
                        f.write(chunk)
                        if f.tell() % (64 << 20) < len(chunk):
                            f.flush()
                            os.fdatasync(f.fileno())
            except (OSError, TimeoutError) as e:
                print("dropped, resuming:", name, e, flush=True)
        h = hashlib.sha256() if want["kind"] == "sha256" else hashlib.sha1(b"blob %d\0" % size)
        with open(path, "rb") as f:
            while chunk := f.read(8 << 20):
                h.update(chunk)
        if path.stat().st_size == size and h.hexdigest() == want["digest"]:
            return path
        print("digest differs, again:", name, h.hexdigest(), want, flush=True)
        path.unlink()
    raise RuntimeError(f"{name} never matched its digest")


if __name__ == "__main__":
    model, out, what = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    files = hub_files(model)
    for name, want in files.items():
        if what == "all" or not name.endswith(".safetensors"):
            get(model, name, want, out)
            print("ok", name, want["size"], flush=True)
    (out.parent / "source_manifest.json").write_text(json.dumps(
        dict(repo=MODELS[model]["repo"], revision=MODELS[model]["rev"], files=files), indent=1))
    print("FETCHED", MODELS[model], what)
