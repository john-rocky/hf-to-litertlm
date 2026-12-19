"""Fetch and verify the pinned checkpoint, bundles, and export metadata."""
import json
from pathlib import Path
import re
import shutil
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

from fetch_pinned import git_blob_sha1, sha256_file
from variant_3dcoder import BASE, DEFAULT, select_variant

SOURCE = f"ccore/{BASE}"
SOURCE_REV = "196c03ff49d8d99f49235ad19c7d48f940bc7523"
HUB_REPO = f"litert-community/{BASE}"
TOKENIZER_SHA = "a5cd9732badce41de57e6efce8302930ded1c1188c5f81feb2bd6c24c4a1941f"
METADATA_REV = "771b06e1a2c7f70a399a718599109facf37e38fd"
METADATA_SHA = "2bdb4bcbd0f61abd4bddeb3c32e76d172b9049281eff9b692aa4b4b965b44229"
ROOT = "https://huggingface.co"


def hub_url(repo, rev, name):
    return f"{ROOT}/{repo}/resolve/{rev}/{quote(name)}"


def get(url, path, *, sha256=None, size=None, blob=None):
    def verify(file):
        if size is not None:
            assert file.stat().st_size == size, (file, "size mismatch")
        if blob is not None:
            assert git_blob_sha1(file) == blob, (file, "Git blob mismatch")
        digest = sha256_file(file)
        if sha256 is not None:
            assert digest == sha256, (file, "SHA-256 mismatch", digest)
        return digest

    if path.exists():
        digest = verify(path)
    else:
        part = path.with_name(path.name + ".part")
        for attempt in range(5):
            try:
                with urlopen(url, timeout=60) as response, part.open("wb") as output:
                    shutil.copyfileobj(response, output, 4 << 20)
                break
            except (URLError, TimeoutError, ConnectionError) as error:
                if attempt == 4 or isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(2 ** attempt)
        digest = verify(part)
        part.replace(path)
    print(digest, path, path.stat().st_size, flush=True)
    return digest


def fetch_inputs(variant):
    manifest = Path("inputs.json")
    with urlopen(f"{ROOT}/api/models/{SOURCE}/revision/{SOURCE_REV}?blobs=true", timeout=60) as response:
        model = json.load(response)
    assert model["sha"] == SOURCE_REV
    files = {}
    for item in model["siblings"]:
        name = item["rfilename"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.(safetensors|json|jinja|txt|model|tiktoken)", name):
            continue
        lfs = item.get("lfs")
        digest = (lfs or {}).get("sha256")
        blob = item["blobId"]
        assert re.fullmatch("[0-9a-f]{40}", blob)
        if lfs or name.endswith(".safetensors"):
            assert digest and re.fullmatch("[0-9a-f]{64}", digest)
        if name == "tokenizer.json":
            assert digest in (None, TOKENIZER_SHA)
            digest = TOKENIZER_SHA
        files[name] = dict(size=item["size"], sha256=digest, blob=None if lfs else blob)
    assert {"config.json", "tokenizer.json"} <= files.keys()
    assert any(name.endswith(".safetensors") for name in files)
    checkpoint = Path("checkpoint")
    checkpoint.mkdir(exist_ok=True)
    for name, pins in sorted(files.items()):
        pins["sha256"] = get(hub_url(SOURCE, SOURCE_REV, name), checkpoint / name, **pins)
    assert {p.name for p in checkpoint.iterdir()} == files.keys()
    assert json.loads((checkpoint / "config.json").read_text())["model_type"] == "qwen3_5"
    for index in checkpoint.glob("*.safetensors.index.json"):
        assert set(json.loads(index.read_text())["weight_map"].values()) <= files.keys()

    pin = variant.donor
    donor = dict(size=pin.size, sha256=pin.sha256)
    get(hub_url(HUB_REPO, pin.revision, variant.donor_name), Path("donor.litertlm"), **donor)
    records = {f"checkpoint/{name}": pins for name, pins in files.items()}
    records["donor.litertlm"] = donor
    manifest.write_text(json.dumps({"checkpoint_revision": SOURCE_REV, "donor_revision": pin.revision, "files": records},
                                   sort_keys=True, indent=2) + "\n")
    Path("inputs.sha256").write_text("".join(f"{pins['sha256']}  {name}\n" for name, pins in sorted(records.items())))


def main(mode, kv=str(DEFAULT.kv)):
    variant = select_variant(kv)
    if mode == "inputs":
        fetch_inputs(variant)
    elif mode == "metadata":
        url = f"https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/{METADATA_REV}/models/qwen3_5/LlmMetadataProto.pbtext"
        get(url, Path("official.pbtext"), sha256=METADATA_SHA)
    elif mode == "published":
        pin = variant.published
        get(hub_url(HUB_REPO, pin.revision, variant.published_name), Path("published.litertlm"),
            sha256=pin.sha256, size=pin.size)
    elif mode == "pins":
        print(HUB_REPO, variant.published_name, variant.published.sha256, ",".join(map(str, variant.prefill)))
    else:
        raise SystemExit(f"unknown input: {mode}")


if __name__ == "__main__":
    main(*sys.argv[1:])
