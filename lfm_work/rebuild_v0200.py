# /// script
# requires-python = ">=3.11"
# ///
"""rebuild_v0200.py [NAME ...] [--folder DIR]: makes a published LFM2, LFM2.5 or LFM2.5-VL file once more and compares the two, byte for byte.

v0200.json names the files for LiteRT-LM 0.20 on huggingface.co/litert-community that end with _v0200, each at one
revision of its page. Without a NAME they are printed; NAME is the name of a file or a part of it. For each of them the script

  1. installs the packages of v0200.lock.txt into DIR/env and fetches litert-torch at one commit,
  2. exports the model at one revision, with the GPU forms of its operators, a cache of 4,096 tokens (4,099 with pictures), and prompt graphs of 1 to
     1,024 tokens; 8 bits have one scale a row, 4 bits one scale for 32 weights, searched with OCTAV, and 8 bits in the token table and the output matrix,
  3. runs tools/externalize of this repository on the exported file,
  4. lays the decoder, its weights and the notes on its caches into the published file in the place of those that are there. The chat template, the
     tokenizer and the parts that see a picture are not made again: they stay as they are,
  5. writes the published time, number and version of the container into the header, where every writing puts its own, and compares the SHA-256 of the two files.

Three older files, whose names end with _int8_fixB, are not exported: the script takes the parts that see a picture from one file of the page and
everything else from another one, and goes on with step 5.

It needs uv, git, free disk and memory: 4 GB and 7 GB for the 230M model, 12 GB and 19 GB for 1.2B, 23 GB and 41 GB for 2.6B (REPRODUCE.md has a table).
The packages need Linux on a processor with AVX2; on a Mac this was not tried.

Exit code: 0 the same file, 1 another one, 2 something did not come or broke off."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTERNALIZE = HERE.parent / "tools/externalize"
LITERT_TORCH = "5d18d996eae94d7fe5e29c4f0ff405c49631349e"
SHAPE = "--externalize_weights=False", "--prefill_lengths=[1024,512,256,128,64,32,16,8,4,2,1]"
MADE = "ExecutorMetadataProto", "TFLiteModel_tf_lite_prefill_decode", "TFLiteWeights_tf_lite_prefill_decode"
HEADER = 16384  # bytes in front of the first part of a file
NEW_EVERY_TIME = rb"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}\+00:00"


class Broken(Exception):
    """A step that did not end well."""


def run(words, log, *command, **environment):
    print(words, flush=True)
    with open(log, "ab") as out:
        done = subprocess.run([str(x) for x in command], stdin=subprocess.DEVNULL, stdout=out, stderr=out, env=os.environ | {k: str(v) for k, v in environment.items()})
    if done.returncode:
        raise Broken(f"{words}: this step broke off, see {log}")


def prepare(folder):
    """The packages, litert-torch, and the two tools that move weights. What an earlier run brought is used again."""
    env, torch, log = folder / "env", folder / "litert-torch", folder / "prepare.log"
    if not (env / "whole").exists():
        run("making a Python environment", log, "uv", "venv", "--clear", "--python", "3.12", env)
        run("installing the packages", log, "uv", "pip", "install", "--python", env / "bin/python", "--torch-backend", "cpu", "-r", HERE / "v0200.lock.txt")
        (env / "whole").touch()
    if not (torch / "litert_torch").is_dir():
        run("making a folder for litert-torch", log, "git", "init", "-q", torch)
        run("fetching litert-torch", log, "git", "-C", torch, "fetch", "-q", "--depth", "1", "https://github.com/google-ai-edge/litert-torch", LITERT_TORCH)
        run("laying it out", log, "git", "-C", torch, "checkout", "-q", "FETCH_HEAD")
    run("fetching the tools that move weights", log, "bash", EXTERNALIZE / "fetch_tools.sh", folder / "litert-tools", XR_PY=env / "bin/python")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def part(folder, name):
    (found,) = (p for p in folder.iterdir() if name in p.name)
    return found


def with_the_header_of(published, new):
    """The published time, number and version of the container in the header of the new file."""
    with open(published, "rb") as theirs, open(new, "r+b") as ours:
        header, wanted = ours.read(HEADER), theirs.read(HEADER)
        for pattern in NEW_EVERY_TIME:
            mine, other = re.findall(pattern, header), re.findall(pattern, wanted)
            if len(mine) == len(other) == 1:
                header = header.replace(mine[0], other[0])
        ours.seek(0)
        ours.write(header[:8] + wanted[8:20] + header[20:])


def export(row, folder, work, log):
    """The decoder, its weights and the notes on its caches, in the folder work/ours."""
    name, tools, weights = row["file"], folder / "env/bin", folder / "weights" / row["model"].split("/")[1]
    (work / "raw").mkdir()
    run(f"fetching {row['model']}", log, tools / "hf", "download", row["model"], "--revision", row["revision"], "--local-dir", weights)
    recipe = "dynamic_wi8_afp32" if row["bits"] == 8 else HERE / "v0200_int4.json"
    kind = ["--task=image_text_to_text", "--cache_length=4099"] if "-VL-" in name else ["--cache_length=4096"]
    run("exporting it", log, tools / "python", HERE / "v0200_export.py", "export_hf", weights, *kind, f"--output_dir={work / 'raw'}", f"--quantization_recipe={recipe}",
        *SHAPE, PYTHONPATH=folder / "litert-torch", PYTHONHASHSEED=0, OMP_NUM_THREADS=4, HF_HUB_OFFLINE=1)
    run("running tools/externalize", log, "bash", EXTERNALIZE / "externalize_repo.sh", row["page"], f"{name}.litertlm", "--source", work / "raw/model.litertlm",
        "--no-hub", "--keep-float-inline", "--no-smoke", "--workdir", work / "move", "--staging", work / "moved", XR_PY=tools / "python", XR_LITERT_LM=tools / "litert-lm",
        XR_BUILDER=tools / "litert-lm-builder", XR_PEEK=tools / "litert-lm-peek", XR_TOOLS_PATH=folder / "litert-tools")
    run("taking the new file apart", log, tools / "litert-lm", "unpack", work / "moved" / f"{name}.litertlm", "--output-dir", work / "ours")


def rebuild(row, folder):
    """(the published file, the new one)."""
    name, tools, work = row["file"], folder / "env/bin", folder / row["file"]
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    log, published, new, whole = work / "log.txt", work / "published" / f"{name}.litertlm", work / f"{name}.litertlm", work / "whole"

    def fetch(file):
        run(f"fetching {file} from its page", log, tools / "hf", "download", row["page"], f"{file}.litertlm", "--revision", row["page_revision"],
            "--local-dir", published.parent)

    def take_apart(file, to):
        run(f"taking {file} apart", log, tools / "litert-lm", "unpack", published.parent / f"{file}.litertlm", "--output-dir", to)

    fetch(name)
    if sha256(published) != row["sha256"]:
        raise Broken(f"{published.name}: what came from {row['page']} has another SHA-256 than v0200.json says")
    take_apart(name, whole)
    if "pictures" in row:
        for source in (row["pictures"], row["others"]):
            fetch(source)
            take_apart(source, work / source)
        for path in [path for path in whole.iterdir() if path.suffix != ".toml"]:
            shutil.copyfile(part(work / row["pictures" if "vision" in path.name else "others"], re.sub(r"^Section\d+_", "", path.name)), path)
    else:
        export(row, folder, work, log)
        for made in MADE:
            shutil.copyfile(part(work / "ours", made), part(whole, made))
    run("putting it together", log, tools / "litert-lm", "pack", whole, "--output", new)
    with_the_header_of(published, new)
    for used in [path for path in work.iterdir() if path.is_dir() and path != published.parent]:
        shutil.rmtree(used)
    return published, new


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="NAME")
    parser.add_argument("--folder", type=Path, default=Path("v0200"), metavar="DIR", help="where everything is laid; default ./v0200")
    asked = parser.parse_args()
    rows = json.loads((HERE / "v0200.json").read_text())
    chosen = [row for row in rows if row["file"] in asked.names] or [row for row in rows if any(name.lower() in row["file"].lower() for name in asked.names)]
    if not chosen:
        made_from = lambda row: f"parts of {row['others']} and {row['pictures']}" if "pictures" in row else f"{row['model']} at {row['revision'][:8]}"
        print(*(f"{row['file']}  {row['bytes']:>13,} bytes, from {made_from(row)}" for row in rows), sep="\n")
        return 2 if asked.names else 0
    folder, others = asked.folder.resolve(), 0
    folder.mkdir(parents=True, exist_ok=True)
    try:
        prepare(folder)
        for row in chosen:
            published, new = rebuild(row, folder)
            if (found := sha256(new)) == row["sha256"]:
                print(f"THE SAME FILE  {new}  {found}", flush=True)
                continue
            others += 1
            print(f"ANOTHER FILE   {new}  {found}\n               the published one is {row['sha256']}; part by part:", flush=True)
            subprocess.run([folder / "env/bin/python", HERE.parent / "scripts/section_identity.py", published, new])
    except (Broken, OSError) as why:
        print(why, file=sys.stderr)
        return 2
    return min(others, 1)


if __name__ == "__main__":
    sys.exit(main())
