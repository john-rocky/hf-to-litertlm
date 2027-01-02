# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#     'numpy==2.5.5',
#     'flatbuffers==26.12.11',
#     'protobuf==7.37.1',
#     'litert-lm-builder==0.21.0',
#     'huggingface-hub==2.8.0',
#     'jinja2==3.1.6',
#     'sentencepiece==0.2.3',
#     'tokenizers==1.0.1',
#     'ai-edge-litert==2.5.0; sys_platform != "darwin" or platform_machine == "arm64"',
#     'litert-lm==0.21.0; sys_platform != "darwin" or platform_machine == "arm64"',
# ]
# ///
"""make_again.py [NAME ...] [--folder DIR] [--tool DIR]: writes a published fast file once more and compares it with the one on its page.

made.json names, for every file, its page, the file it was made from, the version of this tool that wrote it, and the words of the command. Without a
NAME the list is printed; NAME is a part of a file's name. For each file that fits, the script fetches the file it was made from (0.3 to 10 GB), takes
the tool at that version out of the history of this repository, runs the command, and compares the SHA-256 of the result with the published one. If they
differ, it says which parts of the two files are the same.

older.json names files that are older than this tool and hold the rounded weights of a plain file on the same page. For those the script writes the plain
file with this copy of the tool, fetches the published file as well, and compares their matrices, codes and scales: each layer has to hold the same rows
at the same step. The line tells rows that stand in another order there, and rows that one file keeps in floats and the other rounded. Then the released
runtime reads four short texts with both files on this processor. That can show what the matrices do not: two of them that changed places in a
layer, another rotation, a wrong gain or bias. A small fault of that kind can pass, also a prompt graph without the keys or the values of its last layer, and any fault in
a prompt graph that these texts do not use. The new file has today's graph, so its bytes are others.

--folder DIR  where the files are laid (default: ./again). A file that is there with the right SHA-256 is not fetched twice.
--tool DIR    this copy of tools/fast in place of the version in the list. A newer version may write other bytes: it adds graphs for short prompts, for
              instance. `uv run fast.py test PUBLISHED NEW` then compares the weights, the scores and a few answers of the two files.

Exit code: 0 the same bytes (older.json: the same matrices, and scores close by), 1 others, 2 a file or a version did not come, 3 the tool wrote no file, or
can not compare the two."""
import argparse
import hashlib
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from struct import pack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fast import reading
from fast.arguments import KEEP_FULL
from fast.check_file import File
from fast.check_texts import TEXTS
from fast.check_weights import compare_weights
from fast.container import Container
from fast.errors import Refused, Unusable
from fast.names import test_command
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

PIECE = 1 << 22
WITHOUT = "chat template without: "  # what "also" may say: this piece was taken out of the template after the command
APART, IN_ONE_TEXT = 0.3, 0.4  # a token: in the mean of all, and in the mean of the text where the two files lie farthest apart. Two graphs with the same
#   weights stay below both, and k and v of one layer in each other's place can lie above. A small fault in one layer, such as one gain 10 percent too large, can
#   stay below them too, and is then not seen


class Missing(Exception):
    """Something that has to be fetched did not come."""


def files_made():
    return json.loads((HERE / "made.json").read_text(encoding="utf-8"))


def older_files():
    return [{"written_by": "", "version": "", "prompt_graphs": "", "also": ""} | row for row in json.loads((HERE / "older.json").read_text(encoding="utf-8"))]


def sha256(path):
    found = hashlib.sha256()
    with open(path, "rb") as f:
        while piece := f.read(PIECE):
            found.update(piece)
    return found.hexdigest()


def address(page, revision, name):
    return f"https://huggingface.co/{page}/resolve/{revision}/{name}"


def occupied(path):
    folder = path.parent
    other = folder.with_name(folder.name + "-new") if folder.name else folder / "again"
    while os.path.lexists(other):
        other = other.with_name(other.name + "-new")
    return Missing(f"{path} already exists. It was left unchanged. Run again with --folder \"{other}\".")


def available(path):
    if os.path.lexists(path):
        raise occupied(path)


def fetched(row, name, wanted, folder):
    """A file by the revision in the list: today the page may hold other content under the same name."""
    path = folder / f"{wanted[:8]}-{name}"
    if path.is_file() and sha256(path) == wanted:
        return path
    available(path)
    where = address(row["page"], row["revision"], name)
    print(f"fetching  {where}", flush=True)
    try:
        with urllib.request.urlopen(where, timeout=60) as there, open(path, "xb") as here:
            while piece := there.read(PIECE):
                here.write(piece)
    except FileExistsError:
        raise occupied(path) from None
    except (OSError, http.client.HTTPException) as e:
        raise Missing(f"{where} did not come: {e!r}") from None
    if sha256(path) != wanted:
        raise Missing(f"{path} is not the file of the list: its SHA-256 is another one")
    return path


def tool_at(version, folder):
    """tools/fast as it was in one commit of this repository."""
    place = folder / f"tool-{version}"
    tool = place / "tools/fast"
    complete = place / ".complete"
    if not (complete.is_file() and (tool / "fast.py").is_file()):
        available(place)
        top = subprocess.run(["git", "-C", HERE, "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
        packed = subprocess.run(["git", "-C", top or HERE, "archive", version, "tools/fast"], capture_output=True)
        if packed.returncode:
            raise Missing(f"this folder does not know the version {version}. In a git clone of the repository: git fetch --unshallow")
        with tarfile.open(fileobj=io.BytesIO(packed.stdout)) as archive:
            try:
                place.mkdir()
            except FileExistsError:
                raise occupied(place) from None
            archive.extractall(place, filter="data")
        if not (tool / "fast.py").is_file():
            raise Missing(f"The tool at {version} is incomplete. No file was written. Use --tool with a complete copy.")
        complete.touch(exist_ok=False)
    return tool


def check_output(new):
    available(new)
    available(new.with_suffix(".unchecked.litertlm"))


def publish(made, path):
    try:
        os.link(made, path)
    except FileExistsError:
        raise occupied(path) from None
    except OSError:
        with made.open("rb") as source:
            try:
                target = path.open("xb")
            except FileExistsError:
                raise occupied(path) from None
            try:
                with target:
                    shutil.copyfileobj(source, target, PIECE)
            except BaseException:
                path.unlink()
                raise


def write(tool, row, old, new):
    """The file that the tool wrote, or None."""
    check_output(new)
    # An older tool may replace existing files. Only edit a result from this run.
    with tempfile.TemporaryDirectory(dir=new.parent) as folder:
        target = Path(folder, new.name)
        words = row["words"].split()
        if tool == HERE.parent and not any(w.startswith("activations.") for w in words):
            words += ["--form", KEEP_FULL]  # the published files go on asking a GPU for 32-bit floats, and `file` wants a word about that
        command = [tool / "fast.py", "file", old, target, *words, "--no-test"]
        if row["prompt_graphs"]:
            command = [HERE / "with_lengths.py", tool, row["prompt_graphs"], *command]
        done = subprocess.run([sys.executable, "-B", *command], cwd=tool, stdout=subprocess.PIPE, text=True)
        for made in (target, target.with_suffix(".unchecked.litertlm")):
            if made.is_file():
                if row["also"].startswith(WITHOUT):
                    take_out(row["also"].removeprefix(WITHOUT), made)
                path = new.parent / made.name
                publish(made, path)
                said = (done.stdout or "").replace(os.sep + target.parent.name + os.sep, os.sep)
                print(said, end="")
                if "fast.py test " not in said:
                    print(f"Run {test_command(old, path, gpu=path != new)}")
                return path
        print(done.stdout, end="")


def take_out(piece, path):
    """Takes `piece` out of the chat template of a file, in place. The metadata gets shorter by it; every other part stays where it is."""
    sections = Container(path).sections
    metadata = next(s for s in sections if s.kind == "LlmMetadataProto")
    with open(path, "r+b") as f:
        header = f.read(min(s.begin for s in sections))
        f.seek(metadata.begin)
        before = f.read(metadata.end - metadata.begin)
        words = LlmMetadata.FromString(before)
        words.jinja_prompt_template = words.jinja_prompt_template.replace(piece, "", 1)
        after = words.SerializeToString()
        changes = [(pack("<Q", metadata.end), pack("<Q", metadata.begin + len(after)))]
        changes += [(sha.encode(), hashlib.sha256(after).hexdigest().encode()) for sha in [metadata.items.get("sha256")] if sha]
        for old, new in changes:
            if header.count(old) != 1:
                raise Missing(f"{path}: the header does not name the metadata once")
            header = header.replace(old, new)
        f.seek(0)
        f.write(header)
        f.seek(metadata.begin)
        f.write(after + bytes(len(before) - len(after)))


def parts(where):
    """{kind and model of a part: its SHA-256 as the header of the file says, or its size where the header has none}."""
    return {f"{s.kind} {s.model_type}".strip(): s.items.get("sha256") or f"{s.end - s.begin} bytes" for s in Container(where).sections}


def compare(row, made):
    """Whether the file has the bytes of the published one."""
    found = sha256(made)
    if found == row["sha256"]:
        print(f"the same bytes  {row['file']} {found}")
        return True
    print(f"other bytes     {row['file']} {found}, on the page {row['sha256']}")
    try:
        ours, theirs = parts(made), parts(address(row["page"], row["revision"], row["file"]))
    except (OSError, http.client.HTTPException, Refused, Unusable) as e:
        print(f"  which parts differ stays open: {e}")
        return False
    for part in ours | theirs:
        word = "another " if ours.get(part) != theirs.get(part) else "as long " if ours[part].endswith(" bytes") else "the same"
        print(f"  {word} {part}")
    return False


def apart(published, made):
    """How far apart the scores of a token lie when the released runtime reads four short texts with each file: in the mean of all tokens, in the mean of the
    text where they lie farthest apart, and how many tokens that are."""
    texts = json.loads(TEXTS.read_text(encoding="utf-8"))
    first = {kind: text for kind, text in reversed(texts)}
    long = "\n\n".join(text for kind, text in texts if kind in ("English", "German", "Spanish", "French"))
    cuts = [(kind, first[kind], len(first[kind]) // 4) for kind in ("English", "Chinese", "Python")] + [("long", long, 4000)]
    pieces = [{"id": name, "kind": name, "given": text[:at], "rest": text[at : at + 200]} for name, text, at in cuts]
    ours, theirs = (reading.read(path, pieces, cpu=True, threads=os.cpu_count() or 1)["pieces"] for path in (made, published))
    if [(p["front"], p["rest"]) for p in ours] != [(p["front"], p["rest"]) for p in theirs]:
        raise Unusable("the two files cut a text into other tokens, so their scores can not be compared")
    gaps = [[abs(a - b) for a, b in zip(p["scores"], q["scores"], strict=True)] for p, q in zip(ours, theirs, strict=True)]
    tokens = sum(map(len, gaps))
    return sum(map(sum, gaps)) / tokens, max(sum(gap) / len(gap) for gap in gaps), tokens


def same_weights(row, made, published):
    """Whether the file has the matrices of the published one, the old file in this line, and reads a few texts like it."""
    line = compare_weights(File(published), File(made), os.cpu_count() or 1, related=False)
    if not line.passed:
        print(f"other matrices  {row['file']}: {line.sentence}")
        return False
    gap, worst, tokens = apart(published, made)
    near = gap <= APART and worst <= IN_ONE_TEXT
    print(f"{'the same matrices' if near else 'other scores'}  {row['file']}: {line.sentence}; both files read {tokens} tokens of four texts, "
          f"and their scores lie {gap:.2f} a token apart in the mean, {worst:.2f} in the text where they differ most"
          f"{'' if near else f' (allowed: {APART} and {IN_ONE_TEXT})'}")
    return near


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="NAME")
    parser.add_argument("--folder", type=Path, default=Path("again"), metavar="DIR")
    parser.add_argument("--tool", type=Path, metavar="DIR")
    asked = parser.parse_args()
    rows = files_made() + older_files()
    chosen = [row for row in rows if any(name.lower() in row["file"].lower() for name in asked.names)]
    if not chosen:
        print(*(f"{row['file']}\n    {'made from' if row['version'] else 'the weights of'} {row['made_from']} {row['words']}".rstrip() for row in rows), sep="\n")
        return 2 if asked.names else 0
    folder = asked.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    worst = 0
    for row in chosen:
        try:
            check_output(folder / row["file"])
            tool = asked.tool.resolve() if asked.tool else tool_at(row["version"], folder) if row["version"] else HERE.parent
            made = write(tool, row, fetched(row, row["made_from"], row["made_from_sha256"], folder), folder / row["file"])
            published = made and not row["version"] and fetched(row, row["file"], row["sha256"], folder)
            same = made and (same_weights(row, made, published) if published else compare(row, made))
        except (Missing, Refused, Unusable) as e:
            print(e, file=sys.stderr)
            worst = max(worst, 2 if isinstance(e, Missing) else 3)
            continue
        except Exception as e:  # a damaged file breaks somewhere, and Python would end with 1, which means others here
            print(f"{row['file']} can not be compared: {e!r}", file=sys.stderr)
            worst = 3
            continue
        worst = max(worst, 3 if made is None else 0 if same else 1)
    return worst


if __name__ == "__main__":
    sys.exit(main())
