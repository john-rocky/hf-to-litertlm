"""The command `pieces`: text for the command `read`, cut into pieces.

A kind is a language, or novel, python, c or code. A set has 20 pieces of every kind, of about 1,000 characters in English and the same paragraphs
in every other language. About the first quarter of a piece is given, and every token of the rest is scored. The sets 1 to 4 have no piece in common: a
kind that looks lower in one of them is read again in the next.

None of the text comes with this tool. It is fetched at fixed revisions, so the same words of the command should make the same pieces everywhere, and the
SHA-256 of the pieces that is printed says whether they did:

  a language          news and stories of google/wmt24pp on Hugging Face, written in English and translated by people into 55 languages; en is the
                      English side
  novel               English novels whose copyright has ended, from GITenberg on GitHub
  python, c, code     source files of public projects on GitHub; code holds files in 14 other languages

The tool does not round with any of it. If you round a model with a text of your own (--text), take other pages than these.
"""
import hashlib
import http.client
import json
import os
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .errors import Unusable

SOURCES = Path(__file__).with_name("piece_sources.json")  # with the SHA-256 of every file from GitHub
SETS, PIECES, LONG, SPAN = 4, 20, 1000, 800  # characters: of a piece from one file, and the least of the English paragraphs of a translated one
SPACE = re.compile(r"\s")
FIELDS = "id", "kind", "given", "rest"


def sources():
    return json.loads(SOURCES.read_text(encoding="utf-8"))


def digest(pieces):
    """What tells two sets apart. It does not depend on how the file is laid out."""
    return hashlib.sha256(json.dumps(sorted([p[k] for k in FIELDS] for p in pieces)).encode()).hexdigest()


def load(path):
    """(the pieces, the number of the set) of a file of the command `pieces`. A list of your own, [{"id", "kind", "given", "rest"}], has no number."""
    try:
        found = json.loads(Path(path).read_text(encoding="utf-8"))
        pieces, number = (found["pieces"], found.get("set")) if isinstance(found, dict) else (found, None)
        good = pieces and all(isinstance(p[k], str) and p[k].strip() for p in pieces for k in FIELDS)
    except OSError as error:
        raise Unusable(f"{path} can not be read: {error.strerror}") from error
    except (ValueError, KeyError, TypeError):
        good = False
    if not good or len({p["id"] for p in pieces}) != len(pieces):
        raise Unusable(f"{path} is no list of pieces: every piece needs an id of its own, a kind, the text that is given and the rest")
    seen = {}
    for p in pieces:
        if "\0" in p["given"] + p["rest"]:
            raise Unusable(f"the piece {p['id']} holds a character with the number 0, and the runtime ends a text there")
        if (other := seen.setdefault((p["given"], p["rest"]), p["id"])) != p["id"]:
            raise Unusable(f"the pieces {other} and {p['id']} are the same text")
    return pieces, number if type(number) is int and 1 <= number <= SETS else None


def near(text, at):
    """The next space from a place on where the language has any near, else the place itself."""
    space = SPACE.search(text, at, at + 40)
    return space.start() if space else at


def parts(text, long):
    """(the quarter that is given, the rest)."""
    at = near(text, long // 4)
    return text[:at], text[at:]


def of_a_file(text, kind):
    """The piece that a file gives to each of the four sets, or None for a file that is too short for four that do not overlap. The places lie
    evenly between its ends; each piece begins behind an empty line."""
    text = text.replace("\r\n", "\n")
    if kind == "novel":
        begin, end = re.search(r"\*\*\* ?START OF.*?\n", text), re.search(r"\n.*\*\*\* ?END OF", text)
        if not begin or not end:
            return None
        text = re.sub(r"\n{2,}", "\n\n", re.sub(r"(?<!\n)\n(?!\n)", " ", text[begin.end() : end.start()]))
    found, last = [], 0
    for n in range(SETS):
        begin = text.find("\n\n", max(last, len(text) * (2 * n + 1) // (2 * SETS))) + 2
        last = near(text, begin + LONG)
        if begin < 2 or last > len(text):
            return None
        found.append(parts(text[begin:last], LONG))
    return found


def of_a_language(lines, side):
    """[(given, rest)] of all pieces: whole paragraphs of one document, until the English ones have 800 characters."""
    documents, found = {}, []
    for line in lines:
        if line["domain"] in ("news", "literary"):
            documents.setdefault(line["document_id"], []).append(line)
    for paragraphs in documents.values():
        here = []
        for line in paragraphs:
            here.append(line)
            if sum(len(x["source"]) + 1 for x in here) > SPAN:
                text = "\n\n".join(x[side].strip() for x in here)
                found.append(parts(text, len(text)))
                here = []
    return found


def offline():
    return os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in ("1", "ON", "YES", "TRUE")


def fetch(repository, commit, path, sha256):
    if offline():
        raise Unusable("HF_HUB_OFFLINE prevents downloading test files from GitHub.")
    url, why = f"https://raw.githubusercontent.com/{repository}/{commit}/{path}", ""
    for wait in (0, 5, 20):
        time.sleep(wait)
        try:
            data = urllib.request.urlopen(url, timeout=60).read()
        except (OSError, http.client.HTTPException) as error:
            why = f": {error}"
            continue
        if hashlib.sha256(data).hexdigest() == sha256:
            return data.decode()
        why = ": what came is not the file of that commit"
    raise Unusable(f"{url} could not be fetched{why}")


def file_of(name, known):
    """The part of wmt24pp that holds a language."""
    if name == "en":
        return "en"
    if found := next((x for x in known["wmt24pp"]["languages"] if x == name or x.partition("_")[0] == name), None):
        return found
    raise Unusable(f"there is no text in {name}; the kinds are {', '.join(known['files'])}, en, {', '.join(known['wmt24pp']['languages'])}")


def language(file, revision):
    """The lines of a part of wmt24pp. Every part holds the English side."""
    if offline():
        raise Unusable("HF_HUB_OFFLINE prevents downloading test files from Hugging Face.")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise Unusable("the languages come from Hugging Face: pip install huggingface_hub") from None
    from .find_model import why

    try:
        path = hf_hub_download("google/wmt24pp", f"en-{'de_DE' if file == 'en' else file}.jsonl", repo_type="dataset", revision=revision)
    except Exception as error:
        raise Unusable(f"the text in {file} could not be fetched: {why(error)}") from None
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def files_of(kinds, known):
    """The source of each kind, once only."""
    files = {kind: kind if kind in known["files"] else file_of(kind, known) for kind in kinds}
    if twice := [kind for kind, file in files.items() if Counter(files.values())[file] > 1]:
        raise Unusable(f"{' and '.join(twice)} are the same text")
    return files


def make(kinds, number):
    """All pieces of a set, kind by kind."""
    known, pieces = sources(), []
    files = files_of(kinds, known)
    with ThreadPoolExecutor(min(8, int(os.environ.get("FAST_PIECE_THREADS", 8)))) as pool:
        for kind, file in files.items():
            if kind in known["files"]:
                texts = pool.map(lambda x: fetch(*x), known["files"][kind])
                found = [cut[number - 1] for text in texts if (cut := of_a_file(text, kind))]
            else:
                found = of_a_language(language(file, known["wmt24pp"]["revision"]), "source" if file == "en" else "target")[number - 1 :: SETS]
            whole = [(given, rest) for given, rest in found[:PIECES] if given.strip() and rest.strip()]
            if len(whole) < PIECES:
                raise Unusable(f"the sources give {len(whole)} whole pieces of {kind} to set {number}, and {PIECES} are needed")
            pieces += [{"id": f"{kind}.{number}.{n}", "kind": kind, "given": given, "rest": rest} for n, (given, rest) in enumerate(whole)]
    return pieces


DEFAULT_KINDS = "en,novel,python,c"


def names(text):
    return list(dict.fromkeys(x.strip() for x in text.split(",") if x.strip()))


def add_pieces_command(parsers):
    import argparse

    p = parsers.add_parser("pieces", help="fetch text for the command read", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", metavar="PIECES", help="the JSON file to write")
    p.add_argument("--kinds", type=names, default=names(DEFAULT_KINDS), metavar="NAMES", help="names with commas between them: the languages that the model is made for, and novel, python, c, code; default: en,novel,python,c")
    p.add_argument("--set", type=int, choices=range(1, SETS + 1), default=1, dest="number", help="which of the four sets; default 1")
    p.set_defaults(run=_run)


def _run(a):
    from .new_file import whole_or_none

    if not a.kinds:
        raise Unusable("--kinds names no kind")
    with whole_or_none(a.out) as out:
        pieces = make(a.kinds, a.number)
        json.dump({"set": a.number, "kinds": a.kinds, "sha256": digest(pieces), "pieces": pieces}, out, ensure_ascii=False, indent=1)
    print(f"written   {a.out}: {len(pieces)} pieces, {PIECES} each of {', '.join(a.kinds)}; sha256 of the pieces {digest(pieces)}")
    return 0
