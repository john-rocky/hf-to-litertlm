"""What `look` says last: a file that is made already from the same input, and the command that comes next."""
import json
import shlex
from itertools import count
from pathlib import Path

from .pack import digest_of

LIST = Path(__file__).parent.parent / "made/made.json"  # the published files that `file` wrote, with their inputs


def published(path):
    """The entry of the list whose input is this file, byte for byte. A file of another name is not read for it."""
    name = str(path).rpartition("/")[2]
    found = [x for x in json.loads(LIST.read_text(encoding="utf-8")) if x["made_from"] == name] if LIST.is_file() else []
    if not found:
        return None
    if "://" in str(path):
        return next((x for x in found if f"/{x['page']}/" in str(path)), None)
    digest = digest_of(path)
    return next((x for x in found if x["made_from_sha256"] == digest), None)


def free_name():
    """A name for the new file that no file here has."""
    return next(name for i in count(1) if not Path(name := f"faster{i if i > 1 else ''}.litertlm").exists())


def words(path, options=False, choose=False):
    """`options`: whether the user gave some. A published file then has another graph than the one that is planned. `choose`: `file` stops without one of the forms that were named."""
    if entry := None if options else published(path):
        yield f"ready     https://huggingface.co/{entry['page']} has the new file already: {entry['file']}, written from this file by an earlier version."
    if "://" in str(path):
        yield "next      download the file and give its name to the command `file`" + (", with one of the forms above" if choose else "") + ". It writes a second file and checks it."
        return
    name = shlex.quote(f"./{path}" if str(path).startswith("-") else str(path))
    if not name.endswith((".litertlm", ".litertlm'")):
        yield "next      give the file a name that ends with .litertlm: `file` and the runtime go by it."
        return
    yield f"next      uv run fast.py file {name} {free_name()}" + (" --form FORM, with one of the forms above" if choose else "") + (" and the same options" if choose and options else ", with the same options" if options else "")
    yield "          It writes a second file and checks it, in a minute to an hour. Then time both files on your GPU: only that shows the gain."
