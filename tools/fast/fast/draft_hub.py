"""Small Hugging Face replies for draft discovery. No snapshots or weights."""
import http.client
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import quote

from . import draft_settings, origin
from .container import HUB
from .errors import Unusable
from .find_model import licence_of

LIMIT = 8 << 20
INCOMPLETE = "Hugging Face sent an incomplete or invalid answer."


class SearchError(Unusable):
    """The search itself failed."""


class Unreadable(SearchError):
    """One repository can be unavailable while others are usable."""


def repository(name):
    if isinstance(name, str) and (match := origin.REPO.fullmatch(name)):
        if all(not part.startswith((".", "-")) and not part.endswith(".") for part in match[1].split("/")):
            return match.groups()


def enabled(key):
    return os.environ.get(key, "").upper() in ("1", "ON", "YES", "TRUE")


def fetch(path, *, settings=False):
    if enabled("HF_HUB_OFFLINE"):
        raise SearchError("Hugging Face access is off (HF_HUB_OFFLINE).")
    request = urllib.request.Request(HUB.rstrip("/") + path)
    if not enabled("HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        try:
            from huggingface_hub import get_token
            if token := get_token():
                request.add_unredirected_header("Authorization", "Bearer " + token)
        except (ImportError, OSError):
            pass
    try:
        with urllib.request.urlopen(request, timeout=10) as reply:
            length = reply.headers.get("Content-Length")
            data = reply.read(LIMIT + 1)
            if reply.status != 200 or len(data) > LIMIT or length is not None and len(data) != int(length):
                raise Unreadable(INCOMPLETE)
        return (draft_settings.parse if settings else json.loads)(data.decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 429 or 500 <= error.code < 600:
            raise SearchError("Hugging Face is busy, so try again later.") from None
        if error.code in (401, 403, 404):
            raise Unreadable("The model is private, gated or missing, so check access on Hugging Face.") from None
        raise Unreadable(f"Hugging Face refused the request (HTTP {error.code}).") from None
    except (ValueError, RecursionError, http.client.IncompleteRead):
        raise Unreadable(INCOMPLETE) from None
    except (OSError, http.client.HTTPException):
        raise SearchError("Cannot reach Hugging Face over the network.") from None


def queries(model):
    maker, stem = model.split("/")
    yield f"filter=base_model:drafter:{model}", 20
    yield f"author={maker}&search={stem}", 50
    if stem.casefold().startswith(("qwen3", "llama")):
        yield f"search={stem} eagle3", 30
    for word in ("speculator", "DFlash", "DSpark"):
        yield f"search={stem} {word}", 20


def words(value):
    return tuple(word for word in value if isinstance(word, str)) if isinstance(value, list) else ()


@dataclass(frozen=True)
class Card:
    name: str
    tags: tuple
    files: frozenset | None
    licence: str
    downloads: int | None
    date: str
    gated: bool
    revision: str
    public: bool = False  # everybody gets it without a login. Only an answer that says so counts

    @property
    def maker(self):
        return self.name.split("/")[0]

    @property
    def reference(self):
        return self.name + ("@" + self.revision if self.revision else "")

    def settings(self):
        data = fetch(f"/{quote(self.name)}/resolve/{self.revision or 'main'}/config.json", settings=True)
        if not isinstance(data, dict):
            raise Unreadable("The draft config.json must hold an object.")
        return data


def card(row):
    name = row.get("id") or row.get("modelId")
    if not repository(name) or "@" in name:
        raise Unreadable(INCOMPLETE)
    tags = words(row.get("tags"))
    licences = [t[8:] for t in tags if t.startswith("license:")]
    details = row.get("cardData")
    sha = row.get("sha")
    sha = sha if isinstance(sha, str) and re.fullmatch("[0-9a-fA-F]{40}", sha) else ""
    licence = licence_of(details, f"{HUB.rstrip('/')}/{name}/blob/{sha or 'main'}/") if isinstance(details, dict) else ""
    files = row.get("siblings")
    if isinstance(files, list):
        files = frozenset(words([f.get("rfilename") if isinstance(f, dict) else f for f in files]))
    else:
        files = None
    downloads = row.get("downloads")
    date = str(row.get("createdAt") or row.get("lastModified") or "")[:10]
    return Card(name, tags, files, " ".join((licence or ", ".join(licences)).split()),
                downloads if type(downloads) is int and downloads >= 0 else None,
                date if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) else "unknown date",
                row.get("gated") in (True, "true", "auto", "manual"),
                sha,
                row.get("private") is False and row.get("gated") is False)


def catalogue(model):
    """Keep the first full entry for a model, including its commit when supplied."""
    found = {}
    for query, limit in queries(model):
        path = "/api/models?" + quote(query, safe="=&:/") + f"&sort=downloads&direction=-1&limit={limit}&full=true"
        rows = fetch(path)
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise SearchError(INCOMPLETE)
        for row in rows:
            item = card(row)
            found.setdefault(item.name.casefold(), item)
    return found
