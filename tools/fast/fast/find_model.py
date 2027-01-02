"""Finds an original model: a folder on this machine, or a name on Hugging Face such as owner/model.

A name means the model as it is on Hugging Face now, or as it was at the revision behind an @. When the server can not be asked, an older copy on this machine is not taken in
its place without a word: the work ends, and the sentence names the folder of the copy.

The small files come first. The weights are gigabytes, so they are fetched only when the small files have shown that the model can be taken.
"""
import math
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import progress
from .errors import Refused, Unusable
from .languages import card_of, of_a_card
from .read_hf import ADAPTER, INDEX, ONE, read_header, read_index, weight_files, weights_index
from .refetch import damaged

BYTE_BPE = "vocab.json", "merges.txt"
SENTENCE_PIECE = "tokenizer.model", "spiece.model"
SMALL = ["*.json", "*.jinja"]
FOLDERS = ["*/*"]  # other forms of the model


@dataclass
class Source:
    folder: Path
    name: str
    revision: str | None = None
    changed: str | None = None
    sizes: dict | None = None                 # {file: bytes} in the repository; None for a folder of the user
    read: list = field(default_factory=list)  # the files of weights that the work reads
    languages: list = field(default_factory=list)  # as the model's card names them
    licence: str = ""                         # and the licence, with the name and the link of one that has no short name of its own
    extract: dict | None = None              # tensors read from a separate look-ahead file

    def missing(self, only=None):
        """The files of weights that are not on this machine yet. A model that is not whole, or that is there twice, is refused here."""
        self.read = weight_files(self.folder, self.sizes) if only is None else [only]
        if self.sizes is None:
            return []
        if lost := [f for f in self.read if f not in self.sizes]:
            raise Unusable(f"{self.name} is not complete on Hugging Face: its list of weights names {lost[0]}, and there is no such file.")
        for file in self.read:
            if (self.folder / file).is_file():
                self.check_length(file)
        return [f for f in self.read if not (self.folder / f).is_file()]

    def left_out(self):
        """A line for a model whose repository or folder holds a second set of weights, which nobody reads."""
        names = {f.name for f in self.folder.iterdir()} if self.sizes is None else self.sizes
        if INDEX not in names or ONE not in self.read or weights_index(self.folder, names):
            return None
        second = sorted(set(read_index(self.folder).values()).intersection(names))
        return second and f"The model comes with two sets of weights. The new file is made from {ONE}, which the Transformers library reads too, and not from {files_in_words(second)}."

    def check_length(self, file):
        expected = (self.sizes or {}).get(file)
        path = self.folder / file
        actual = path.stat().st_size if path.is_file() else None
        if actual is None:
            raise damaged(file, "is missing after download", self)
        if expected is not None and actual != expected:
            raise damaged(file, f"has {actual:,} bytes but the server reports {expected:,}", self)

    def get_weights(self, tell, only=None):
        """Fetches what is missing. `tell` gets one sentence with the size before."""
        missing = self.missing(only)
        for file in self.read:
            if file not in missing:
                read_header(self.folder / file, self)
        if not missing:
            return
        size, free = sum(self.sizes[f] or 0 for f in missing), shutil.disk_usage(self.folder).free
        with progress.during("downloading the weights"):
            tell(f"{files_in_words(missing)}, {size_in_words(size)}")
            if size > free:
                raise Unusable(f"{self.name} needs {size_in_words(size)} for its weights, and the disk of {self.folder} has {size_in_words(free)} left. HF_HOME names another place.")
            download(self.name, self.revision, missing)
        for file in missing:
            self.check_length(file)
            read_header(self.folder / file, self)

    def weights(self):
        """[(file, bytes, the day on which it was written here)] of the files that the work reads."""
        found = [(name, (self.folder / name).stat()) for name in self.read if (self.folder / name).is_file()]
        return [(name, s.st_size, datetime.fromtimestamp(s.st_mtime, timezone.utc).strftime("%Y-%m-%d")) for name, s in found]

    def as_dict(self):
        found = {"name": self.name, "revision": self.revision, "changed": self.changed, "folder": str(self.folder), "weights": [list(x) for x in self.weights()]}
        if self.extract:
            found["extract"] = self.extract
        return found | ({"licence": self.licence} if self.licence else {})

    def in_a_note(self):
        """The name for others: a folder of this machine has none."""
        return f"{self.name}@{self.revision}" if self.revision else "a folder"

    def open_weight(self, file):
        path = self.folder / file
        if path.is_file() or not self.revision:
            return open(path, "rb")
        from huggingface_hub import HfFileSystem

        return HfFileSystem().open(f"{self.name}/{file}", "rb", revision=self.revision, cache_type="none")

    def one_tensor(self, file, choose):
        """(name, type, shape, bytes) of one tensor in a file of weights, or None. choose(names) says which. The rest of the file is not fetched if it is not here."""
        from contextlib import ExitStack

        from . import read_hf
        from .look_ahead_download import NoRanges, reader

        there = self.folder / file
        if there.is_file():
            self.check_length(file)
        size = there.stat().st_size if there.is_file() else (self.sizes or {}).get(file)
        if type(size) is int and size < 10:
            raise damaged(file, "is too short for a tensor header", self)
        if type(size) is not int:
            raise Unusable(f"Check the size of {file} before reading the tensor.")
        try:
            with ExitStack() as stack:
                read = reader(stack, self, file, size)
                header = read_hf.tensor_header(file, size, read, remote=not there.is_file(), source=self)
                read_hf.check_index(file, header, read_hf.weights_index(self.folder, self.sizes))
                name = choose(list(header))
                if name is None:
                    return None
                kind, shape, at = header[name]
                length = math.prod(shape) * read_hf.ELEMENT_BYTES.get(kind, 0)
                if not 0 < length <= 16 << 20:
                    raise Unusable(f"{name} has an invalid size for a norm row.")
                return name, kind, shape, read(at, length)
        except NoRanges:
            raise Unusable(f"Download {file} first because the server does not support ranges.") from None
        except (Refused, Unusable):
            raise
        except Exception as e:
            if there.is_file() or not self.revision:
                raise Unusable(f"{there} can not be read: {type(e).__name__}: {e}") from None
            raise not_downloaded(self.name, e) from None

    def in_words(self):
        """One line by which a person sees whether this is the model that was meant."""
        if self.revision:
            return f"{self.name}, revision {self.revision[:8]}, changed on {self.changed}"
        found = self.weights()
        if not found:
            return self.name
        return f"{self.name}: {files_in_words(self.read)}, {sum(n for _, n, _ in found):,} bytes, written on {max(day for *_, day in found)}"


def size_in_words(size):
    return f"{size / 1e9:.1f} GB" if size >= 1e8 else f"{size:,} bytes"


def files_in_words(names):
    return names[0] if len(names) == 1 else f"{len(names)} files of weights"


TEXT_FILES = ["config.json", "generation_config.json", "chat_template.jinja", "chat_template.json", "tokenizer.json",
              "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"]


def find_model(model, head=False, small=None, *, text_only=False):
    """The Source of a model, with its small files on this machine."""
    if text_only:
        small = TEXT_FILES
    if Path(model).is_dir():
        if text_only:
            return Source(Path(model), model)
        card = card_of(model)
        source = Source(Path(model), model, languages=of_a_card(card.get("language")), licence=licence_of(card))
    elif re.fullmatch(r"[\w.-]+/[\w.-]+(@[\w./-]+)?", model):
        source = ask_server(*model.split("@")) if small is None else ask_server(*model.split("@"), small=small)
    else:
        raise Unusable(f"{model} is neither a folder nor a name on Hugging Face such as owner/model.")
    if text_only:
        return source
    if head:
        names = set(source.sizes) if source.sizes is not None else {p.name for p in source.folder.iterdir()}
        files = [name for name in names if name.endswith(".safetensors")]
        if len(files) == 1 and not names.intersection((INDEX, ONE, *ADAPTER)):
            source.missing(files[0])
            return source
    if small is not None and "config.json" in small:
        from . import eagle_settings, draft_settings
        names = source.sizes if source.sizes is not None else {p.name for p in source.folder.iterdir()}
        if "pytorch_model.bin" in names and not set(names).intersection((ONE, INDEX, *ADAPTER)):
            if eagle_settings.recognized(draft_settings.load(source.folder)):
                source.missing("pytorch_model.bin")
                return source
    source.missing()
    return source


def rank_files(folder):
    if (folder / "tiktoken.model").is_file() and not any((folder / f).is_file() for f in SENTENCE_PIECE):
        return ("tiktoken.model", *sorted(p.name for p in folder.glob("*.py") if p.is_file()))
    return ()


def ask_server(model, revision=None, small=SMALL):
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise Unusable("Install huggingface_hub to download a model, or name a folder that holds it.") from None
    try:
        now = patiently(lambda: HfApi().model_info(model, revision=revision, files_metadata=True))
    except Exception as e:
        raise not_downloaded(model, e) from None
    sizes = {f.rfilename: f.size for f in now.siblings or [] if "/" not in f.rfilename}
    if small in (SMALL, TEXT_FILES) and "tokenizer.json" not in sizes:
        for name in SENTENCE_PIECE:
            if name in sizes:
                small = [*small, name]
                break
        else:
            if "tiktoken.model" in sizes:
                small = [*small, "tiktoken.model", *(f for f in sizes if f.endswith(".py"))]
            elif all(f in sizes for f in BYTE_BPE):
                small = [*small, *BYTE_BPE]
    changed = now.last_modified and now.last_modified.strftime("%Y-%m-%d")
    card = now.card_data.to_dict() if now.card_data else {}
    return Source(download(model, now.sha, small), model, now.sha, changed, sizes, languages=of_a_card(card.get("language")), licence=licence_of(card, f"https://huggingface.co/{model}/blob/{now.sha}/"))


def licence_of(card, place=""):
    """What a card says behind `license:`. One without a short name of its own is `other`, and then `license_name` and `license_link` say which it is; the link can be a file beside the card."""
    short, name, link = (x.strip() if isinstance(x := card.get(key), str) else "" for key in ("license", "license_name", "license_link"))
    licences = card.get("license")
    if isinstance(licences, list):
        short = ", ".join(x.strip() for x in licences if isinstance(x, str) and x.strip())
    if short == "other":
        short = name or short
    if link and not link.startswith(("http://", "https://")):
        link = place + link
    return " ".join(x for x in (short, link and f"({link})") if x)


def download(model, revision, files):
    from huggingface_hub import snapshot_download

    try:
        return Path(patiently(lambda: snapshot_download(model, revision=revision, allow_patterns=files, ignore_patterns=FOLDERS)))
    except Exception as e:
        raise not_downloaded(model, e) from None


def patiently(ask):
    """ask(), and again when Hugging Face takes no more requests from here. It counts them over five minutes, and says how long the wait is."""
    from .container import pause

    for attempt in range(3):
        try:
            return ask()
        except Exception as e:
            answer = answer_behind(e)
            if attempt == 2 or getattr(answer, "status_code", None) != 429:
                raise
            left = re.search(r";\s*t=(\d+)", answer.headers.get("ratelimit") or "")  # "api";r=0;t=55
            wait = pause(answer.headers.get("retry-after") or left and left[1], attempt)
        progress.say(f"waiting   Hugging Face takes no more requests from here at the moment. Trying again in {wait + 1} seconds ({attempt + 2} of 3)")
        time.sleep(wait + 1)


def answer_behind(error):
    """The answer of the server; it can lie behind another error."""
    while error is not None:
        if getattr(answer := getattr(error, "response", None), "status_code", None) is not None:
            return answer
        error = error.__cause__ or error.__context__


def not_downloaded(model, error):
    return Unusable(f"{model} could not be downloaded: {why(error)}{old_copy(model)}")


def old_copy(model):
    from huggingface_hub.constants import HF_HUB_CACHE

    copies = [f for f in Path(HF_HUB_CACHE, f"models--{model.replace('/', '--')}", "snapshots").glob("*") if any(f.glob("*.safetensors"))]
    if not copies:
        return ""
    return f" An earlier copy is on this machine; to use it as it is, name its folder: {max(copies, key=lambda f: f.stat().st_mtime)}"


def why(error):
    """One sentence for what the download library reports in many lines."""
    text, answer, kinds = f"{type(error).__name__}: {' '.join(str(error).split())}", getattr(answer_behind(error), "status_code", None), set()
    while error is not None:
        kinds.add(type(error).__name__)
        error = error.__cause__ or error.__context__
    if "RevisionNotFoundError" in kinds:
        return "it has no such revision."
    if "GatedRepoError" in kinds or answer == 403:
        return "the author wants to be asked first. Ask on the page of the model, then log in with `hf auth login`."
    if answer in (401, 404):
        return "there is no such public model. If it needs a login, log in with `hf auth login` first."
    if answer == 429:
        return "Hugging Face takes no more requests from here for a while. Try again later, or log in with `hf auth login`."
    return text[:300].rstrip(". ") + "."
