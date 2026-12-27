"""Finds an original model: a folder on this machine, or a name on Hugging Face such as owner/model.

A name means the model as it is on Hugging Face now, or as it was at the revision behind an @. When the server can not be asked, an older copy on this machine is not taken in
its place without a word: the work ends, and the sentence names the folder of the copy.

The small files come first. The weights are gigabytes, so they are fetched only when the small files have shown that the model can be taken.
"""
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .errors import Unusable
from .languages import of_a_card, of_a_folder
from .read_hf import ADAPTER, INDEX, ONE, weight_files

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

    def missing(self, only=None):
        """The files of weights that are not on this machine yet. A model that is not whole, or that is there twice, is refused here."""
        self.read = weight_files(self.folder, self.sizes) if only is None else [only]
        if self.sizes is None:
            return []
        if lost := [f for f in self.read if f not in self.sizes]:
            raise Unusable(f"{self.name} is not complete on Hugging Face: its list of weights names {lost[0]}, and there is no such file.")
        return [f for f in self.read if not (self.folder / f).is_file()]

    def get_weights(self, tell, only=None):
        """Fetches what is missing. `tell` gets one sentence with the size before."""
        missing = self.missing(only)
        if not missing:
            return
        size, free = sum(self.sizes[f] or 0 for f in missing), shutil.disk_usage(self.folder).free
        tell(f"{files_in_words(missing)}, {size / 1e9:.1f} GB")
        if size > free:
            raise Unusable(f"{self.name} needs {size / 1e9:.1f} GB for its weights, and the disk of {self.folder} has {free / 1e9:.1f} GB left. HF_HOME names another place.")
        download(self.name, self.revision, missing)

    def weights(self):
        """[(file, bytes, the day on which it was written here)] of the files that the work reads."""
        found = [(name, (self.folder / name).stat()) for name in self.read if (self.folder / name).is_file()]
        return [(name, s.st_size, datetime.fromtimestamp(s.st_mtime, timezone.utc).strftime("%Y-%m-%d")) for name, s in found]

    def as_dict(self):
        return {"name": self.name, "revision": self.revision, "changed": self.changed, "folder": str(self.folder), "weights": [list(x) for x in self.weights()]}

    def in_words(self):
        """One line by which a person sees whether this is the model that was meant."""
        if self.revision:
            return f"{self.name}, revision {self.revision[:8]}, changed on {self.changed}"
        found = self.weights()
        if not found:
            return self.name
        return f"{self.name}: {files_in_words(self.read)}, {sum(n for _, n, _ in found):,} bytes, written on {max(day for *_, day in found)}"


def files_in_words(names):
    return names[0] if len(names) == 1 else f"{len(names)} files of weights"


def find_model(model, head=False):
    """The Source of a model, with its small files on this machine."""
    if Path(model).is_dir():
        source = Source(Path(model), model, languages=of_a_folder(model))
    elif re.fullmatch(r"[\w.-]+/[\w.-]+(@[\w./-]+)?", model):
        source = ask_server(*model.split("@"))
    else:
        raise Unusable(f"{model} is neither a folder nor a name on Hugging Face such as owner/model.")
    if head:
        names = set(source.sizes) if source.sizes is not None else {p.name for p in source.folder.iterdir()}
        files = [name for name in names if name.endswith(".safetensors")]
        if len(files) == 1 and not names.intersection((INDEX, ONE, *ADAPTER)):
            source.missing(files[0])
            return source
    source.missing()
    return source


def ask_server(model, revision=None):
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise Unusable("Install huggingface_hub to download a model, or name a folder that holds it.") from None
    try:
        now = HfApi().model_info(model, revision=revision, files_metadata=True)
    except Exception as e:
        raise not_downloaded(model, e) from None
    sizes = {f.rfilename: f.size for f in now.siblings or [] if "/" not in f.rfilename}
    changed = now.last_modified and now.last_modified.strftime("%Y-%m-%d")
    return Source(download(model, now.sha, SMALL), model, now.sha, changed, sizes, languages=of_a_card(getattr(now.card_data, "language", None)))


def download(model, revision, files):
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(model, revision=revision, allow_patterns=files, ignore_patterns=FOLDERS))
    except Exception as e:
        raise not_downloaded(model, e) from None


def not_downloaded(model, error):
    return Unusable(f"{model} could not be downloaded: {why(error)}{old_copy(model)}")


def old_copy(model):
    from huggingface_hub.constants import HF_HUB_CACHE

    copies = [f for f in Path(HF_HUB_CACHE, f"models--{model.replace('/', '--')}", "snapshots").glob("*") if any(f.glob("*.safetensors"))]
    if not copies:
        return ""
    return f" An earlier copy is on this machine; to use it as it is, name its folder: {max(copies, key=lambda f: f.stat().st_mtime)}"


def why(error):
    """One sentence for what the download library reports in many lines. The answer of the server can lie behind another error."""
    text, answer, kinds = f"{type(error).__name__}: {' '.join(str(error).split())}", None, set()
    while error is not None and answer is None:
        kinds.add(type(error).__name__)
        answer, error = getattr(getattr(error, "response", None), "status_code", None), error.__cause__ or error.__context__
    if "RevisionNotFoundError" in kinds:
        return "it has no such revision."
    if "GatedRepoError" in kinds or answer == 403:
        return "the author wants to be asked first. Ask on the page of the model, then log in with `hf auth login`."
    if answer in (401, 404):
        return "there is no such public model. If it needs a login, log in with `hf auth login` first."
    if answer == 429:
        return "Hugging Face takes no more requests from here for a while. Try again later, or log in with `hf auth login`."
    return text[:300].rstrip(". ") + "."
