"""Match a published draft to one language model before fetching weights."""
import re
from collections import defaultdict
from dataclasses import dataclass

from . import draft_hub, draft_lengths, draft_settings, drafter, window_draft
from .errors import Refused, Unusable
from .read_hf import ADAPTER, INDEX, ONE

KINDS = {"eagle3": "EAGLE 3", "dspark": "DSpark", "dflash2": "DFlash 2", "dflash": "DFlash"}
DRAFT_TAG = "base_model:drafter:"
DRAFT = re.compile(r"(?:^|[-_.])(dspark|dflash[-_.]?2|dflash|speculators?|draft(?:er)?|eagle\d*|peagle|hspec)(?=$|[-_.])", re.I)
FORMAT = re.compile(r"(?:^|[-_.])(gguf|npu\d*|mlx|nvfp4|mxfp4|gptq|hgptq|awq|exl\d+|w\d+a\d+|int[48]|fp8|onnx)(?=$|[-_.])", re.I)


def hint(name):
    if match := DRAFT.search(name):
        kind = re.sub("[-_.]", "", match[1].lower())
        return KINDS.get(kind, match[1])


def target_tags(item):
    return [t[len(DRAFT_TAG):] for t in item.tags if t.lower().startswith(DRAFT_TAG)]


def draft_kind(item):
    marks = [m[1] for m in DRAFT.finditer(item.name.split("/")[1])]
    marks.extend(t for t in item.tags if t.lower() in KINDS)
    for mark in marks:
        if not mark.lower().startswith(("speculator", "draft")):
            return hint(mark)
    if marks or target_tags(item) or {"draft-model", "speculative-decoding-draft", "drafter"} & set(item.tags):
        return "unknown kind"


def check_files(item):
    files = item.files
    name = item.name.split("/")[1]
    match = FORMAT.search(name)
    if not match:
        # A repository can also offer GGUF beside the original weights.
        ordinary = files and "config.json" in files and files.intersection((ONE, INDEX, "pytorch_model.bin"))
        match = next((m for tag in item.tags if (m := FORMAT.fullmatch(tag)) and not (tag.lower() == "gguf" and ordinary)), None)
    if match and not (match[1].lower() == "nvfp4" and draft_kind(item) == "DSpark" and files and "config.json" in files and window_draft.recognized(item.settings())):
        raise Refused(f"This tool cannot read the {match[1].upper()} conversion.")
    if files is not None:
        if "config.json" not in files:
            raise Refused("There is no config.json.")
        if files.intersection(ADAPTER):
            raise Refused("The repository contains an adapter.")
        if not files.intersection((ONE, INDEX, "pytorch_model.bin")):
            raise Refused("There are no model.safetensors weights or shard index.")


def name_match(item, model):
    """Match whole components. Keep all digits, including those after a decimal point."""
    def parts(name):
        return re.sub(r"[._-]+", "-", name.split("/")[1].casefold())

    name, stem = parts(item.name), parts(model)
    before, found, after = ("-" + name + "-").partition("-" + stem + "-")
    if not found:
        # A tagged draft can have an unrelated name. A different size or
        # generation of this family in its name contradicts that tag.
        family = re.split(r"[\d-]", stem, 1)[0]
        if family and re.search(rf"(?:^|-){re.escape(family)}-?\d", name):
            raise Refused(f"The name is for another model than {model}.")
        return False
    if re.search(r"(?:^|-)(sft|finetune|finetuned|instruct|chat|base|thinking|distill|uncensored|draftfit)-", before + after):
        raise Refused(f"The name is for a variant of {model}.")
    if re.match(r"(?:\d{4,}|a?\d+b)-", after):
        raise Refused(f"The name is for a variant of {model}.")
    if before and not hint(before):
        return False
    return bool(hint(before) or DRAFT.match(after))


def parent(name, model, revision):
    if not isinstance(name, str):
        raise Refused("The target name is invalid.")
    repo, _, tag = name.partition("@")
    if repo.casefold() != model.casefold():
        raise Refused(f"The draft names a different target than {model}.")
    if tag and revision and tag != revision:
        raise Refused(f"The draft names another revision of {model}.")


def declared(settings, model, revision):
    spec = settings.get("speculators_config") or {}
    verifier = spec.get("verifier") if isinstance(spec, dict) else None
    verifier = verifier if isinstance(verifier, dict) else {}
    names = (draft_settings.target(settings), settings.get("base_model_name_or_path"), settings.get("target_model_name_or_path"),
             settings.get("target_model_id"))
    for name in names:
        if name:
            parent(name, model, revision)
    for tag in (settings.get("target_revision"), verifier.get("revision")):
        if revision and tag and tag != revision:
            raise Refused(f"The draft names another revision of {model}.")
    return any(names)


@dataclass
class Candidate:
    item: draft_hub.Card
    kind: str | None
    own: bool
    explicit: bool = False
    reason: str = ""
    settings: dict | None = None

    def inspect(self, model, revision, language, asked, default, options):
        for tag in self.item.tags:
            if not tag.lower().startswith("base_model:"):
                continue
            base = tag.rsplit(":", 1)[1]
            # A fine-tune can also name an earlier draft as its source.
            if not tag.lower().startswith(DRAFT_TAG) and (not draft_hub.repository(base) or hint(base.split("/")[1])):
                continue
            parent(base, model, revision)
            self.explicit = True
        matches = name_match(self.item, model)
        check_files(self.item)
        raw = self.item.settings()
        if not self.kind:
            if not draft_settings.separate(raw):
                return
            self.kind = "unknown kind"
        from . import eagle_settings
        inkling = getattr(language, "inkling", False)
        eagle = not inkling and eagle_settings.recognized(raw)
        if not eagle and (options or self.item.files and not self.item.files.intersection((ONE, INDEX))):
            raise Refused("These options or weights require EAGLE 3.")
        # Inkling counts visits and has an extra tap after the last visit.
        if inkling:
            from . import inkling_drafted
            s = inkling_drafted.read(raw, language)
        else:
            s = draft_settings.read(eagle_settings.resolve(raw, options), language)
        self.explicit |= declared(s, model, revision)
        if not (self.explicit or matches or self.own and self.item.name.casefold().startswith(model.casefold() + "-")):
            raise Refused(f"Cannot match this draft to {model} by name or target.")
        layers = s.get("transformer_layer_config", s)
        if s.get("quantization_config") or layers.get("quantization_config"):
            raise Refused("This model uses quantized draft weights.")
        # The reader builds a default list of attention kinds of this length.
        if layers.get("num_hidden_layers", 0) > 1_000_000:
            raise Refused("The draft layer count is too large.")
        d = inkling_drafted.build(s, language) if inkling else drafter.configured(s, None)
        self.kind = KINDS[d.kind]
        if inkling:
            inkling_drafted.count(language, d, asked)
        else:
            if language.parts:
                if d.kind != "dflash2":
                    raise Refused("The dory2 decoder needs a DFlash 2 draft model.")
                drafter.check_target(d.config.hidden, d.config.vocab, d.taps, True, (language.vocab, language.hidden), language.layers)
            else:
                d = drafter.configured(s, language)
            draft_lengths.count(language, d, asked, default)
        self.settings = raw


def popular(row):
    return (not row.own, not row.explicit, -(row.item.downloads or 0), row.item.name.casefold())


def ranked(rows):
    """Compare the best remaining draft from each maker by downloads."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.item.maker.casefold()].append(row)
    for group in groups.values():
        group.sort(key=lambda r: (not r.explicit, r.kind == "DFlash", popular(r)), reverse=True)
    while groups:
        maker = min(groups, key=lambda name: popular(groups[name][-1]))
        yield groups[maker].pop()
        if not groups[maker]:
            del groups[maker]


def search(model, revision, language, asked, default, options=None):
    cards = draft_hub.catalogue(model)
    base = cards.get(model.casefold())
    maker = model.split("/")[0].casefold()
    accepted, refused = [], []
    for item in cards.values():
        name = item.name.casefold()
        kind = draft_kind(item)
        if name == model.casefold() or not (kind or name.startswith(model.casefold() + "-")):
            continue
        row = Candidate(item, kind, item.maker.casefold() == maker)
        try:
            row.inspect(model, revision, language, asked, default, options or {})
        except draft_hub.Unreadable as why:
            row.reason = str(why)
        except draft_hub.SearchError:
            raise
        except (Refused, Unusable) as why:
            row.reason = str(why)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError, RecursionError):
            row.reason = "The draft settings are invalid."
        if row.kind:
            (refused if row.reason else accepted).append(row)
    return base, [*ranked(accepted), *sorted(refused, key=popular)]
