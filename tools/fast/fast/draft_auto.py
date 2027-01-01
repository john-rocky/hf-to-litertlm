"""Find the language model of OLD and show the draft choices."""
import json
from copy import copy
from pathlib import Path

from . import eagle_settings, draft_hub, draft_search, origin, read_lm
from .check_draft_source import check_ports
from .errors import Refused, Unusable
from .next_steps import quoted


def reported(old):
    """Use a neighbouring report only if its output digest belongs to OLD."""
    path = Path(old)
    for report in (Path(f"{old}.json"), path.with_suffix(".json")):
        try:
            if not report.is_file() or report.stat().st_size > draft_hub.LIMIT:
                continue
            doc = json.loads(report.read_bytes())
            output = doc["output"]
            if output.get("bytes", path.stat().st_size) != path.stat().st_size or not output.get("sha256"):
                continue
            if output["sha256"] != origin.input_digest(old):
                continue
            for source in (doc.get("input"), doc.get("original"), doc.get("head", {}).get("original")):
                if isinstance(source, dict) and (name := draft_hub.repository(source.get("name"))):
                    revision = source.get("revision")
                    # A local folder can also have a two-part name.
                    if revision:
                        if isinstance(revision, str) and draft_hub.repository(f"{name[0]}@{revision}"):
                            return name[0], revision
                    elif "folder" not in source:
                        return name
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            continue


def supplied(author):
    """A two-part folder name is not necessarily a repository name."""
    folder = Path(author)
    if not folder.is_dir():
        return draft_hub.repository(author)
    folder = folder.resolve()
    if folder.parent.name == "snapshots" and folder.parent.parent.name.startswith("models--"):
        return draft_hub.repository(folder.parent.parent.name[8:].replace("--", "/") + "@" + folder.name)
    try:
        settings = json.loads((folder / "config.json").read_bytes())
        return draft_hub.repository(settings.get("_name_or_path"))
    except (OSError, ValueError, AttributeError, RecursionError):
        return None


def original(a, box):
    named = origin.named_model(box.system)
    if not named or not draft_hub.repository(named[0]):
        named = reported(getattr(a, "previous", {}).get("path", a.old))
        if named and not a.author:
            a.author = "@".join(filter(None, named))
            return named
    given = supplied(a.author) if a.author else None
    if named:
        if given and (given[0].casefold() != named[0].casefold() or given[1] and named[1] and given[1] != named[1]):
            raise Refused(f"--original disagrees with OLD. Check the name and revision of {named[0]}.")
        return named[0], named[1] or (given and given[1])
    if given:
        return given
    raise Unusable("OLD does not name a Hugging Face model. Give --original OWNER/MODEL.")


def command(a, draft="DRAFTER"):
    words = ["uv run fast.py draft", quoted(getattr(a, "previous", {}).get("path", a.old)), quoted(draft), quoted(a.new or "NEW.litertlm")]
    if a.author:
        words += ["--original", quoted(a.author)]
    if a.drafts:
        words += ["--drafts", str(a.drafts)]
    if getattr(a, "inkling_embedding_norm", False):
        words.append("--inkling-embedding-norm")
    for key, value in eagle_settings.options(a).items():
        words += ["--" + key.replace("_", "-"), quoted(str(value))]
    return " ".join(words)


def details(row, base):
    item = row.item
    notes = ["licence " + (item.licence or "unknown")]
    if base and base.licence and item.licence and base.licence.casefold() != item.licence.casefold():
        notes.append(f"differs from {base.licence} for the language model")
    if item.gated:
        notes.append("gated, consent may be needed")
    return ", ".join(notes)


def listing(model, base, rows):
    licence = base.licence if base and base.licence else "unknown"
    print(f"Language model  {model}, licence {licence}")
    for row in rows:
        item = row.item
        maker = "same maker" if row.own else "third party"
        count = item.downloads if item.downloads is not None else "unknown"
        verdict = " ".join(row.reason.split()) if row.reason else "Accepted on settings."
        print(f"{item.name} | {row.kind} | {maker} | {details(row, base)} | {count} downloads | {item.date} | {verdict}")


def language_of(old, box):
    """(the settings of the language model in a file, whether that file holds all that its drafts need)"""
    from .check_file import File

    if any("inkling2_loop" in s.items for s in box.sections):
        from .inkling_draft_file import Language

        return Language(File(old)).config, True
    if any("model_passes" in s.items for s in box.sections):
        from .pass_file import Language

        return Language(File(old)).config, False
    return read_lm.read(box, for_draft=True).config, False


def choose(a, box, default, report):
    a = copy(a)
    try:
        model, revision = original(a, box)
        language, whole = language_of(a.old, box)
        if whole:
            a.author = None  # The name identifies the search. Inkling reads all target weights from OLD.
        options = eagle_settings.options(a)
        base, rows = draft_search.search(model, revision, language, a.drafts, default, **({"options": options} if options else {}))
    except Unusable as why:
        raise Unusable(f"{why}\n{command(a)}") from None

    first = rows[0] if rows and not rows[0].reason else None
    if not a.new:
        listing(model, base, rows)
        if first:
            print(command(a, first.item.reference))
        else:
            print(f"No compatible draft found for {model}.\n{command(a)}")
        return
    if not first:
        why = [f"{r.item.name} ({details(r, base)})  {r.reason}" for r in rows]
        raise Refused("\n".join([f"No compatible draft found for {model}.", *why, command(a)]))
    item = first.item
    check_ports(box, item.reference)
    maker = "Same maker" if first.own else f"Third party (no compatible draft found from {model.split('/')[0]})"
    print(f"{maker}  {item.name}, {first.kind} by {item.maker}, {details(first, base)}", flush=True)
    for row in rows:
        if row.item.gated and row.reason:
            print(f"look at   {row.item.name} is gated. {row.reason}")
    a.drafter = item.reference
    a.auto_settings = first.settings
    report["search"] = dict(model=model, maker=item.maker, same_maker=first.own, gated=item.gated, licence=item.licence)
    return a
