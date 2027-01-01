"""Evidence for a common parent. A name can be an alias and a fork can share a tokenizer."""
import hashlib
import json
import re

from . import line_ends, metadata, origin
from .check_text import _pieces
from .errors import Refused, Unusable

DIGESTS = {"target_sha256", "target_model_sha256", "target_checkpoint_sha256", "parent_sha256",
           "parent_checkpoint_sha256", "base_model_sha256", "verifier_sha256", "target_file_sha256", "target_tokenizer_sha256"}
VERIFIER = {"sha256", "checkpoint_sha256", "model_sha256", "revision"}


def ids(data, kind):
    if kind == "SP_Tokenizer":
        return {word: i for i, (word, _) in enumerate(_pieces(bytes(data)))}
    return line_ends.unpack(data)[1]


def tokens(folder, old, section):
    path = folder / "tokenizer.json"
    if not path.is_file():
        return {"status": "missing"}
    try:
        # Keep the vocabulary and the added tokens, including number zero.
        other = json.loads(path.read_bytes())
        theirs, by_id = metadata.token_table(other, 2**31)
        ours = ids(old.container.data(section), section.kind)
        if not theirs or not ours:
            return {"status": "unavailable"}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError, Refused, Unusable):
        return {"status": "unavailable"}
    shared = len(ours.keys() & theirs.keys())
    moved = sum(i != ours[word] for word, i in theirs.items() if word in ours)
    conflicts = sum(i in by_id and word != by_id[i] for word, i in ours.items())
    status = "different" if moved or conflicts else "match" if ours == theirs else "partial"
    return dict(status=status, shared=shared, moved=moved, conflicting_ids=conflicts, old=len(ours), draft=len(theirs))


def compare(settings, source, old, section, digest, look):
    from .draft_settings import target

    system = old.container.system
    named = origin.named_model(system)
    made = "@".join(filter(None, named)) if named else system.get("made_from", "unknown")
    spec = settings.get("speculators_config")
    verifier = spec.get("verifier") if isinstance(spec, dict) else None
    verifier = verifier if isinstance(verifier, dict) else {}
    parent = target(settings) or settings.get("base_model_name_or_path")
    if look and getattr(source, "revision", None):
        parent = source.in_a_note()
    names = "unknown"
    revision = verifier.get("revision") or settings.get("target_revision")
    if parent:
        name, _, tag = str(parent).partition("@")
        revision = tag or revision
        if not named or name != named[0]:
            names = "different" if named else "unverified"
        elif revision and revision != named[1]:
            names = "different revision" if named[1] else "unverified revision"
        else:
            names = "match"
        if names != "match":
            label = str(parent) if origin.REPO.fullmatch(str(parent)) else "a different name"
            before = made if named else "no comparable name"
            print(f"look at   The drafter names {label} as its target. OLD names {before}. Check the parent model and token IDs.", flush=True)

    elif revision and named and named[1] and revision != named[1]:
        names = "different revision"
        print("look at   The draft model names a different parent revision. Check the checkpoint.", flush=True)

    declared = {k: settings[k] for k in DIGESTS if k in settings}
    declared.update({"verifier." + k: verifier[k] for k in VERIFIER - {"revision"} if k in verifier})
    hashes = {}
    for key, value in sorted(declared.items()):
        # A file hash includes packing and metadata. Compare it only to an explicit file digest.
        known = digest() if key == "target_file_sha256" else system.get("checkpoint_sha256")
        if key in ("target_model_sha256", "verifier.model_sha256"):
            known = system.get("model_sha256", known)
        if key == "target_tokenizer_sha256":
            data = old.container.data(section)
            known = hashlib.sha256(data if section.kind == "SP_Tokenizer" else line_ends.text_of(data)).hexdigest()
        if not all(isinstance(x, str) and re.fullmatch("[0-9a-fA-F]{64}", x) for x in (value, known)):
            hashes[key] = "unverified"
        else:
            hashes[key] = "match" if value.lower() == known.lower() else "different"
        if hashes[key] != "match":
            print(f"look at   Parent digest {key} is {hashes[key]}. Check the checkpoint.", flush=True)
    table = tokens(source.folder, old, section)
    if table["status"] in ("partial", "different", "unavailable"):
        print(f"look at   Draft token mapping is {table['status']}. Check the tokenizer and added tokens.", flush=True)
    status = "unverified"
    if "different" in hashes.values() or table["status"] == "different":
        status = "conflict"
    elif any(value == "match" and key != "target_tokenizer_sha256" for key, value in hashes.items()):
        status = "digest match"
    print(f"parent    {status}, name {names}, token mapping {table['status']}", flush=True)
    return dict(status=status, name=names, digests=hashes, tokens=table, embeddings="not supplied")


NEAR = 0.25  # A 4-bit table can differ from the original by 0.15 of a row length.


def table_factor(old, own, mask, turned, parent, label, numbers_of):
    """(the rows of OLD divided by those of the draft model's table, whether the vector of `mask` is another one in that table)"""
    import numpy as np
    from . import progress, spread
    from .look_ahead_download import table_rows

    progress.step("comparing the token tables")
    table, c = old.matrices["embed"], old.config
    ids = table_rows(c.vocab)
    full = mask is None and own.shape[0] == c.vocab

    def rows(start, count):
        mine = own.rows(start, count)
        if turned:
            mine = spread.spread(mine, c.norm_groups)
        return mine, numbers_of(table, start, count)

    mine = own.rows(0, len(ids)) if mask is None and not full else np.concatenate([own.rows(i, 1) for i in ids])
    mine = spread.spread(mine, c.norm_groups) if turned else mine
    theirs = np.concatenate([numbers_of(table, i, 1) for i in ids])
    used = mine.any(1) & theirs.any(1) & (np.asarray(ids) != mask)
    if (full or mask is not None) and not used.any():
        for start in range(0, c.vocab, 1024):
            stop = min(start + 1024, c.vocab)
            mine, theirs = rows(start, stop - start)
            used = mine.any(1) & theirs.any(1) & (np.arange(start, stop) != mask)
            if used.any():
                break
    if not used.any():
        raise Refused("Could not find the token table scale. No available row is nonzero in both tables. Choose a checkpoint with matching nonempty rows.")
    ratio = np.einsum("ij,ij->i", mine, theirs) / np.maximum(np.einsum("ij,ij->i", mine, mine), 1e-30)
    factor = float(np.median(ratio[used]))
    if mask is not None:
        far = np.linalg.norm(theirs - factor * mine, axis=1) / np.maximum(np.linalg.norm(theirs, axis=1), 1e-30)
        if not factor > 0 or np.median(far[used]) > NEAR:
            raise Refused("The draft model holds the token table of another model than this one. Take one that was trained for the very model in the file.")
    # A common scale must be positive. A sign reversal counts as disagreement.
    factor = abs(factor)
    factor = 1.0 if abs(factor - 1) < 0.03 else float(f"{factor:.3g}")
    other = False
    if mask is not None:
        mine, theirs = rows(mask, 1)
        mine, theirs = mine.astype("f8"), theirs.astype("f8")
        if not np.isfinite(mine).all():
            raise Refused("The mask vector of the draft model needs finite numbers.")
        other = mine.any() != theirs.any() or not np.linalg.norm(theirs - factor * mine) <= NEAR * np.linalg.norm(theirs)
    count = c.vocab if full or mask is not None else len(ids)
    bad = 0
    for start in range(0, count, 1024):
        if full or mask is not None:
            mine, theirs = rows(start, min(1024, count - start))
        distance = np.linalg.norm(theirs - factor * mine, axis=1)
        far = ~(distance <= NEAR * np.linalg.norm(theirs, axis=1))
        bad += int(np.count_nonzero(far))
    print(f"table     compared {count} token rows of {c.vocab}, {bad} disagree after scaling", flush=True)
    if parent is not None:
        parent.update(rows_compared=count, rows_different=bad, embeddings="full" if count == c.vocab else "sampled")
    if bad > int(other):  # a mask vector of its own is no fault
        print("look at   Some token vectors differ. Check the parent model and token order.", flush=True)
    if mask is None and (not factor > 0 or 10 * bad > count):
        raise Refused(f"The {label} token table disagrees with OLD in {bad} of {count} compared rows after scaling.")
    return factor, other
