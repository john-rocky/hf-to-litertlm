"""Chooses the form of a graph from the ledger forms.json, and says why.

A form is one way to write one part of the graph. Its id is "part.name", for example "attention.one_operator". For each part the ledger
holds its defaults, switches and rejected forms, with supporting timings or source lines where available. The selector applies the ledger
along with graph and backend constraints.

The head of the ledger:
    release    for whom the defaults are chosen: the runtime that people use today, the GPU paths on which a default must have been measured
               faster (must_gain), and those on which it must not have been measured slower (must_not_lose). "machine" is what the
               name of a device begins with when its gain counts. When a later version drives a GPU in another way, only this head
               changes, and every default that lacks a timing there is named.
    models     the shape of every model that a timing was made on. A timing speaks for a form only when its model lies inside the limits
               of the form.

An entry of the ledger, under "forms":
    id         "part.name"; parts and names generally describe forms that decoder.write_graph takes, with a few other entries:
               "activations" is a note in the head of the file (precision.py), "prompt" is which prompt graphs there are (prompt_lengths.py),
               and "norm.one_operator" is an edit of an existing graph (norms.py)
    where      "decode", "prompt" or "both"
    does       what it changes in the graph, one sentence
    status     "default", "switch" (used only when it is asked for by name) or "rejected" (kept with the reason, never written)
               "model" records a part a model may have, or a way of writing it that the command model has an option for.
               It requires proofs, takes no limits, needs no timing and cannot be selected.
    applies    where it is the default, or where a switch may be used; a key that is missing sets no limit:
                   heads_per_key_head   [lowest, highest]
                   cache_places         [lowest, highest], how many tokens the cache of the file has room for; a timing says nothing about it
                   dense_pieces         [lowest, highest], how many expert widths make up the dense part
                   min_expert_gib       minimum GiB of expert codes, excluding scales
                   bits                 [4, 8]
                   paths                "webgpu", "metal", "opencl", "cpu"
                   runtime              [first version, first version that no longer holds, or null]
    why        why it is faster, one sentence
    evidence   lines with: changes (the ids of all forms that were changed at once in this comparison), timed ("decode" or "prompt"), model,
               bits, device, path, runtime, before, after, unit ("tok/s" or "ms"), mark ("measured", "calculated", "read"), recounted (true
               when somebody who did not make it counted it again), source_kind ("published_file", "mlx", "litert_code", "own_timing"), source, date
    pitfalls   what goes wrong when it is written carelessly
    proofs     names of the checks that a file with this form has to pass
"""
import json
import re
from dataclasses import replace
from datetime import date
from pathlib import Path

LEDGER = Path(__file__).with_name("forms.json")
KEYS = ("id", "where", "does", "status", "applies", "why", "evidence", "pitfalls", "proofs")
LINE = ("changes", "timed", "model", "bits", "device", "path", "runtime", "before", "after", "unit", "mark", "recounted", "source_kind", "source", "date")
RANGES = ("heads_per_key_head", "cache_places", "dense_pieces")
LIMITS = (*RANGES, "bits", "paths", "runtime", "min_expert_gib")
PLACES = {"decode": ("decode",), "prompt": ("prompt",), "both": ("decode", "prompt")}
WRITABLE = ("default", "switch")
PATHS, UNITS, MARKS = ("webgpu", "metal", "opencl", "cpu"), ("tok/s", "ms"), ("read", "calculated", "measured")
ON_A_CPU = "attention.two_products"  # in every graph, see choose
ALIBI_LIMIT = "Omit the activation form because ALiBi needs 32-bit activations."
NORM = "norm.one_operator"  # an edit of an existing graph
NOISE = 0.03  # two timings of one file can lie this far apart; a gain or a loss counts only beyond it
OLDEST_RUNTIME = "0.20.0"  # 0.19 opens a new file as well when the embedding comes from outside, but not one whose graph takes the token itself
EXPERT_RUNTIME = "0.21.0"  # Earlier GPU kernels can fuse the sum into moe incorrectly.
VERSION = re.compile(r"\d+\.\d+(\.\d+)?((\.dev|\.post|rc)\d+)?")


class LedgerError(ValueError):
    pass


class NotAnew(LedgerError):
    """A decoder that is written anew does not take this form, and one that is edited in place may."""


class Unavailable(LedgerError):
    """The ledger has no form for this model, path or runtime without another choice."""


def version(text):
    """Turns "0.21.0" or "0.22.0.dev1" into numbers that can be compared; a development build comes before its release."""
    parts = text.split(".")
    numbers = [int(p) for p in parts if p.isdigit()]
    build = next((int(p[3:]) for p in parts if p.startswith("dev") and p[3:].isdigit()), None)
    return (*(numbers + [0, 0, 0])[:3], 1 if build is None else 0, build or 0)


def wanted(runtime):
    """The version that a user names, when it is one that a file of this tool can run on."""
    if not VERSION.fullmatch(runtime):
        raise LedgerError(f"{runtime} is not a version of LiteRT-LM; write it like 0.21.0")
    if version(runtime) < version(OLDEST_RUNTIME):
        raise Unavailable(f"the files that this tool writes need LiteRT-LM {OLDEST_RUNTIME} or later, not {runtime}")
    return runtime


def speedup(line):
    """How many times as fast the changed file was."""
    return line["before"] / line["after"] if line["unit"] == "ms" else line["after"] / line["before"]


def holds_at(limits, runtime):
    first, end = limits.get("runtime", (runtime, None))
    return version(first) <= version(runtime) and not (end and version(runtime) >= version(end))


def inside(limits, key, number):
    low, high = limits.get(key, (number, number))
    return key not in limits or number is not None and low <= number <= high


def within(limits, heads_per_key_head, bits, runtime):
    """Does a model, or a timing, lie inside the limits of an entry? The path and the cache are compared elsewhere."""
    heads = "heads_per_key_head" not in limits or heads_per_key_head is not None and inside(limits, "heads_per_key_head", heads_per_key_head)
    return heads and bits in limits.get("bits", [bits]) and holds_at(limits, runtime)


def timings(entry, path, models):
    """The measured lines on one GPU path that speak for an entry: this form was among the changes, the part of the work was timed that the
    form changes, and the model lies inside the limits."""
    return [x for x in entry["evidence"] if x["mark"] == "measured" and x["path"] == path and entry["id"] in x["changes"]
            and x["timed"] in PLACES[entry["where"]] and within(entry["applies"], models[x["model"]].get("heads_per_key_head"), x["bits"], x["runtime"])]


def apart(a, b):
    """True when no model, runtime or machine can meet the limits of both."""
    for key in LIMITS:
        if key not in a or key not in b:
            continue
        x, y = a[key], b[key]
        if key == "min_expert_gib":
            continue
        if key in RANGES:
            if x[1] < y[0] or y[1] < x[0]:
                return True
        elif key == "runtime":
            for p, q in ((x, y), (y, x)):
                if p[1] and version(p[1]) <= version(q[0]):
                    return True
        elif not set(x) & set(y):
            return True
    return False


def is_date(text):
    try:
        return bool(date.fromisoformat(text))
    except ValueError:
        return False


def is_range(x):
    return isinstance(x, list) and len(x) == 2 and all(type(n) is int for n in x) and 0 < x[0] <= x[1]


def check_line(name, line, ids, models):
    if set(line) != set(LINE):
        raise LedgerError(f"{name}: a line of evidence must have {', '.join(LINE)}")
    if line["path"] not in PATHS or line["unit"] not in UNITS or line["mark"] not in MARKS or line["timed"] not in PLACES["both"]:
        raise LedgerError(f"{name}: a line of evidence has an unknown path, unit, mark or timed")
    if unknown := set(line["changes"]) - ids:
        raise LedgerError(f"{name}: a line of evidence names forms that the ledger does not have: {sorted(unknown)}")
    if line["model"] not in models:
        raise LedgerError(f"{name}: the head of the ledger does not know the model {line['model']}")
    if line["mark"] == "measured" and not all(type(line[k]) in (int, float) and line[k] > 0 for k in ("before", "after")):
        raise LedgerError(f"{name}: a measured line needs two numbers above zero")
    if not is_date(line["date"]) and line["date"] != "unverified":
        raise LedgerError(f"{name}: the date of a line is written as 2026-12-23, or \"unverified\"")
    if not VERSION.fullmatch(line["runtime"]) and line["runtime"] != "unverified":
        raise LedgerError(f"{name}: the runtime of a line is written as 0.21.0, or \"unverified\"")


def check_default(entry, release, models):
    """A default needs a gain that somebody else has counted again. The gain has to be on the runtime, the machine and the paths of the head;
    a default whose limits leave these out needs it on each of its own paths. And no timing inside its limits may show a loss there or on a
    phone, on whatever version or machine: where a later version is slower with it, its limits have to say so."""
    name, limits = entry["id"], entry["applies"]
    own = limits.get("paths", release["must_gain"])
    of_head = [p for p in release["must_gain"] if p in own] if holds_at(limits, release["runtime"]) else []
    for path in of_head or own:
        lines, where = timings(entry, path, models), path
        if of_head:
            lines = [x for x in lines if version(x["runtime"]) == version(release["runtime"]) and x["device"].startswith(release["machine"])]
            where = f"{path} with {release['runtime']} on a {release['machine']}"
        if not any(speedup(x) > 1 + NOISE and x["recounted"] is True and is_date(x["date"]) for x in lines):
            raise LedgerError(f"{name}: a default needs a measured gain on {where}, more than {NOISE:.0%} and counted again")
    for path in PATHS:
        if path in own or (path in release["must_not_lose"] and path in limits.get("paths", PATHS)):
            for x in timings(entry, path, models):
                if speedup(x) < 1 - NOISE:
                    raise LedgerError(f"{name}: a default must not lose on {path}, but {x['model']} did with {x['runtime']} ({x['source']})")


def check(ledger):
    """Refuses a ledger that breaks its own rules, and names the entry."""
    seen, defaults, ids = [], [], {e.get("id") for e in ledger["forms"]}
    for e in ledger["forms"]:
        name = e.get("id", "an entry without id")
        if set(e) != set(KEYS) or name.count(".") != 1:
            raise LedgerError(f"{name}: the fields must be {', '.join(KEYS)}, and the id part.name")
        if e["status"] not in (*WRITABLE, "rejected", "model") or e["where"] not in PLACES:
            raise LedgerError(f"{name}: unknown status or place")
        if e["status"] == "model":
            if e["applies"]:
                raise LedgerError(f"{name}: leave applies empty for a model part.")
            if not e["proofs"]:
                raise LedgerError(f"{name}: list the proofs for this model part.")
        if unknown := set(e["applies"]) - set(LIMITS):
            raise LedgerError(f"{name}: unknown limits {sorted(unknown)}")
        minimum = e["applies"].get("min_expert_gib", 1)
        if type(minimum) is not int or minimum <= 0:
            raise LedgerError(f"{name}: give a positive whole number for min_expert_gib.")
        if wrong := [k for k in RANGES if k in e["applies"] and not is_range(e["applies"][k])]:
            raise LedgerError(f"{name}: {wrong[0]} is written as [lowest, highest]")
        if any((name, e["where"], e["status"]) == (x["id"], x["where"], x["status"]) and not apart(e["applies"], x["applies"]) for x in seen):
            raise LedgerError(f"{name} stands twice for the same place, and some models lie inside the limits of both")
        seen.append(e)
        for line in e["evidence"]:
            check_line(name, line, ids, ledger["models"])
        if e["status"] != "default":
            continue
        check_default(e, ledger["release"], ledger["models"])
        for other in defaults:
            same_place = set(PLACES[e["where"]]) & set(PLACES[other["where"]])
            if same_place and other["id"].split(".")[0] == name.split(".")[0] and not apart(e["applies"], other["applies"]):
                raise LedgerError(f"{name} and {other['id']} are both the default of the same part for some models")
        defaults.append(e)


def load(path=LEDGER):
    ledger = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(ledger) != {"release", "models", "forms"} or set(ledger["release"]) != {"runtime", "machine", "must_gain", "must_not_lose"}:
        raise LedgerError("the ledger must have release (with runtime, machine, must_gain and must_not_lose), models and forms")
    check(ledger)
    return ledger


def in_place_without(path):
    """Edits in place whose defaults are for other paths."""
    if path is None:
        return set()
    return {e["id"] for e in load()["forms"] if e["id"] == NORM and path not in e["applies"].get("paths", PATHS)}


def kept_forms(old):
    """Recover the forms before choosing the new graph, also when other forms were requested."""
    from . import precision
    from .errors import Unusable

    forms = []
    if old.section.items.get("products") == "fp16":
        if not precision.gpu_only(old.section.items.get("backend_constraint")):
            raise Unusable("products.fp16 needs a GPU-only decoder.")
        forms.append("products.fp16")
    if old.config.blocks:
        from .nemotron_file import joined_input, short_steps

        if short_steps(old):
            forms.append("steps.short")
        if joined_input(old):
            forms.append("mamba_input.joined")
    if old.config.mixture and old.config.mixture.inside:
        forms.append("experts.with_dense")
    return forms


def dense_pieces(config):
    m = getattr(config, "mixture", None)
    if not m or not config.expert_layers or not set(config.expert_layers) <= set(config.shared_layers):
        return 0
    count, left = divmod(config.shared_width or config.ffn, m.width)
    return 0 if left else count


def pack_dense(config, copying=False):
    """Copied expert graphs can hide the table width. Splitting the dense matrix needs the original rows."""
    count = dense_pieces(config)
    unknown = config.expert_layers and not config.mixture and set(config.expert_layers) <= set(config.shared_layers)
    if copying and (unknown or 1 <= count <= 4 and count != config.mixture.inside):
        raise LedgerError("experts.with_dense needs the original weights. Run uv run fast.py model MODEL NEW --form experts.with_dense --bits 4.")
    if not 1 <= count <= 4:
        raise LedgerError("Use experts.with_dense only when every expert layer has a dense part as wide as one to four whole experts.")
    return replace(config, mixture=replace(config.mixture, inside=count))


def expert_bytes(config):
    m = getattr(config, "mixture", None)
    if not m:
        return getattr(config, "expert_bytes", 0)
    return (m.padded + m.inside) * (3 if m.gate else 2) * m.width * config.hidden * m.bits * len(config.expert_layers) // 8


def table_layout(config, switches):
    # The writer places dense pieces in the tables only after the forms are chosen.
    if "experts.with_dense" in switches and getattr(config, "mixture", None) and any(s.rpartition(":")[2] == "experts.awake" for s in switches):
        return replace(config, mixture=replace(config.mixture, inside=dense_pieces(config)))
    return config


def model_layout(config, form):
    """The graph and rounding must agree on which weights share a table."""
    if not config.linear_heads and any("linear_attention" in parts for parts in form.values()):
        raise LedgerError("Use linear_attention.block only with recurrent linear attention layers.")
    if not config.mamba_heads and any("mamba" in parts for parts in form.values()):
        raise LedgerError("Use mamba.step only with a Mamba model.")
    if form["decode"].get("experts") == "with_dense":
        config = replace(config, mixture=replace(config.mixture, inside=dense_pieces(config)))
    if form["decode"].get("gates") == "joined":
        config = replace(config, gate_groups=("zba",))
    return config


def ratios(config):
    return {h // config.kv_heads for h in getattr(config, "heads_per_layer", ()) or (config.heads,)}


def fits(entry, config, bits, paths, runtime, *, groups=None):
    from .given import opened

    a = entry["applies"]
    if "min_expert_gib" in a and expert_bytes(config) < a["min_expert_gib"] << 30:
        return False
    if "dense_pieces" in a and not inside(a, "dense_pieces", dense_pieces(config)):
        return False
    return all(within(a, group, bits, runtime) for group in groups or ratios(config)) and inside(a, "cache_places", opened(config.cache)) and set(paths) <= set(a.get("paths", PATHS))


def why_not(entry, config):
    """In words, which limit of an entry this model does not keep; where that is none of its numbers, all limits as they stand in the ledger."""
    from .given import opened

    a, heads = entry["applies"], config.heads // config.kv_heads
    for key, number, words in (("heads_per_key_head", heads, "query heads on a key head"), ("cache_places", opened(config.cache), "places in the cache")):
        if not inside(a, key, number):
            low, high = a[key]
            return f"is only for {f'{low:,} to ' if low > 1 else 'up to '}{high:,} {words}, and this model has {number:,}"
    return f"is not meant for this model, runtime or machine: {json.dumps(a)}"


def in_words(line):
    return f"{line['before']} to {line['after']} {line['unit']}"


def timing_of(entry, bits, paths, models):
    """The line of evidence that says most about this choice, in words; "" when there is none. A timing on the wanted path with a clear gain
    comes first, then one in which nothing else was changed, then one with the same bits, then the newest. What was changed at the same time
    is named, because its gain is in the number too; where there is a timing of this form alone, that one is given beside it."""

    def rank(x):
        clear = x["mark"] == "measured" and speedup(x) > 1 + NOISE
        return MARKS.index(x["mark"]), x["path"] in paths, clear, x["changes"] == [entry["id"]], x["bits"] == bits, x["date"]

    if not entry["evidence"]:
        return ""
    x = max(entry["evidence"], key=rank)
    others = [c for c in x["changes"] if c != entry["id"]]
    runtime = "" if x["runtime"] == "unverified" else f" with {x['runtime']}"
    text = f"{x['model']}, {x['bits']} bits, {x['device']}, {x['path']}{runtime}, {x['timed']}: {in_words(x)}"
    if others:
        text += f", together with {', '.join(others)}"
        alone = [y for y in timings(entry, x["path"], models) if y["changes"] == [entry["id"]]]
        if alone:
            y = max(alone, key=rank)
            text += f"; alone {in_words(y)} on {y['model']}"
    return f" ({text}; {x['mark']}, {x['date']})"


def asked_for(name, entries, config, bits, paths, runtime):
    """Map (place, part) to the requested entry for this model. A default elsewhere may be asked for anywhere."""
    place, _, bare = name.rpartition(":")
    if place not in ("", *PLACES["both"]):
        raise LedgerError(f"{name}: in front of the name of a form stands decode: or prompt: or nothing")
    found = [e for e in entries if e["id"] == bare and e["status"] != "model"]
    if not found:
        if any(e["id"] == bare for e in entries):
            raise LedgerError(f"{bare} is a model part and cannot be selected with --form.")
        names = sorted({e["id"] for e in entries if e["status"] != "model"})
        raise LedgerError(f"there is no form {bare}; the forms are {', '.join(names)}")
    found = sorted((e for e in found if place in ("", *PLACES[e["where"]])), key=lambda e: fits(e, config, bits, paths, runtime))
    if not found:
        raise LedgerError(f"{bare} is not a form of the {place}")
    if bare == "logits.softcap" and (not getattr(config, "layer_width", 0) or config.cap not in (0., 30.)):
        raise LedgerError("Use logits.softcap with per-layer embeddings and no other soft cap.")
    if bare.startswith("flint_") and not getattr(config, "sinks", False):
        raise LedgerError(f"Use {bare} only with learned attention sinks.")
    if bare == "flint_router.unit" and not (config.mixture and config.mixture.total == 1):
        raise LedgerError("Use flint_router.unit with the original weights and shares that sum to one.")
    if bare.startswith(("kimi.", "kimi_")) and not getattr(config, "query_rank", 0):
        raise LedgerError(f"Use {bare} only for channel-wise decay with grouped routing.")
    if bare == "kimi_cache.split" and (place or config.kv_rank % 4):
        raise LedgerError("Use kimi_cache.split for prompt and decode together with a latent width divisible by four.")
    if bare in ("kimi_unit.rms", "kimi_heads.rms") and config.linear_value & (config.linear_value - 1):
        raise LedgerError(f"Use {bare} with a power of two for the head width.")
    if bare in ("products.fp16", "kimi_products.fp16"):
        if "cpu" in paths:
            raise LedgerError("products.fp16 needs a GPU, so omit --path cpu.")
        from .half_products import refusal

        if reason := refusal(config):
            other_way = bare == "products.fp16" and not getattr(config, "expert_layers", ()) and not getattr(config, "blocks", ())
            raise (NotAnew if other_way else LedgerError)(reason)
        if place:
            raise LedgerError(f"Use {bare} for prompt and decode together.")
    if bare == "steps.short" and not getattr(config, "blocks", ()):
        raise LedgerError("steps.short is for Nemotron-H only.")
    if bare == "mamba_input.joined":
        if "M" not in getattr(config, "blocks", ()):
            raise LedgerError("mamba_input.joined needs a Nemotron-H model with a Mamba layer.")
        if place:
            raise LedgerError("Use mamba_input.joined for prompt and decode together. They share the matrix.")
    if getattr(config, "latent", None) and bare in ("attention.rows", "rotation.fused", "projection.joined"):
        raise LedgerError(f"{bare} needs separate keys and values or multiple key heads.")
    if bare == "experts.by_rank":
        if not config.expert_layers:
            raise LedgerError("Use experts.by_rank on a model with experts.")
        if config.mixture and (why := rank_limit(config.mixture.experts, config.mixture.chosen)):
            raise LedgerError(why)
    if bare.startswith("gate.") and not getattr(config, "gated_shared", ()) and not (bare == "gate.one_row" and config.shared_layers):
        raise LedgerError(f"Use {bare} only with a scalar gate on a shared part.")
    if bare.startswith("gate.") and place:
        raise LedgerError(f"Ask for {bare} in all graphs because they share the dense gate.")
    if bare == "gates.joined":
        if place:
            raise LedgerError("Ask for gates.joined in all graphs because they share the gate matrix.")
        if not config.linear_heads:
            raise LedgerError("Use gates.joined only on a model with recurrent linear attention layers.")
        if config.z_gain or config.basis:
            raise LedgerError("Leave out gates.joined because z reads a different input from b and a.")
    if bare == "router.with_gate":
        if place:
            raise LedgerError("Ask for router.with_gate in all graphs because they share the router table.")
        if not getattr(config, "mixture", None):
            raise LedgerError("Use router.with_gate with model and the original weights of a gated dense part.")
        if not config.expert_layers or not set(config.expert_layers) <= set(config.gated_shared) & set(config.shared_layers):
            raise LedgerError("Use router.with_gate only when each expert layer has a gated dense part.")
    if bare == "experts.awake" and not any(fits(e, config, bits, paths, runtime) for e in found):
        minimum = found[0]["applies"]["min_expert_gib"]
        raise LedgerError(f"Use experts.awake with at least {minimum} GiB of expert tables because on smaller models the prompt graph ends before macOS releases the weights.")
    if bare == "experts.with_dense" and not any(fits(e, config, bits, paths, runtime) for e in found):
        if not getattr(config, "expert_layers", ()):
            raise LedgerError("This model has no experts.")
        raise LedgerError("Use experts.with_dense only when every expert layer has a dense part as wide as one to four whole experts.")
    usable = [e for e in found if e["status"] == "default" or (e["status"] == "switch" and fits(e, config, bits, paths, runtime))]
    if not usable and all(e["status"] == "rejected" for e in found):
        raise LedgerError(f"{bare} is not written any more: {found[0]['why']}")
    if not usable:
        raise LedgerError(f"{bare} {why_not(found[0], config)}")
    return {key: e for e in usable for key in parts_of(e) if place in ("", key[0])}


def outside_limits(names, config, bits, path=None, runtime=None):
    """The ids of the forms that were asked for by name although this model does not lie inside their limits."""
    config = table_layout(config, names)
    ledger = load()
    release = ledger["release"]
    paths, runtime = [path] if path else release["must_gain"], runtime or release["runtime"]
    found = [e for name in names for e in asked_for(name, ledger["forms"], config, bits, paths, runtime).values()]
    return sorted({e["id"] for e in found if not fits(e, config, bits, paths, runtime)})


def proven_on(form, config, bits):
    """{id: [[path, runtime], ...]}: where each part of a form has a measured line in the ledger that speaks for this model."""
    ledger, out = load(), {}
    for place, parts in form.items():
        for part, name in parts.items():
            lines = out.setdefault(identifier(part, name), set())
            for e in ledger["forms"]:
                if e["id"] == identifier(part, name) and place in PLACES[e["where"]] and all(inside(e["applies"], "heads_per_key_head", group) for group in ratios(config)):
                    lines |= {(path, x["runtime"]) for path in PATHS for x in timings(e, path, ledger["models"]) if x["timed"] == place}
    return {name: [list(x) for x in sorted(lines)] for name, lines in sorted(out.items())}


def rank_limit(n, k):
    if k < 8:
        return "Choose at least eight experts for experts.by_rank because TOPK takes at most two rounds below eight."
    if n > 1024:
        return "Use experts.by_rank with at most 1,024 experts because it compares every pair of scores."


# Three choices that do not depend on each other: where the dense part stands, how the experts are chosen, and whether their tables stay in use.
PART_OF = {"experts.by_rank": "choice", "experts.awake": "awake"}


def identifier(part, name):
    if part == "attention" and isinstance(name, (tuple, list)):
        return "attention.by_layer"
    return next((i for i, p in PART_OF.items() if p == part), f"{part}.{name}")


def parts_of(entry):
    part = PART_OF.get(entry["id"], entry["id"].split(".")[0])
    return {(place, part): entry for place in PLACES[entry["where"]]}


def not_timed(taken, defaults, path, models):
    """Which chosen forms have no timing on a path, for each part of the work that they change. A form that was asked for by name counts as
    timed where the default that it replaces was: that timing is the comparison of the two."""

    def timed(entry, place):
        return any(x["timed"] == place for x in timings(entry, path, models))

    for place in PLACES["both"]:
        bare = [e["id"] for key, e in taken.items() if key[0] == place and not timed(e, place) and not (path == "cpu" and e["id"] == "attention.two_products") and not (key in defaults and timed(defaults[key], place))]
        if bare:
            yield f"not timed on {path} for the {place} so far: {', '.join(bare)}"


def precision_limit(config, switches):
    """The same constraints apply to a new graph and to a rewrite."""
    parts = {name.rpartition(":")[2].partition(".")[0] for name in switches}
    if "activations" in parts and getattr(config, "alibi", ""):
        return ALIBI_LIMIT
    if "activations" in parts and getattr(config, "sinks", False):
        return "The Flint router needs 32-bit activations."
    if parts & {"activations", "products"}:
        if getattr(config, "hybrid", None):
            return "Small hybrids need 32-bit activations and products."
        if "activations" in parts and getattr(config, "query_rank", 0):
            return "Bailing needs 32-bit activations for its router and recurrent state."


def choose(config, kind, bits, path=None, runtime=None, switches=(), ledger=None, without=(), *, exact_lengths=False):
    """Returns {"decode": {part: name}, "prompt": {part: name}} and lines for a person: the reason for each chosen form, what was left for a
    form that was asked for, and what has not been timed yet.

    A switch replaces a default, with "prompt:" or "decode:" for one place only. For a CPU the attention is two products in every graph: one joined attention
    operator anywhere in a file moves the whole decoder to another CPU library of the runtime, and this tool holds no timing of it.
    `without` holds the ids of forms that this file can not have."""
    config = table_layout(config, switches)
    ledger = load() if ledger is None else ledger
    release, entries, models = ledger["release"], [e for e in ledger["forms"] if e["id"] != NORM and e["id"] not in without], ledger["models"]
    paths, runtime = [path] if path else release["must_gain"], wanted(runtime) if runtime else release["runtime"]
    absent = set() if config.linear_heads else {"linear_attention"}  # parts that no layer of this model has: nobody chooses a form for them
    if not getattr(config, "gated_shared", ()) or "router.with_gate" in switches:
        absent.add("gate")
    for switch in switches:
        name = switch.rpartition(":")[2]
        if getattr(config, "query_rank", 0) and name in {"linear_attention.block", "gates.joined", "rotation.fused", "projection.joined",
                                                         "experts.by_rank", "prompt.lengths", "gate.one_row"}:
            raise LedgerError(f"Omit --form {switch} for Bailing because it uses separate latent projections and grouped routing.")
        if getattr(config, "hybrid", None) and name in {"gates.joined", "linear_attention.block", "end.cache", "prompt.lengths"}:
            raise LedgerError(f"Omit --form {switch} for {config.hybrid} because it uses 16-token recurrent calls with logits.")
    if any(s.rpartition(":")[2] in ("kimi_prompt.long", "kimi_scan.tiles", "kimi_decay.factored", "kimi_state.scale") for s in switches):
        switches = [*switches, "kimi.block"]
    if reason := precision_limit(config, switches):
        raise LedgerError(reason)
    defaults = {}  # {(place, part): entry}; the rules of `check` leave at most one for each
    for e in entries:
        if e["status"] == "default" and fits(e, config, bits, paths, runtime):
            defaults |= {key: e for key in parts_of(e) if key[1] not in absent}
    decode = "decode", "attention"
    if len(ratios(config)) > 1 and decode not in defaults:
        choices = {}
        for h in set(config.heads_per_layer):
            for e in entries:
                if e["status"] == "default" and decode in parts_of(e) and fits(e, config, bits, paths, runtime, groups=(h // config.kv_heads,)):
                    choices[h] = e
        if choices.keys() == set(config.heads_per_layer):
            layers = tuple(choices[h]["id"].split(".")[1] for h in config.heads_per_layer)
            why = " ".join(f"For {h // config.kv_heads} query heads per key head use {choices[h]['id']}." for h in sorted(choices))
            if len(set(layers)) == 1:
                defaults[decode] = choices[config.heads] | dict(why=why)
            else:
                defaults[decode] = dict(id="attention.by_layer", where="decode", layers=layers, why=why, evidence=[])
    if path == "cpu":
        defaults |= asked_for(ON_A_CPU, entries, config, bits, paths, runtime)
    if getattr(config, "layer_width", 0) and path != "cpu":
        defaults |= asked_for("attention.one_operator", entries, config, bits, paths, runtime)
    if getattr(config, "latent", None):
        absent.add("projection")
        # The two projections have different inputs and the rotation acts on their tails.
        defaults |= asked_for("rotation.operator", entries, config, bits, paths, runtime)
        for place in PLACES["both"]:
            defaults.pop((place, "projection"), None)
    sinks = getattr(config, "sinks", False)
    dash = getattr(config, "dash", False)
    alibi = getattr(config, "alibi", "")
    if sinks or dash or alibi:
        defaults |= asked_for("attention.two_products", entries, config, bits, paths, runtime)
    if getattr(config, "query_rank", 0) and path != "cpu":
        from .bailing import PLAIN, usual

        if not any(s.rpartition(":")[2] == PLAIN for s in switches):
            for name in usual(config):
                if name not in without:
                    defaults |= asked_for(name, entries, config, bits, paths, runtime)
    taken = dict(defaults)
    for name in switches:
        if name != NORM:  # the writer already gives each RMS norm one operator
            taken |= asked_for(name, entries, config, bits, paths, runtime)
    if taken.get(("decode", "kimi_read"), {}).get("id") == "kimi_read.direct":
        taken.pop(("decode", "kimi_step"), None)  # the direct reads take the place of the paired one
    for place, part in sorted({key for e in entries if e["status"] == "default" for key in parts_of(e) if key[1] not in absent} - set(taken)):
        names = sorted({e["id"] for e in entries if e["status"] in WRITABLE and (place, part) in parts_of(e)})
        raise Unavailable(
            f"no form of {part} is the default for the {place} on {', '.join(paths)} with {runtime}: name one of {', '.join(names)}"
        )
    if alibi and any(e["id"] != "attention.two_products" for (_, part), e in taken.items() if part == "attention"):
        raise LedgerError("Use attention.two_products for ALiBi because GPU attention takes no per-head bias.")
    if dash and any(e["id"] != "attention.two_products" for (_, part), e in taken.items() if part == "attention"):
        raise LedgerError("DASH adds a block bias before softmax and needs attention.two_products.")
    if sinks and any(e["id"] != "attention.two_products" for (_, part), e in taken.items() if part == "attention"):
        raise LedgerError("Learned attention sinks require attention.two_products.")
    if any(("decode", x) in taken for x in ("products", "kimi_products")) and any(part == "activations" for _, part in taken):
        raise LedgerError("products.fp16 needs 32-bit activations. Omit the activation form.")
    if "gate" in absent:
        taken = {key: e for key, e in taken.items() if key[1] != "gate"}
    if exact_lengths:
        taken.pop(("prompt", "prompt"), None)
    ungated = getattr(config, "ungated", False)
    apart = ungated or config.activation not in ("silu", "gelu_tanh")
    width = next((n for n in (config.ffn, getattr(config, "shared_width", 0)) if n % 4), None)
    if width and any(name.rpartition(":")[2] == "feed_forward.joined" for name in switches):
        raise LedgerError(f"feed_forward.joined needs a width divisible by 4. This model has width {width}. Omit that form to keep the matrices separate.")
    if apart or width or getattr(config, "blocks", ()):
        taken = {key: e for key, e in taken.items() if key[1] != "feed_forward"}
    form = {place: {part: e.get("layers", e["id"].split(".")[1]) for (at, part), e in taken.items() if at == place} for place in PLACES["both"]}

    def once(found):
        return list({(id(new), id(old)): (new, old) for new, old in found}.values())

    reasons = [f"{e['id']}: {e['why']}{timing_of(e, bits, paths, models)}" for e, _ in once((e, e) for e in taken.values())
               if not ((sinks or alibi) and e["id"] == "attention.two_products")]
    if alibi:
        reasons.append("ALiBi needs attention.two_products because the GPU attention operator takes no per-head bias.")
        reasons.append("ALiBi requests 32-bit activations to preserve differences between attention scores.")
    if sinks:
        reasons.append("attention.two_products lets each head add a learned score before softmax. This use has no GPU timing.")
    if path == "cpu" and {parts.get("attention") for parts in form.values()} == {"two_products"}:
        reasons.append(f"{ON_A_CPU} for a CPU: one joined attention operator anywhere in a file moves the whole decoder to another CPU library. README.md has times of both with Qwen3-0.6B")
    for new, old in once((e, defaults[key]) for key, e in taken.items() if key in defaults and defaults[key]["id"] != e["id"]):
        reasons.append(f"asked for: {new['id']} instead of {old['id']}{timing_of(old, bits, paths, models)}")
    if ungated:
        reasons.append("feed_forward: one projection into GELU and one back, without a gate")
    elif apart:
        reasons.append("feed_forward: from two matrices and with ordinary operators, because no GPU has an operator of its own for a gate with this activation")
    elif width:
        for parts in form.values():
            parts["feed_forward"] = "apart"
        reasons.append(f"feed_forward.apart: The gate and up matrices stay separate. The joined gate needs a width divisible by 4 on a GPU. This model has width {width}.")
    for p in paths if path else [*paths, *release["must_not_lose"]]:
        reasons += not_timed(taken, defaults, p, models)
    return form, reasons
