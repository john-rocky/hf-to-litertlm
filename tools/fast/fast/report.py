"""What the commands `look` and `file` say, for a person and for a program."""
import hashlib
import importlib.metadata
import platform
import sys
import time
from copy import copy
from pathlib import Path
from types import SimpleNamespace

from . import tiles
from . import __version__, embedder, forms, precision, prompt_lengths
from .given import largest_room, opened
from .pack import RUN, as_packed, notes_about_model, oldest_runtime, scale_layout
from .prove import LIMIT as COPY_LIMIT
from .read_lm import loses_length

ROLES = "0.q", "0.head_gate", "0.o", "0.gate", "0.down", "back", "head", "embed"
FAST_ALREADY = "This file is in the fast form already."
FOR_TEST = 1_500_000_000  # what the runtime takes beside the two files, a little more than was seen; its copy of the weights lies on the disk


class Clock:
    """Seconds by part of the work, and the most memory held up to the end of the part. A file that is read again counts as memory there."""

    def __init__(self):
        self.begin = self.last = time.monotonic()
        self.parts, self.memory = {}, {}

    def stop(self, part):
        now = time.monotonic()
        self.parts[part], self.memory[part], self.last = round(self.parts.get(part, 0) + now - self.last, 1), peak_memory(), now

    def total(self):
        return round(time.monotonic() - self.begin, 1)


def tool():
    """The tool as a program can tell it apart: the version, and one sha256 over all of its own files."""
    here, digest = Path(__file__).parent, hashlib.sha256()
    for path in sorted([here.parent / "fast.py", *here.glob("*.py"), *here.glob("*.json")]):
        digest.update(f"{path.relative_to(here.parent).as_posix()} {hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return {"name": "fast.py", "version": __version__, "sha256": digest.hexdigest(), "forms_sha256": hashlib.sha256(forms.LEDGER.read_bytes()).hexdigest()}


def versions():
    """Of Python and of the packages: the same input gives the same bytes only with the same ones."""

    def version(package):
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {"python": platform.python_version()} | {p: version(p) for p in ("numpy", "flatbuffers", "protobuf", "litert-lm-builder", "litert-lm", "ai-edge-litert")}


def model_type(container):
    """The kind of model that the file names to the runtime, such as "qwen3"; None where it names none."""
    notes = next((notes_about_model(s.number, container.data(s)) for s in container.sections if s.kind == "LlmMetadataProto"), None)
    return notes.llm_model_type.WhichOneof("model_type") if notes is not None else None


def kind_of(name):
    return {"embed": "table"}.get(name, name.split(".")[-1])


def with_others(names, matrices):
    """The matrices of one layer, and those of other layers that have other bits than these.
    A kind that this layer lacks appears only where its matrices differ. Then the first one with the fewest bits stands for it."""
    shown, others, kinds = [n for n in names if n in matrices], [], {}
    for n in matrices:
        kinds.setdefault(kind_of(n), []).append(n)
    for kind, same in kinds.items():
        usual = next((n for n in shown if kind_of(n) == kind), None)
        first = usual or min(same, key=lambda n: matrices[n].bits)
        if apart := [n for n in same if n not in names and matrices[n].bits != matrices[first].bits]:
            shown += [first] * (not usual)
            others += apart
    return shown + others


def attention_before(model):
    """Distinguish operators with the same name but different shapes or masks."""
    result = {}
    for name in model.signature_names:
        groups = []
        for op in model.signature(name).graph.operators:
            if op.kind != "odml.sdpa_transposed":
                continue
            entry = {"input_shapes": [list(t.shape) if t is not None else None for t in op.inputs],
                     "causal": bool(op.attributes.get("is_causal"))}
            if entry not in groups:
                groups.append(entry)
        result[name] = groups
    return result


def target(report, runtime):
    if runtime:
        meant = report["meant_for"]
        meant["runtime"] = runtime
        meant["meets_minimum"] = forms.version(runtime) >= forms.version(meant["oldest_runtime"])
        if not meant["meets_minimum"]:
            report["warnings"].append(f"The requested runtime {runtime} is below the file minimum {meant['oldest_runtime']}.")
    return report


def describe(plan):
    """All that is known before a file is written, as numbers and names."""
    c, m = plan.old.config, plan.old.matrices
    names = ROLES
    if c.conv_layers:
        first = plan.old.roles.first
        conv = f"{c.conv_layers[0]}."
        names = first + "q", first + "head_gate", conv + "abc", conv + "filter", *ROLES[2:]
        if c.mamba_heads:
            names = first + "q", conv + ("channels" if c.blocks else "mamba"), conv + "filter", *ROLES[2:]
        elif c.linear_heads:
            names = first + "q", first + "channel_gate", conv + "channels", conv + "filter", conv + "z", conv + "b", conv + "a", *ROLES[2:]
    r = {
        "tool": tool(),
        "versions": versions(),
        "taken": True,
        "changed": not plan.stays,
        "rewrite": "none" if plan.stays else "whole",
        "why_not": FAST_ALREADY if plan.stays else None,
        "keeps_its_length": not loses_length(plan.old.model, plan.new, c.cache),
        "old_graph_hides_with": getattr(plan.old, "hides", None),
        "old_table_ends": getattr(plan.old, "table_ends", None),
        "old_graph_rounds_positions": plan.rounds_positions,
        "model_type": model_type(plan.old.container),
        "bits": {n: m[n].bits for n in names if n in m},
        "heads_per_key_head": c.heads // c.kv_heads,
        "config": c.as_dict(),
        "room": opened(c.cache),
        "prompt_lengths": plan.old.lengths,
        "new_prompt_lengths": plan.lengths,
        "weights": {n: scheme(m[n]) for n in with_others(names, m)},
        "slow": [] if plan.stays else plan.slow_parts(),
        "operators": {"before": sum(plan.before.values()), "after": sum(plan.after.values())},
        "matrix_products": {"before": plan.before["FULLY_CONNECTED"], "after": plan.after["FULLY_CONNECTED"]},
        "form_before": plan.form_before,
        "sdpa_before": attention_before(plan.old.model),
        "graph_plan": "whole",
        "form": plan.form,
        "asked_for": plan.asked_for,
        "asked_for_outside_its_limits": forms.outside_limits(plan.asked_for, c, plan.bits, plan.path, plan.runtime),
        "proven_on": forms.proven_on(plan.form, c, plan.bits),
        "reasons": plan.reasons,
        "meant_for": {"path": plan.path or ("gpu" if plan.gpu_only else "any"), "runtime": plan.runtime or "any", "oldest_runtime": oldest_runtime(plan.old.container, plan.oldest_runtime)},
        "needs": needs(plan),
        "graph_checks": {"passed": None} if plan.for_check else {
            "what": "decode at both ends of the context and every prompt graph, with random weights, against a plain decoder in 64 bits",
            "largest_difference": {"old_graph": plan.proved_old, "new_graph": plan.proved_new},
            "limit": plan.limit,
            "passed": True,
        },
        "warnings": [precision.WARNING] * bool(plan.notes) + [embedder.WARNING] * plan.takes_tokens_now("decode"),
        **({"omitted_metadata": plan.graph_notes.omitted} if plan.graph_notes.omitted and not plan.stays else {}),
        "facts": plan.facts(),
        "not_known": "the speed: time both files on your GPU",
    }
    if r["room"] != c.cache:
        r["default_room"] = plan.default_room
        r["adjustable_room"] = [(min(map(opened, plan.lengths)) + 3) // 4 * 4, largest_room(c.cache)]
    if plan.requested_lengths:
        r["requested_prompt_lengths"] = plan.requested_lengths
        r["proven_on"].pop(prompt_lengths.FORM, None)  # measured sets need not match this list
    if c.layer_width:
        r["embedding_tables"] = [dict(shape=t.shape, bits=t.bits, block=t.block) for t in plan.old.tables]
        if plan.add_cap:
            r["warnings"].append("Adding the soft cap changes scores and can change answers.")
    if not plan.for_check and plan.form["decode"].get("products") == "fp16":
        r["graph_checks"]["copy_limit"] = COPY_LIMIT
    if c.linear_heads and all(plan.old.roles.steps[f"{i}.z"] is plan.old.roles.steps[f"{i}.b"] for i in c.conv_layers):
        for parts in r["form_before"].values():
            parts["gates"] = "joined"
        r["facts"].append("This file uses gates.joined for the recurrent layers.")
    if plan.rank_warning:
        r["warnings"].append(plan.rank_warning)
    if plan.old.experts:
        layouts = {}
        for name, layers in plan.old.experts.parts.items():
            rows = {part.shared_gate.inputs[1].shape[0] for part in layers.values() if part.shared_gate}
            layouts[name] = "mixed" if len(rows) > 1 else {1: "one_row", 4: "four_rows"}.get(next(iter(rows), None))
        if any(layouts.values()):
            r["gates"] = layouts
            for place, parts in r["form_before"].items():
                ways = {way for name, way in layouts.items() if (name == "decode") == (place == "decode")}
                if ways != {None}:
                    parts["gate"] = ways.pop() if len(ways) == 1 else "mixed"
            for name, way in layouts.items():
                what = "no separate dense gate" if not way else "both dense gate layouts" if way == "mixed" else "gate." + way
                r["facts"].append(f"{name} uses {what}.")
        if plan.old.experts.awake:
            r["form_before"]["prompt"]["awake"] = "awake"
            r["facts"].append("This file uses experts.awake to keep expert tables in use during long prompts.")
        layers = plan.old.experts.parts["decode"]
        part = next(iter(layers.values()))
        a = part.moe.attributes
        table, scales = part.weights["up_codes"], part.weights["gate_scales"]
        finer = str(plan.old.section.items.get("model_finer_layers", "")).split()
        sizes = {i: p.block for i, p in layers.items()}
        for i, p in layers.items():
            if str(i) in finer and not sizes[i]:
                width = p.weights["up_codes"].shape[-1]
                if width in (32, 64) and width == p.weights["down_codes"].shape[-1]:
                    sizes[i] = width
        block = 0 if finer else min(sizes.values())
        r["experts"] = {"experts": part.choice.real, "chosen": a["num_active_experts"] - part.inside, "bits": 4 if table.type == "INT4" else 8,
                        "block": block, "scale_bits": 16 if scales.type == "FLOAT16" else 32}
        if c.blocks:
            r["experts"]["shared_width"] = c.shared_width
        if exceptions := {i: b for i, b in sizes.items() if b != block}:
            r["experts"]["blocks"] = exceptions
        names = ["experts.by_rank"] * part.choice.by_rank + ["router.with_gate"] * part.with_gate
        if names:
            r["experts"]["forms"] = names
        if part.inside:
            r["experts"]["inside"] = part.inside
    return target(r, plan.runtime)


def experts_in_words(m):
    scale = f"for {m['block']} weights" if m["block"] else "a row"
    shared = f", shared width {m['shared_width']}" if "shared_width" in m else ""
    count = m.get("inside", 0)
    extra = f", plus the dense part in {count} table slot{'s' if count > 1 else ''}" if count else ""
    for layer, block in m.get("blocks", {}).items():
        extra += f", layer {int(layer) + 1} takes one scale for {block} weights"
    if m.get("forms"):
        extra += ", " + ", ".join(m["forms"])
    return f"{m['experts']} experts, {m['chosen']} per token, {m['bits']} bits with one {m['scale_bits']}-bit scale {scale}{shared}{extra}"


def needs(plan):
    """What `file` will take, first without the test and then with it, as upper bounds.
    The files are mapped: their pages count as memory of the process, but the system can take them back."""
    from .half_products import requested

    own, output, old = plan.own_memory(), plan.output_bytes(), plan.old.container.source.size
    half = requested(plan.old.section.items)
    after = requested(getattr(plan, "form", {}).get("decode", {}))
    disk = test_space(plan.old.container, output, half, half or after, any(m.bits == 2 for m in plan.old.matrices.values()))
    return {
        "output_bytes": output,
        "own_memory_bytes": own,
        "peak_memory_bytes": own + old + output,
        "with_test": {"peak_memory_bytes": max(own, FOR_TEST) + old + output, **disk},
    }


def test_space(container, output, old_half, new_half, int2=False):
    """Keep the space check separate from the estimate for optional CPU copies."""
    from .int2 import in_graph, room

    old = container.source.size
    cache = max(old, output)
    required = old + output if old_half else cache
    if int2:
        required = room(old, output)
    copies = old * int(old_half) + output * int(new_half)
    peak = cache + copies
    if not copies and (int2 or any(in_graph(container.source, s) for s in container.sections if getattr(s, "kind", None) == "TFLiteModel")):
        peak = room(old, output)
    return {"temporary_disk_bytes": required, "estimated_peak_disk_bytes": peak}


def scheme(m):
    if m.bits > 8:
        return f"{m.bits} bits, floating point"
    block, _ = scale_layout(m)
    return f"{m.bits} bits, " + (f"a scale for {block} numbers" if block else "a scale a row")


SENSES = {"vision": ("pictures", "looks at a picture"), "audio": ("sound", "listens to a sound")}  # words in the names of the other models of a file


def other_senses(container):
    """A sentence about a model that takes more than text, or None."""
    found = [words for part, words in SENSES.items() if any(part in s.model_type for s in container.sections)]
    if not found:
        return None
    what, checks = " and ".join(name for name, _ in found), " or ".join(check for _, check in found)
    return f"This model also takes {what}. Only its text part is written anew; the other parts stay byte for byte, and no check {checks}: ask the new file about one of your own."


def parts_in_words(c):
    """What this model has and most decoders do not, a sentence for each, from the Config as a dict."""
    some = lambda layers: f"in {len(layers)} of {c['layers']} layers"
    if c.get("sinks"):
        yield "each query head adds a learned score to the softmax denominator"
    if c.get("blocks"):
        yield f"Nemotron-H blocks {''.join(c['blocks'])} with one residual sum per block"
    if c.get("conv_layers"):
        if c.get("mamba_heads"):
            yield f"{some(c['conv_layers'])} Mamba-2 keeps one convolution history per layer and one matrix per head ({c['mamba_heads']} heads)"
        elif c.get("linear_heads"):
            yield f"{some(c['conv_layers'])} linear attention mixes the last four tokens and keeps a matrix for each of {c['linear_heads']} heads"
        else:
            yield f"{some(c['conv_layers'])} a convolution mixes the last {c['conv_length']} tokens"
    if c.get("layer_width"):
        yield f"two embedding tables give {c['hidden']} numbers and {c['layers']} groups of {c['layer_width']} per token"
        yield f"the table scales are {c['table_scales'][0]:g} and {c['table_scales'][1]:g}"
        yield "each group mixes its token vector with a normalized projection of the first embedding"
        writers = max(c["owners"]) + 1
        sources = ", ".join(map(str, sorted(set(c["owners"][writers:]))))
        yield f"the first {writers} layers write caches and the others read layers {sources} (from zero)"
        yield f"sliding attention turns all {c['head_dim'] // 2} pairs with base {c['theta']:g}"
        from .rotation import partial

        base, _ = partial(c["frequencies"])
        yield f"full attention uses heads of width {c['full_width']}, with {sum(bool(v) for v in c['frequencies'])} pairs turned at base {base:g}"
        yield "each block has norms before and after it and each layer ends with a scalar"
        yield f"the logits have a soft cap of {c['cap']:g}" if c["cap"] else "the logits have no soft cap"
    if c["window"]:
        yield f"{some(c['window_layers'])} a token sees only the last {c['window']:,} tokens"
    if c["frequency_layers"] and not c.get("layer_width"):
        turned, others = 2 * len(c["frequencies"]), c["turned"] or c["head_dim"]
        yield f"{some(c['frequency_layers'])} the heads turn by other frequencies" + (f", and {turned} numbers of each instead of {others}" if turned != others else "")
    if c.get("heads_per_layer"):
        yield "query head counts by layer are " + ", ".join(map(str, c["heads_per_layer"]))
    if c.get("head_activation") == "softplus":
        yield "the head gates use softplus"
    elif c["head_gates"]:
        yield "what each query head finds is multiplied by a gate of its own"
    if c["activation"] == "gelu":
        yield "the feed-forward part has GELU with the error function where most models have SiLU"
    if c["side_by_side"]:
        yield "the attention and the feed-forward part stand side by side behind one norm"
    if c["centered_norms"]:
        yield "the norms of the hidden state take the mean away first, as LayerNorm does"


def in_words(r, why=False):
    """The report as the lines of the command `look`."""
    from .inplace import NOTES  # which imports this module

    c = r["config"]
    counts = " or ".join(map(str, sorted(set(c.get("heads_per_layer") or [c["heads"]]))))
    heads = f"{counts} query heads on {c['kv_heads']} key heads of {c['head_dim']} numbers"
    if c.get("blocks") and "*" not in c["blocks"]:
        heads = "no attention"
    cache = f"{r['default_room']:,} tokens by default" if "default_room" in r else r["room"]
    yield f"what      a decoder of {c['layers']} layers, {c['hidden']} wide, {heads}, {c['vocab']} tokens, a cache of {cache}"
    if "adjustable_room" in r:
        first, last = r["adjustable_room"]
        yield f"cache     choose {first:,} to {last:,} tokens in multiples of four"
    if c.get("kv_scales"):
        yield "cache     8-bit keys and values"
    yield from (f"part      {text}" for text in parts_in_words(c))
    if m := r.get("experts"):
        yield "experts   " + experts_in_words(m)
    groups, kinds = {}, set()
    for name, text in r["weights"].items():
        groups.setdefault(text, []).append(name if kind_of(name) in kinds else kind_of(name))
        kinds.add(kind_of(name))
    few = lambda names: ", ".join(names[:12]) + (f" and {len(names) - 12} more" if len(names) > 12 else "")
    yield "weights   " + "; ".join(f"{text} ({few(names)})" if len(groups) > 1 else text for text, names in groups.items())
    if any(text.startswith("2 bits,") for text in groups):
        disk = r["needs"]["with_test"]["temporary_disk_bytes"]
        yield f"disk      allow {disk:,} bytes for the test including two temporary INT4 copies if the CPU cannot run INT2"
    space = r["needs"]["with_test"]
    if space["estimated_peak_disk_bytes"] > space["temporary_disk_bytes"]:
        yield f"disk      allow about {space['estimated_peak_disk_bytes']:,} bytes for CPU copies and the runtime cache"
    if r["changed"] and r["slow"]:
        yield "slow      " + ". ".join(r["slow"])
    if not r["changed"]:
        kept = [f"{part}.{form}" for part, form in r["form_before"]["decode"].items() if part in ("steps", "products", "experts", "mamba_input")]
        if kept:
            yield "form      " + ", ".join(kept)
    before, after = ((r["operators"][k], r["matrix_products"][k]) for k in ("before", "after"))
    line = f"operators {before[0]} for one token, {before[1]} of them with a matrix"
    yield f"{line}; in the new file {after[0]} and {after[1]}" if r["changed"] else f"{line}; {FAST_ALREADY[0].lower()}{FAST_ALREADY[1:-1]}"
    explicit = "requested_prompt_lengths" in r
    if explicit or r["new_prompt_lengths"] != r["prompt_lengths"] or prompt_lengths.named(r["asked_for"]):
        yield f"prompt    {prompt_lengths.in_words(r['prompt_lengths'], r['new_prompt_lengths'], explicit)}"
    if r["changed"] or explicit and why:
        yield from form_in_words(r["form"], r["reasons"], why)
    if r["changed"]:
        yield f"runtime   LiteRT-LM {r['meant_for']['oldest_runtime']} or later opens the new file"
    if not r["keeps_its_length"]:
        yield "length    context expansion in the new file ends at the last row of its rotation table"
    if end := r["old_table_ends"]:
        which, then = ("the old file", "; the new one is right up to its whole cache") if r["changed"] else ("this file", "")
        yield f"length    {which} is wrong behind position {end:,} when it is asked for more{then}"
    if r["old_graph_rounds_positions"]:
        yield ("exact     on a GPU that computes in 16 bits the old graph rounds the angles by which it turns the heads: above 128 by up to 0.06, "
               "above 1,024 by up to 0.5, and behind position 2,048 by more; the new one does not")
    if hides := r["old_graph_hides_with"]:
        which, then = ("the old graph", "; the new one hides it whatever the scores are, and is the more exact one there") if r["changed"] else ("this graph", "")
        if r["changed"] and r["form"]["prompt"]["attention"] == "one_operator":  # its kernels for a prompt have a number as well, see check_limits.py
            then = "; on a CPU the new one hides it whatever the scores are, and on a GPU the operator for a prompt has such a number, too: the test looks for scores that low"
        what = f"adds {hides:,.0f} to the score of a slot outside a window" if c["window"] and not c.get("position_window") else f"gives a hidden slot the score {hides:,.0f}"
        yield f"exact     {which} {what}, which a real score can fall below{then}"
    yield from (f"warning   {text}" for text in r["warnings"])
    for name in sorted({*r.get("omitted_metadata", ())} - NOTES - {"metadata_buffer"}):
        yield f"look at   The new graph omits {name}. It may refer to old operator, tensor or buffer numbers. Keep the original file if you need this note."
    yield from (f"fact      {text}" for text in r["facts"])


def form_in_words(form, reasons, why):
    """How the graph is written: the names of its parts, and with `why` the reason for each."""
    if why:
        yield from (f"form      {text}" for text in reasons)
        return
    decode, prompt = (dict.fromkeys(forms.identifier(part, name) for part, name in form[place].items()) for place in ("decode", "prompt"))
    other = [name for name in prompt if name not in decode]
    yield f"form      {', '.join(decode)}{'; for a prompt ' + ', '.join(other) if other else ''} (--why gives the reasons)"


class Hashed:
    """Hash each part before the packer joins it. Several signatures can ask for the same scales."""

    def __init__(self, matrix):
        self.matrix = matrix
        self.codes_hash, self.scales_hash = hashlib.sha256(), hashlib.sha256()

    def __getattr__(self, name):
        return getattr(self.matrix, name)

    def codes(self, start, count):
        data = self.matrix.codes(start, count)
        if not start:
            self.codes_hash = hashlib.sha256()
        self.codes_hash.update(data)
        return data

    def scales(self, start, count):
        data = self.matrix.scales(start, count)
        if not start:
            self.scales_hash = hashlib.sha256()
        self.scales_hash.update(as_packed(self.matrix, data))
        return data


def hashing(matrices):
    # Match pack.Weight. Reused layers can have distinct views of the same rows.
    unique, written = {}, {}
    for name, matrix in matrices.items():
        key = getattr(matrix, "identity", id(matrix))
        if key not in unique:
            unique[key] = Hashed(matrix)
        written[name] = unique[key]
    return written


def collected(matrices):
    digest = hashlib.sha256()
    for name, m in sorted(matrices.items()):
        block, bits = scale_layout(m)
        digest.update(f"{name} {m.shape} {m.bits} {block} {bits}\n".encode())
        digest.update(m.codes_hash.digest())
        digest.update(m.scales_hash.digest())
    return {"matrices": len(matrices), "sha256": digest.hexdigest()}


def weights_hash(matrices, file=None):
    """Hash matrices independently of the order in which they were written."""
    def read(at, count):
        file.seek(at)
        return file.read(count)

    source = SimpleNamespace(read=read) if file is not None else None
    found = {}
    for name, m in matrices.items():
        if source is not None:
            m = copy(m)
            m.source = source
        found[name] = part = Hashed(m)
        rows = max(1, min(RUN, tiles.current.get().bytes) * 8 // (m.shape[1] * m.bits))
        for start in range(0, m.shape[0], rows):
            count = min(rows, m.shape[0] - start)
            part.codes(start, count)
            part.scales(start, count)
    return collected(found)


def process_peaks():
    """High water marks in bytes. Separate maxima need not occur at the same time."""
    try:
        import resource
    except ImportError:
        return {}
    unit = 1 if sys.platform == "darwin" else 1024
    return {name: resource.getrusage(who).ru_maxrss * unit for name, who in
            (("parent", resource.RUSAGE_SELF), ("largest_child", resource.RUSAGE_CHILDREN))}


def peak_memory():
    """The largest single process, including resident mapped pages."""
    return max(process_peaks().values(), default=None)
