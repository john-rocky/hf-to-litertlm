"""What the commands `look` and `file` say, for a person and for a program."""
import hashlib
import importlib.metadata
import platform
import sys
from pathlib import Path

from . import __version__, embedder, forms, precision, prompt_lengths
from .pack import RUN, notes_about_model, oldest_runtime, packed_scales, scale_layout
from .read_lm import loses_length

ROLES = "0.q", "0.head_gate", "0.o", "0.gate", "0.down", "back", "head", "embed"
FAST_ALREADY = "This file is in the fast form already."
FOR_TEST = 1_500_000_000  # what the runtime takes beside the two files, a little more than was seen; its copy of the weights lies on the disk


def tool():
    """The tool as a program can tell it apart: the version, and one sha256 over all of its own files."""
    here, digest = Path(__file__).parent, hashlib.sha256()
    for path in sorted([here.parent / "fast.py", *here.glob("*.py"), forms.LEDGER]):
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
    return {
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
        "prompt_lengths": plan.old.lengths,
        "new_prompt_lengths": plan.lengths,
        "weights": {n: scheme(m[n]) for n in names if n in m},
        "slow": plan.slow_parts(),
        "operators": {"before": sum(plan.before.values()), "after": sum(plan.after.values())},
        "matrix_products": {"before": plan.before["FULLY_CONNECTED"], "after": plan.after["FULLY_CONNECTED"]},
        "form_before": plan.form_before,
        "form": plan.form,
        "asked_for": plan.asked_for,
        "asked_for_outside_its_limits": forms.outside_limits(plan.asked_for, c, plan.bits, plan.path, plan.runtime),
        "proven_on": forms.proven_on(plan.form, c, plan.bits),
        "reasons": plan.reasons,
        "meant_for": {"path": plan.path or "any", "runtime": plan.runtime or "any", "oldest_runtime": oldest_runtime(plan.old.container, plan.oldest_runtime)},
        "needs": needs(plan),
        "graph_checks": {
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


def needs(plan):
    """What `file` will take, first without the test and then with it, as upper bounds. The files are mapped: their pages count as memory of the process, but the system can take them back."""
    own, output, old = plan.own_memory(), plan.output_bytes(), plan.old.container.source.size
    from .int2 import room

    temporary = room(old, output) if any(m.bits == 2 for m in plan.old.matrices.values()) else max(old, output)
    return {
        "output_bytes": output,
        "own_memory_bytes": own,
        "peak_memory_bytes": own + old + output,
        "with_test": {"peak_memory_bytes": max(own, FOR_TEST) + old + output, "temporary_disk_bytes": temporary},
    }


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
    if c.get("blocks"):
        yield f"Nemotron-H blocks {''.join(c['blocks'])} with one residual sum per block"
    if c.get("conv_layers"):
        if c.get("mamba_heads"):
            yield f"{some(c['conv_layers'])} Mamba-2 keeps one convolution history per layer and one matrix per head ({c['mamba_heads']} heads)"
        elif c.get("linear_heads"):
            yield f"{some(c['conv_layers'])} linear attention mixes the last four tokens and keeps a matrix for each of {c['linear_heads']} heads"
        else:
            yield f"{some(c['conv_layers'])} a convolution mixes the last {c['conv_length']} tokens"
    if c["window"]:
        yield f"{some(c['window_layers'])} a token sees only the last {c['window']:,} tokens"
    if c["frequency_layers"]:
        turned, others = 2 * len(c["frequencies"]), c["turned"] or c["head_dim"]
        yield f"{some(c['frequency_layers'])} the heads turn by other frequencies" + (f", and {turned} numbers of each instead of {others}" if turned != others else "")
    if c["head_gates"]:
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
    heads = f"{c['heads']} query heads on {c['kv_heads']} key heads of {c['head_dim']} numbers"
    if c.get("blocks") and "*" not in c["blocks"]:
        heads = "no attention"
    yield f"what      a decoder of {c['layers']} layers, {c['hidden']} wide, {heads}, {c['vocab']} tokens, a cache of {c['cache']}"
    yield from (f"part      {text}" for text in parts_in_words(c))
    groups = {}
    for name, text in r["weights"].items():
        groups.setdefault(text, []).append({"embed": "table"}.get(name, name.split(".")[-1]))
    yield "weights   " + "; ".join(f"{text} ({', '.join(names)})" if len(groups) > 1 else text for text, names in groups.items())
    if any(text.startswith("2 bits,") for text in groups):
        disk = r["needs"]["with_test"]["temporary_disk_bytes"]
        yield f"disk      allow {disk:,} bytes for the test including two temporary INT4 copies if the CPU cannot run INT2"
    otherwise = "the graph has another form than the one that this tool writes" if r["changed"] else "nothing that this tool can change"
    yield "slow      " + ("; ".join(r["slow"]) or otherwise)
    before, after = ((r["operators"][k], r["matrix_products"][k]) for k in ("before", "after"))
    line = f"operators {before[0]} for one token, {before[1]} of them with a matrix"
    yield f"{line}; in the new file {after[0]} and {after[1]}" if r["changed"] else f"{line}; {FAST_ALREADY[0].lower()}{FAST_ALREADY[1:-1]}"
    if r["new_prompt_lengths"] != r["prompt_lengths"] or prompt_lengths.named(r["asked_for"]):
        yield f"prompt    {prompt_lengths.in_words(r['prompt_lengths'], r['new_prompt_lengths'])}"
    if r["changed"]:
        yield from form_in_words(r["form"], r["reasons"], why)
        yield f"runtime   LiteRT-LM {r['meant_for']['oldest_runtime']} or later opens the new file"
    if not r["keeps_its_length"]:
        yield f"length    the new file can not be made longer than {c['cache']} with --allow_context_length_expansion; the old one can"
    if end := r["old_table_ends"]:
        which, then = ("the old file", "; the new one is right up to its whole cache") if r["changed"] else ("this file", "")
        yield f"length    {which} is wrong behind position {end:,} when it is asked for more{then}"
    if r["old_graph_rounds_positions"]:
        yield "exact     on a GPU that computes in 16 bits the old graph rounds the angles by which it turns the heads: above 128 by up to 0.06, above 1,024 by up to 0.5, and behind position 2,048 by more; the new one does not"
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
    decode, prompt = (dict.fromkeys(f"{part}.{name}" for part, name in form[place].items()) for place in ("decode", "prompt"))
    other = [name for name in prompt if name not in decode]
    yield f"form      {', '.join(decode)}{'; for a prompt ' + ', '.join(other) if other else ''} (--why gives the reasons)"


def weights_hash(matrices):
    """(number of matrices and rows of numbers, one sha256 over all of them): name, size, codes and scales, in the order of the names."""
    digest = hashlib.sha256()
    for name in sorted(matrices):
        m = matrices[name]
        block, bits = scale_layout(m)
        digest.update(f"{name} {m.shape} {m.bits} {block} {bits}\n".encode())
        rows = max(1, RUN * 8 // (m.shape[1] * m.bits))
        for start in range(0, m.shape[0], rows):
            count = min(rows, m.shape[0] - start)
            digest.update(m.codes(start, count))
            digest.update(packed_scales(m, start, count))
    return {"matrices": len(matrices), "sha256": digest.hexdigest()}


def peak_memory():
    """The most memory that this process or one that it started has held, in bytes, with the pages of mapped files; None where the system does not say."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = max(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return peak if sys.platform == "darwin" else peak * 1024
