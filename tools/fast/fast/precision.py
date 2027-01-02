"""16-bit floats on a GPU, asked for by one note in the header of the file.

    why_not(section, skim, form)   a sentence if the decoder in `section` can not be switched, None if it can
    fact(section)            a sentence if the file asks for 32 bits, None if it does not
    way_out(section, skim, forms, path)    what can be tried with such a file

Without a note the runtime computes the text model in 16 bits. These checks
read the constants and positions. See sixteen for the run with real weights.
"""
from typing import NamedTuple

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from .arguments import KEEP_FULL
from .errors import Refused, Unusable
from .forms import ALIBI_LIMIT, VERSION, version
from .kinds import unrolled
from .skim import MOE

FORM = "activations.fp16"
ACCUM = "activations.fp16_fp32_accum"
NOTE, FULL, HALF = "prefer_activation_type", ("fp32", "float32"), "fp16"
NOTES = {FORM: HALF, ACCUM: "fp16_fp32_accum"}
LONG = 4096  # tokens of prompt and answer; with room for more, `model` asks for ACCUM
WHAT = "The file asks a GPU for 16-bit floats in place of 32-bit ones."
WARNING = (
    "Whether the answers of this model stay as good in 16 bits has not been tested on a GPU, and a CPU can show only some faults: "
    "there are models that answer with nothing but \"!!!\". Score the answers of both files on a GPU before you use or share the new one."
)
HALF_WARNING = "No GPU has answered with these products in 16 bits yet. Score the answers of both files on a GPU before you use or share the new one."
FACT = "This file asks the GPU to compute in 32-bit numbers."
PRODUCTS = "--form products.fp16 --gpu runs only the large matrix products in 16 bits."
KEEP = f"To keep the request for 32-bit numbers, use --form {KEEP_FULL}."
STAYS = "OLD asks a GPU for 32-bit numbers. That is slower on many GPUs, most of all for prompts."
KEPT = "OLD asks a GPU for 32-bit numbers, and so does NEW. That is slower on many GPUs, most of all for prompts."
COMES = "NEW would ask a GPU for 32-bit numbers, and OLD does not. That is slower on many GPUs, most of all for prompts. The form mamba.step needs them for the state of the Mamba layers. To write the file so, use --form mamba.step."

ROTATIONS = {"odml.rope": 1, "odml.qkv_norm_rope": 1}  # a GPU computes these angles in 32 bits always; the input with the positions
LARGEST = 65504.0  # of the 16-bit floats


def gpu_only(backends):
    backends = str(backends).lower()
    return "gpu" in backends and "cpu" not in backends


def requested(switches, runtime=None):
    """The selected precision form, if any. Both forms change the same note."""
    chosen = NOTES.keys() & {name.rpartition(":")[2] for name in switches}
    if len(chosen) > 1:
        raise Unusable(f"Choose only one of {FORM} and {ACCUM}.")
    form = next(iter(chosen), None)
    if (first := oldest_runtime(form)) and runtime:
        if not VERSION.fullmatch(runtime):
            raise Unusable(f"{runtime} is not a version of LiteRT-LM; write it like 0.21.0")
        if reason := _too_early(form, runtime):
            raise Unusable(reason)
    return form


def oldest_runtime(form):
    return "0.21.0" if form == ACCUM else ""


def for_room(tokens, path=None, runtime=None):
    """The form for a new decoder without 32-bit floats and with room for this many tokens, or None.

    With sums in 16 bits, MiniCPM5-2B repeated one of nine numbers that stood in texts of 11,000 words; with sums in 32 bits it repeated all nine
    (LiteRT-LM 0.21.0, NVIDIA RTX PRO 6000). A CPU does not read the note."""
    if tokens <= LONG or path == "cpu":
        return None
    first = oldest_runtime(ACCUM)
    if runtime and version(runtime) < version(first):
        raise Unusable(f"With room for more than {LONG:,} tokens, the file asks a GPU for sums in 32 bits, and only LiteRT-LM {first} or later takes such a file. "
                       f"Give --context {LONG}, or --path cpu for a file that is meant for a CPU.")
    return ACCUM


def for_slots(slots):
    """A variable cache needs wide sums if it can take the first longer context."""
    from .given import by_itself

    return for_room(by_itself(slots, LONG + 4))


def changed_form(before, after):
    """The precision form that could explain a changed note in a pair of files."""
    if before == after or after in FULL:  # mamba.step writes an explicit full-precision note
        return None
    for form, note in NOTES.items():
        if after == note:
            if form == ACCUM and (reason := _note_refusal(before, form)):
                raise Refused(reason)
            return form
    raise Refused(f"The decoder's activation note changes to {after!r}, which these edits do not write.")


def what(section, form):
    if form == FORM:
        return WHAT
    if fact(section):
        return "The GPU uses 16-bit tensors and adds up matrix products in 32 bits."
    return "The GPU still uses 16-bit tensors. The sums in matrix products go from 16 to 32 bits, which can be slower and more exact."


def fact(section):
    return FACT if str(section.items.get(NOTE)).lower() in FULL else None


def takes_half(skim):
    """Whether most large products take 16-bit numbers already, in the graph of the replies and in every other one, whatever the note in the header says."""
    from .largest import key_of

    def values(graph, op):
        """The input with the computed values, None for an operator that is no product with a stored matrix."""
        if op.name == "BATCH_MATMUL":
            x, y = (key_of(skim, graph._tensors[t]) is None for t in op.inputs[:2])
            return None if x == y else op.inputs[0 if x else 1]
        return op.inputs[0] if op.name in ("FULLY_CONNECTED", MOE) else None

    kinds = [[call.graph.kind(t) == tfl.TensorType.FLOAT16 for op in call.graph.operators if (t := values(call.graph, op)) is not None] for call in skim.signatures.values()]
    kinds = [half for half in kinds if half]
    return bool(kinds) and all(2 * sum(half) >= len(half) for half in kinds)


def on_a_gpu(section, path=None):
    """Whether a GPU may read the note of this decoder."""
    backends = str(section.items.get("backend_constraint", "")).lower()
    return gpu_only(backends) or path != "cpu" and ("cpu" not in backends or "gpu" in backends)


class WayOut(NamedTuple):
    text: str
    stops: bool  # there is something to choose, so nothing is written before a person has chosen


def way_out(section, skim, forms=(), path=None, *, container=None, rewrite=False, products=None, runtime=None):
    """What can be tried with a file that asks a GPU for 32 bits, or None where that is no question.

    The note is there because answers went wrong in 16 bits, or because an exporter writes it into every file, and the file does not say which.
    So a person decides. `skim` is the graph that would be written: one that is written anew no longer computes its angles (`rewrite`).
    `products`: whether the tool can write this decoder with products.fp16. mamba.step asks for 32 bits itself, and its entry in forms.json says so."""
    from . import half_places
    from .inplace import slots_of
    from .pictures import text_only

    names = {name.rpartition(":")[2] for name in forms}
    if not fact(section) or not on_a_gpu(section, path) or "verify" in skim.signatures or "model_drafts" in section.items:
        return None
    if names & {*NOTES, KEEP_FULL, "products.fp16", "mamba.step"} or section.items.get("products") == HALF or takes_half(skim):
        return None
    best = for_slots(slots_of(skim) or 0) or FORM
    unseen = None if "mask" in dict(skim.signatures["decode"].inputs) else "`fast.py sixteen` can not check this decoder first, because it takes no mask."
    if container:
        try:
            text_only(container, "sixteen")
        except Refused as error:
            unseen = str(error)
    reasons = {form: _too_early(form, runtime) or unseen or why_not(section, skim, form, rewrite=rewrite) for form in (FORM, ACCUM)}
    if can := [f"--form {form}" for form in (FORM, ACCUM) if not reasons[form]]:
        text = f"Run `fast.py sixteen OLD`. If it passes and names {' or '.join(can)}, use that form with --gpu. If it does not pass, or if answers go wrong later, do not use it."
    else:
        reason = reasons[ACCUM] if reasons[FORM].endswith(f"use {ACCUM} to keep sums in 32 bits.") else reasons[best]
        text = f"All numbers in 16 bits are not possible here: {reason.removesuffix(' Use --form products.fp16 instead.')}"
    if products is None and container:
        products = half_places.possible(skim, container, section)
    if not can and not products:
        return WayOut(f"{text} So there is no form to choose, and the request stays.", False)
    return WayOut(f"{text} {PRODUCTS + ' ' if products else ''}{KEEP}", True)


def _too_early(form, runtime):
    first = oldest_runtime(form)
    return f"{form} requires LiteRT-LM {first} or later." if first and runtime and version(runtime) < version(first) else None


def plain_half(section):
    return section.items.get(NOTE) == NOTES[FORM]


def notes_for(section, skim, form, *, rewrite=False):
    if reason := why_not(section, skim, form, rewrite=rewrite):
        raise Refused(reason)
    return {NOTE: NOTES[form]}


def _note_refusal(note, form):
    value = str(note).lower()
    if value in FULL:
        return None
    if form == ACCUM:
        if value == NOTES[form]:
            return f"The file already asks for {value}."
        if note is None or value == HALF:
            return None
    else:
        if note is None:
            return "The file does not ask for 32-bit floats, and without such a note a GPU computes the text model in 16 bits already."
        if value == HALF:
            return "The file asks for 16-bit floats already."
    return f"The file asks for `{note}`, a mixture of 16 and 32 bits, and this tool leaves that as it is."


BYTE_CACHE = "The 16-bit check cannot simulate keys and values stored in 8 bits."


class ByteCache(Refused):
    """Stop before scoring or proposing a rewrite, even for a partial graph scan."""


def check_cache(call):
    from .kv_cache import PORTS

    if any(name.startswith(PORTS) and tensor.type == "INT8" for ports in (call.inputs, call.outputs) for name, tensor in ports.items()):
        raise ByteCache(BYTE_CACHE)


def why_not(section, skim, form=FORM, *, rewrite=False):
    from .inplace import stored_slots
    from .kv_cache import PORTS

    call = skim.signatures["decode"]
    if any(name.startswith(PORTS) and call.graph.kind(t) == tfl.TensorType.INT8 for name, t in call.inputs + call.outputs):
        return BYTE_CACHE
    from .bias_proof import guard

    try:
        guard(skim.model)
    except Refused as why:
        return str(why)
    if section.items.get("products") == "fp16":
        return "products.fp16 needs 32-bit activations. Omit the activation form."
    if decode := skim.signatures.get("decode"):
        if any(t.text(3) == "alibi" for t in decode.graph._tensors):
            return ALIBI_LIMIT
        ports = dict(decode.inputs)
        if kind := unrolled(ports, (t.text(3) or "" for t in decode.graph._tensors)):
            return f"{kind} needs 32-bit activations for its recurrent state."
    if any(_normalized_router(call.graph) for call in skim.signatures.values()):
        advice = "Keep 32-bit activations."
        if rewrite and fact(section) and all(call.graph.kind(i) == tfl.TensorType.FLOAT16
                                              for call in skim.signatures.values() for op in call.graph.operators
                                              if op.name == MOE for i in op.inputs[4:9:2]):
            advice = "Use --form products.fp16 instead."
        return "The expert router needs 32 bits to normalize its sigmoid scores. In 16 bits their sum can become zero. " + advice
    if "nemotron_h" in section.items:
        return "Nemotron-H needs 32-bit activations for every layer schedule."
    if reason := _note_refusal(section.items.get(NOTE), form):
        return reason
    if form == FORM and for_slots(stored_slots(skim) or 0):
        return f"With room for more than {LONG:,} tokens, use {ACCUM} to keep sums in 32 bits."
    seen = set()
    for name, call in skim.signatures.items():
        if reason := _spoiled(skim, call.graph, f"the graph {name}", seen):
            return reason
    return None


def _normalized_router(graph):
    mixtures = [op for op in graph.operators if op.name == MOE]
    if not mixtures:
        return False
    made = {i: op for op in graph.operators for i in op.outputs}
    for op in mixtures:
        # Trace only the routed shares. A separate sigmoid can gate the shared part.
        pending, seen, kinds = [op.inputs[1]], {op.inputs[0]}, set()
        while pending:
            i = pending.pop()
            if i in seen or i not in made:
                continue
            seen.add(i)
            step = made[i]
            kinds.add(step.name)
            if step.name != "FULLY_CONNECTED":
                pending.extend(step.inputs[:1] if step.name == "CONCATENATION" else step.inputs)
        if "LOGISTIC" in kinds and ({"DIV", "SUM"} <= kinds or {"SOFTMAX", "LOG"} <= kinds):
            return True
    return False


def _spoiled(skim, graph, where, seen, inner=False):
    """What is sure to go wrong in 16 bits, in a graph or in the body of an operator that a GPU may take apart."""
    if graph.index in seen:
        return None
    seen.add(graph.index)
    for op in graph.operators:
        if op.name in ("SIN", "COS"):
            return f"In 16 bits, positions behind 2,048 are no longer exact, and {where} computes angles itself (operator {op.name})."
        if op.name in ROTATIONS:
            if graph.kind(op.inputs[ROTATIONS[op.name]]) == tfl.TensorType.FLOAT32:
                return f"In 16 bits, positions behind 2,048 are no longer exact, and {where} turns them into floats before {op.name}."
        elif op.body is not None and (reason := _spoiled(skim, skim.graph(op.body), f"the body of {op.name}", seen, inner=True)):
            return reason
        if not inner and (number := next(filter(_too_large, (x for t in op.inputs for x in graph.few_floats(t))), None)) is not None:
            return f"In 16 bits, the number {number:g} that {where} holds (operator {op.name}) becomes infinite."
    return None


def _too_large(x):
    with np.errstate(over="ignore"):
        return np.isfinite(x) and np.isinf(np.float16(x))


def next_step(report, current):
    result = report.get("planned", report)
    details = result["details"]
    best = details.get("recommended")
    if not result["passed"] or best not in NOTES.values():
        if current not in FULL:
            return "A GPU runs this file in 16 bits. Check its answers on the target GPU before you rely on it."
        return "Keep fp32 until the file passes on the target GPU."
    if details.get("alternative", {}).get("details", {}).get("recommended", best) != best:
        return f"The kernel paths disagree. Test {best} against fp32 on the target GPU before switching."
    if current == best and "planned" not in report:
        return f"Keep {best} and verify the answers on the target GPU."
    need = " (LiteRT-LM 0.21.0 or later)" if best == NOTES[ACCUM] else ""
    return f"Try fast.py file OLD NEW --form activations.{best}{need} and check the answers on the target GPU."
