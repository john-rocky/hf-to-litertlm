"""The line "weights" for a file that was made from an original model: is every number of the original in the file, in its place, and
rounded no further than it has to be?

The original is read once more from its safetensors files, by code that the writer of the file does not use. A matrix of the file is found by the place where the graph
works with it (see check_file.matrices), never by its name. A row of the matrix must then be this very row of the original: q, k and v below each other, gate above up. What is allowed:

8-bit and plain INT4 values may differ by up to 0.501 scale steps when unclipped. Clipped blocks and unusually coarse scales must pass a baseline squared-error check with scale and 1% error allowances.
INT4 rows that were rounded with a text may lie further off, because a weight makes up for the errors of others. The yardstick is plain
rounding in the same form, a block or a row with one scale; the scale is that of the largest number of the original, whatever the file has,
but never below 2^-14. This test lets no block hold a smaller one. The rows of older files can, and lie nearer to the original then.
A row may have 8 times its squared error, and the rows of a matrix twice in the mean; right files stay well below that.
A row beyond 2 times must not be nearer to another row of the original. Such an error may lie where no input goes, or not: that is the
business of the line "products" (check_products.py). For experts see check_expert_weights.py.

gains, bias   equal, as 32-bit numbers, but for the last digits of rows that the writer computed, as for a turned file or the gains of a loop

Trained files keep the text row and matrix limits, even for plain rounding. Norms may move within a tenth of their mean size.
The table, head and biases keep the checks of the original rounding. Every section still has to match its hash.

Whether the graph itself is right is not seen here."""
import json
import re
from copy import copy
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import bailing, bailing_file, classic, check_classic, check_expert_weights, check_nemotron, check_olmicro, mixtures, check_checkpoint
from .check_sources import NUMBERS, Tensor, mapped_tensor, delta_projections
from .check_fp8 import CheckedScales
from .check_gains import compare_gains as _compare_gains
from .check_file import Line, Refused, layers, tables
from .check_spread import in_the_coordinates_of_the_file, same_rows
from .check_stopped import NotFinished
from .check_one_block import one_block, plain_rows, text_bounds
from .given import context_for
from .hf_config import TYPES, settled
from .wholes import IDEFICS, LLAVA, llava_ties
from .product_places import BACK, by_place, first_product, stored_by_place
from .quantize import LARGEST_BLOCK_SCALE, LEAST_BLOCK_SCALE, as_stored

HALF = 0.5 + 1e-3  # of a step; the rest is for the rounding of x / scale itself
WORSE = 1.01  # a block of 4 bits may be off by so much more than with the plain scale
KEPT = 2.0**-8  # a runtime keeps the 8 leading bits of such a scale, so the plain one may lie so much higher or lower
FURTHER = 8.0  # times the squared error of plain rounding, for a row that was rounded with a text
WHOLE = 2.0  # the same for the mean of the rows of a matrix
LOOK = 2.0  # a row that is further off must not be nearer to another row of the original
ROWS = 256  # so many rows are compared at once
NOTHING = 1e-9  # two directions that lie nearer than this are one

STEPS = {"o": 1, "gate": 2, "up": 2, "down": 3}  # products behind the cache of a layer; the q, k and v of the next layer are the fourth
PARTS = {  # how the tensors of a layer end, and what they are; two names for one thing come from different types of models
    "self_attn.g_proj": "head gate", "mlp.experts.e_score_correction_bias": "expert bias",
    "self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.qkv_proj": "q k v", "self_attn.o_proj": "o",
    "mlp.gate_proj": "gate", "mlp.up_proj": "up", "mlp.gate_up_proj": "gate up", "mlp.down_proj": "down",
    "mlp.shared_expert.gate_proj": "gate", "mlp.shared_expert.up_proj": "up", "mlp.shared_expert.down_proj": "down",
    "mlp.gate.e_score_correction_bias": "expert bias",
    "mlp.shared_experts.gate_proj": "gate", "mlp.shared_experts.up_proj": "up", "mlp.shared_experts.down_proj": "down",
    "mlp.shared_expert_gate": "shared_gate", "mlp.gate": "expert_router",
    "shared_mlp.input_linear": "gate up", "shared_mlp.output_linear": "down",
    "self_attn.sinks": "sinks",
    "self_attn.q_norm": "qn", "self_attn.k_norm": "kn", "self_attn.query_layernorm": "qn", "self_attn.key_layernorm": "kn",
    "input_layernorm": "first norm", "post_attention_layernorm": "second norm", "post_feedforward_layernorm": "third norm",
    "linear_attn.in_proj_qkv": "channels", "linear_attn.in_proj_z": "z", "linear_attn.in_proj_b": "b", "linear_attn.in_proj_a": "a", "linear_attn.out_proj": "o",
    "linear_attn.conv1d": "filter", "linear_attn.A_log": "a_log", "linear_attn.dt_bias": "a_bias", "linear_attn.norm": "norm in front of z",
    "conv.in_proj": "a b c", "conv.conv": "filter", "conv.out_proj": "o", "self_attn.out_proj": "o", "self_attn.gate_proj": "head gate",
    "self_attn.q_layernorm": "qn", "self_attn.k_layernorm": "kn", "feed_forward.w1": "gate", "feed_forward.w3": "up", "feed_forward.w2": "down",
    "operator_norm": "first norm", "post_operator_norm": "norm behind the first part", "ffn_norm": "second norm", "post_ffn_norm": "third norm",
}  # fmt: skip
NOT_THE_DECODER = (  # what may stand beside it in a checkpoint; the file has none of it
    "vision_encoder.", "vision_projection.", "visual.", "vision_tower.", "multi_modal_projector.", "merger.", "mtp.", "vpm.", "resampler.", "apm.", "audio_projection_layer.", "tts.",
)
FROM_ONE = "qwen3_5_text", "qwen3_5_moe_text", "qwen3_next"  # gains are stored as the excess over one
GRANITE_EXPERTS = {
    "router.layer.weight": "gate.weight", "router.weight": "gate.weight",
    "input_linear.weight": "experts.gate_up_proj", "experts.gate_up_proj": "experts.gate_up_proj",
    "output_linear.weight": "experts.down_proj", "experts.down_proj": "experts.down_proj",
}
GATE_IN_Q = (*FROM_ONE, "minicpm5_moe")
FROM_ONE_NORMS = "first norm", "second norm", "qn", "kn", "last norm"
ENDS = {"embed_tokens.weight": "table", "norm.weight": "last norm", "embedding_norm.weight": "last norm", "lm_head.weight": "head"}
ANSWER = "channel_gate ", "head gate ", "z ", "idx_q "  # what of the last layer only the answer needs: a prompt graph that ends with the states has no such product


def compare_with_original(file, folder, threads, by_text=None):
    """`file` is a check_file.File, `folder` holds config.json and the safetensors files. `by_text`: 4 bits are rounded by the inputs of a text."""
    from .check_half import fault, for_cpu

    if problem := fault(file):
        return problem
    trained = getattr(file, "tuned", False)
    if trained:
        from .container import Container
        from .errors import Unusable
        from .tune_file import check_trained

        try:
            box = Container(file.path)
            box.check_hashes()
            if any("sha256" not in s.items for s in box.sections if s.kind != "GenericBinaryData"):
                return Line(False, "a section of the trained file lacks its hash")
            if digest := box.system.get("trained_sha256"):
                check_trained(file.path, digest)
        except (Unusable, Refused) as why:
            return Line(False, str(why))
    from .check_lift import without_lift

    try:
        file = without_lift(for_cpu(file))
    except Refused as why:
        return Line(False, str(why))
    by_text = file.rounding == "text" if by_text is None else by_text
    if file.passes:
        from .pass_checks import compare
        from .read_hf import read_model
        from .check_cache import balanced
        return compare(file, balanced(file, read_model(folder, context_for(file.decoder.slots()), file.passes)), threads, by_text)
    try:
        original, extra, passes, groups, tied = _original(Path(folder), file.blocks, file)
    except Refused as why:
        return Line(False, str(why))
    if file.spread and not extra:
        original = in_the_coordinates_of_the_file(original, tied, groups, file.blocks, passes > 1)
    count, own = layers(file.decoder), len({layer for layer, _ in original if layer is not None})
    if extra:
        return Line(False, f"the original has {extra[0]}, and these checks do not know where it belongs")
    if count != own * passes:
        return Line(False, f"the file has {count} layers, and the original has {own}" + (f", which it runs {passes} times" if passes > 1 else ""))
    if file.kv_scales:
        from .check_cache import projections
        projections(file, folder, original, own)
    banks = {layer: source for (layer, part), source in original.items() if part == "expert weights"}
    rank_steps, decoded = set(), None
    if banks:
        try:
            mixture = next(iter(banks.values())).mixture
            if mixture.bias and not mixture.gate and not any(b.bias is not None and b.bias.any() for b in banks.values()):
                mixture = replace(mixture, bias=False)
            decoded = check_expert_weights.tables_by_layer(file.decoder, "decode", rebuild=True, mixture=mixture)
            for parts in decoded.values():
                rank_steps.update(getattr(parts["up"], "rank_steps", ()))
            for i, bank in banks.items():
                bank.with_gate = i in decoded and decoded[i]["up"].with_gate
                if i in decoded and (pieces := decoded[i]["up"].inside):
                    bank.append_dense(original, i, pieces)
        except Refused as why:
            return Line(False, str(why))
    between = range(own - 1, count - 1, own) if file.spread and passes > 1 else ()
    wanted, gains = by_place(original, count, own, file.blocks, bool(file.spread and tied), between)
    last_input = first_product(count - 1, between)
    try:
        stored = {signature: stored_by_place(file.decoder, signature) for signature in file.decoder.signatures}
    except Refused as why:
        return Line(False, str(why))
    jobs, wrong, compared = [], [], set()
    if between:
        # The reference uses a single correction for every pass, including the head when tied.
        corrections = [stack for places in stored.values() for place, stack in places.items()
                       if place in wanted and wanted[place][0][0] == BACK]
        if any(len(stack) != 1 or stack[0].bits != 8 for stack in corrections) or len({stack[0].identity for stack in corrections}) > 1:
            wrong.append("The corrections of the last norm must share one INT8 matrix.")
    for signature, places in {"decode": stored["decode"], **stored}.items():
        if signature == "decode" and (lost := sorted(set(wanted) - set(places))):
            wrong.append(f"the graph has no matrix for {wanted[lost[0]][0][0]}")
        for place, stack in places.items():
            if place not in wanted:
                wrong.append(f"{signature} has a matrix that the original has not, behind {place[1]} products of layer {place[0]}")
            elif (pair := (tuple(m.identity for m in stack), tuple(words for words, *_ in wanted[place]))) not in compared:
                compared.add(pair)  # the same matrix in the same role: another graph, or another pass through the layers
                parts = wanted[place]
                if file.blocks and signature != "decode" and sum(m.rows for m in stack) < sum(len(t.data) for _, t, _ in parts):
                    parts = [p for p in parts if not p[0].startswith(("z ", "q "))]
                elif signature != "decode" and any(p[0].startswith("kva ") for p in parts) and "logits" not in file.decoder.ports(signature)[1] and place[0] == count - 1:
                    parts = [p for p in parts if p[0].startswith("kva ")]
                elif signature != "decode" and place == last_input and sum(m.rows for m in stack) < sum(len(t.data) for _, t, _ in parts):
                    parts = [p for p in parts if p[0].startswith("kv ")] if (0, "kv") in original else [p for p in parts if not p[0].startswith(ANSWER)]
                    # A cache-only prompt with separate projections stops after k and v.
                    # Require the exact pair from decode, whose q is checked too.
                    full = stored["decode"].get(place, [])
                    if ("logits" not in file.decoder.ports(signature)[1]
                            and [words.split()[0] for words, *_ in parts] == ["q", "k", "v"]
                            and len(full) == 3 and [m.identity for m in stack] == [m.identity for m in full[1:]]):
                        parts = parts[1:]
                if place[1] == 2 and (bank := banks.get((place[0] - 1) % own)):
                    m = bank.mixture
                    if bank.with_gate or m.padded != m.experts:
                        # The router proof checks filling rows separately.
                        router = copy(stack[-1])
                        router.rows -= 3 * bank.with_gate + m.padded - m.experts
                        if bank.with_gate and m.padded != m.experts:
                            rows = [*range(m.experts), m.padded]
                            router.codes, router.scales = router.codes[rows], router.scales[rows]
                        stack = [*stack[:-1], router]
                learned = trained and place not in ((count, 4), (count, 5))
                jobs.append((signature, parts, stack, "trained" if learned else by_text))
        faults = (check_classic.vectors(file.decoder, signature, original, count) if (None, "last norm bias") in original else
                  check_nemotron.compare_gains(file.decoder, signature, gains) if file.blocks else
                  _compare_gains(file.decoder, signature, gains, signature == "decode", bool(file.spread), groups, last_input, trained, rank_steps))
        wrong += [f"{signature}, {fault}" for fault in faults]
    last = next(reversed(wanted))
    if (None, "last norm bias") in original:
        gains = {key: t for key, t in original.items() if "norm" in key[1]}
    heads = {m.identity for places in stored.values() for m in places.get(last, [])}
    try:
        lookups = tables(file)
    except Refused as why:
        return Line(False, str(why))
    shared = all(m.identity in heads for m in lookups)
    if len({m.bits for m in lookups}) != 1:
        wrong.append("the graphs have token tables with different numbers of bits")
    for m in lookups:
        together = m.identity in heads
        if m.bits == 4 and together != tied:
            wrong.append("the INT4 token table and output matrix must " + ("share their numbers" if tied else "have their own numbers"))
        if not together or not tied:
            jobs.append(("the table of the tokens", [("the table of the tokens", original[None, "table"], None)], [m], False))
    statistics = defaultdict(list) if by_text or trained else None
    ungated = any("gate" not in b.parts for b in banks.values())
    with ThreadPoolExecutor(threads) as pool:
        try:
            expert_faults, expert_results = check_expert_weights.compare(file.decoder, banks, count, own, pool, threads, statistics, decoded) if not wrong else ([], [])
        except Refused as why:
            return Line(False, str(why))
        wrong += expert_faults
        results = [_compare(signature, parts, stack, pool, text) for signature, parts, stack, text in jobs] if not wrong else []
    wrong += [fault for fault, *_ in results if fault]
    experts = check_expert_weights.summary(statistics) if statistics else {}
    extra_details = {"expert_rows": experts} if experts else {}
    if wrong:
        return Line(False, wrong[0] + (f" (and {len(wrong) - 1} more)" if len(wrong) > 1 else ""), {"faults": wrong} | extra_details)
    plain, fitted = [r[0] for r in expert_results], [values["max"] for values in experts.values()]
    counted = {}
    for (_, _, stack, uses_text), (_, distance, clipped) in zip(jobs, results):
        (fitted if uses_text and any(m.bits == 4 for m in stack) else plain).append(distance)
        for m, cuts in zip(stack, clipped):
            counted.setdefault(m.identity, (m.rows * m.columns, cuts))
    numbers = sum(n for n, _ in counted.values()) + sum(r[2] for r in expert_results)
    cuts = sum(c for _, c in counted.values()) + sum(r[1] for r in expert_results)
    matrices_checked = len(counted) + len(expert_results)
    furthest = max(plain, default=0.)
    text = (f"every number of the original is in the file, in its place: {matrices_checked} matrices with {numbers:,} numbers, "
            f"none further off than {furthest:.3f} steps of its scale")
    text += f", but for {cuts / numbers:.2%} that a scale of 4 bits cuts off" if cuts else ""
    if fitted:
        off = max(fitted)
        text = (f"{matrices_checked} matrices with {numbers:,} numbers have the rows of the original in their places; "
                f"those that a text rounded have up to {off:.1f} times the squared error of plain rounding")
    details = {"matrices": matrices_checked, "numbers": numbers, "furthest_in_steps": furthest, "cut_off": cuts, "vectors": len(gains),
               "table_bits": lookups[0].bits, "table_shared": shared}
    if expert_results:
        from .check_floors import describe

        details["expert_matrices"] = len(expert_results)
        what = "expert matrices (up and down)" if ungated else "expert tables"
        minimum = "2^-14"
        if ungated:
            ups = [layer["up"] for layer in decoded.values()]
            minimum = f"{ups[0].minimum_text} for up and 2^-14 for down"
            rows = sum(int(np.count_nonzero((t.scales[i:i + ROWS] == t.minimum * t.square.up).any(-1))) for t in ups for i in range(0, t.rows, ROWS))
            details["up_rows_at_minimum"] = rows
            minimum += f", with {rows:,} up rows at the minimum in at least one block"
        widths = sorted({t.scales.itemsize * 8 for layer in decoded.values() for t in layer.values()})
        scales = " and ".join(f"{width}-bit" for width in widths)
        if experts:
            details.update(extra_details)
            text += f", including {len(expert_results)} {what} with {scales} scales of at least {minimum}"
        else:
            text += (f", including {len(expert_results)} {what} (allowed: {HALF:.3f} scale steps, "
                     f"plain rounding error with its allowance for clipped or coarse blocks, and {scales} scales of at least {minimum})")
    if lookups[0].bits == 4:
        text += ", with one INT4 matrix for lookup and output" if shared else ", with separate INT4 matrices for lookup and output"
    if fitted:
        details["most_times_plain_error"] = round(off, 3)
    floors = describe(decoded, details) if expert_results else ""
    if trained and fitted:
        details["trained"] = True
        return Line(True, f"{matrices_checked} matrices in place, trained rows at most {off:.2f} times plain squared error, norms within bounds", details)
    text += f"; {len(gains)} vectors are the same to the last bit{floors}"
    if isinstance(original.get((None, "table")), check_olmicro.Table):
        text += ". The Olmicro state shapes match the checkpoint."
    return Line(True, text, details)


class MediaTable:
    """Compare the two media placeholders with the embedding of token zero, even across row batches."""

    def __init__(self, tensor, outer):
        self.tensor, self.data = tensor, tensor.data
        self.ids = outer.get("image_token_id", 200092), outer.get("video_token_id", 200091)

    def floats(self, start, stop):
        rows = self.tensor.floats(start, stop)
        for token in self.ids:
            if start <= token < stop and np.isfinite(rows[token - start]).all():
                rows[token - start] = self.tensor.floats(0, 1)[0]
        return rows


def _original(folder, blocks=(), file=None):
    """The original tensors, any unknown names, the number of passes through the layers, over how many groups of channels the norms run,
    and whether the tables are tied."""
    outer = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    inner = outer.get("text_config", outer)
    if isinstance(inner, dict) and inner.get("model_type") == "nemotron_h":
        return check_nemotron.original(folder, settled(inner), blocks)
    text = check_checkpoint.decoder(outer)
    if text["model_type"] in ("internlm2", "internlm3"):
        from .hf_config import language_part
        text, _ = language_part(outer)
        return check_classic.original(check_checkpoint.tensors_of(folder, outer, text), text, file)
    if text["model_type"] in classic.DEFAULTS:
        return check_classic.original(check_checkpoint.tensors_of(folder, outer, text), text, file)
    outer = llava_ties(outer)
    if text.get("model_type") in check_checkpoint.KINDS:
        c, tensors, banks = check_checkpoint.read(folder, outer, 1, text)  # Shapes need only one position.
        if file and getattr(c, "dash", False):
            from .check_conditions import _open
            from .check_ocr_dash import check_marker
            check_marker(_open(file).signature("decode"), replace(c, cache=file.decoder.slots()))
        mapped = {}
        found = {(i, part): mapped_tensor(mapped, entry) for i, _, part, _, entry in tensors}
        for (_, part), tensor in found.items():
            if text["model_type"] == check_checkpoint.ERNIE and part in ("q", "k"):
                from .check_sources import SelectedRows
                tensor.data = SelectedRows(tensor.data, check_checkpoint.paired_rows(len(tensor.data), c.head_dim))
            if part == "filter":
                tensor.data = tensor.data.T
        if c.latent:
            check_checkpoint.check_latent.fold(c, found, banks)
        elif c.mixture and c.mixture.bias:
            for i, bank in banks.items():
                bank.bias = found[i, "expert bias"].floats(0, c.mixture.experts).ravel()
                if not np.isfinite(bank.bias).all():
                    raise Refused(f"Give layer {i} one finite e_score_correction_bias per expert.")
        found.update({(i, "expert weights"): source for i, source in banks.items()})
        tied = check_checkpoint.tied(outer)
        if tied:
            found[None, "head"] = found[None, "table"]
        return found, [], 1, 1, tied
    settings = settled(text)
    model_type = settings.get("text_model_type", settings.get("model_type"))
    tie = "tie_word_embeddings"
    said = {s[tie] for s in (outer, settings) if s.get(tie) is not None}
    if outer.get("model_type") in IDEFICS and False in said:
        said = {False}  # one no is enough for Transformers
    if len(said) > 1:
        raise Refused(f"config.json says both true and false for {tie}.")
    table, part = settings.get("embedding_multiplier", 1.0), settings.get("residual_multiplier", 1.0)
    # The graph has no place for these factors of Granite, so the weights carry them; the last norm takes that of the table back.
    factors = {"table": table, "head": table, "o": part, "down": part, "last norm": 1 / (table * settings.get("logits_scaling", 1.0))}
    found, extra, mapped = {}, [], {}
    ungated = settings.get("mlp_hidden_act", settings.get("hidden_act")) == "relu2"
    banks = {i: check_expert_weights.Sources(settings) for i in range(settings["num_hidden_layers"])} if model_type == "qwen3_5_moe_text" and not ungated else {}
    granite = model_type in ("granitemoehybrid", "granitemoe")
    seen = set()
    if granite and settings.get("num_local_experts", 8):
        routing = dict(hidden_size=4096, num_local_experts=8, num_experts_per_tok=2) | settings
        routing["moe_intermediate_size"] = settings.get("intermediate_size", 11008)
        banks = {i: check_expert_weights.Sources(routing, down_factor=part) for i in range(settings.get("num_hidden_layers", 32))}
    if model_type == "qwen3_next":
        sparse, _ = check_checkpoint.routing(settings, settings["num_hidden_layers"])
        banks = {i: check_expert_weights.Sources(settings) for i in sparse}
    if model_type == "flint":
        from .flint import sparse_layers
        banks = {i: check_expert_weights.Sources(settings) for i in sparse_layers(settings)}
    if model_type in ("minicpm5_moe", bailing.KIND):
        mixture = bailing.fields(settings)[1]["mixture"] if model_type == bailing.KIND else None
        banks = {i: check_expert_weights.Sources(settings, mixture=mixture) for i in mixtures.sparse_layers(settings)}
    for name, entry in check_checkpoint.tensors_of(folder, outer, text).items():
        path, offset, kind, shape = entry
        if model_type == bailing.KIND:
            name = bailing.canonical(name)
        short = re.sub(r"^(model\.|language_model\.|llm\.)+", "", name)
        if outer.get("model_type") in LLAVA and short == "image_newline":
            continue
        if model_type == "muse_glimmer_text" and short.startswith("vision_adapter."):
            continue
        if outer.get("model_type") in ("idefics3", "smolvlm"):
            if short.startswith(("vision_model.", "connector.")):
                continue
            short = short.removeprefix("text_model.")
        if model_type == "granite_docling_text":
            if short.startswith(("vision_model.", "density_router.")):
                continue
            short = short.removeprefix("text_model.")
        if model_type in ("paddleocr_vl", "paddleocr_vl_text") and short.startswith(("mlp_AR.", "projector.")):
            continue
        if name.endswith("rotary_emb.inv_freq") or short.startswith(NOT_THE_DECODER):
            continue
        if granite and ".block_sparse_moe." in short:
            prefix, _, suffix = short.partition(".block_sparse_moe.")
            if suffix in GRANITE_EXPERTS:
                short = prefix + ".mlp." + GRANITE_EXPERTS[suffix]
                if short in seen:
                    raise Refused(f"The original gives the expert tensor {name} twice.")
                seen.add(short)
        expert = re.fullmatch(r"layers\.(0|[1-9][0-9]*)\.mlp\.experts\.(.+)", short)
        if expert:
            i = int(expert[1])
            if ungated and i not in banks:
                banks[i] = check_expert_weights.Sources(settings, gate=False)
            bank = banks.get(i)
            if bank is None or not bank.add(name, expert[2], entry):
                extra.append(name)
            continue
        layer = re.fullmatch(r"layers\.(0|[1-9][0-9]*)\.(.+?)(?:\.(weight|bias))?", short)
        if model_type == "qwen3_next" and layer and layer[2] in ("linear_attn.in_proj_qkvz", "linear_attn.in_proj_ba") and layer[3] == "weight":
            delta_projections(found, int(layer[1]), layer[2], mapped_tensor(mapped, entry), settings)
            continue
        key = (int(layer[1]), PARTS.get(layer[2])) if layer else (None, ENDS.get(short))
        if granite and layer and layer[2].startswith("mamba."):
            part = {"in_proj": "mamba", "out_proj": "o", "conv1d": "filter", "norm": "out_norm",
                    "A_log": "rate", "D": "skip", "dt_bias": "dt_bias"}.get(layer[2][6:])
            key = key[0], part
        if model_type == "muse_glimmer_text" and layer:
            part = {"post_attention_layernorm": "norm behind the first part", "pre_feedforward_layernorm": "second norm",
                    "self_attn.gate_proj": "channel_gate"}.get(layer[2], key[1])
            key = key[0], part
        if model_type == "spark2_5":
            if short == "embedding.weight":
                key = None, "table"
            if layer and layer[2] == "self_attn.q_k_v_proj":
                key = key[0], "q k v"
        if model_type == bailing.KIND:
            key = key[0], bailing_file.part(layer, settings, key[1])
        if model_type == check_olmicro.KIND:
            key = key[0], check_olmicro.part(layer, short, key[1])
        if model_type == "lfm3" and layer and layer[2] == "self_attn.g_proj":
            key = key[0], "head gate"
        if ungated and layer and (layer[2] in ("mlp.gate.e_score_correction_bias", "mlp.e_score_correction_bias") or layer[2] == "mlp.gate" and layer[3] == "bias"):
            key = key[0], "expert bias"
        elif key[1] is not None and layer and layer[3] == "bias":
            key = key[0], f"{key[1]} bias"
        if key[1] == "head gate" and key in found:
            raise Refused(f"Layer {key[0]} has two attention gates. Use a checkpoint with one gate per layer.")
        if key[1] is None or key in found or (kind not in NUMBERS and not isinstance(kind, CheckedScales)):
            extra.append(name)
            continue
        offset = model_type in FROM_ONE and key[1] in FROM_ONE_NORMS
        if model_type == "muse_glimmer_text":
            offset = key[1] in ("first norm", "norm behind the first part", "second norm", "third norm")
        found[key] = mapped_tensor(mapped, entry, factors.get(key[1], 1.0), float(offset))
        if granite and key[1] == "rate":
            rate = found[key]
            with np.errstate(over="ignore"):
                rate.data = (-np.exp(rate.floats(0, len(rate.data)).astype("f8"))).astype("<f4")
            rate.brain = False
            if not (np.isfinite(rate.data) & (rate.data < 0)).all():
                raise NotFinished(f"Replace the invalid Mamba rates in {name}.")
        if outer["model_type"] == "muse_glimmer" and key == (None, "table"):
            found[key] = MediaTable(found[key], outer)
        if key[1] == "filter":  # stored channel by channel; the file has the channels of the oldest token first
            found[key].data = found[key].data.T
        if key[1] == "q" and model_type in GATE_IN_Q:
            found[key], found[key[0], "channel_gate"] = found[key].cut(shape[0] // (2 * settings["num_attention_heads"]))
    if model_type == "llama":
        for key, parts in (("attention_bias", ("q", "k", "v", "o")), ("mlp_bias", ("gate", "up", "down"))):
            wanted = settings.get(key) if settings.get(key) is not None else False
            if type(wanted) is not bool:
                raise Refused(f"Use true or false for {key}.")
            for (i, part), tensor in found.items():
                if part in parts and i is not None:
                    bias = found.get((i, part + " bias"))
                    if bool(wanted) != (bias is not None) or bias and bias.data.shape != (len(tensor.data), 1):
                        raise Refused(f"Match the bias of layer {i} {part} to {key} and the number of output rows.")
    if model_type == bailing.KIND:
        bailing_file.vectors(found, settings)
        bailing_file.fold(found, settings)
    if model_type == check_olmicro.KIND:
        check_olmicro.fold(found, settings)
        if file is not None:
            from .hf_config import to_config
            check_olmicro.states(file.decoder, to_config(settings, context_for(file.decoder.slots())))
    for i, part in found:
        if part in ("expert_router", "expert bias") and i not in banks:
            extra.append(f"an expert router without experts in layer {i}")
    if not extra:
        for i, bank in banks.items():
            bank.complete(i, found.get((i, "expert bias")))
            found[i, "expert weights"] = bank
    if outer.get("model_type") in IDEFICS and said == {False} and (None, "head") not in found:
        raise Refused(f"config.json says false for {tie}, and the checkpoint has no output matrix.")
    kind = TYPES.get(model_type)
    tied = bool(next(iter(said), settings.get(tie, kind and kind.tied))) or (None, "head") not in found  # null means no
    if model_type == check_olmicro.KIND or model_type == "granite_docling_text" and (None, "head") in found:
        tied = False
    if tied and outer["model_type"] == "muse_glimmer":
        raise Refused("Give a Muse Glimmer checkpoint with an output matrix of its own.")
    if tied and (None, "table") in found:
        found[None, "head"] = Tensor.__new__(Tensor)
        found[None, "head"].__dict__ = found[None, "table"].__dict__ | {"factor": np.float32(factors["head"])}
    return found, extra, settings.get("num_loops") or 1, settings.get("layernorm_num_groups") or 1, tied


def _compare(signature, parts, stack, pool, by_text):
    """Return the fault, largest distance or error ratio, and clipping counts by matrix."""
    if sum(m.rows for m in stack) != sum(len(t.data) for _, t, _ in parts) or {m.columns for m in stack} != {t.data.shape[1] for _, t, _ in parts}:
        return f"{signature}: {' and '.join(words for words, *_ in parts)} have another shape in the file", 0, []
    jobs, at = [], 0
    ends = np.cumsum([0] + [m.rows for m in stack])
    for words, tensor, bias in parts:
        for start in range(0, len(tensor.data), ROWS):
            for i, (m, begin, end) in enumerate(zip(stack, ends, ends[1:])):
                low, high = max(at + start, begin), min(at + min(start + ROWS, len(tensor.data)), end)
                if low < high:
                    jobs.append((words, m, low - begin, high - begin, tensor, low - at, bias, i))
        at += len(tensor.data)
    results = list(pool.map(lambda job: _some_rows(*job[:-1], by_text), jobs))
    fault = next((fault for fault, *_ in results if fault), None)
    for words, tensor, _ in parts if not fault else ():
        found = [(job[1:4], job[5], rows) for job, (*_, rows) in zip(jobs, results) if job[0] == words and rows]
        fault = fault or found and _whole_matrix(words, tensor, found)
    clipped = [sum(r[2] for job, r in zip(jobs, results) if job[-1] == i) for i in range(len(stack))]
    return f"{signature}: {fault}" if fault else None, max(r[1] for r in results), clipped



def _some_rows(words, m, start, stop, tensor, first, bias, by_text):
    x = tensor.floats(first, first + stop - start)
    if not np.isfinite(x).all():
        raise NotFinished(f"The original checkpoint has a weight that is not finite in {words}. Replace the damaged checkpoint and try again.")
    added = None if bias is None else bias.floats(first, first + stop - start).ravel()
    if added is not None and not np.isfinite(added).all():
        raise NotFinished(f"The original bias of {words} is not finite. Replace the damaged checkpoint and try again.")
    if (bias is None) != (m.bias is None) or added is not None and not np.array_equal(added, m.bias[start:stop].ravel().astype("f4")):
        return f"the bias of {words} is not the original's", 0, 0, None
    if m.bits > 8:
        return (None if same_rows(tensor, x, m.floats(start, stop)) else f"{words} is not the original's"), 0, 0, None
    scales = m.scales[start:stop]
    if not np.isfinite(scales).all() or (scales <= 0).any():
        return f"{words} has a scale that is not finite and positive", 0, 0, None
    if m.bits == 4 and m.block and m.raw_scales.dtype != np.dtype("<f2"):
        return f"{words} has INT4 blocks without 16-bit scales", 0, 0, None
    y = m.floats(start, stop)
    if hasattr(tensor, "row_factors"):
        # Check the stored limits, then undo the fold to use the original rounding floor.
        if scales.min() < LEAST_BLOCK_SCALE or scales.max() > LARGEST_BLOCK_SCALE:
            return f"{words} has a balanced scale outside the range of the GPU", 0, 0, None
        factor = tensor.row_factors[first : first + stop - start]
        x, y, scales = x / factor, y / factor, scales / factor
    if by_text and m.bits == 4:
        if m.block and (scales < LEAST_BLOCK_SCALE).any():
            return f"{words} has a scale below 2^-14, and a GPU raises such a scale", 0, 0, None
        if by_text == "trained":
            if m.block and not np.array_equal(scales, as_stored(scales)):
                return f"{words} has a scale that a runtime would round", 0, 0, None
            live = np.abs(x).max(1) >= LEAST_BLOCK_SCALE
            if ((np.einsum("ij,ij->i", x, y) <= 0) & live).any():
                return f"{words} has a missing or reversed row", 0, 0, None
        return _rows_by_text(m.block, x, y, scales)
    fault, steps, cut = _plain_rows(words, m.bits, m.block, x, y, scales)
    return fault, steps, cut, None


def lost_row(table, expert, read, energies=None, text_scales=None):
    erased = ~table.codes[:, table.slot(expert)].any(1)
    if not erased.any():
        return
    if energies is None:
        energies = np.empty(len(erased))
        for start in range(0, len(erased), ROWS):
            x = read(start, start + ROWS)
            energies[start:start + ROWS] = np.einsum("ij,ij->i", x, x, dtype="f8")
    lengths = np.sqrt(energies)
    for row in np.flatnonzero(erased & (lengths > 0) & (lengths >= .01 * np.median(lengths))):
        floor = text_scales is not None and (text_scales[row] == table.minimum).all()
        if np.abs(read(row, row + 1)).max() > (table.minimum if floor else table.minimum / 2):
            return f"has lost row {row}"


def _plain_rows(words, bits, block, x, y, scales, minimum=None):
    """Apply the same rounding limits to ordinary matrices and expert rows."""
    single = bits == 4 and one_block(block, x.shape[1])
    x, y = (z.reshape(*scales.shape, -1) for z in (x, y))
    with np.errstate(over="ignore", invalid="ignore"):
        steps, codes = (x - y) / scales[:, :, None], np.rint(y / scales[:, :, None])
    if not np.isfinite(steps).all() or not np.isfinite(codes).all():
        return f"The difference for {words} is not finite. Check the weights and their scales.", 0, 0
    cut = ((codes == 7) & (steps > HALF) | (codes == -8) & (steps < -HALF)) if bits == 4 else np.zeros(1, "?")
    furthest = float(np.abs(np.where(cut, 0, steps)).max())
    if not furthest <= HALF:
        return f"{words} is not the original's: a number is {furthest:.2f} steps of its scale away (allowed: half a step)", furthest, 0
    if single:
        if not plain_rows(x[:, 0], y[:, 0], scales, block, minimum):
            return f"{words} is not the original's: check the code or scale of a single block row", furthest, 0
        return None, furthest, int(cut.sum())
    # Half a step says little where the steps are too large: with a scale that is far too coarse even zeros are "half a step" away.
    most = 7 if bits == 4 else 127
    plain = np.maximum(np.abs(x).max(2) / np.float32(most), LEAST_BLOCK_SCALE if minimum is None else minimum)
    kept = KEPT
    blocks = (scales > plain * (1 + kept)) | cut.any(-1)
    if blocks.any():
        x, y, plain = x[blocks], y[blocks], plain[blocks][:, None]
        x, y, plain = (z.astype("f8") for z in (x, y, plain))
        allowed = np.max([np.square(np.clip(np.rint(x / scale), -most - (bits == 4), most) * scale - x).sum(1) for scale in (plain, plain * (1 - kept), plain * (1 + kept))], 0)
        actual = np.square(y - x).sum(1)
        if worse := int((~(actual <= allowed * WORSE)).sum()):
            unit = "block" if bits == 4 else "row"
            count = f"one {unit} is" if worse == 1 else f"{worse:,} {unit}s are"
            return f"{words} is not the original's: {count} further off than with the scale of its largest number", furthest, 0
    return None, furthest, int(cut.sum())


def _whole_matrix(words, tensor, found):
    """The rule for the text-rounded rows of a whole matrix, given the file slices and results of its jobs."""
    times = np.concatenate([times for _, _, (times, _) in found])
    if wrong := int((~(times <= FURTHER)).sum()):
        return f"{words} is not the original's: {wrong:,} of {len(times):,} rows are more than {FURTHER:g} times as far off as with plain rounding"
    if not times.mean() <= WHOLE:
        return f"{words} is not the original's: its rows are {times.mean():.1f} times as far off as with plain rounding in the mean (allowed: {WHOLE:g})"
    # A row that is far off may be another one: two tokens can lie so near that the size of the error does not tell. The angle between the rows
    # does, also where the scale cuts off a weight that is far longer than the others.
    unit = lambda x: x / np.maximum(np.sqrt(np.square(x).sum(1, keepdims=True)), 1e-30)
    far = [(m, first + i, offset + i) for (m, first, _), offset, (_, rows) in found for i in map(int, rows)]
    for some in (far[n : n + ROWS] for n in range(0, len(far), ROWS)):
        y = unit(np.concatenate([m.floats(at, at + 1) for m, at, _ in some]).astype("f8"))
        own = unit(np.concatenate([tensor.floats(i, i + 1) for *_, i in some]).astype("f8"))
        distance = 1 - (y * own).sum(1)
        for start in range(0, len(tensor.data), ROWS):
            angles = 1 - y @ unit(tensor.floats(start, min(start + ROWS, len(tensor.data))).astype("f8")).T
            if (nearer := angles < 0.99 * distance[:, None] - NOTHING).any():
                row, other = np.argwhere(nearer)[0]
                return f"{words} is not the original's: row {some[row][2]:,} is nearer to row {start + other:,} of the original than to its own"
    return None


def finer(file):
    """The advice to take more scales, for a file that was rounded with a text and can have them."""
    if file.passes:
        from .pass_checks import products
        return ", or take --scales 32" if any(m.bits == 4 and m.block != 32 for m in products(file.decoder).values()) else ""
    blocks = {(m.block, m.columns) for stack in stored_by_place(file.decoder, "decode").values() for m in stack if m.bits == 4}
    return ", or take --scales 32" if any(block != 32 for block, _ in blocks) and not any(columns % 32 for _, columns in blocks) else ""


def plain(x, block, back=False, minimum=None):
    """Plain 4-bit or 8-bit rows and their scales, one per block or per row when block is zero."""
    parts, most = x.reshape(len(x), -1, block or x.shape[1]), np.float32(127 if back else 7)
    scales = np.maximum(np.abs(parts).max(2) / most, LEAST_BLOCK_SCALE if minimum is None else minimum)
    other = parts / scales[:, :, None]
    np.rint(other, out=other)
    other *= scales[:, :, None]
    return other.reshape(x.shape), scales


def text_ratios(block, x, y, minimum=None, mean_energy=None, *, experts=True, stored=None, with_scales=False):
    """Expert rows can have just one live column. Ordinary matrices also have long outliers that the text deliberately clips."""
    if stored is not None:
        minimum, silent, wrong = text_bounds(block, x, y, stored, minimum if minimum is not None else LEAST_BLOCK_SCALE)
    with np.errstate(over="ignore"):
        other, scales = plain(x, block, minimum=minimum)
    error, allowed = (np.einsum("ij,ij->i", d, d) for d in (np.subtract(z, x, dtype="f8") for z in (y, other)))
    noise = np.square(scales, dtype="f8") / 12
    if not experts:
        allowed = np.maximum(allowed, noise.sum(1) * (block or x.shape[1]))
    else:
        loss = np.square(x.reshape(len(x), scales.shape[1], -1), dtype="f8")
        if mean_energy is None:
            mean_energy = loss.sum() / len(x)
        np.minimum(loss, noise[:, :, None], out=loss)
        allowed = np.maximum(np.maximum(allowed, loss.sum((1, 2))), .001 * mean_energy)
    if stored is not None:
        allowed[silent] = np.square(x[silent], dtype="f8").sum(1)
        error[wrong] = np.inf
    # An entirely silent matrix must stay silent.
    times = np.divide(error, allowed, out=np.where(error == 0, 0., np.inf), where=(allowed > 0) & np.isfinite(allowed))
    return (times, scales) if with_scales else times


def _rows_by_text(block, x, y, scales):
    """The last result is what _whole_matrix wants of these rows."""
    times = text_ratios(block, x, y, experts=False, stored=scales)
    return None, float(times.max()), 0, (times, np.flatnonzero(~(times <= LOOK)))
