"""Details of the final report for a checkpoint conversion, and the room that its matrices take."""
import itertools

from . import __version__, half_products
from .given import opened
from .pack import ALIGN, scale_layout
from .prove import LIMIT as COPY_LIMIT
from .report import Clock as Clock, experts_in_words, form_in_words


class PlanReport:
    """Describe the selected graph and the weights that will be written."""

    def words(self, a):
        """What the new file will be, as lines for a person."""
        from . import blocks, metadata, read_hf
        from .check_texts import reading_work

        c = self.config
        layers = f"{len(c.parts)} layers ({c.layers} visits)" if c.parts else f"{c.layers} layers"
        yield f"what      {self.kind}: {layers}, {c.hidden} wide, {c.vocab} tokens; {a.bits} bits, room for {opened(c.cache)} tokens of prompt and answer"
        if getattr(a, "kv_cache", None):
            yield "cache     8-bit keys and values, balanced on sample text"
        if c.heads_per_layer:
            counts = " or ".join(map(str, sorted(set(c.heads_per_layer))))
            yield f"attention {counts} query heads, {c.kv_heads} key and value heads, each {c.head_dim} wide"
        if a.bits == 4:
            scale = {"row": "32-bit scale a row", "mixed": "32-bit scale a row (gate and up: one 16-bit scale for 32 weights)"}
            scale = scale.get(str(a.scales), f"16-bit scale for {a.scales} weights")
            if isinstance(a.scales, dict):
                roles = {name.rpartition(".")[2] for name in read_hf.shapes(c)} if a.scale_overrides else a.scales
                scale = blocks.in_words({r: a.scales[r] for r in a.scales if r in roles}, a.table, a.output_bits, a.scale_overrides)
            table = f"{'an' if a.table == 8 else 'a'} {a.table}-bit token table"
            end = ", the output matrix with 8 bits" if a.output_bits == 8 else ""
            if c.mixture:
                unit = f"for {c.mixture.block} weights" if c.mixture.block else "a row"
                end += f", experts with one 16-bit scale {unit}"
            if getattr(a, "auto_output", False) and not hasattr(self, "original"):
                end += ". A sample will decide the output bits"
            yield f"rounding  {a.rounding} with one {scale} and {table}{end}"
        if c.mixture:
            yield "experts   " + experts_in_words(self.expert_details())
            if a.bits == 8 and a.rounding == "text":
                yield "rounding  text selects one scale per row using the input energy of each column"
            if a.bits == 4 and a.rounding == "text" and not c.mixture.block and (size := blocks.finer_block(c)):
                yield f"rounding  each expert layer may take two rounds, the second with one scale for {size} weights, then one more graph proof"
        if getattr(a, "prompt_lengths", None):
            yield f"prompts   graphs of {', '.join(map(str, self.lengths))} tokens"
        if a.bits == 4 and not a.no_test and (a.rounding == "text" or not a.no_sums):
            tasks = reading_work(a.rounding == "text", not a.no_sums)
            yield f"test      each reader checks {tasks} in batches, one layer at a time and the output matrix in rows"
        if a.type != metadata.TYPES[0]:
            yield (f"type      the file calls its model {a.type}, so the runtime reads the calls of tools as it does for that family"
                   + ("" if self.chat.calls else "; this chat template offers none"))
        if self.media:
            yield from self.media.words()
            yield from self.media.weights_in_words(a)  # what this tool builds itself comes later
        yield from form_in_words(self.form, self.reasons, a.why)
        if half_products.requested(self.form["decode"]):
            yield "products  This file runs on a GPU only. The CPU checks a copy with 32-bit products."
        yield from (f"look at   {text}" for text in self.notes)

    def expert_details(self):
        m = self.config.mixture
        details = {"experts": m.experts, "chosen": m.chosen, "bits": m.bits, "block": m.block, "scale_bits": 16}
        if self.config.blocks:
            details["shared_width"] = self.config.shared_width
        if m.blocks:
            details["blocks"] = dict(m.blocks)
        if m.inside:
            details["inside"] = m.inside
        return details

    def describe(self, a):
        r = {
            "tool": {"name": "fast.py", "version": __version__},
            "taken": True,
            "bits": a.bits,
            "type": a.type,
            "config": self.config.as_dict() | {"cache": opened(self.config.cache)},
            "prompt_lengths": self.lengths,
            "form": self.form,
            "reasons": self.reasons,
            "look_at": self.notes,
            "meant_for": {"path": a.path or "any", "runtime": a.runtime or "any", "oldest_runtime": self.oldest_runtime},
            "graph_checks": {"largest_difference": {"new_graph": self.proved}},
            "not_known": "the speed: time the file on your GPU",
        }
        if half_products.requested(self.form["decode"]):
            from .half_products import LIMIT

            r["graph_checks"].update(limit=LIMIT, copy_limit=COPY_LIMIT)
            r["meant_for"]["path"] = a.path or "gpu"
        if self.config.mixture:
            if self.config.mixture.inside:
                r["config"]["mixture"]["inside"] = self.config.mixture.inside
            distinct = {id(w): w for w in itertools.chain(self.original.weights.values(), self.original.vectors.values())}
            r.update(experts=self.expert_details(), parameters=sum(w.shape[0] * w.shape[1] for w in distinct.values()))
        return r


def coarse_experts(report, errors):
    """Report each expert once, with the largest errors first."""
    if not errors:
        return
    found = sorted(errors, key=lambda x: (-x["relative_error"], x["layer"], x["expert"]))
    report["experts"].update(coarse=found, coarse_count=len(found))
    who = "expert remains" if len(found) == 1 else "experts remain"
    print(f"note      {len(found)} {who} above the error limit after the retry")
    for item in found[:3]:
        print("note      layer {layer}, expert {expert}: {part} has a relative error of {relative_error:.2f} after the retry".format(**item))


def stored_scales(report, matrices):
    """The rounding policy can differ from the scale layout on disk."""
    stored = report["stored_scales"] = {}
    groups = {}
    for name, matrix in matrices.items():
        if matrix.bits not in (4, 8) or not matrix.scale_bits:
            continue
        block, bits = scale_layout(matrix)
        stored[name] = dict(block=block, scale_bits=bits)
        if matrix.bits == 4:
            groups.setdefault((block, bits), set()).add(name.rpartition(".")[2])
    for (block, bits), names in sorted(groups.items()):
        where = f"for {block} weights" if block else "a row"
        print(f"stored    INT4 with one {bits}-bit scale {where} ({', '.join(sorted(names))})")


def matrix_bytes(matrices, four_rows, gone, automatic_table):
    """Count each stored buffer once. Padded gates are new buffers even when the original section stays."""
    seen, size = set(), 0
    for name, m in matrices.items():
        gate = name.endswith(".shared_gate")
        padded = gate and four_rows
        key = m.identity, padded
        if key in seen:
            continue
        seen.add(key)
        rows, width = m.shape
        if gate or m is not automatic_table and (m.section is None or m.section.begin in gone):
            size += (4 if padded else rows) * width * m.bits // 8 + ALIGN
        block, bits = scale_layout(m)
        if bits:
            size += rows * (width // block * bits // 8 if block else 12) + ALIGN
    return size
