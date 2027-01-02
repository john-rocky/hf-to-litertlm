"""The rounded matrices for the command `model`: by the numbers alone, by a text, or taken from an older file."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import device_choice, hf_config, long_outputs, origin, progress
from .by_inputs import AT_ONCE, need_room, rounded_by_inputs
from .check_template import sample_options, tokens_of
from .errors import Unusable
from .expert_weights import Bank, Tables
from .languages import lacking, warning
from .output_bits import Trial
from .quantize import Kept, Rounded, rounded
from .template_render import read_template
from .text_inputs import LONG, Reading, chosen, in_pieces, most_pieces, read_talks, sample_talks


def shared_table(settings):
    """Olmicro normalizes the input rows only, so even a tied checkpoint needs two matrices in the file."""
    kind = settings["model_type"]
    return kind != "olmicro" and settings.get("tie_word_embeddings", hf_config.DECODERS[kind].tied)


def settle_the_ends(a, settings, by_text):
    """The bits of the output matrix and of the token table where the user says nothing. Where they are one matrix, they have the same. A table of its
    own with one scale a row loses much in 4 bits unless --spread has flattened its rows, and 8 bits cost no time: a token reads one row."""
    kind = hf_config.DECODERS[settings["model_type"]]
    asked, tied = a.table, shared_table(settings)
    a.auto_output = a.bits == 4 and a.output_bits is None and kind.output_bits == 4 and not (tied and asked == 4)
    a.output_bits = a.output_bits or (kind.output_bits if a.bits == 4 else 8)
    # The text cannot round the token table. With one scale a row in 4 bits it can lose more than any other matrix, and only one of its rows is read a token.
    rough = a.output_scales == "row" and not a.spread and not tied
    a.table_for_text = asked or (8 if rough else a.output_bits)
    a.table = a.table_for_text if by_text else asked or 8
    if a.table < a.output_bits and a.bits == 4 and tied:
        raise Unusable(f"--table {asked} needs --output-bits 4 for this model: its token table is also its output matrix.")
    if a.output_scales and a.table == a.output_bits == 8 and a.bits == 4:
        raise Unusable("--output-scales has nothing to say here: the output matrix and the token table have 8 bits, with one scale a row. Take it away, or add --output-bits 4.")


def sensitive_layers(original):
    """A large hidden coordinate can drive a gated unit that writes straight back to it.

    On the CPU each token's inputs share a byte scale. When one input sets that scale,
    small inputs can disappear. A coarse weight on the large input can then change
    the sign of the residual (SmolLM2-1.7B). Inspect only the rows returning to
    coordinates with an unusually high gain. The two bounds are empirical.
    """
    for i in range(original.config.layers):
        prefix = f"{i}."
        norm = original.vectors.get(prefix + "post_norm")
        if not norm or prefix + "gate" not in original.weights:
            continue
        gains = np.abs(np.frombuffer(norm.codes(0, 1), "<f4").astype("f8"))
        down = original.weights[prefix + "down"]
        for j in np.flatnonzero(gains > 2 * np.sqrt(np.mean(gains ** 2))):
            if gains[j] * np.abs(down.rows(int(j), 1)).max() >= 4:
                yield i
                break


def text_pieces(a, source, plan, report):
    progress.step("reading the text for rounding")
    talks = tokens_of(source.folder, plan.config, read_template(a.template, source.folder), sample_talks(plan.chat, a.text), **sample_options(plan))
    most = most_pieces(plan.config) if a.text else None
    if not a.text and a.long_outputs == 8:
        plan.starts = [talk[:long_outputs.LONG] for talk in talks[:long_outputs.TALKS]]
    if a.rounding == "plain":  # only to measure keys and values
        from .kv_balance import sample

        pieces = sample(talks)
        if plan.config.learned_positions:
            pieces = [piece[:plan.config.learned_positions] for piece in pieces]
    else:
        pieces = in_pieces(talks, most, plan.config.learned_positions)
    whole = sum(map(len, talks))
    report["text"] = {"file": str(a.text) if a.text else None, "talks": len(talks), "tokens": whole, "tokens_read": len(pieces) * len(pieces[0])}
    if a.text and whole > (most + 1) * LONG:
        print(f"text      {a.text} holds {whole:,} tokens. At most {most * LONG:,} of them are read, in talks taken evenly from the whole file", flush=True)
    words = read_talks(a.text)
    if missing := lacking(source.languages, [words[n] for n in chosen(talks, most)]):
        print(f"look at   {warning(missing)}", flush=True)
    return pieces


class Rounding:
    """The rounded matrices of the model. With a text they are made once, also when the file is written twice."""

    def __init__(self, a, pieces, layers=None, starts=None):
        self.trial = Trial(pieces if a.rounding == "text" else None) if getattr(a, "auto_output", False) else None
        self.layers, self.starts, self.saved = layers, starts, None
        self.a, self.pieces, self.made = a, pieces, None
        self.timings, self.experts, self.counts, self.eight, self.balance = {}, None, [], frozenset(), None
        self.taken = Counter()
        self.blocks, self.coarse = {}, []  # the layers whose experts needed finer scales, and the experts that still have a large error

    def find_long(self, original, report, clock):
        """The original reads the beginnings of some conversations once, also when the file is written twice."""
        if self.a.bits == 4 and not self.a.spread and not original.config.mixture and "first_round" not in report:
            if layers := list(sensitive_layers(original)):
                self.eight = frozenset(f"{i}.{role}" for i in layers for role in ("gate", "up"))
                report["sensitive_layers"] = layers
                where = ("layer " if len(layers) == 1 else "layers ") + ", ".join(map(str, layers))
                self.a.origin["made_with"] += f" (8-bit gate and up in {where})"
                print(f"8 bits    Kept 8 bits for gate and up in {where} (counting from zero). A large input can change the sign of the hidden state.", flush=True)
        if not self.starts:
            return
        progress.step("looking for very long outputs")
        with ThreadPoolExecutor(self.a.threads) as pool:
            head = self.trial if self.a.rounding == "plain" and len(self.starts[0]) >= 2 else None
            found = long_outputs.find(original, self.starts, pool, progress.part, head=head)
        self.starts, self.eight = None, self.eight.union(found)
        report["long_outputs"] = {name: round(times, 1) for name, times in found.items()}
        print("8 bits    " + long_outputs.in_words(found, original.config), flush=True)
        clock.stop("long outputs")

    def choose_output(self, plan, matrices, pool, report, clock):
        """Settle both tables before the first attention reads the rounded embeddings."""
        if self.trial is None or "output_choice" in report:
            return
        if self.made:
            clock.stop("text rounding")
        print(self.trial.choose(self.a, plan, matrices, pool, report), flush=True)
        if self.made:
            self.made.update(head=matrices["head"], embed=matrices["embed"])
            if matrices["head"].bits == 8:
                self.taken.pop("head", None)
        clock.stop("output choice")

    def plain(self, original, pool):
        """These matrices give their sizes and storage before any numbers are read."""
        weights = original.weights
        if mixture := original.config.mixture:
            self.experts = Tables(mixture, pool, self.a.threads, progress)
            weights = {name: w for name, w in weights.items() if not isinstance(w, Bank)}
            if mixture.inside:
                for layer in original.config.expert_layers:
                    for part in ("gate", "up", "down"):
                        weights.pop(f"{layer}.{part}", None)
        joined = getattr(original.config, "gate_groups", ()) == ("zba",)
        kept, eight = {}, self.eight
        if getattr(original.config, "inkling", False):
            from .inkling_weights import precision
            kept = {name: Kept(w) for name, w in weights.items() if precision(name) == 32}
            weights = {name: w for name, w in weights.items() if name not in kept}
            eight = eight.union(name for name in weights if precision(name) == 8)
        made = dict(rounded(weights, self.a.bits, pool, scales=self.a.scales, table=self.a.table, output=self.a.output_bits,
                            eight=eight, joined_gates=joined, mixture=mixture))
        made.update(kept)
        if self.experts:
            for name, bank in original.weights.items():
                if isinstance(bank, Bank):
                    dense = original.weights.get(name.replace(".expert_", ".")) if mixture.inside else None
                    made.update(self.experts.tables(name, bank, dense))
        return made

    def eight_by_text(self, original, pool):
        """Share one input profile across the experts of a layer, weighted by their routed shares."""
        made = self.plain(original, pool)
        reading = Reading(original, self.pieces, pool, progress.part, threads=self.a.threads, routed=True)
        routed = {"expert_gate": "expert gate up", "expert_up": "expert gate up", "expert_down": "expert down"}
        for layer, group, total in reading:
            energy = total.diagonal().copy()
            for name, weight in original.weights.items():
                prefix, _, role = name.rpartition(".")
                if prefix != ("" if layer is None else str(layer)):
                    continue
                if routed.get(role) == group:
                    for expert in weight.weights:
                        self.experts.energy[expert.name] = energy
                elif name in made and reading.groups.get(role) == group:
                    made[name].energy = energy
        return made

    def on_device(self, original, pool, reader, head_only):
        """None if the tool chose a GPU that is too small. Then the processor reads the text."""
        from .device import TooLittle, convert, memory_failure

        before = origin.reading_words(self.a)
        try:
            made, self.saved = convert(self, original, pool, reader, head_only, progress.part)
            return made
        except (TooLittle, RuntimeError, MemoryError) as why:
            if not memory_failure(why) or not device_choice.processor(self.a, "the GPU has too little free memory."):
                raise
            self.timings.clear()
            self.counts.clear()
            if self.balance:
                from .kv_balance import Balance

                self.balance = Balance(original)
            if self.trial:
                self.trial = Trial(self.pieces)
        if head_only:
            self.a.mixed_device = before[1] + "+cpu"
            self.a.origin["made_with"] += f" (layers on {before[1]}, output on cpu)"
        else:
            origin.read_elsewhere(self.a, before)
        need_room(self.a, original, self.pieces, AT_ONCE, head_only=head_only)

    def matrices(self, original, pool, reader=None):
        if self.made is not None:
            # A second writer has a new pool for the matrices rounded on demand.
            if self.experts:
                self.experts.pool = pool
            for m in self.made.values():
                if isinstance(m, Rounded):
                    m.pool = pool
            return self.made
        if getattr(self.a, "kv_cache", None):
            from .kv_balance import Balance

            self.balance = Balance(original)
        if not self.pieces or self.balance and self.a.rounding == "plain":
            made = self.plain(original, pool)
            if self.balance:
                progress.step("measuring keys and values on sample text")
                self.balance.plain(original, self.pieces, pool, self.a.threads)
            return self.layers.take(original, made) if self.layers else made
        taken = self.layers.take(original, self.plain(original, pool)) if self.layers else None
        if taken and taken["head"] is not None:
            self.made = taken
            return taken
        made, tensors = None, getattr(self.a, "device", "cpu") != "cpu" or getattr(self.a, "torch_cpu", False)
        eight = getattr(self.a, "bits", 4) == 8
        if not eight:
            need_room(self.a, original, self.pieces, 1 if tensors else AT_ONCE, head_only=bool(taken))
        progress.step("the rounding by the inputs")
        try:
            if eight:
                self.made = self.eight_by_text(original, pool)
                return self.made
            if tensors:
                made = self.on_device(original, pool, reader, bool(taken))
            if made is None:
                made = rounded_by_inputs(original, self.pieces, pool, Path(self.a.new).parent, progress.part,
                                         self.a.scales, self.a.table, self.timings, self.a.threads, reader, self.a.output_bits, self.counts, head_only=bool(taken),
                                         eight=self.eight, coarse=self.coarse, blocks=self.blocks, balance=self.balance, taken=self.taken,
                                         capture=self.trial.capture if self.trial else None)
            self.made = taken | made if taken else made
        except MemoryError:
            raise Unusable("There is too little memory for rounding by text. Try fewer threads or --rounding plain.") from None
        except RuntimeError as why:
            if "out of memory" in str(why):
                raise Unusable("The GPU ran out of memory. Close other programs, or repeat the command with --room and fewer GB, or with --device cpu.") from None
            if "new thread" not in str(why):
                raise
            raise Unusable("The system does not allow so many threads. Take fewer with --threads.") from None
        except OSError as why:  # numpy names no reason when a disk is full: "4096 requested and 0 written"
            why = "the disk is full" if "requested and" in str(why) else why
            raise Unusable(f"Text rounding could not read the checkpoint or write temporary files in {Path(self.a.new).parent} ({why}). "
                           "Check the named file or folder, or retry with --rounding plain.") from None
        return self.made
