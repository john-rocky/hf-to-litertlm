"""The rounded matrices for the command `model`: by the numbers alone, by a text, or taken from an older file."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import long_outputs, progress
from .by_inputs import AT_ONCE, need_room, rounded_by_inputs
from .check_template import tokens_of
from .errors import Unusable
from .expert_weights import Bank, Tables
from .languages import lacking, warning
from .quantize import Rounded, rounded
from .template_render import read_template
from .text_inputs import LONG, chosen, in_pieces, most_pieces, read_talks, sample_talks


def text_pieces(a, source, plan, report):
    progress.step("reading the text for rounding")
    talks, most = tokens_of(source.folder, plan.config, read_template(a.template), sample_talks(plan.chat, a.text)), most_pieces(plan.config) if a.text else None
    if a.rounding == "plain":  # only to measure keys and values
        from .kv_balance import sample

        pieces = sample(talks)
    else:
        pieces = in_pieces(talks, most)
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
        self.layers, self.starts, self.saved = layers, starts, None
        self.a, self.pieces, self.made = a, pieces, None
        self.timings, self.experts, self.counts, self.eight, self.balance = {}, None, [], frozenset(), None

    def find_long(self, original, report, clock):
        """The original reads the beginnings of some conversations once, also when the file is written twice."""
        if not self.starts:
            return
        progress.step("looking for very long outputs")
        with ThreadPoolExecutor(self.a.threads) as pool:
            found = long_outputs.find(original, self.starts, pool, progress.part)
        self.starts, self.eight = None, frozenset(found)
        report["long_outputs"] = {name: round(times, 1) for name, times in found.items()}
        print("8 bits    " + long_outputs.in_words(found, original.config), flush=True)
        clock.stop("long outputs")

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
        made = dict(rounded(weights, self.a.bits, pool, scales=self.a.scales, table=self.a.table, output=self.a.output_bits, eight=self.eight))
        if self.experts:
            for name, bank in original.weights.items():
                if isinstance(bank, Bank):
                    dense = original.weights.get(name.replace(".expert_", ".")) if mixture.inside else None
                    made.update(self.experts.tables(name, bank, dense))
        return made

    def matrices(self, original, pool, reader=None):
        if self.made is not None:
            # A second writer has a new pool for the matrices rounded on demand.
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
        tensors = getattr(self.a, "device", "cpu") != "cpu" or getattr(self.a, "torch_cpu", False)
        need_room(self.a, original, self.pieces, 1 if tensors else AT_ONCE, head_only=bool(taken))
        progress.step("the rounding by the inputs")
        try:
            if tensors:
                from .device import convert

                made, self.saved = convert(self, original, pool, reader, bool(taken), progress.part)
            else:
                made = rounded_by_inputs(original, self.pieces, pool, Path(self.a.new).parent, progress.part,
                                         self.a.scales, self.a.table, self.timings, self.a.threads, reader, self.a.output_bits, self.counts, head_only=bool(taken),
                                         eight=self.eight, balance=self.balance)
            self.made = taken | made if taken else made
        except MemoryError:
            raise Unusable("There is too little memory for rounding by text. Try fewer threads or --rounding plain.") from None
        except RuntimeError as why:
            if "new thread" not in str(why):
                raise
            raise Unusable("The system does not allow so many threads. Take fewer with --threads.") from None
        except OSError as why:  # numpy names no reason when a disk is full: "4096 requested and 0 written"
            why = "the disk is full" if "requested and" in str(why) else why
            raise Unusable(f"Text rounding could not read the checkpoint or write temporary files in {Path(self.a.new).parent} ({why}). "
                           "Check the named file or folder, or retry with --rounding plain.") from None
        return self.made
