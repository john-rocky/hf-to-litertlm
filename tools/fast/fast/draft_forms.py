"""Recover the decoder's attention forms from its graphs and saved options."""
import argparse
from dataclasses import replace

from . import origin, precision
from .arguments import form_name
from .check_draft_source import VECTOR_PROMPTS, needs_vectors
from .contract import ATTENTION, PRODUCT
from .embedder import EMBEDDER, FORM, equal
from .errors import Refused
from .plans import Whole
from .rewrite import opened


class Language(Whole):
    compares_rooms = False  # the drafts fix the length of OLD

    def __init__(self, *args, copy=False, **kwargs):
        self.copy = copy
        super().__init__(*args, **kwargs)

    def _open(self, where, switches, before_layers):
        old = opened(where, switches, before_layers, for_check=self.for_check, for_draft=True)
        c = old.config
        self.move_table = c.decode_input == "embeddings" or c.prefill_input == "embeddings" and (self.copy or bool(old.experts))
        self.keep_vectors = self.move_table and bool(c.places or c.input_width or needs_vectors(old.container))
        if self.keep_vectors:
            if self.copy or old.experts:
                raise Refused(VECTOR_PROMPTS)
            # Ask Rewrite for the same lookup and small-scale checks as file --form input.tokens.
            self.asked_for.append(FORM)
        if self.move_table and c.token_lift:
            raise Refused("The replies of OLD read a raised copy of the token table, which draft checks against the separate lookup of the prompts. "
                          "Copy and models with experts would remove that lookup. Use a trained draft model.")
        self.reply_table = old.matrices.get("embed")
        return old

    def _table_fits_16_bits(self):
        """Nobody asked for input.tokens here. The table has to move because of the drafts."""
        if self.move_table and (rows := self._rows_too_small()):
            only = "Copy" if self.copy else "A draft for a model with experts"
            now = (f"{only} needs prompts of token numbers, and this table cannot serve them. Use a trained draft model." if self.copy and not self.old.experts else
                   f"{only} needs a text-only file without such rows." if self.old.experts else
                   f"First run `uv run fast.py file OLD BASE.litertlm --form {FORM}`, then give BASE.litertlm to draft.")
            raise Refused(f"The token table has {rows:,} {'row' if rows == 1 else 'rows'} with nonzero codes and a scale below the GPU rewrite's 2^-14 cutoff. {now}")

    def _kept(self):
        kept, gone = super()._kept()
        if self.move_table and not self.keep_vectors:
            gone.update(s.begin for s in kept if s.model_type == EMBEDDER)
            kept = [s for s in kept if s.begin not in gone]
        return kept, gone

    def _form(self, switches, path, runtime):
        if self.keep_vectors:
            # Recovering the attention of OLD would undo the choices made by file.
            self.recovered = True
            self.low_scores = not {"attention.two_products", "decode:attention.two_products"}.isdisjoint(switches)
            return super()._form([FORM, *switches], path, runtime)
        saved = named_in(origin.graph_words(self.old.container.system)) if not switches else []
        if self.old.experts:
            saved = [s for s in saved if s.rpartition(":")[2] not in ("experts.with_dense", "router.with_gate")]
        chosen = super()._form(switches or saved, path, runtime)
        changes = []
        for place, name in (("prompt", f"prefill_{min(self.old.lengths)}"), ("decode", "decode")):
            for op in self.old.model.signature(name).graph.operators:
                if op.kind == PRODUCT and self.old.config.places and op.inputs[1].shape[2] == 4:  # count picture positions
                    continue
                if op.kind == PRODUCT:
                    form = "two_products"
                elif op.kind == ATTENTION:
                    form = "rows" if place == "decode" and op.inputs[0].shape[2] > 1 else "one_operator"
                else:
                    continue
                if form != chosen[0][place]["attention"]:
                    changes.append(f"{place}:attention.{form}")
                break
        self.recovered = bool(saved or changes)
        # Preserve an explicit choice of two products to protect low scores in verify.
        self.low_scores = not {"attention.two_products", "decode:attention.two_products"}.isdisjoint([*saved, *changes, *(switches or ())])
        form, reasons, table = super()._form([*saved, *changes, *switches], path, runtime) if changes else chosen
        if self.move_table:
            # Let Rewrite prove the lookup, scales and ports with the original input declarations.
            for parts in form.values():
                parts["input"] = "tokens"
            reasons = [reason for reason in reasons if not reason.startswith("input.tokens")]
        return form, reasons, table

    def use_tokens(self, out=None):
        """Switch the draft graphs only after the new token inputs have passed the rewrite proof."""
        old = self.old
        if self.keep_vectors:
            old.config = replace(old.config, decode_input="tokens")
            print("input     Decode and verify now read token IDs (input.tokens). Prompts keep their vectors. The embedder and picture or sound models are unchanged.",
                  file=out, flush=True)
            return
        table, head = old.matrices["embed"], old.matrices["head"]
        if self.reply_table is not None and not equal(table, self.reply_table):
            raise Refused("The prompts and replies use different token tables. They cannot share one table for drafts.")
        self.automatic_table = table if equal(table, head) else None
        if self.automatic_table is not None:
            cost = "The table shares the output matrix and needs no extra table memory."
        elif self.reply_table is not None:
            cost = "The prompts reuse the reply table and need no extra table memory."
        else:
            size = table.shape[0] * table.shape[1] * table.bits // 8
            cost = f"Allow about {size / 2**20:,.2f} MiB of extra GPU memory for the table, plus scales."
        print(f"input     The prompt, decode and verify graphs now read token IDs and look up their vectors. {cost}", file=out, flush=True)
        old.config = replace(old.config, prefill_input="tokens", decode_input="tokens")


def named_in(words):
    """Restore graph options only. The weights already include numerical changes."""
    words, found = words.split(), []
    for word, name in zip(words, words[1:]):
        if word == "--form" and not name.startswith("picture_") and name.rpartition(":")[2] not in {"head.int4", *precision.NOTES}:
            try:
                found.append(form_name(name))
            except argparse.ArgumentTypeError:  # Ignore unrecognized forms.
                pass
    return found
