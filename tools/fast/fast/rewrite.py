"""From a finished file to a faster one with the same weights. Both graphs are proved before a file is written."""
from collections import Counter
from dataclasses import replace
from functools import cached_property
from . import (contract, embedder, empty_places, expert_bias, forms, gate, half_products, lift, linear, linear_counts, mamba, open_length, parallel, precision, progress,
               places, prompt_lengths, recurrent, table_lift)
from .container import Container, Source
from .decoder import stretched_layers, write_graph
from .embedder import equal, for_a_graph, same_scales, table_of
from .given import largest_room, place_holder
from .errors import Refused, Unusable
from .fields import Graph as Tables, open_graph
from .inplace import unread_scores
from .kinds import OtherModel, can_edit
from .lengths import proof_tokens, short_sizes
from .line_ends import LineEnds
from .lists import each_once
from .model_report import matrix_bytes
from .old_graph import OUTSIDE, GraphNotes, Model
from .origin import chose_lengths, named_model, new_graph
from .pack import ALIGN, PAGE, RUN, file_parts, write_sections
from .prove import LIMIT, PASSING
from .prove_new import prove_graph, stand_in_by_name  # noqa: F401
from .read_lm import read
from .report import model_type, other_senses, weights_hash
from .roles import RUNNING, own_axes
from .skim import Skim
from .stop_list import StopList
from .weight_map import by_matrix, no_other_reader, whole_map

ONE_OPERATOR = "attention.one_operator"
PRODUCTS = "attention.two_products"  # hides a slot by itself, whatever the scores are
BLOCK = "linear_attention.block"
COUNTED = prompt_lengths.COUNTED
WITH_BLOCK = f"This model has linear attention: --form {BLOCK} writes its whole decoder anew where it can."
HAS_BLOCK = f"The linear attention of this file is one operator already. To write the other layers anew as well, use --form {BLOCK}, and time both files."


def kinds(model, signature="decode"):
    """How often each operator stands in a graph. A composite counts as one."""
    graph = model.signature(signature).graph
    counts = Counter(o.kind for o in graph.operators if not o.added)
    return linear_counts.original_counts(graph, counts)


def without_precision(form):
    """Leave out the precision note and the choices already in the decoder configuration."""
    return {place: {part: name for part, name in parts.items() if part not in ("activations", "linear_attention", "mamba", "gates", "expert_bias", "logits")} for place, parts in form.items()}


def inside(sentence):
    """A sentence as a part of another one: without its point, and with a small letter in front, unless it begins with a name such as WebGPU."""
    first = sentence.split()[0]
    return (sentence[0].lower() + sentence[1:] if first[1:] == first[1:].lower() else sentence).rstrip(".")


def check_linear(decode, switches):
    """Whether to let the ledger choose the block. Where the operator is already in decode, most of the gain is there too.
    The type of the numbers alone asks for no other graph, and neither do the forms of the experts, which stand beside the attention."""
    switches = [name for name in switches if name.rpartition(":")[2] not in (*precision.NOTES, expert_bias.FORM, *forms.PART_OF, "products.fp16", "gate.one_row", "gate.four_rows")]
    if not any(map(RUNNING.match, decode.inputs)) or any(name.rpartition(":")[2] == BLOCK for name in switches):
        return False
    if not switches and any(o.kind == "custom operator moe" for o in decode.graph.operators):
        return True
    if recurrent.token_blocks(decode):
        return True
    if any(o.kind == linear.NAME for o in decode.graph.operators):
        raise recurrent.ByName(HAS_BLOCK)
    if switches:
        raise recurrent.ByName(WITH_BLOCK)
    return True


def opened(where, switches=None, before_layers=None, *, for_check=False, for_draft=False):
    """The old file, read and proved. A damaged graph can break the reader at any place, and is no fault of the tool."""
    progress.step("reading the old file")
    old = None
    try:
        check = before_layers or check_linear
        old = read(where, None if switches is None else lambda decode: check(decode, switches), for_draft=for_draft)
        if for_check:
            return old
        progress.step("comparing the old graph with a plain decoder")
        old.proved = old.prove()
    except (gate.Fault, OtherModel, Unusable, MemoryError):
        raise
    except Refused as reason:
        if not for_check and not str(where).startswith("https://"):
            progress.step("checking the old file hashes")
            Container(where).check_hashes()  # a damaged file is no unknown model
        if old is not None and old.config.linear_heads and not isinstance(reason, recurrent.SizeError):
            raise recurrent.ProofError(str(reason)) from None
        raise
    except Exception as e:
        raise Unusable(f"{where} is damaged, or of a kind that this tool does not know ({type(e).__name__}: {e})") from e
    return old


class Rewrite:
    """All that is known about a file, and the graph that would take the place of the old one."""

    add_cap = False
    compares_rooms = True  # shows that a graph with an open length fits every room; not where the graph only serves a trial, or gets a fixed length later

    def __init__(self, where, switches=(), path=None, runtime=None, anyway=False, preview=False, *, lengths=None, for_check=False, open_context=False):
        self.for_check, self.open_context = for_check, open_context
        self.preview = preview
        self.requested_lengths = lengths
        self.path, self.runtime, self.asked_for = path, runtime, list(switches)
        self.automatic_block, self.activation_form = False, precision.requested(switches, runtime)
        try:
            self._prepare(where, switches, path, runtime, anyway)
        except (recurrent.SizeError, MemoryError) as why:
            if not self.automatic_block:
                raise
            reason = str(why) if isinstance(why, recurrent.SizeError) else "There was not enough memory to write the whole decoder."
        else:
            return
        del self  # let the partial rewrite go before the edit in place is tried
        raise recurrent.ProofError(reason)

    def _prepare(self, where, switches, path, runtime, anyway):
        def before_layers(decode, names):
            if embedder.FORM in names and lift.already_lifted(decode.graph.model):
                raise Refused("This decoder already has its small scales raised. Start from the file before that change. "
                              f"Run file twice, first --form {embedder.FORM}, then --form {precision.ACCUM}.")
            self.automatic_block = check_linear(decode, names)

        self.old = old = self._open(where, None if anyway or self.requested_lengths else switches, before_layers)
        self.can_edit = can_edit(old.container)
        if self.open_context and old.config.layer_width:
            raise OtherModel("A file with per-layer embeddings keeps its room for prompt and answer.")
        if not self.requested_lengths and (anyway or not prompt_lengths.named(switches)) and chose_lengths(old.container.system):
            self.requested_lengths = old.lengths
        if self.requested_lengths:
            prompt_lengths.check(self.requested_lengths, old.config, old)
        self.graph_notes = GraphNotes(old.model, {"CONVERSION_METADATA"})  # the others are what an exporter noted about its own graph
        progress.step("planning the new graph")
        self.lines = LineEnds(old.container)
        self.stops = StopList(old.container, only=None, lines=self.lines)
        if self.activation_form == precision.ACCUM and precision.plain_half(old.section) and lift.already_lifted(old.model):
            raise Refused("The decoder already has its small scales raised.")
        self.kept = forms.kept_forms(old)
        switches = [*self.kept, *switches]
        self.gpu_only = "products.fp16" in switches or precision.gpu_only(old.section.items.get("backend_constraint"))
        self.half = bool(self.activation_form) or not precision.fact(old.section)
        self.bits = next(old.matrices[k].bits for k in ("0.o", "0.down", "0.expert_down_codes") if k in old.matrices)
        self.biases = expert_bias.rewrite(old, switches, self.activation_form)
        self.rank_warning = old.experts.rank_warning(self.biases) if old.experts else None
        if self.rank_warning and any(s.rpartition(":")[2] == "experts.by_rank" for s in switches):
            raise Refused(f"Cannot use experts.by_rank. {self.rank_warning}")
        self.limit = half_products.LIMIT if "products.fp16" in switches else PASSING if old.passes else LIMIT
        self.proved_old = None if self.for_check else old.proved
        self.form, self.reasons, self.automatic_table = self._form(switches, path, runtime)
        self.default_room = open_length.default_room(old.container, old.config.cache, self.form)
        self.add_cap = self.form["decode"].get("logits") == "softcap" and not old.config.cap
        if self.add_cap:
            old.config = replace(old.config, cap=30.)
            self.reasons.append("logits.softcap changes the scores and can change answers")
        needs_block = self.automatic_block or (old.config.linear_heads and not kinds(old.model)[linear.NAME])
        if needs_block and any(f.get("linear_attention") != "block" for f in self.form.values()):
            raise recurrent.ByName(WITH_BLOCK)
        if not old.config.linear_heads and any("linear_attention" in f for f in self.form.values()):
            raise Refused("linear_attention.block was asked for, and this file has nothing that it could change.")
        if any(parts.get("rotation") == "computed" for parts in self.form.values()) and not self.computes_waves:
            raise Unusable("rotation.computed is for a model whose old graph computes the rotation from frequencies that do not come from one theta, and this one does not")
        if old.front:
            old.front.computed = self.form["decode"]["rotation"] == "computed"
            if old.front.computed != (self.form["prompt"]["rotation"] == "computed"):
                raise Unusable("rotation.computed goes into all graphs of this file at once; ask for it without decode: or prompt: in front of it")
        looks_up = self.takes_tokens_now("decode") or self.takes_tokens_now("prompt")
        measured = False
        if looks_up:
            if old.front and old.front.reads_vectors:
                raise Refused("Operators in front of the layers read the input `embeddings`, so the graph can not look the vectors up by itself.")
            padding = places.width(old.config) - old.config.hidden if old.config.places else 0
            table = self.automatic_table or for_a_graph(table_of(old.container, old.config, padding=padding), old.matrices["head"], self.half)
            old.matrices["embed"] = table
            if not self.activation_form and self.half and table.bits in (4, 8) and any(s.rpartition(":")[2] == embedder.FORM for s in self.asked_for):
                change, reason = table_lift.plan(old.container, table, old.matrices["head"], old.config.embed_scale)
                measured = True
                if change:
                    old.config = replace(old.config, token_lift=change)
                    table.lookup_power = change[0]
                    self.reasons.append(reason)
        if self.requested_lengths:
            self.lengths = self.requested_lengths
            self.reasons = prompt_lengths.explain(self.reasons, self.lengths)
        else:
            self.lengths = prompt_lengths.defaults(old, self.form, self.reasons, COUNTED)
        prompt_lengths.minimum_context(self.lengths, old.room if old.config.layer_width else largest_room(old.config.cache))
        try:
            self.graph = self._write(old.config)
            if self.compares_rooms and contract.opened(old.config.cache) != old.config.cache and not self.for_check:
                self._stays_open()
        except ValueError as e:
            raise Refused(f"This tool has no form for the model: {e}") from None
        self.new = Model(Source(self.graph))
        self.signatures = prompt_lengths.signatures(self.new, self.lengths)
        self.oldest_runtime = contract.oldest_runtime(self.new, cpu=path == "cpu", runtime=runtime)
        if runtime and forms.version(runtime) < forms.version(self.oldest_runtime):
            refusal = recurrent.ProofError if self.automatic_block else Unusable
            raise refusal(
                f"On a GPU the new file would need LiteRT-LM {self.oldest_runtime} or later, not {runtime}: an older one does not take a "
                f"convolution over {old.config.conv_length} tokens as one operator."
            )
        self.oldest_runtime = max(self.oldest_runtime, precision.oldest_runtime(self.activation_form), key=forms.version)
        self.notes = precision.notes_for(old.section, Skim(self.new), self.activation_form, rewrite=path != "cpu") if self.activation_form else {}
        if not self.for_check:
            self._prove_new(old)
        progress.step("checking the graph inputs and scales")
        self.before, self.after = kinds(old.model), kinds(self.new)
        self._same_ports()
        same_scales(self.old)
        if self.open_context:
            self._let_the_app_choose()
        self.lifts = None
        if self.notes and (lift.inspect(old.container, old.section) or looks_up):
            self._prepare_lifts()
        elif looks_up and not precision.fact(old.section) and not measured:
            self._table_fits_16_bits()

    def _write(self, config):
        return write_graph(config, self._graph_form(), self.lengths, self.old.front, self.old.experts)

    def _stays_open(self):
        """An app already chooses the length of OLD. The new graph has sides that OLD had not, such as those of other prompt lengths, and has to fit every length too."""
        copied = open_length.tensors_of(self.graph, self.old.front.operators) if self.old.front else set()
        if found := open_length.fault(self.old.config, self.graph, self._write, copied):
            raise Refused(f"OLD lets the app choose the room, and the released runtime would not open the new graph rightly for every room ({found}). "
                          "Name other prompt lengths with --prompt-lengths, or write the file anew from the original model.")

    def _let_the_app_choose(self):
        """Write the proved graph once more with a place holder for the length of its cache, and prove that one too."""
        old, length = self.old, self.old.config.cache
        if contract.opened(length) != length:
            raise Refused(f"An app can already choose the room with this file. {open_length.room(length, old.lengths)}")
        name = "@".join(filter(None, named_model(old.container.system) or ("MODEL",)))
        command = f"uv run fast.py model {name} NEW.litertlm --bits 8 --context open"
        if length % 256:
            raise Refused(f"--context open needs a cache whose length is a multiple of 256, and this file has room for {length:,} tokens. Run `{command}`.")
        if old.front:
            raise Refused("This file has operators in front of its layers that are copied with the length of the old cache, so --context open cannot change it.")
        progress.step("writing the graph with an open length")
        config = replace(old.config, cache=place_holder(length))
        try:
            config, self.graph = open_length.written(config, self._write, "Leave --context open out")
        except ValueError as e:
            raise Refused(f"This tool has no form with an open length for the model: {e}") from None
        self.default_room = open_length.default_room(old.container, config.cache, self.form)
        prompt_lengths.minimum_context(self.lengths, self.default_room)
        # A place holder leaves room for a few tokens more than OLD had. Without the word of `model` nobody knows whether the model allows them, so they are not offered.
        known = old.container.system.get("open_room") == str(largest_room(config.cache))
        self.open_room = open_length.room(config.cache if known else length, self.lengths)
        if not known and (more := largest_room(config.cache)) > length:
            self.open_room += f" The runtime also takes up to {more:,}, which OLD had no room for. This tool did not check whether the model allows that."
        self.new = Model(Source(self.graph))
        if not self.for_check:
            self._prove_new(old, config)

    def _open(self, where, switches, before_layers):
        return opened(where, switches, before_layers, for_check=self.for_check)

    def _prove_new(self, old, config=None):
        weights, _ = old.stand_ins()
        expert_bias.stand_ins(weights, self.graph, self.biases)
        try:
            self.proved_new = prove_graph(self.graph, config or old.config, weights, self.limit, old.front, rounded=bool(self.notes) or not precision.fact(old.section))
            if old.experts:
                self.routers = old.experts.compare(self.new, Tables(Source(self.graph), 0, len(self.graph)), named=True, short=self.form["decode"].get("steps") == "short", names=self.signatures)
            self.copied = old.front.compare(self.new, Tables(Source(self.graph), 0, len(self.graph)), self.signatures) if old.front else {}
        except (Refused, Unusable) as e:  # a fault of the writer, and none of the file
            refusal = recurrent.ProofError if old.config.linear_heads else Refused
            raise refusal(f"The graph that this tool would write for this model does not pass its own proof: {e}") from None

    def _form(self, switches, path, runtime):
        if self.old.config.mamba_heads and mamba.FORM not in switches and (self.requested_lengths or self.preview and not self.asked_for):
            switches = [*switches, mamba.FORM]
        switches = mamba.switches_for(self.old.config, switches)
        stays = path == "cpu" and all(contract.WHOLE_ATTENTION & set(kinds(self.old.model, name)) for name in self.old.model.signature_names)
        if stays:  # and with it the CPU library that the runtime takes for the old file
            switches = [ONE_OPERATOR, *switches]
        copied = (self.old.front or self.old.experts) and not self.requested_lengths and not prompt_lengths.named(switches)
        without = [prompt_lengths.FORM] if copied else []
        if self.old.config.layer_width:
            without.extend([prompt_lengths.FORM, embedder.FORM])
        if self.rank_warning:
            without.append("experts.by_rank")
        table, input_reason = None, None
        try:
            ledger = forms.load()
            default = any(e["id"] == embedder.FORM and e["status"] == "default" for e in ledger["forms"])
            if default and not any(name.rpartition(":")[2] == embedder.FORM for name in switches):
                inside, table, input_reason = self._default_input
                if not inside:
                    without.append(embedder.FORM)
            c = self.old.config
            if self.old.experts:
                if any(name.rpartition(":")[2] == "experts.with_dense" for name in switches):
                    forms.pack_dense(c, copying=True)
                if c.gated_shared:
                    c = replace(c, gated_shared=tuple(i for i in c.gated_shared if f"{i}.shared_gate" in self.old.matrices))
            form, reasons = forms.choose(c, "", self.bits, path, runtime, switches, ledger=ledger, without=without,
                                          exact_lengths=bool(self.requested_lengths))
        except forms.LedgerError as e:
            refusal = recurrent.ProofError if self.automatic_block and isinstance(e, forms.Unavailable) else Refused if isinstance(e, forms.NotAnew) else Unusable
            raise refusal(str(e)) from None
        if stays and {parts["attention"] for parts in form.values()} == {"one_operator"}:
            reasons = [text for text in reasons if not text.startswith(f"asked for: {ONE_OPERATOR}")]
            reasons.append(f"{ONE_OPERATOR} for a CPU: every graph of the old file has the attention as one operator, so the new one stays with the CPU library of the old one")
        if copied and prompt_lengths.lacking(self.old.lengths, self.old.config.cache):
            what = "routers" if self.old.experts else "operators in front of the layers"
            reasons.append(f"{prompt_lengths.FORM} is left out: {what} are copied from each prompt graph of the old file, so the new one has the same lengths")
        if self.old.config.given_rotation:
            reasons.append("in this model ordinary operators turn the heads in every form: those that do it on a GPU take a position and theta, and no given cosine and sine")
        if input_reason:
            reasons.append(input_reason)
        if self.old.config.mamba_heads:
            mamba.check_form(form, reasons, self.old.config.blocks)
        return form, reasons, table

    @cached_property
    def _default_input(self):
        """Whether the token table goes into decode, the table if decode can share it with the last matrix, and a reason if the decision needs explaining."""
        old = self.old
        if old.config.layer_width or old.config.decode_input != "embeddings":
            return False, None, None
        left_out = f"{embedder.FORM} is left out"
        if self.path == "cpu":
            return False, None, f"{left_out}: its timings are on GPUs"
        if old.front and old.front.reads_vectors:
            return False, None, f"{left_out}: operators in front of the layers read the input `embeddings`"
        try:
            table = for_a_graph(table_of(old.container, old.config), old.matrices["head"], self.half)
            sample = old.container.source.address is not None and table.shape[0] > embedder.SAMPLE_ROWS
            tied = equal(table, old.matrices["head"], sample=sample)
            rows = self._rows_too_small() if self.half else 0
        except (Refused, Unusable) as e:
            return False, None, f"{left_out}: {inside(str(e))}"
        if table.bits not in (4, 8):
            return False, None, f"{left_out}: the token table has {table.bits}-bit numbers. This rewrite moves only INT4 or INT8 token tables into the decoder."
        if rows:
            return False, None, f"{left_out}: a GPU computes the new file in 16 bits, and {rows:,} {'row' if rows == 1 else 'rows'} of the token table would need a scale below 2^-14"
        if not tied:
            mib = table.shape[0] * table.shape[1] * table.bits / 8 / 2**20
            if (share := mib * 2**20 / old.container.source.size) > embedder.LARGEST_SHARE:
                return False, None, f"{left_out}: it would store the token table a second time and make the file {share:.0%} larger. --form {embedder.FORM} puts it in"
            return True, None, (
                f"{embedder.FORM}: the token table and the last matrix differ in numbers, scales or layout, so the GPU holds the table as a matrix of "
                f"its own, about {mib:,.2f} MiB more"
            )
        if sample:
            return True, table, f"{embedder.FORM}: {embedder.SAMPLE_ROWS} rows and all scales match, and one matrix for both depends on all rows being the same"
        return True, table, None

    @property
    def form_before(self):
        rows, out = self.old.roles.rows, {}
        for place, name in (("decode", "decode"), ("prompt", f"prefill_{min(self.old.lengths)}")):
            has, signature = kinds(self.old.model, name), self.old.model.signature(name)
            choice = lambda **forms: next((form for form, there in forms.items() if there), None)
            out[place] = {
                "projection": choice(joined=rows.get(self.old.roles.first + "q") is not None),
                "rotation": choice(fused=has["odml.qkv_norm_rope"], operator=has["odml.rope"], written=has["MUL"]),
                "feed_forward": choice(joined=rows.get("0.gate") is not None),
                "cache": choice(operator=has["odml.cache_update"]),
                "attention": choice(one_operator=has["odml.sdpa_transposed"], two_products=has["odml.runtime_bmm"]),
            }
            out[place].update(n.split(".") for n in self.kept if place == "decode" or n != "steps.short")
            if place == "prompt":
                out[place]["end"] = choice(cache="logits" not in signature.outputs)
                if "prompt" in self.form[place]:
                    out[place]["prompt"] = choice(lengths=self.lengths == self.old.lengths)
        return out

    def _graph_form(self):
        return without_precision(self.form)

    @property
    def needs_gpu(self):
        return bool(self.notes)

    def facts(self):
        mixed = self.old.section.items.get("products") == "fp16"
        note = "products.fp16 runs the large layer products in 16 bits on a GPU and keeps 32-bit activations." if mixed else precision.fact(self.old.section)
        open_note = self.open_room if self.open_context else None
        found = [open_note, other_senses(self.old.container), note, None if self.gpu_only else self._on_a_cpu() or self._slower_somewhere(), empty_places.unnamed(self.old.container, self.old.decode)]
        if self.old.config.mamba_heads and mamba.prefix_mask(self.old.decode, self.old.config):
            found.append("The old decode reads up to the live end in param_tensor and ignores the mask. The new decode obeys the mask.")
        if self.old.config.token_lift and not self.takes_tokens_now("decode"):
            power, fold = self.old.config.token_lift
            extra = " together with the embedding factor" if fold else ""
            found.append(f"The decoder raises the token scales by 2^{power} and multiplies by 2^-{power} after lookup{extra}.")
        try:
            found.append(unread_scores(Skim(self.old.model)))
        except Refused:  # its prompt graphs end in another way than the edits in place know, and that is no fault here
            pass
        if self.notes:
            found.append(lift.fact(self.lifts.rows if self.lifts else 0))
        if self.activation_form == precision.ACCUM:
            found.append(precision.what(self.old.section, self.activation_form))
        if self.old.front:
            found.append(self.old.front.in_words())
        if self.old.experts and not self.for_check:
            count = len(self.old.config.expert_layers)
            found.append(f"The graph keeps the expert weights of {count} layers." if self.routers else f"The expert tables stay inside the graph in {count} layers.")
        return [text for text in found if text]

    def _on_a_cpu(self):
        chooses = forms.version(self.runtime or contract.TWO_LIBRARIES) >= forms.version(contract.TWO_LIBRARIES)
        if not chooses or self.path not in (None, "cpu") or "gemma" in (model_type(self.old.container) or ""):
            return None
        if contract.newer_library(self.old.model) or not contract.newer_library(self.new):
            return None
        text = (
            "On a CPU under Linux, macOS or Android the runtime runs the new file with another library than the old one, because its attention is one "
            f"operator now. There a token costs more as the chat grows; with the old file each one costs as much as {self._full_cache()}, also in a short "
            "chat. On an Arm processor, as in phones, the new file can still write its replies slower, so time both there. An answer can differ in a word."
        )
        other = self._graph_with([*self.asked_for, PRODUCTS])
        return text if other is None or contract.newer_library(other) else f"{text} --form {PRODUCTS} writes a file that stays with the library of the old one."

    def _full_cache(self):
        """The length that the older library computes for every token, in words."""
        cache = self.old.config.cache
        return f"a full cache of {cache:,} tokens" if contract.opened(cache) == cache else "a full cache of the length that you open it with"

    def takes_tokens_now(self, place):
        """Whether a graph that took vectors is to look up its tokens itself."""
        before = self.old.config.decode_input if place == "decode" else self.old.config.prefill_input
        return before == "embeddings" and self.form[place].get("input") == "tokens"

    def _rows_too_small(self):
        """Count token-table rows with a scale below 2^-14 in a block with nonzero codes."""
        c = self.old.container
        return sum(lift.Lifts(open_graph(c, s)).rows for s in c.sections if s.kind == "TFLiteModel" and s.model_type == embedder.EMBEDDER)

    def _table_fits_16_bits(self):
        """The runtime looks words up on the processor, in 32 bits. Inside this graph a GPU does it in 16, where the file does not ask for 32."""
        if rows := self._rows_too_small():
            raise Refused(
                f"The token table has {rows:,} {'row' if rows == 1 else 'rows'} with nonzero codes and a scale below the GPU rewrite's 2^-14 cutoff. "
                f"Omit --form {embedder.FORM} to keep the separate token lookup."
            )

    def _same_ports(self):
        """The caches and the inputs must stay as they were: the notes in the file, and other graphs, speak of them."""
        for before, after in prompt_lengths.pairs(self.old.lengths, self.lengths):
            old, new = self.old.model.signature(before), self.new.signature(after)
            asked = self.takes_tokens_now("decode" if before == "decode" else "prompt")
            for port, tensor in old.inputs.items():
                if port == "embeddings" and asked and "tokens" in new.inputs:
                    continue
                other = new.inputs.get(port)
                shape = prompt_lengths.resized(port, tensor.shape, before, after)
                same = other is not None and other.shape == shape and (port == "mask" or other.type == tensor.type)
                if port.startswith(("kv_cache_c_", "kv_cache_lc_")) and other is not None:
                    same = other.type == tensor.type and other.shape in (tensor.shape, (1, tensor.shape[2], tensor.shape[1]))
                if self.old.config.mamba_heads and port.startswith(("kv_cache_mc_", "kv_cache_mr_")):
                    continue  # both layouts were checked in mamba.ports
                if not same and port != "param_tensor":
                    raise Refused(f"The new graph would take another {port} than the old one.")

    @property
    def is_fast(self):
        """Nothing would change: the old graphs have all that the new ones would have, and their length stays as it is."""
        return not self.open_context and self.has_the_form

    @property
    def has_the_form(self):
        """The old graphs have the input port and the operators that the new ones would have, and the same notes."""
        if self.automatic_table is not None or self.notes or set(self.old.lengths) - set(self.lengths):
            return self.automatic_table is None and not self.notes and self.looks_like([*self.kept, *self.asked_for])
        return all(kinds(self.old.model, name) == kinds(self.new, name) for name in self.old.model.signature_names)

    @property
    def stays(self):
        """Nothing is left to do: the old graphs are fast, and none is added."""
        if not self.can_edit and (self.lines.section or self.stops.section):
            return False
        return not self.open_context and not self.biases and self.lengths == self.old.lengths and self.is_fast and not any(m.block and m.block == m.shape[1] for m in self.old.matrices.values())

    def _slower_somewhere(self):
        kind = model_type(self.old.container)
        return contract.slower_somewhere(self.path, self.runtime, self.form, kind, lambda: self._graph_with(self.asked_for, path=None))

    def _graph_with(self, switches, **other):
        """Build the graph with these switches without running the proof."""
        try:
            form, _, _ = self._form(switches, other.get("path", self.path), self.runtime)
            return Model(Source(write_graph(self.old.config, without_precision(form), self.old.lengths, self.old.front, self.old.experts)))
        except (Unusable, ValueError):
            return None

    def looks_like(self, switches):
        """Whether the old graphs have the operators of the form with these switches."""
        graph = self._graph_with(switches)
        return graph is not None and all(kinds(self.old.model, name) == kinds(graph, name) for name in self.old.model.signature_names)

    def slow_parts(self):
        """What costs time in the old graph, in words."""
        old, out = self.before, []
        if self.old.roles.rows.get(self.old.roles.first + "q", False) is None:
            where = "each layer that writes a cache" if self.old.config.layer_width else "every attention layer"
            out.append(f"q, k and v come from three matrices in {where}")
        if self.old.roles.rows.get("0.gate", False) is None and self.form["decode"].get("feed_forward") == "joined":
            out.append("gate and up come from two")
        if old["DYNAMIC_UPDATE_SLICE"] > self.after["DYNAMIC_UPDATE_SLICE"]:
            out.append("the whole cache is copied for every token")
        fused = "odml.qkv_norm_rope"  # a table of angles leaves neither COS nor odml.rope behind
        written = old["COS"] > self.after["COS"] or old["odml.rope"] > self.after["odml.rope"] or old[fused] < self.after[fused]
        if written and not self.old.config.given_rotation and not (self.old.config.mamba_heads and self.old.config.unrotated):
            out.append("the heads are turned by operators of their own")
        if old["SOFTMAX"] > self.after["SOFTMAX"]:
            out.append("the attention is written in small steps")
        if old["odml.sdpa_transposed"] > self.after["odml.sdpa_transposed"]:
            out += [inside(text.split(": ", 1)[1].rsplit(" (", 1)[0]) for text in self.reasons if text.startswith("attention.") and "decode" in self._places(text)]
        prompt = f"prefill_{min(self.old.lengths)}"
        if "logits" in self.old.model.signature(prompt).outputs and "logits" not in self.new.signature(f"prefill_{min(self.lengths)}").outputs:
            out.append("the prompt computes scores that nobody reads")
        added = [n for n in self.lengths if n not in self.old.lengths]
        if any(n < min(self.old.lengths) for n in added):
            out.append("a short question computes all places of a longer prompt graph")
        if any(min(self.old.lengths) < n < max(self.old.lengths) for n in added):
            out.append("a prompt between two lengths of its graphs takes several calls")
        if any(n > max(self.old.lengths) for n in added):
            out.append("a long prompt takes many calls")
        if self.notes and precision.fact(self.old.section):
            out.append("the file asks a GPU for 32-bit floats")
        return out

    @property
    def computes_waves(self):
        """Whether the old graph makes cosine and sine of a stretched rotation, or of one with other positions, with ordinary operators and not from a table."""
        return kinds(self.old.model)["COS"] > 0 and bool(stretched_layers(self.old.config))

    @property
    def rounds_positions(self):
        """Whether the old graph makes cosine and sine from its angles with ordinary operators, and the new one does not. A GPU that computes in
        16 bits then holds an angle in 16 bits: in steps of 1/8 from 128 on, of 1 from 1,024 on, and behind 2,048 the position is rounded, too."""
        return self.before["COS"] > 0 and self.after["COS"] == 0 and self.old.config.cache > 2049 and not self.old.in_pieces

    def _places(self, reason):
        """Where the form that a line of reason speaks of is used."""
        part, name = reason.split(":", 1)[0].split(".")
        return [place for place, parts in self.form.items() if parts.get(part) == name]

    # The new file

    def _kept(self):
        """The sections other than the old graph and its weights."""
        own = self.old.section
        gone = {own.begin} | {m.section.begin for m in self.old.matrices.values() if m.section is not None and m.section.model_type == own.model_type}
        return [s for s in self.old.container.sections if s.begin not in gone], gone

    @property
    def activation_note(self):
        """What the new file asks a GPU for."""
        return "fp32" if self.old.config.mamba_heads or self.old.config.alibi else (self.notes or self.old.section.items).get(precision.NOTE)

    def output_bytes(self):
        """The size of the new file, or a little more."""
        if self.lifts:
            return PAGE + sum(PAGE + (self.lifts.size if kind == "TFLiteModel" else sum(map(len, pieces()))) for kind, _, pieces in self.parts)
        kept, gone = self._kept()
        size = self.lines.growth + sum(s.end - s.begin for s in kept) + len(self.graph) + PAGE * (len(kept) + 3)
        c = self.old.config
        if c.linear_heads:
            size += len(c.conv_layers) * (4 * (c.linear_heads + (c.channels if c.conv_length == 5 else 0)) + ALIGN)
        return size + matrix_bytes(self.old.matrices, self.form["decode"].get("gate") == "four_rows", gone, self.automatic_table)

    schedule = None

    def write(self, path, origin={}):
        """Writes the new file and returns its size and hash. The old one is compared with its own hashes first: a damaged file must not get new ones."""
        old, container = self.old, self.old.container
        if self.for_check:
            raise Refused("The graph has not been proved.")
        progress.step("checking the old file hashes")
        self.hashes_checked = container.check_hashes()
        self._no_other_reader()
        if self.automatic_table is not None:
            progress.step("comparing the token table and output matrix")
            if not equal(self.automatic_table, old.matrices["head"]):
                raise Unusable("The token table and the last matrix differ in a full comparison, so run file on a local copy to choose the form again.")
        progress.step("writing the new file")
        parts = self.parts if self.lifts else self._parts()
        if self.stops.section:
            parts = self.stops.parts(parts, self.oldest_runtime)
        return write_sections(path, self.schedule.sections(parts) if self.schedule else parts, new_graph(container.system, origin))

    def _parts(self):
        old, own, container = self.old, self.old.section, self.old.container
        kept, gone = self._kept()
        data = lambda s: own_axes(container.data(s)) if s.kind == "ExecutorMetadataProto" else self.lines.data(s)
        sections = [(s.number, {k: v for k, v in s.items.items() if k != "sha256"}, data(s)) for s in kept]
        if old.config.mamba_heads and not any(s.kind == "ExecutorMetadataProto" for s in kept):
            # LiteRT-LM cannot infer the convolution and recurrent states from the attention cache names.
            from .metadata import caches

            sections.append(("ExecutorMetadataProto", {}, caches(old.config).SerializeToString()))
        elsewhere, matrices = {}, old.matrices | self.biases
        for name, m in old.matrices.items():
            if name == "embed" and self.automatic_table is not None:
                matrices[name] = old.matrices["head"]
            elif name not in self.biases and m.section is not None and m.section.begin not in gone:
                if len(m.runs) != 1 or m.runs[0][0]:
                    raise Refused(f"The weight {name} is a part of a matrix of another graph, which this tool can not point to.")
                if name == "embed" and equal(m, old.matrices["head"]):  # a GPU keeps one copy for each number of a buffer, so this one costs it nothing
                    matrices[name] = old.matrices["head"]
                else:
                    elsewhere[name] = str(m.section.items["model_type"]), m.at - m.section.begin
        if matrices.get("embed") is matrices.get("head") and "head" in elsewhere:
            elsewhere["embed"] = elsewhere["head"]
        return file_parts(
            self.graph,
            matrices,
            sections,
            items={k: v for k, v in own.items.items() if k != "sha256"} | ({precision.NOTE: note} if (note := self.activation_note) else {})
            | (dict(final_logit_softcapping="30") if self.add_cap else {})
            | (dict(products="fp16", backend_constraint="gpu") if self.form["decode"].get("products") == "fp16" else {}) or None,
            at=sum(s.begin < own.begin for s in kept),
            elsewhere=elsewhere,
            describe=self.graph_notes,
            weight_notes=next((s.items for s in container.sections if s.begin in gone and s.kind == "TFLiteWeights"), None),
            runtime=self.oldest_runtime,
        )

    def _prepare_lifts(self):
        parts = self.parts = self._parts()
        weights = {}
        for kind, notes, pieces in parts:
            if kind == "TFLiteWeights":
                weights[OUTSIDE] = list(pieces())
        for s in self.old.container.sections:
            if s.kind == "TFLiteWeights" and s.model_type != self.old.section.model_type:
                weights[f"{OUTSIDE}:{s.items['model_type']}"] = [self.old.container.data(s)]
        for i, (kind, notes, pieces) in enumerate(parts):
            if kind == "TFLiteModel":
                data = list(pieces())
                self.plain = lift.assembled(data, weights)
                plan = lift.Lifts(self.plain)
                self.after.update(plan.count("decode"))
                if plan.rows:
                    self.lifts = plan
                    parts[i] = kind, notes, plan.write

    def compare(self, path):
        if self.stops.section:
            self.stops.check(Container(path), self.oldest_runtime)
        if self.lifts or self.activation_form == precision.ACCUM:
            from .inplace import find_decoder

            new, expected = Container(path), self.notes[precision.NOTE]
            section = find_decoder(new)
            if section.items.get(precision.NOTE) != expected:
                what = "16-bit floats" if self.activation_form == precision.FORM else expected
                raise Refused(f"The new decoder does not ask for {what}.")
        if self.lifts:
            from .check_lift import Restored
            from .check_inplace import compare_graphs

            if self.old.config.layer_width:
                from .layer_inputs import check_metadata

                check_metadata(new, self.old.config, self.lengths)
            graph = open_graph(new, section)
            count = each_once(graph.places.table)
            if self.schedule:
                self.schedule.original_order(graph)
            proof = compare_graphs(self.plain, Restored(graph).tables(), {})
            return {"same": True, "lifted": True, "lists_in_a_place_of_their_own": count} | proof
        new = read(path)
        prompt_lengths.signatures(new.model, self.lengths)
        if self.old.config.layer_width:
            def groups(model, name):
                # Follow each slice through the gate and projection to its norm. Order can exchange the factors.
                ops = model.signature(name).graph.operators
                slices = {o.outputs[0]: tuple(t and t.index for t in o.inputs) for o in ops if o.kind == "SLICE"}
                gates = {o.outputs[0]: (slices[t], o.inputs[1 - i].index) for o in ops if o.kind == "MUL" and all(o.inputs)
                         for i, t in enumerate(o.inputs) if t in slices}
                projections = {o.outputs[0].index: gates[o.inputs[0]] for o in ops if o.kind == "FULLY_CONNECTED" and o.inputs[0] in gates}
                norms = {o.outputs[0].index: o.inputs[0].index for o in ops if o.kind == "odml.rms_norm" and o.inputs[0].index in projections}
                return projections, norms

            for name in self.signatures:
                if groups(new.model, name) != groups(self.new, name):
                    raise Refused(f"The layers of {name} do not read the slices that were proved.")
            if new.config.cap != self.old.config.cap or new.config.factors != self.old.config.factors:
                raise Refused("The layer scalars or the soft cap changed.")
            if any(not equal(a, b) for a, b in zip(self.old.tables, new.tables, strict=True)):
                raise Refused("The embedding tables changed.")
        if new.config.token_lift != self.old.config.token_lift:
            raise Refused("The new decoder did not keep the proved token lookup factor.")
        packed, graph = new.model, None
        if self.schedule and self.schedule.before is not None:
            graph = open_graph(new.container, new.section)
            self.schedule.original_order(graph)
            packed = Model(Source(graph.tables), sections=new.model.sections)
        packed.check_constants(self.new)
        count = each_once(new.model.table)
        if self.old.front:
            self.old.front.compare(packed, graph or open_graph(new.container, new.section), self.signatures)
        if self.old.experts:
            self.old.experts.compare(new.model, new.experts.tables, proven=self.routers, names=self.signatures)
        before, after = weights_hash(self.old.matrices | self.biases), weights_hash(new.matrices)
        return {"before": before, "after": after, "same": before == after, "centred_biases": len(self.biases), "lists_in_a_place_of_their_own": count}

    def where(self, path):
        """The map of the weights in both files, for a program that wants to check them by itself."""
        if self.lifts:
            from .inplace import find_decoder
            from .weight_map import by_content, opened

            new = Container(path)
            entries = by_content(self.old.model, opened(new, find_decoder(new)))
            return whole_map(self.old.container, new, entries, self.old.section)
        new = read(path)
        return whole_map(self.old.container, new.container, by_matrix(self.old.matrices, new.matrices), self.old.section)

    def own_memory(self):
        """About how much memory `file` takes for itself, without the test: the new graph several times over while it is packed, or the cache of the proofs."""
        c, tokens = self.old.config, proof_tokens(self.old.config, self.lengths)
        slots = short_sizes(c, tokens).get(c.cache, c.cache)
        proof = 8 * slots * (8 * c.kv_heads * c.head_dim + 4 * max(c.heads_per_layer or (c.heads,)) * tokens)
        if c.linear_heads:  # each worker of the proof holds the arrays of a prompt graph of its own
            longest = max(*self.lengths, *self.old.lengths)
            proof = max(proof, parallel.memory(c, longest) * max(1, parallel.workers(c, longest) - 1))
        inside = self.output_bytes() - sum(m.shape[0] * m.shape[1] * m.bits // 8 for m in self.old.matrices.values())
        return int(3e8 + max(proof, 5 * max(inside, 0)) + 3 * RUN)

    def _no_other_reader(self):
        kept, gone = self._kept()
        no_other_reader(self.old, kept, gone)
