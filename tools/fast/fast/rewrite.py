"""From a finished file to a faster one with the same weights.

The order is the safety of it: the old graph is read and proved first, then the new graph is written in memory and proved in the
same way, and only then a file is written. Whatever is not understood ends the work before that.
"""
from collections import Counter
from dataclasses import replace

import numpy as np
from google.protobuf.message import DecodeError
from litert_lm_builder.runtime.proto.executor_metadata_pb2 import ExecutorMetadata

from . import accounted, contract, forms, precision, progress
from .container import Container, Source
from .decoder import write_graph
from .embedder import same_numbers, table_of
from .errors import Refused, Unusable
from .fields import Graph as Tables, open_graph
from .graph import WEIGHT
from .inplace import unread_scores
from .lists import each_once
from .old_graph import OUTSIDE, Model
from .operators import PASS
from .pack import ALIGN, JOINED, PAGE, RUN, write_file
from .prove import LIMIT, PASSING
from .read_lm import proof_tokens, prove_model, read, short_sizes
from .report import model_type, other_senses, weights_hash
from .roles import PORT
from .skim import Skim
from .simulate import Stacked
from .stored import StoredMatrix
from .weight_map import by_matrix, whole_map

AXES = {"k": 2, "v": 3}  # along which axis the caches of the new graph grow
ONE_OPERATOR = "attention.one_operator"
PRODUCTS = "attention.two_products"  # hides a slot by itself, whatever the scores are


def stand_in_by_name(weights):
    """The stand-ins for a graph that names its weights, as decoder.write_graph makes it."""

    def stand_in(tensor):
        if not tensor.name.startswith(WEIGHT):
            return None
        name = tensor.name[len(WEIGHT) :]
        layer, _, role = name.rpartition(".")
        parts = [weights(f"{layer}.{n}") for n in JOINED[role]] if role in JOINED else [weights(name)]
        if isinstance(parts[0], np.ndarray):
            return np.concatenate(parts).reshape(tensor.shape)
        return parts[0] if len(parts) == 1 else Stacked([(m, 0, m.shape[0]) for m in parts])

    return stand_in


def prove_graph(graph, config, weights, limit=LIMIT, front=None):
    """Shows that every signature of the graph `graph` (bytes) computes the decoder of `config`. Its constants have 32 bits, so the scale of q has too."""
    source = Source(graph)
    accounted.check(Model(source))
    scale = np.float32(config.q_scale)
    if config.passing_norm:  # the scale sits in a gain, and the gain is what has 32 bits
        scale = np.float32(np.float32(PASS) * scale) / np.float64(PASS)
    config = replace(config, q_scale=float(scale))
    progress.step("comparing the new graph with a plain decoder")
    return prove_model(lambda sizes: Model(source, sizes=sizes), config, weights, stand_in_by_name(weights), limit=limit, front=front)


def kinds(model, signature="decode"):
    """How often each operator stands in a graph. A composite counts as one."""
    return Counter(o.kind for o in model.signature(signature).graph.operators if not o.added)


def without_precision(form):
    """The parts of a form that the graph has; the precision stands in the header."""
    return {place: {part: name for part, name in parts.items() if part != "activations"} for place, parts in form.items()}


def inside(sentence):
    """A sentence as a part of another one: without its point, and with a small letter in front, unless it begins with a name such as WebGPU."""
    first = sentence.split()[0]
    return (sentence[0].lower() + sentence[1:] if first[1:] == first[1:].lower() else sentence).rstrip(".")


def own_axes(data):
    """The section that tells the runtime along which axis each cache grows, made true for the new graph. The runtime takes the smallest size
    on these axes for the longest context (runtime/executor/litert/state.cc in LiteRT-LM): a wrong one would leave the width of a head."""
    try:
        meta = ExecutorMetadata.FromString(bytes(data))
    except DecodeError:
        raise Unusable("the file is damaged: its notes about the caches can not be read") from None
    ports = [(b, PORT.match(b.decode_input_name or b.prefill_input_name)) for b in meta.llm_executor_metadata.state_buffers if b.HasField("sequence_axis")]
    wrong = [(b, AXES[m[1]]) for b, m in ports if m and b.sequence_axis != AXES[m[1]]]
    for b, axis in wrong:
        b.sequence_axis = axis
    return meta.SerializeToString(deterministic=True) if wrong else data


def opened(where):
    """The old file, read and proved. A damaged graph can break the reader at any place, and is no fault of the tool."""
    progress.step("comparing the old graph with a plain decoder")
    try:
        old = read(where)
        old.proved = old.prove()
    except Refused:
        if not str(where).startswith("https://"):
            Container(where).check_hashes()  # a damaged file is no unknown model
        raise
    except (Unusable, MemoryError):
        raise
    except Exception as e:
        raise Unusable(f"{where} is damaged, or of a kind that this tool does not know ({type(e).__name__}: {e})") from e
    return old


class Rewrite:
    """All that is known about a file, and the graph that would take the place of the old one."""

    def __init__(self, where, switches=(), path=None, runtime=None):
        self.path, self.runtime, self.asked_for = path, runtime, list(switches)
        self.old = old = opened(where)
        self.bits = old.matrices["0.o"].bits
        if contract.opened(old.config.cache) % 4:
            raise Refused(f"The cache has {old.config.cache} slots, and a GPU runs the attention as one operator only for a multiple of 4.")
        self.limit = PASSING if old.passes else LIMIT
        self.proved_old = old.proved
        self.form, self.reasons = self._form(switches, path, runtime)
        if self._takes_tokens_now("decode") or self._takes_tokens_now("prompt"):
            if old.front and old.front.reads_vectors:
                raise Refused("Operators in front of the layers read the input `embeddings`, so the graph can not look the vectors up by itself.")
            old.matrices["embed"] = table_of(old.container, old.config)
        try:
            self.graph = write_graph(old.config, self._graph_form(), old.lengths, old.front)
        except ValueError as e:
            raise Refused(f"This tool has no form for the model: {e}") from None
        self.new = Model(Source(self.graph))
        self.notes = self._precision()
        weights, _ = old.stand_ins()
        try:
            self.proved_new = prove_graph(self.graph, old.config, weights, self.limit, old.front)
            self.copied = old.front.compare(self.new, Tables(Source(self.graph), 0, len(self.graph))) if old.front else {}
        except (Refused, Unusable) as e:  # a fault of the writer, and none of the file
            raise Refused(f"The graph that this tool would write for this model does not pass its own proof: {e}") from None
        self.before, self.after = kinds(old.model), kinds(self.new)
        self._same_ports()
        self._same_scales()

    def _form(self, switches, path, runtime):
        stays = path == "cpu" and all(contract.WHOLE_ATTENTION & set(kinds(self.old.model, name)) for name in self.old.model.signature_names)
        if stays:  # and with it the CPU library that the runtime takes for the old file
            switches = [ONE_OPERATOR, *switches]
        try:
            form, reasons = forms.choose(self.old.config, "", self.bits, path, runtime, switches)
        except forms.LedgerError as e:
            raise Unusable(str(e)) from None
        if stays and {parts["attention"] for parts in form.values()} == {"one_operator"}:
            reasons = [text for text in reasons if not text.startswith(f"asked for: {ONE_OPERATOR}")]
            reasons.append(f"{ONE_OPERATOR} for a CPU: every graph of the old file has the attention as one operator, so the new one stays with the CPU library of the old one")
        if self.old.config.given_rotation:
            reasons.append("in this model ordinary operators turn the heads in every form: those that do it on a GPU take a position and theta, and no given cosine and sine")
        return form, reasons

    @property
    def form_before(self):
        """The parts of the old graph by the names of the ledger; None for a part that it writes in no form of the ledger."""
        rows, out = self.old.roles.rows, {}
        for place, name in (("decode", "decode"), ("prompt", f"prefill_{min(self.old.lengths)}")):
            has, signature = kinds(self.old.model, name), self.old.model.signature(name)
            choice = lambda **forms: next((form for form, there in forms.items() if there), None)
            out[place] = {
                "projection": choice(joined=rows["0.q"] is not None),
                "rotation": choice(fused=has["odml.qkv_norm_rope"], operator=has["odml.rope"], written=has["MUL"]),
                "feed_forward": choice(joined=rows["0.gate"] is not None),
                "cache": choice(operator=has["odml.cache_update"]),
                "attention": choice(one_operator=has["odml.sdpa_transposed"], two_products=has["odml.runtime_bmm"]),
            }
            if place == "prompt":
                out[place]["end"] = choice(cache="logits" not in signature.outputs)
        return out

    def _graph_form(self):
        """The parts of the form that the graph has; the precision stands in the header."""
        return without_precision(self.form)

    def _precision(self):
        """The notes of the header that change: 16-bit floats on a GPU, only when somebody asks."""
        if not any("activations" in parts for parts in self.form.values()):
            return {}
        if reason := precision.why_not(self.old.section, Skim(self.new)):
            raise Refused(reason)
        return {precision.NOTE: precision.HALF}

    @property
    def needs_gpu(self):
        """Whether a CPU can not show what changes: the new file is not checked before a GPU has answered with it."""
        return bool(self.notes)

    def facts(self):
        """What is worth knowing about the old file, or about both, in whole sentences."""
        found = [other_senses(self.old.container), precision.fact(self.old.section), self._on_a_cpu()]
        try:
            found.append(unread_scores(Skim(self.old.model)))
        except Refused:  # its prompt graphs end in another way than the edits in place know, and that is no fault here
            pass
        if self.old.front:
            found.append(self.old.front.in_words())
        return [text for text in found if text]

    def _on_a_cpu(self):
        """A sentence when the runtime runs the new file with another library on a CPU than the old one, else None."""
        chooses = forms.version(self.runtime or contract.TWO_LIBRARIES) >= forms.version(contract.TWO_LIBRARIES)
        if not chooses or self.path not in (None, "cpu") or "gemma" in (model_type(self.old.container) or ""):
            return None
        if contract.newer_library(self.old.model) or not contract.newer_library(self.new):
            return None
        text = (
            "On a CPU under Linux, macOS or Android the runtime runs the new file with another library than the old one, because its attention is one "
            "operator now: its speed there is another, and an answer can differ in a word."
        )
        other = self._graph_with([*self.asked_for, PRODUCTS])
        return text if other is None or contract.newer_library(other) else f"{text} --form {PRODUCTS} writes a file that stays with the library of the old one."

    def _takes_tokens_now(self, place):
        """Whether a graph that took vectors is to look up its tokens itself."""
        before = self.old.config.decode_input if place == "decode" else self.old.config.prefill_input
        return before == "embeddings" and self.form[place].get("input") == "tokens"

    def _same_ports(self):
        """The caches and the inputs must stay as they were: the notes in the file, and other graphs, speak of them."""
        for name in self.old.model.signature_names:
            old, new = self.old.model.signature(name), self.new.signature(name)
            asked = self._takes_tokens_now("decode" if name == "decode" else "prompt")
            for port, tensor in old.inputs.items():
                if port == "embeddings" and asked and "tokens" in new.inputs:
                    continue
                other = new.inputs.get(port)
                same = other is not None and other.shape == tensor.shape and (port == "mask" or other.type == tensor.type)
                if not same and port != "param_tensor":
                    raise Refused(f"The new graph would take another {port} than the old one.")

    def _same_scales(self):
        """The new file holds every matrix once, as decode reads it, so the old prompt graphs must read the same numbers in the same way."""
        decode = self.old.model.signature("decode").graph
        stored = {m.at: StoredMatrix(decode, m.tensor) for m in self.old.matrices.values() if m.scale_bits and m.tensor.model is decode.model}
        names = {m.at: n for n, m in self.old.matrices.items()}
        for name in self.old.model.signature_names:
            graph = self.old.model.signature(name).graph
            for tensor in graph.tensors:
                one = stored.get(tensor.place[0]) if tensor.place else None
                if one is not None and tensor is not one.tensor and not same_numbers(one, StoredMatrix(graph, tensor)):
                    raise Refused(f"The graph {name} reads the weight {names[tensor.place[0]]} with other scales than decode, and the new file can hold only one kind.")

    @property
    def is_fast(self):
        """The old graphs have the operators that the new ones would have. Fewer operators are not always faster, so the count decides nothing."""
        return not self.notes and all(kinds(self.old.model, name) == kinds(self.new, name) for name in self.old.model.signature_names)

    def _graph_with(self, switches):
        """The graph in the form with these switches, or None when it is not for this model, this path or this runtime. Nothing is proved, so this takes
        seconds and not minutes."""
        try:
            form, _ = self._form(switches, self.path, self.runtime)
            return Model(Source(write_graph(self.old.config, without_precision(form), self.old.lengths, self.old.front)))
        except (Unusable, ValueError):
            return None

    def looks_like(self, switches):
        """Whether the old graphs have the operators of the form with these switches."""
        graph = self._graph_with(switches)
        return graph is not None and all(kinds(self.old.model, name) == kinds(graph, name) for name in self.old.model.signature_names)

    def slow_parts(self):
        """What costs time in the old graph, in words."""
        old, out = self.before, []
        if self.old.roles.rows["0.q"] is None:
            out.append("q, k and v come from three matrices in every layer")
        if self.old.roles.rows["0.gate"] is None:
            out.append("gate and up come from two")
        if old["DYNAMIC_UPDATE_SLICE"] > self.after["DYNAMIC_UPDATE_SLICE"]:
            out.append("the whole cache is copied for every token")
        fused = "odml.qkv_norm_rope"  # a table of angles leaves neither COS nor odml.rope behind
        written = old["COS"] > self.after["COS"] or old["odml.rope"] > self.after["odml.rope"] or old[fused] < self.after[fused]
        if written and not self.old.config.given_rotation:
            out.append("the heads are turned by operators of their own")
        if old["SOFTMAX"] > self.after["SOFTMAX"]:
            out.append("the attention is written in small steps")
        if old["odml.sdpa_transposed"] > self.after["odml.sdpa_transposed"]:
            out += [inside(text.split(": ", 1)[1].rsplit(" (", 1)[0]) for text in self.reasons if text.startswith("attention.") and "decode" in self._places(text)]
        prompt = f"prefill_{min(self.old.lengths)}"
        if "logits" in self.old.model.signature(prompt).outputs and "logits" not in self.new.signature(prompt).outputs:
            out.append("the prompt computes scores that nobody reads")
        if self.notes:
            out.append("the file asks a GPU for 32-bit floats")
        return out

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
        """The sections that go into the new file as they are: all but the old graph and its weights."""
        own = self.old.section
        gone = {own.begin} | {m.section.begin for m in self.old.matrices.values() if m.section is not None and m.section.model_type == own.model_type}
        return [s for s in self.old.container.sections if s.begin not in gone], gone

    def output_bytes(self):
        """The size of the new file, or a little more."""
        kept, gone = self._kept()
        size = sum(s.end - s.begin for s in kept) + len(self.graph) + PAGE * (len(kept) + 3)
        for m in {m.identity: m for m in self.old.matrices.values()}.values():
            if m.section is None or m.section.begin in gone:
                size += m.shape[0] * m.shape[1] * m.bits // 8 + ALIGN
            if m.scale_bits:  # a row of 8 bits has a zero point of 8 bytes beside its scale
                size += m.shape[0] * (m.shape[1] // m.block * m.scale_bits // 8 if m.block else 12) + ALIGN
        return size

    def write(self, path):
        """Writes the new file and returns its size and hash. The old one is compared with its own hashes first: a damaged file must not get new ones."""
        old, own = self.old, self.old.section
        container = old.container
        self.hashes_checked = container.check_hashes()
        self._no_other_reader()
        kept, gone = self._kept()
        data = lambda s: own_axes(container.data(s)) if s.kind == "ExecutorMetadataProto" else container.data(s)
        sections = [(s.number, {k: v for k, v in s.items.items() if k != "sha256"}, data(s)) for s in kept]
        elsewhere = {}
        for name, m in old.matrices.items():
            if m.section is not None and m.section.begin not in gone:
                if len(m.runs) != 1 or m.runs[0][0]:
                    raise Refused(f"The weight {name} is a part of a matrix of another graph, which this tool can not point to.")
                elsewhere[name] = str(m.section.items["model_type"]), m.at - m.section.begin
        return write_file(
            path,
            self.graph,
            old.matrices,
            sections,
            items={k: v for k, v in own.items.items() if k != "sha256"} | self.notes or None,
            at=sum(s.begin < own.begin for s in kept),
            system=container.system,
            elsewhere=elsewhere,
            describe=lambda model: setattr(model, "description", old.model.table.text(3) or None),
        )

    def compare(self, path):
        """Reads the new file as if it were an old one, and compares every stored number with the old file."""
        new = read(path)
        count = each_once(new.model.table)
        if self.old.front:
            self.old.front.compare(new.model, open_graph(new.container, new.section))
        before, after = weights_hash(self.old.matrices), weights_hash(new.matrices)
        return {"before": before, "after": after, "same": before == after, "lists_in_a_place_of_their_own": count}

    def where(self, path):
        """The map of the weights in both files, for a program that wants to check them by itself."""
        new = read(path)
        return whole_map(self.old.container, new.container, by_matrix(self.old.matrices, new.matrices), self.old.section)

    def own_memory(self):
        """About how much memory `file` takes for itself, without the test: the new graph several times over while it is packed, or the cache of the proofs."""
        c, tokens = self.old.config, proof_tokens(self.old.config, self.old.lengths)
        slots = short_sizes(c, tokens).get(c.cache, c.cache)
        proof = 8 * slots * (8 * c.kv_heads * c.head_dim + 4 * c.heads * tokens)
        inside = self.output_bytes() - sum(m.shape[0] * m.shape[1] * m.bits // 8 for m in self.old.matrices.values())
        return int(3e8 + max(proof, 5 * max(inside, 0)) + 3 * RUN)

    def _no_other_reader(self):
        """The weights change their order, and sometimes the values in the cache too, so no other graph of the file may read them."""
        own = self.old.section
        exchanged = any(self.old.model.signature(name).graph.ports for name in self.old.model.signature_names)
        for s in self.old.container.sections:
            if s.kind == "TFLiteModel" and s is not own:
                other_model = Model(self.old.container.source, s.begin)
                if exchanged and any(port.startswith("kv_cache_") for name in other_model.signature_names for port in other_model.signature(name).inputs):
                    raise Refused(f"Another graph of the file, {s.model_type or 'without a name'}, reads the cache, and the new file would keep the values in another order.")
                for group in other_model.table.tables(8):
                    name, _, other = group.text(0).partition(":")
                    if name == OUTSIDE and (other.lower() or s.model_type) == own.model_type:
                        raise Refused(f"Another graph of the file, {s.model_type or 'without a name'}, reads the weights of the decoder.")
