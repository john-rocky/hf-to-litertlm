"""Reads a finished .litertlm file: the Config of its decoder, and a Matrix for every weight.

    old = read(path)            or an https address; only the graph is read
    old.prove()                 raises Refused where the Config does not describe what the graph computes

Sizes come from the shapes, scales and frequencies from the constants on the way of the numbers, and all layers must agree. Nothing
is guessed: what is found is compared with a plain decoder, number by number (prove.py), before anything is written.
"""
import math
from dataclasses import replace

import numpy as np

from . import accounted, convolutions, linear_counts, mamba, parallel, recurrent, spread
from .attributes import compare
from .container import Container
from .errors import Refused
from .experts import Experts, branches
from .fields import open_graph
from .flow import Flow
from .front import Front, vectors_between
from .kinds import check_notes, check_ports, check_signatures, compiled, no_decoder, section_names
from .layers import SLOT_COMPARISONS, Layer, alike
from .lengths import SHORT, NotAlike, Unsure, free, holds_numbers, rename, short_cache, short_sizes
from .old_graph import OUTSIDE, Model
from .padded import prove_padded
from .prove import LIMIT, PASSING, References, Weights, prove
from .record import Config, ExpertConfig, ExpertLinearConfig, LinearConfig, MambaConfig, MixedConfig, expected
from .roles import Roles, hidden_values
from .rotation import in_config, in_pieces
from .simulate import Stacked
from .stored import StoredFilter, StoredMatrix, StoredRow
from .tables import loses_length, table_of, with_tables  # noqa: F401

ROWS = ("norm", "qn", "kn", "_bias", ".rate", ".a_log", ".filter", ".z_gain", ".skip")  # weights that are one row of 32-bit numbers
FAR = (1 << 17) - 1  # a position near the end of the longest contexts


class OldFile:
    """What a finished file holds. `config` and `matrices` are in the terms of record.py."""

    def __init__(self, where, before_layers=None):
        self.container = Container(where)
        self.section, self.model = self._decoder()
        self.decode = self.model.signature("decode")
        check_ports(self.decode)
        if before_layers:
            before_layers(self.decode)
        self.lengths = check_signatures(self.model.signature_names)
        for tokens in self.lengths:
            check_ports(self.model.signature(f"prefill_{tokens}"))
        self.counted = {}
        for name in self.model.signature_names:
            call = self.model.signature(name)
            if found := linear_counts.layers(call):
                self.counted[name] = found
                call.graph.counted = found
                linear_counts.share_products(call.graph, found)
        if "nemotron_h" in self.section.items:
            from .nemotron_file import load

            load(self)
            return
        branches(self.decode)
        self.roles = Roles(Flow(self.decode))
        self.matrices = self._matrices()
        if self.roles.conv and not self.roles.linear and not self.roles.mamba:
            self.length, filters = convolutions.weights(self.model, self.roles, self.matrices["head"].shape[1])
            self.matrices.update(filters)
        self.config = self._config()
        c = self.config
        self.biases = mamba.constants(self.model, c) if c.mamba_heads else recurrent.constants(self.model, c) if c.linear_heads else {}
        self.experts = None
        if c.expert_layers:
            self.experts = Experts(self.model, open_graph(self.container, self.section), c)
            self.matrices.update(self.experts.matrices)
        has_front = c.input_width or c.given_rotation or c.vectors_between
        self.front = Front(self.model, lambda: open_graph(self.container, self.section), c) if has_front else None

    def _decoder(self):
        found, all_sections = [], self.container.sections
        for s in all_sections:
            if s.kind == "TFLiteModel":
                model = Model(self.container.source, s.begin, lambda group, own=s: self._weights(group, own))
                if "decode" in model.signature_names or s.model_type.endswith("prefill_decode"):
                    if refusal := compiled(model):
                        raise refusal
                if "decode" in model.signature_names:
                    found.append((s, model))
        if not found:
            raise no_decoder(all_sections)
        if all(s.model_type and not s.model_type.endswith("prefill_decode") for s, _ in found):  # the runtime goes by this name; a section without one is the decoder
            raise no_decoder(all_sections)
        check_notes(all_sections)
        if len(found) > 1:
            raise Refused(f"The file has {len(found)} decoders ({section_names([s for s, _ in found])}); this tool takes files with one.")
        if (kind := found[0][0].items.get("model_spread", spread.KIND)) != spread.KIND:
            raise Refused(f"The hidden state of this file was spread in a way that this tool does not know ({kind}).")
        return found[0]

    def _weights(self, group, own):
        name, _, other = group.partition(":")
        return self.container.weights_of(other.lower() or own.model_type) if name == OUTSIDE else None

    def _stored(self, name, value, runs=None):
        kind = StoredRow if name.endswith(ROWS) or name.startswith("signs_") else StoredMatrix
        tensor = self.roles.flow.tensors[value]
        if name.endswith(".filter") and tensor.type == "INT8":
            return StoredFilter(self.decode.graph, tensor)
        if name.endswith(".filter") and tensor.shape[1:3] == (5, 1):
            if np.any(tensor.values()[0, 0]):
                raise Refused("The first row of the extended filter must be zero.")
            runs = [(tensor.shape[-1], 4 * tensor.shape[-1])]
        return kind(self.decode.graph, tensor, runs)

    def _matrices(self):
        return {name: self._stored(name, value, self.roles.rows[name]) for name, value in self.roles.tensors.items()}

    def _config(self):
        roles, m, tables = self.roles, self.matrices, {}
        layers = [Layer(roles, i, tables) for i in roles.attentions]
        rotated = [x for x in layers if x.rotations]
        if not rotated and not roles.mamba:
            raise Refused("The heads are not turned by their positions; this tool takes models with rotary positions.")
        unrotated = [x for x in layers if not x.rotations]
        shared = {
            field: alike(some, field, words)
            for some, field, words in (
                (rotated or layers, "q_scale", "scales its attention in another way"),
                (rotated or layers, "given", "gets the cosine and sine of its rotation in another way"),
                (layers, "epsilon", "has another epsilon in its norms"),
                (layers, "norm_groups", "has norms of another width"),
                (layers, "centered", "has norms of another kind"),
                (rotated or layers, "qk_norm", "has its norms on q and k in another place"),
            )
        }
        if unrotated:
            shared["unrotated"] = tuple(x.layer for x in unrotated)
            scale = alike(unrotated, "q_scale", "scales its attention in another way")
            shared["unrotated_q_scale"] = 0.0 if scale == shared["q_scale"] else scale
        self.passes, d = any(x.passes for x in layers), roles.head_dim
        self.in_pieces = any(in_pieces(roles.flow, x._angles) for x in rotated)
        shared |= {"theta": 10000.0, "given_rotation": True} if shared.pop("given") else in_config(rotated, d) if rotated else {"theta": 10000.0}
        windows = {x.window for x in layers} - {0}
        if len(windows) > 1:
            raise Refused("Some layers see a longer window of the last tokens than others, which this tool does not write.")
        hidden, vocab = m["head"].shape[1], m["head"].shape[0]
        width = self.decode.inputs["embeddings"].shape[-1] if "embeddings" in self.decode.inputs else hidden
        self.is_wide = width != hidden
        specific = {}
        if roles.mamba:
            options, specific = mamba.config(roles, hidden)
            shared.update(options)
        if roles.linear:
            shared |= recurrent.dimensions(roles)
            shared["gate_groups"] = recurrent.groups(roles.conv, m)
            specific = recurrent.shapes(roles, shared, hidden)
        ffn = next((v.shape[1] for n, v in m.items() if n.endswith(".down")), None)
        if roles.experts:
            shared.update(expert_layers=tuple(roles.experts), shared_layers=tuple(roles.shared), channel_gates=roles.first + "channel_gate" in m)
            if roles.shared:
                shared["gated_shared"] = tuple(i for i, gate in roles.shared.items() if gate)
                shared["shared_width"] = m[f"{min(roles.shared)}.down"].shape[1]
                ffn = next((m[f"{i}.down"].shape[1] for i in range(roles.layers) if i not in roles.experts), ffn)
            ffn = ffn or roles.mixtures[0].operator.attributes["hidden_dim"]
        widths = {str(i): shared["shared_width"] for i in roles.shared}
        for name, x in m.items():
            size = widths.get(name.partition(".")[0], ffn)
            want = expected(name.split(".")[-1], hidden, roles, m[roles.first + "o"].shape[1], size, vocab, shared["qk_norm"])
            if name == "basis":
                want = (shared["basis"],) * 2
            elif name.startswith("signs_"):
                want = (1, int(name.split("_")[1]))
            elif name in specific:
                want = specific[name]
            elif name.endswith(".filter"):
                want = (1, self.length * hidden)
            elif not roles.mamba and name in {f"{i}.o" for i in roles.conv}:
                want = (hidden, hidden)
            if x.shape != want:
                raise Refused(f"The weight {name} has the size {list(x.shape)} where {list(want)} was expected; the layers are not all alike.")
        tables = bool(rotated) and not shared.get("given_rotation") and self._rotation_tables(rotated)
        if roles.linear:
            shared["conv_layers"] = roles.conv
        elif roles.conv and not roles.mamba:
            shared |= dict(conv_layers=roles.conv, conv_length=self.length, extra_norms=roles.extra_norms)
            shared["position_window"] = any(x.window and roles.flow.inputs["mask"] not in roles.flow.backward(x.mask)[2] for x in layers)
        kind = MambaConfig if roles.mamba else LinearConfig if roles.linear else MixedConfig if roles.conv else Config
        if roles.experts:
            kind = ExpertLinearConfig if roles.linear else ExpertConfig
        return kind(
            layers=roles.layers,
            hidden=hidden,
            heads=m[roles.first + "o"].shape[1] // d,
            kv_heads=roles.kv_heads,
            head_dim=d,
            ffn=ffn,
            vocab=vocab,
            cache=roles.cache,
            norm_eps=shared.pop("epsilon"),
            qkv_bias=roles.first + "q_bias" in m,
            head_gates=roles.first + "head_gate" in m,
            window=max(windows, default=0),
            window_layers=tuple(x.layer for x in layers if x.window),
            activation=roles.activation,
            norms_behind=roles.norms_behind,
            side_by_side=roles.side_by_side,
            centered_norms=shared.pop("centered"),
            norms_between=roles.norms_between,
            back=roles.back,
            mean_by_sum=layers[0].by_sum,
            passing_norm=self.passes,
            tables=tables,
            exact_angles=not tables and any(x.exact_angles for x in rotated if x.frequencies == shared.get("frequencies")),
            input_width=width if self.is_wide else 0,
            vectors_between=tuple(sorted(vectors_between(roles.flow))),
            **shared,
            **self._scales(),
            **self._ways(shared["theta"]),
        )

    def _rotation_tables(self, rotated):
        """Whether all layers look up cosine and sine in two tables of the kind that the new graph can use again. They become weights."""
        tensors = self.roles.flow.tensors
        places = {tuple(tensors[y].place[0] for y in x.tables.sources) if x.tables else () for x in rotated}
        sources = rotated[0].tables.sources if len(places) == 1 and rotated[0].tables else ()
        if len(set(sources)) != 2 or any(tensors[y].shape != (self.roles.cache, self.roles.head_dim) for y in sources):
            return False
        for name, value in zip(("cos", "sin"), sources):
            self.matrices[name] = self._stored(name, value)
        return True

    def _scales(self):
        """Numbers that the vectors of the tokens and the scores are multiplied by."""
        flow, roles = self.roles.flow, self.roles
        first = roles.steps["0.q" if roles.norms_behind else "0.in_norm"]
        product = lambda steps: float(np.float32(math.prod(n if s.kind == "MUL" else 1 / n for s, n in flow.numbers_of(steps, ("MUL", "DIV")))))
        front = [] if self.is_wide else flow.backward(first.inputs, roles.stop)[0]  # what makes the hidden state is copied with its factors
        inside = flow.in_norms(front)
        found = {
            "embed_scale": product([s for s in front if s.index not in inside]),
            "logit_scale": product(flow.forward(roles.steps["norm"].outputs)[0]),
        }
        return {field: scale for field, scale in found.items() if scale != 1.0}

    def _ways(self, theta):
        """What the old graph says that does not change the numbers: its inputs, and the attributes of its composites."""
        out = {"decode_input": "tokens" if "tokens" in self.decode.inputs else "embeddings"}
        prompt = self.model.signature(f"prefill_{self.lengths[0]}")
        out["prefill_input"] = "tokens" if "tokens" in prompt.inputs else "embeddings"
        for field, signature in (("prefill_causal", prompt), ("decode_causal", self.decode)):
            if said := [bool(o.attributes["is_causal"]) for o in signature.graph.operators if "is_causal" in o.attributes]:
                out[field] = any(said)  # a layer with a window says no in any case
        if bases := [float(o.attributes["max_timescale"]) for o in self.decode.graph.operators if "max_timescale" in o.attributes]:
            out["max_timescale"] = min(bases, key=lambda base: abs(base - theta))  # layers that turn in another way may name a base of their own
        joined = self.roles.rows[self.roles.first + "q"] is not None
        if joined:
            row = self.roles.steps[self.roles.first + "q"].outputs[0]
            row = (self.roles.turned_row(row) or [row])[0]
            readers = self.roles.flow.readers[row]
            out["split"] = "heads" if readers[0].kind == "RESHAPE" else "width"
            rotation = next((s.index for s in self.roles.flow.steps if s.kind == "CAST" and s.outputs[0] in self.roles.positions), 0)
            early = [s for s in self.roles.flow.steps if s.index < rotation and s.kind in ("RESHAPE", "TRANSPOSE") and s.outputs[0] in self.roles.tokens]
            ahead = {s.index for s in self.roles.flow.forward([row], self.roles.stop)[0]}
            out["rope_order"] = "late" if sum(s.index in ahead for s in early) > (2 if out["split"] == "heads" else 1) else "early"
        return out

    # The proof

    def stand_ins(self):
        """(stand-ins by name, stand-ins by the tensor of an old graph)"""
        by_place, same = {}, {}
        for name, x in self.matrices.items():
            key = (x.at, x.tensor.shape, x.tensor.type) if self.experts and name in self.experts.matrices else (x.at, x.runs)
            same[name] = by_place.setdefault(key, name)
        weights = Weights({n: x.shape for n, x in self.matrices.items()}, same, min(1, self.config.head_dim**-0.5 / self.config.q_scale))
        for name in {"cos", "sin"} & set(self.matrices):  # the tables of the rotation stand for themselves
            x = self.matrices[name]
            weights.made[name] = np.frombuffer(x.codes(0, x.shape[0]), "<f4").reshape(x.shape).astype(np.float64)
        if self.experts:
            self.experts.stand_ins(weights)
        parts = {}  # by the place of a tensor: (its first row, the name of the weight, the first row there, the number of rows)
        for name, x in self.matrices.items():
            if self.experts and name in self.experts.matrices:
                continue
            if self.config.mamba_heads and name in self.biases.values():
                mamba.stand_in(weights, name)
            elif isinstance(x, StoredFilter):
                weights.made[name] = x.floats().astype("f8")
            elif name.endswith(".filter"):
                weights.made[name] = np.frombuffer(x.codes(0, 1), "<f4").astype("f8")
            elif name.endswith((".rate", ".a_log")):
                weights.made[name] = np.frombuffer(x.codes(0, 1), "<f4").astype("f8")
                parts[x.at] = [(0, name, 0, x.shape[1])]
            elif name.endswith(".a_bias"):
                # Exercise a modest fade even with long prompts. The original copies are compared byte for byte.
                weights.made[name] = weights(name) - 6
            elif same[name] == name:
                at = 0
                for first, count in x.runs:
                    parts.setdefault(x.at, []).append((first, name, at, count))
                    at += count

        # A prompt can point straight into the last joined projection.
        # Match the exact ranges of both codes and scales before using that part.
        if self.experts:
            for name, m in self.matrices.items():
                if name.endswith((".k", ".v")) and len(m.runs) == 1 and m.runs[0][0] and m.block:
                    first, rows = m.runs[0]
                    at = m.at + first * m.shape[1] * m.bits // 8
                    scales = m.scales_at + first * (m.shape[1] // m.block) * m.scale_bits // 8
                    for length in self.lengths:
                        graph = self.model.signature(f"prefill_{length}").graph
                        for op in graph.operators:
                            if op.kind == "FULLY_CONNECTED" and op.inputs[1].place and op.inputs[1].place[0] == at:
                                other = StoredMatrix(graph, op.inputs[1])
                                if (other.shape, other.bits, other.block, other.scale_bits, other.scales_at) != (m.shape, m.bits, m.block, m.scale_bits, scales):
                                    raise Refused("A prompt reads a part of a joined matrix with different sizes or scales.")
                                parts[at] = [(0, name, 0, rows)]
        inside = {(m.at, m.tensor.shape, m.tensor.type): weights(n) for n, m in self.experts.matrices.items()} if self.experts else {}

        def stand_in(tensor):
            if inside and tensor.place:
                key = tensor.place[0], tensor.shape, tensor.type
                if key in inside:
                    return inside[key]
            if tensor.place and tensor.place[0] in self.biases:
                name = self.biases[tensor.place[0]]
                if self.config.mamba_heads and name.endswith(".filter") and tensor.shape == (1, self.config.channels, 4):
                    return weights(name).reshape(1, 4, -1).transpose(0, 2, 1)
                return weights(name).reshape(tensor.shape)
            pieces = parts.get(tensor.place[0]) if tensor.place else None
            if pieces is None:
                return None
            pieces = [(weights(name), at, count) for _, name, at, count in sorted(pieces)]
            whole, _, count = pieces[0]
            if isinstance(whole, np.ndarray):
                return whole if whole.ndim == 2 else np.concatenate([x[at : at + n] for x, at, n in pieces]).reshape(tensor.shape)
            return whole if len(pieces) == 1 and count == whole.shape[0] else Stacked(pieces)

        if self.experts:
            for i, part in self.experts.parts["decode"].items():
                weights.made[f"{i}.moe"] = lambda x, part=part: part.plain(stand_in, x)
        return weights, stand_in

    def prove(self):
        """Shows that the Config describes the old graph: decode at both ends of the context, and every prompt graph.

        Some exporters give a slot that may not be read the score -10,000, which a real score can fall below. If a graph does just that, it
        is taken, and `hides` keeps the number: the new graph, which hides for any score, is the more exact one of the two. Decode and the
        prompt graphs may hide in different ways, so each is measured with its own number."""
        accounted.check(self.model, self.front)
        if self.front:
            self.front.prove()
        limit, refusals = PASSING if self.passes else LIMIT, []
        stand_ins = self.stand_ins()
        references = References(stand_ins[0])
        for hidden in self._ways_to_hide(limit, stand_ins, references):
            try:
                worst = prove_model(self._short_model, self.config, *stand_ins, limit=limit, hidden=hidden, old=True, front=self.front, references=references)
                self.hides = max((float(n) for n in np.hstack([*hidden.values()]) if np.isfinite(n)), default=None)  # the one that a real score passes first
                self.table_ends = self._end_of_table()
                return worst
            except Refused as e:
                refusals.append(e)
        if not self.config.linear_heads and not self.config.mamba_heads and chooses_slots(self.decode) and not self.config.window:
            raise Refused("The graph compares positions with each other, and not as for layers that see a window of the last tokens, which this tool knows.")
        raise min(refusals, key=lambda e: getattr(e, "difference", np.inf))  # the way that came nearest says most

    def _ways_to_hide(self, limit, stand_ins=None, references=None):
        """{graph: the score of a hidden slot}: none at all in every graph, and then for each graph a number that it holds itself. A graph can hide what
        lies outside a window like the rest, or add such a number there; then the score is a pair, see `prove`. What one token on a short cache
        agrees with comes first, because everything else is only refused for good at the full length, which takes long."""
        c, held = self.config, {name: self._hiding_numbers(self.model.signature(name).graph) for name in self.model.signature_names}
        ways, sizes = [dict.fromkeys(held, -np.inf)], short_cache(self.config, 1)
        for number in sorted(set().union(*held.values())):
            ways.append({name: min(own, key=lambda n: abs(n - number), default=-np.inf) for name, own in held.items()})
            if c.window:
                ways += [{name: (n if all_of_them else -np.inf, n) for name, n in ways[-1].items()} for all_of_them in (False, True)]
        if len(ways) == 1 or not sizes:
            return ways
        decode, few = self._short_model(sizes).signature("decode"), replace(c, cache=sizes[c.cache])
        stand_ins = stand_ins or self.stand_ins()

        def agrees(hidden):
            try:  # behind a window the token sees all slots, for that is where the ways differ
                return prove(decode, few, *stand_ins, max(1, c.window), limit=limit, hidden=hidden["decode"], used=True,
                             full=c.window > 0, front=self.front, references=references) <= limit
            except Refused:
                return False

        if self.experts:
            # Decode may hide well enough either way while the prompt uses
            # a smaller finite value. Try the numbers written there first.
            ways.sort(key=lambda way: sum(way[n] in held[n] for n in held), reverse=True)
        return sorted(ways, key=agrees, reverse=True)

    def _end_of_table(self):
        """The number of positions that the table of the rotation holds, if that is less than the cache may hold; else None."""
        tables = table_of(self.decode)
        rows = len(tables.cosine) if tables else self.config.cache
        return rows if rows < self.config.cache else None

    def _hiding_numbers(self, graph):
        """The numbers that a graph, or a body in it, may put in the place of a score."""
        numbers, graphs = set(), [graph]
        while graphs:
            for o in graphs.pop().operators:
                if o.body is not None:
                    graphs.append(o.outputs[0].model.graph(o.body))
                if o.kind == "SELECT_V2" and holds_numbers(o.inputs[2]) and o.inputs[2].type == "FLOAT32" and np.prod(o.inputs[2].shape) == 1:
                    numbers.add(float(o.inputs[2].values().reshape(-1)[0]))
        return sorted(n for n in numbers if -1e6 < n < -100)

    def _short_model(self, sizes):
        model = Model(self.model.source, self.model.base, self.model.sections, sizes)
        model.counted = self.counted
        return model


def proof_tokens(c, lengths):
    """The most tokens that a prompt graph may have in the proof, where no second graph shows which numbers go with its length."""
    return max(short_sizes(c, n).get(n, n) for n in lengths) if len(lengths) == 1 else SHORT


def kinds_within(graph):
    """The kinds of operators of a graph and of the bodies in it."""
    kinds, seen, graphs = set(), set(), [graph]
    while graphs:
        for o in graphs.pop().operators:
            if o.body is not None and o.body not in seen:
                seen.add(o.body)
                graphs.append(o.outputs[0].model.graph(o.body))
            kinds.add(o.kind)
    return kinds


def chooses_slots(signature):
    """Whether comparisons choose slots beyond the supplied mask. Cosine and sine only meet token values as factors."""
    if not SLOT_COMPARISONS & kinds_within(signature.graph):
        return False
    flow = Flow(signature)
    state = hidden_values(flow)[0]
    meets = {s.index for s in flow.steps if state.intersection(s.inputs)}
    # The writer converts the mask to booleans and repeats it for each head.
    stop = {s.index for s in flow.steps if s.kind not in ("CAST", "CONCATENATION") and not (s.kind in ("EQUAL", "NOT_EQUAL") and any(flow.number(x) == 0 for x in s.inputs))}
    mask = flow.forward([flow.inputs.get("mask")], stop)[2]
    return any(s.kind != "MUL" for s in flow.forward([x for s in flow.steps if s.kind in SLOT_COMPARISONS for x in s.outputs if x not in mask], meets)[1])


def len_of(signature):
    """How many tokens a graph reads."""
    return signature.inputs["input_pos"].shape[0]


def with_own_sizes(attempt, sizes):
    """Runs attempt(sizes). A refusal only counts, and its words are only true of the file, when the graph had its own sizes."""
    try:
        return attempt(sizes)
    except Refused:
        if not sizes:
            raise
        return attempt({})


def prove_model(open_model, config, weights, stand_in, kernels=None, limit=LIMIT, hidden=-np.inf, old=False, front=None, rounded=True, references=None):
    """Shows that every graph of a model computes the decoder of `config`. open_model(sizes) gives the model with other sizes in its shapes.

    Long prompts and long caches are made short (lengths.py). The positions stay those of the long cache, so a table that ends before
    the context does is noticed; only where layers have a window, which goes from the position back over the slots, both are short, and one
    token is run at the end of the long cache. What can not be run with short sizes is run with its own.
    The shortest prompt graph also gets a prompt that does not fill it (padded.py, also for `rounded`). A file that is `old` is taken as it
    is there, and the table of its rotation may end a little early, see check_rows. `hidden` is the score of a hidden slot, or {graph: its own score}.
    `front` says what the layers get from operators in front of them, for a model that has such (front.py).
    """
    model = open_model({})
    hides = hidden if isinstance(hidden, dict) else dict.fromkeys(model.signature_names, hidden)
    for name in model.signature_names:
        compare(model.signature(name), config)
        if config.conv_layers:
            (mamba if config.mamba_heads else convolutions).ports(model.signature(name), config)
    c, weights, rows = with_tables(model, config, weights, old)
    if references is None or references.weights is not weights:
        references = References(weights)
    prompts = sorted(int(n.split("_")[1]) for n in model.signature_names if n != "decode")

    def run(signature, start, sizes):
        few = replace(c, cache=sizes.get(c.cache, c.cache))
        one = lambda at, used: prove(signature, few, weights, stand_in, at, kernels, limit, hides[signature.name], used,
                                     front=front, references=references)
        try:
            return one(start, False)
        except Refused as refusal:
            if start >= few.cache - len_of(signature):
                raise  # used=True would clear an empty suffix and repeat exactly this run.
            # Some graphs read only the slots up to the end that param_tensor gives. The runtime never lets a token see a slot behind it
            # (FillAttentionMask and FillSingleBufferCacheParamTensor in LiteRT-LM 0.21.0). Then the last slots of the cache are tried too.
            try:
                return max(one(at, True) for at in {start, few.cache - len_of(signature)})
            except Refused:
                raise refusal from None

    def run_at_the_end(signature, sizes):
        """The last tokens of a full context. Each of them sees every slot up to its own, also slot 0, which a window that is only one slot
        shorter than the cache would hide. A long prompt graph that can not be made short takes minutes: it only runs so if it may have a window."""
        if len_of(signature) > SHORT and not chooses_slots(signature):
            return 0.0
        few = replace(c, cache=sizes.get(c.cache, c.cache))
        return prove(signature, few, weights, stand_in, end(sizes) - len_of(signature), kernels, limit, hides[signature.name],
                     full=True, front=front, references=references)

    def run_prompt(tokens, part):
        """The ways to run a prompt graph, the fastest first. A refusal counts when it comes from the graph as it is."""
        name, few, trial = f"prefill_{tokens}", free(c, 11), 0

        def run_it(signature, sizes):
            nonlocal trial
            trial += 1
            worst = run(signature, 3, sizes) if part in (None, "start") else 0.0
            if part in (None, "end"):
                worst = max(worst, run_at_the_end(signature, sizes))
            shortest = tokens == min((n for n in prompts if n > 1), default=0)
            if (c.conv_layers and tokens > 1 or not old and (shortest or tokens == 1)) and part in (None, "short"):
                shorter = {c.cache: sizes[c.cache]} if c.cache in sizes else {}
                one = replace(c, cache=sizes.get(c.cache, c.cache))
                prove_padded(signature, open_model(shorter).signature("decode"), one, weights, stand_in, kernels, limit, hides[signature.name], front, old, single=shortest and bool(c.conv_layers), rounded=rounded)
            return (trial, worst) if part else worst

        if c.linear_heads:
            # The last state must include every token, even for graphs with
            # identical operators at two lengths.
            return with_own_sizes(lambda sizes: run_it(open_model(sizes).signature(name), sizes), short_cache(c, tokens))
        if old and c.mamba_heads and tokens > 1:
            from .mamba_lengths import shorten

            sizes = short_cache(c, max(32, few))
            signature = open_model(sizes).signature(name)
            if any(o.kind == "CUMSUM" for o in signature.graph.operators):
                shorten(signature, c)
                return run_it(signature, sizes)
        for others in [n for n in prompts if 1 < n != tokens][-2:] if tokens > SHORT else ():
            sizes = short_cache(c, few)
            if sizes and c.heads // c.kv_heads * tokens == c.cache:  # that number stands in the graph as well, and the two graphs tell where
                sizes = {c.cache: Unsure(sizes[c.cache])}
            signature = open_model(sizes).signature(name)
            try:
                rename(signature.graph, open_model(sizes).signature(f"prefill_{others}").graph, tokens, others, few, max(c.conv_length - 1, 0))
                return run_it(signature, sizes)
            except (NotAlike, Refused):
                continue
        sizes = short_sizes(c, tokens)
        if tokens in sizes:
            try:
                return run_it(open_model(sizes).signature(name), sizes)
            except Refused:
                sizes = short_cache(c, tokens)
        return with_own_sizes(lambda sizes: run_it(open_model(sizes).signature(name), sizes), sizes)

    def end(sizes):
        """The number of positions that are run: those of the long cache, or, with a window, those that the slots have."""
        return min(sizes.get(c.cache, c.cache) if c.window else c.cache, rows or c.cache)

    def run_decode(sizes):
        decode, starts = open_model(sizes).signature("decode"), [1, end(sizes) - 1, *beyond]
        found = [run_at_the_end(decode, sizes), *(run(decode, start, sizes) for start in starts)]
        if 0 < c.window < end(sizes):  # the first token that no longer sees slot 0
            few = replace(c, cache=sizes.get(c.cache, c.cache))
            found.append(prove(decode, few, weights, stand_in, c.window, kernels, limit, hides["decode"], full=True, front=front, references=references))
        if sizes and (c.window or chooses_slots(decode)):
            found.append(run_at_the_end(open_model({}).signature("decode"), {}))
        return max(found)

    beyond = []
    # An odd cache length such as 4,099 is a placeholder: the runtime puts the length that it is asked for in its place. It takes a length up
    # to the placeholder and no longer one, so the last position is cache - 1 (LiteRT-LM 0.21.0, GetTargetNumber in
    # runtime/executor/magic_number_configs_helper.cc). One switch of its C++ program, --allow_context_length_expansion, goes beyond. A graph
    # that computes its angles is right there too, which is proved here; one with a table ends with its table, see loses_length. With a window
    # it can not be run here: the cache would have to be as long.
    if c.cache % 2 and rows is None and not c.window:
        beyond.append(FAR)
    token = with_own_sizes(run_decode, short_cache(c, 1))
    count = 1 if front or kernels or model.source.address else parallel.workers(c, max(prompts, default=0))
    return max([token] + parallel.prompts(prompts, run_prompt, count))


def read(where, before_layers=None):
    return OldFile(where, before_layers)

