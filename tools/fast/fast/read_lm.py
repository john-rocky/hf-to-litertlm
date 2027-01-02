"""Reads a finished .litertlm file: the Config of its decoder, and a Matrix for every weight.

    read(path).prove() compares the graph with a plain decoder before anything is written.
"""
import math
from dataclasses import replace

import numpy as np

from . import (accounted, convolutions, half_products, linear_counts, mamba, parallel, recurrent,
               spread, gate, places, sinks)
from .attributes import compare
from .container import Container
from .decoder_shapes import attention_widths
from .errors import Refused
from .experts import Experts, branches
from .fields import open_graph
from .flow import Flow
from .front import Front, vectors_between
from .kinds import check_notes, check_ports, check_signatures, compiled, decoder_ports, layer_inputs, OtherModel, no_decoder, section_names, unrolled
from .layers import Layer, alike, chooses_slots
from .lengths import SHORT, NotAlike, ProofLengths, Unsure, free, holds_numbers, len_of, rename, short_cache, short_sizes, with_own_sizes
from .old_graph import OUTSIDE, Model
from .padded import prove_padded
from .plain_experts import stand_ins as expert_stand_ins
from .prove import LIMIT, PASSING, References, Weights, prove
from .record import Config, GlimmerConfig, ExpertConfig, ExpertLinearConfig, ExpertMambaConfig, ExpertMixedConfig, LinearConfig, MambaConfig, MixedConfig, expected
from .roles import Roles
from .rotation import in_config, in_pieces, partial
from .simulate import Stacked
from .stored import JoinedRows, StoredFade, StoredFilter, StoredMatrix, StoredRow
from .weight_map import named_rows
from .tables import end_of_table, loses_length, with_tables  # noqa: F401

ROWS = (".sinks", "norm", "qn", "kn", "_bias", ".rate", ".a_log", ".filter", ".z_gain", ".skip")  # weights that are one row of 32-bit numbers
FAR = (1 << 17) - 1  # a position near the end of the longest contexts


class OldFile:
    """What a finished file holds. `config` and `matrices` are in the terms of record.py."""

    def __init__(self, where, before_layers=None, original=None, *, for_draft=False):
        self.container = where if isinstance(where, Container) else Container(where)
        identified = layer_inputs(self.container)
        self.section, self.model = self._decoder()
        self.restored = None
        if for_draft:
            from .check_lift import draft_source

            if restored := draft_source(self.container, self.section, self.model):
                self.restored = restored.decoder()
                self.model = self.restored.places
        if "model_passes" in self.section.items:
            if original is None:
                raise recurrent.SizeError("This tool can reconstruct a looped decoder only from its original checkpoint.")
            self.decode, self.config = self.model.signature("decode"), original.config
            self.matrices = {t.name: (StoredFade if t.name.endswith(".fade") else StoredRow if t.name in original.vectors else StoredMatrix)(self.decode.graph, t)
                             for t in self.decode.graph.tensors if t.name in original.vectors or t.name in original.weights}
            return
        self.decode = decoder_ports(self.model, self.container)
        self.groups = "per_layer_embeddings" in self.decode.inputs
        if self.groups and not identified:
            raise OtherModel("The file with per_layer_embeddings does not identify the supported decoder.")
        check_ports(self.decode, self.groups)
        kind = unrolled(self.decode.inputs, (t.name for t in self.decode.graph.tensors))
        if kind == "Olmicro":
            raise recurrent.NeedsOriginal("To change an Olmicro decoder, run `model` again from the original checkpoint.")
        try:
            self._layers(before_layers)
        except Refused:
            if kind:
                raise recurrent.NeedsOriginal(f"The {kind} state update needs the original checkpoint to rebuild the decoder.") from None
            raise

    def _layers(self, before_layers):
        if before_layers:
            before_layers(self.decode)
        self.lengths = check_signatures(self.model.signature_names)
        for tokens in self.lengths:
            check_ports(self.model.signature(f"prefill_{tokens}"), self.groups)
        self.counted = {}
        for name in self.model.signature_names:
            call = self.model.signature(name)
            if found := linear_counts.layers(call):
                self.counted[name] = found
                call.graph.counted = found
                linear_counts.share_products(call.graph, found)
        if self.groups:
            from .layer_inputs import load

            load(self)
            return
        from .kv_cache import configuration
        if "nemotron_h" in self.section.items:
            from .nemotron_file import load

            load(self)
            self.config = configuration(self.model, self.config)
            return
        decoded = branches(self.decode)
        flow = Flow(self.decode, products=self.section.items.get("products") == "fp16")
        told = places.apart(flow)
        self.roles = Roles(flow, decoded)
        self.matrices = self._matrices()
        self.token_lift = ()
        if "embed" in self.matrices:
            from .check_lift import token_table

            self.token_lift, self.matrices["embed"] = token_table(self.container, self.model, self.matrices["embed"])
        if self.roles.conv and not self.roles.linear and not self.roles.mamba:
            self.length, filters = convolutions.weights(self.model, self.roles, self.matrices["head"].shape[1])
            self.matrices.update(filters)
        self.config = c = configuration(self.model, self._config(told))
        if told:
            self.config = c = places.with_counter(self.model.signature(f"prefill_{self.lengths[0]}"), self.decode, c)
        self.biases = mamba.constants(self.model, c) if c.mamba_heads else recurrent.constants(self.model, c) if c.linear_heads else {}
        self.experts = None
        if c.expert_layers:
            self.experts = Experts(self.model, self.restored or open_graph(self.container, self.section), c, decoded)
            if any(part.choice.real != part.n for part in decoded) or "model_experts" in self.section.items:
                if any(str(part.choice.real) != self.section.items.get("model_experts") for part in decoded):
                    raise Refused("The expert count in the file notes disagrees with the router.")
            self.matrices.update(self.experts.matrices)
            gated = tuple(i for i, part in self.experts.parts["decode"].items() if part.shared_gate or part.with_gate)
            size = sum(m.tensor.place[1] for name, m in self.experts.matrices.items() if name.endswith("_codes"))
            self.config = replace(c, gated_shared=gated, expert_bytes=size)
        has_front = c.input_width or c.given_rotation or c.vectors_between and not c.places
        self.front = Front(self.model, lambda: self.restored or open_graph(self.container, self.section), c) if has_front else None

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
        kind = StoredRow if name == "position" or name.endswith(ROWS) or name.startswith("signs_") else StoredMatrix
        tensor = self.roles.flow.tensors[value]
        if name.endswith(".down") and value in self.roles.split:
            return JoinedRows(self.decode.graph, [self.roles.flow.tensors[s.inputs[1]] for s in self.roles.split[value]])
        if name.endswith(".filter") and tensor.type == "INT8":
            return StoredFilter(self.decode.graph, tensor)
        if name.endswith(".filter") and tensor.shape[1:3] == (5, 1):
            if np.any(tensor.values()[0, 0]):
                raise Refused("The first row of the extended filter must be zero.")
            runs = [(tensor.shape[-1], 4 * tensor.shape[-1])]
        return kind(self.decode.graph, tensor, runs)

    def _matrices(self):
        return {name: self._stored(name, value, self.roles.rows[name]) for name, value in self.roles.tensors.items()}

    def _config(self, counter):
        roles, m, tables = self.roles, self.matrices, {}
        layers = [Layer(roles, i, tables) for i in roles.attentions]
        rotated = [x for x in layers if x.rotations]
        extra = sinks.read(layers, self._stored) if roles.experts and not roles.linear else {}
        m.update(extra)
        position = m["position"].tensor.shape[0] if "position" in m else 0
        inverse = position and any(x.q_scale != layers[0].q_scale for x in layers)
        if inverse and not all(np.isclose(x.q_scale * (x.layer + 1), layers[0].q_scale) for x in layers):
            raise Refused("Use the same attention scale or divide it by each layer number.")
        bias = ""
        if roles.ungated and not rotated and not position:
            bias = "bloom" if "table_norm" in m else "falcon"
            for layer in layers:
                if not any(s.kind == "ADD" and any(x in roles.flow.fixed and roles.flow.tensors[x].shape[-2:] == (1, roles.cache)
                                                   for x in s.inputs) for s in layer.scores):
                    raise Refused("Each unrotated layer needs an ALiBi table or a learned position lookup.")
        if not rotated and not position and not roles.mamba and not extra and not roles.cap and not bias:
            raise Refused("The heads are not turned by their positions; this tool takes models with rotary positions.")
        unrotated = [x for x in layers if not x.rotations]
        shared = {
            field: alike(some, field, words)
            for some, field, words in (
                (layers[:1] if inverse else rotated or layers, "q_scale", "scales its attention in another way"),
                (rotated or layers, "given", "gets the cosine and sine of its rotation in another way"),
                (layers, "epsilon", "has another epsilon in its norms"),
                (layers, "norm_groups", "has norms of another width"),
                (layers, "centered", "has norms of another kind"),
                (rotated or layers, "qk_norm", "has its norms on q and k in another place"),
            )
        }
        if position or bias:
            shared["activation_note"] = self.section.items.get("prefer_activation_type")
        if extra:
            shared["sinks"] = True
        if unrotated:
            shared["unrotated"] = tuple(x.layer for x in unrotated)
            scale = alike(unrotated[:1] if inverse else unrotated, "q_scale", "scales its attention in another way")
            shared["unrotated_q_scale"] = 0.0 if scale == shared["q_scale"] else scale
        self.passes, d = any(x.passes for x in layers), roles.head_dim
        self.in_pieces = any(in_pieces(roles.flow, x._angles) for x in rotated)
        shared |= {"theta": 10000.0, "given_rotation": True} if shared.pop("given") else in_config(rotated, d) if rotated else {"theta": 10000.0}
        windows = {x.window for x in layers} - {0}
        if len(windows) > 1:
            raise Refused("Some layers see a longer window of the last tokens than others, which this tool does not write.")
        hidden, vocab = m["head"].shape[1], m["head"].shape[0]
        width = self.decode.inputs["embeddings"].shape[-1] if "embeddings" in self.decode.inputs else hidden
        self.is_wide = width != hidden and not counter  # places handles the picture columns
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
            shared.update(activation_note=self.section.items.get("prefer_activation_type"), expert_layers=tuple(roles.experts),
                          shared_layers=tuple(roles.shared), channel_gates=roles.first + "channel_gate" in m)
            if roles.shared:
                shared["gated_shared"] = tuple(i for i, gate in roles.shared.items() if gate)
                shared["shared_width"] = m[f"{min(roles.shared)}.down"].shape[1]
                ffn = next((m[f"{i}.down"].shape[1] for i in range(roles.layers) if i not in roles.experts), ffn)
            ffn = ffn or roles.mixtures[0].operator.attributes["hidden_dim"]
        queries = attention_widths(roles, m, shared)
        widths = {str(i): shared["shared_width"] for i in roles.shared}
        for name, x in m.items():
            size = widths.get(name.partition(".")[0], ffn)
            query = queries.get(name.partition(".")[0], m[roles.first + "o"].shape[1])
            want = expected(name.split(".")[-1], hidden, roles, query, size, vocab, shared["qk_norm"], shared.get("latent"))
            if name == "position":
                want = 1, position * hidden
            elif name == "basis":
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
                raise Refused(f"The weight {name} has the size {list(x.shape)} where {list(want)} was expected. "
                              "Rebuild OLD from the original checkpoint with `model` and retry `draft`.")
        tables = bool(rotated) and not shared.get("given_rotation") and self._rotation_tables(rotated)
        if roles.linear:
            shared["conv_layers"] = roles.conv
            if (not tables and not roles.experts and recurrent.token_blocks(self.decode)
                    and not shared.get("frequency_layers") and partial(shared.get("frequencies", ()))):
                shared["frequency_layers"] = tuple(x.layer for x in rotated)
        elif roles.conv and not roles.mamba:
            shared |= dict(conv_layers=roles.conv, conv_length=self.length, extra_norms=roles.extra_norms)
            shared["position_window"] = any(x.window and roles.flow.inputs["mask"] not in roles.flow.backward(x.mask)[2] for x in layers)
        kind = MambaConfig if roles.mamba else LinearConfig if roles.linear else MixedConfig if roles.conv else Config
        if roles.cap:
            kind = GlimmerConfig
            shared.update(qk_norm="before", post_norm_eps=alike(layers, "post_norm_eps", "has another post norm epsilon"))
        if roles.experts:
            kind = ExpertMambaConfig if roles.mamba else ExpertLinearConfig if roles.linear else ExpertMixedConfig if roles.conv else ExpertConfig
            if roles.activation == "relu2":
                from .mixtures import UngatedConfig
                kind = UngatedConfig
        if len(roles.head_functions) > 1:
            raise Refused("Use the same function for every head gate.")
        parallel_mlp = False
        if roles.ungated and not roles.side_by_side and "0.post_norm" in m:
            _, sources, _ = roles.flow.backward(roles.steps["0.post_norm"].inputs, roles.stop)
            parallel_mlp = roles.steps["0.o"] not in sources
        return kind(
            head_activation=next(iter(roles.head_functions), "sigmoid"),
            layers=roles.layers,
            hidden=hidden,
            heads=queries[str(roles.attentions[0])] // d,
            kv_heads=roles.kv_heads,
            head_dim=d,
            ffn=ffn,
            vocab=vocab,
            cache=roles.cache,
            norm_eps=shared.pop("epsilon"),
            qkv_bias=roles.first + "q_bias" in m,
            o_bias="0.o_bias" in m, mlp_bias="0.up_bias" in m, head_bias="head_bias" in m,
            layer_norm_bias="norm_bias" in m, learned_positions=position, inverse_layer_scale=bool(inverse),
            ungated=roles.ungated, parallel_mlp=parallel_mlp, alibi=bias, table_norm="table_norm" in m,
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

        def product(steps, start=1.):
            factors = (n if s.kind == "MUL" else 1 / n for s, n in flow.numbers_of(steps, ("MUL", "DIV")))
            return float(np.float32(math.prod(factors, start=start)))

        front = [] if self.is_wide else flow.backward(first.inputs, roles.stop)[0]  # what makes the hidden state is copied with its factors
        inside = flow.in_norms(front)
        found = {
            "embed_scale": product([s for s in front if s.index not in inside], 2**self.token_lift[0] if self.token_lift else 1.),
            "logit_scale": product(flow.forward(roles.steps["norm"].outputs)[0]),
        }
        if roles.cap:
            _, cap, factor = roles.cap
            found.update(logit_cap=cap, logit_scale=cap * factor)
        if not roles.experts:
            found["down_scale"] = product([s for s in flow.readers[roles.steps["0.down"].outputs[0]] if s.kind == "MUL"])
        return {field: scale for field, scale in found.items() if scale != 1.0 or field == "logit_cap"} | dict(token_lift=self.token_lift)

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

    def stand_ins(self):
        """(stand-ins by name, stand-ins by the tensor of an old graph)"""
        by_place, same = {}, {}
        for name, x in self.matrices.items():
            key = (x.at, x.tensor.shape, x.tensor.type) if self.experts and name in self.experts.matrices else (x.at, x.runs)
            same[name] = by_place.setdefault(key, name)
        weights = Weights({n: x.shape for n, x in self.matrices.items()}, same, min(1, self.config.head_dim**-0.5 / self.config.q_scale))
        if self.config.layer_width:
            weights.low = {name: .02 for name in self.matrices if name.endswith(("ffn_post_norm", "layer_norm", ".qn"))}
            for name, m in self.matrices.items():
                if m.at in self.unit_gains:
                    weights.made[same[name]] = np.ones(m.shape[1])
        if self.config.token_lift:
            weights.lookup_power = self.config.token_lift[0]
        for name in {"cos", "sin"} & set(self.matrices):  # the tables of the rotation stand for themselves
            x = self.matrices[name]
            weights.made[name] = np.frombuffer(x.codes(0, x.shape[0]), "<f4").reshape(x.shape).astype(np.float64)
        if self.config.mixture:
            expert_stand_ins(self.config, weights)
        elif self.experts:
            # LFM's expert projections are built eagerly. Apply the same residual
            # scales as for dense layers before the plain router captures them.
            if isinstance(self.config, ExpertMixedConfig):
                weights = weights.quiet(self.config)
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
            elif isinstance(x, JoinedRows):
                x.stand_ins(parts, name)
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
        if self.config.layer_width:
            for at, name in self.prompt_rows.items():
                parts[at] = [(0, name, 0, self.matrices[name].shape[0])]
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
            if weights.lookup_power and pieces[0][1] == "embed":
                return weights.lookup()
            if len(pieces) == 1 and pieces[0][1].endswith(".shared_gate"):
                return gate.stand_in(weights(pieces[0][1]), tensor.shape)
            pieces = [(weights(name), at, count) for _, name, at, count in sorted(pieces)]
            whole, _, count = pieces[0]
            if isinstance(whole, np.ndarray):
                return whole if whole.ndim == 2 else np.concatenate([x[at : at + n] for x, at, n in pieces]).reshape(tensor.shape)
            return whole if len(pieces) == 1 and count == whole.shape[0] else Stacked(pieces)

        if self.experts and not self.config.mixture:
            for i, part in self.experts.parts["decode"].items():
                weights.made[f"{i}.moe"] = lambda x, part=part: part.plain(stand_in, x)
        return weights, stand_in

    def prove(self):
        """Shows that the Config describes the old graph: decode at both ends of the context, and every prompt graph.

        Some exporters give a slot that may not be read the score -10,000, which a real score can fall below. If a graph does just that, it
        is taken, and `hides` keeps the number: the new graph, which hides for any score, is the more exact one of the two. Decode and the
        prompt graphs may hide in different ways, so each is measured with its own number."""
        accounted.check(self.model, self.front, self.container, self.config if self.config.place_ports or self.config.layer_width or self.config.logit_cap else None)
        if self.front:
            self.front.prove()
        limit, refusals = (half_products.LIMIT if self.section.items.get("products") == "fp16" else PASSING if self.passes else LIMIT), []
        stand_ins = self.stand_ins()
        references = References(stand_ins[0])
        for hidden in self._ways_to_hide(limit, stand_ins, references):
            try:
                worst = prove_model(self._short_model, self.config, *stand_ins, limit=limit, hidden=hidden, old=True, front=self.front, references=references)
                self.hides = max((float(n) for n in np.hstack([*hidden.values()]) if np.isfinite(n)), default=None)  # the one that a real score passes first
                self.table_ends = end_of_table(self.decode, self.config.cache)
                return worst
            except Refused as e:
                refusals.append(e)
        if not self.config.linear_heads and not self.config.mamba_heads and chooses_slots(self.decode) and not self.config.window and not getattr(self.config, "answer_window", None):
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
        model.counted, model.router_scores = self.counted, self.model.router_scores
        return model


def prove_model(open_model, config, weights, stand_in, kernels=None, limit=LIMIT, hidden=-np.inf, old=False, front=None, rounded=True, references=None):
    """Shows that every graph of a model computes the decoder of `config`. open_model(sizes) gives the model with other sizes in its shapes.
    ProofLengths checks window constants before shortening them. Decode also runs at the end of the real cache.
    Failed trials retry at the original sizes. The shortest prompt also runs with empty rows (padded.py).
    `hidden` is the score of a hidden slot or a mapping from signature names to scores.
    """
    if config.sinks:
        open_model = sinks.shortened(open_model, config.cache)
    model = open_model({})
    if config.alibi:
        from .check_classic import check_alibi
        check_alibi(model, config)
    if not model.copy_casts and half_products.mixed(model.signature("decode").graph, config):
        prove_model(half_products.copies(open_model), config, weights, stand_in, kernels, LIMIT, hidden, old, front, rounded)
        limit = half_products.LIMIT
    hides = hidden if isinstance(hidden, dict) else dict.fromkeys(model.signature_names, hidden)
    prefixes = set()
    for name in model.signature_names:
        compare(model.signature(name), config)
        if config.conv_layers:
            (mamba if config.mamba_heads else convolutions).ports(model.signature(name), config)
            if old and config.mamba_heads and mamba.prefix_mask(model.signature(name), config):
                prefixes.add(name)
    c, weights, rows = with_tables(model, config, weights, old)
    if references is None or references.weights is not weights:
        references = References(weights)
    prompts = sorted(int(n.split("_")[1]) for n in model.signature_names if n != "decode")
    lengths, short_prompt = ProofLengths(model, c, old), free(c, 11)

    def run(signature, start, few):
        if c.learned_positions:
            start = min(start, c.learned_positions - len_of(signature))
        one = lambda at, used: prove(signature, few, weights, stand_in, at, kernels, limit, hides[signature.name], used, front=front,
                                     references=references, prefix=signature.name in prefixes)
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

    def run_at_the_end(signature, few):
        """A window one slot shorter than the cache hides slot zero only from the very last token."""
        if len_of(signature) > SHORT and not chooses_slots(signature):
            return 0.0
        return prove(signature, few, weights, stand_in, end(few) - len_of(signature), kernels, limit, hides[signature.name], full=True, front=front, references=references)

    def run_prompt(tokens, part):
        """The ways to run a prompt graph, the fastest first. A refusal counts when it comes from the graph as it is."""
        name, trial = f"prefill_{tokens}", 0
        shortest = tokens == min((n for n in prompts if n > 1), default=0)
        padded = (c.conv_layers and tokens > 1 or not old and (shortest or tokens == 1)) and part in (None, "short")

        def run_it(signature, sizes):
            nonlocal trial
            trial += 1
            shorter = {c.cache: sizes[c.cache]} if c.cache in sizes else {}
            decode = open_model(shorter).signature("decode") if padded else None
            one = lengths.apply(signature, sizes, decode)
            worst = run(signature, 3, one) if part in (None, "start") else 0.0
            if part in (None, "end"):
                worst = max(worst, run_at_the_end(signature, one))
            if padded:
                prove_padded(signature, decode, one, weights, stand_in, kernels, limit, hides[name], front, old, single=shortest and bool(c.conv_layers), rounded=rounded)
            return (trial, worst) if part else worst

        if c.linear_heads:
            # The last state must include every token, even for graphs with
            # identical operators at two lengths.
            return with_own_sizes(lambda sizes: run_it(open_model(sizes).signature(name), sizes), short_cache(c, tokens))
        if old and c.mamba_heads and tokens > 1:
            from .mamba_lengths import shorten

            sizes = short_cache(c, max(32, short_prompt))
            signature = open_model(sizes).signature(name)
            if any(o.kind == "CUMSUM" for o in signature.graph.operators):
                shorten(signature, c)
                return run_it(signature, sizes)
        peers = [n for n in prompts if 1 < n != tokens][-2:] if tokens > SHORT else ()
        if peers:
            sizes = short_cache(lengths.short, short_prompt)
            if sizes and c.cache in (tokens, *(r * tokens for r in c.repeats)):
                # The slice after a sink softmax names the cache width explicitly.
                # Keep that width and shorten only the prompt when the two overlap.
                sizes = {} if c.sinks else {c.cache: Unsure(sizes[c.cache])}
        for others in peers:
            signature = open_model(sizes).signature(name)
            try:
                rename(signature.graph, open_model(sizes).signature(f"prefill_{others}").graph, tokens, others, short_prompt, max(c.conv_length - 1, 0), rotary_tail=bool(c.layer_width))
                return run_it(signature, sizes)
            except (NotAlike, Refused):
                continue
        sizes = short_sizes(lengths.short, tokens)
        if tokens in sizes:
            try:
                return run_it(open_model(sizes).signature(name), sizes)
            except Refused:
                sizes = short_cache(lengths.short, tokens)
        return with_own_sizes(lambda sizes: run_it(open_model(sizes).signature(name), sizes), sizes)

    def end(few):
        return min(few.cache if c.window else c.cache, rows or c.cache)

    def run_decode(sizes):
        decode = open_model(sizes).signature("decode")
        few = lengths.apply(decode, sizes)
        found = [run_at_the_end(decode, few), *(run(decode, at, few) for at in (1, end(few) - 1, *beyond))]
        # A shorter window drops slot zero at a different position. Try both boundaries.
        for cfg in (few, c) if few.window != c.window else (few,):
            if 0 < cfg.window < end(cfg):
                call = decode if cfg is few else model.signature("decode")
                found.append(prove(call, cfg, weights, stand_in, cfg.window, kernels, limit, hides["decode"], full=True, front=front, references=references))
        if sizes and (c.window or chooses_slots(decode)):
            found.append(run_at_the_end(model.signature("decode"), c))
        return max(found)

    # An odd cache length can expand. A table or a window still needs the actual slots.
    beyond = [FAR] if c.cache % 2 and rows is None and not c.window else []
    token = with_own_sizes(run_decode, short_cache(lengths.short, 1))
    if getattr(c, "dash", False):
        decode = model.signature("decode")

        def page(at, mark, previous=None):
            return prove(decode, c, weights, stand_in, at, kernels, limit, hides["decode"],
                         full=True, follow_up=mark, previous_mark=previous)

        # The marker cache checked on the first step is the input to the second.
        last = c.cache-1
        for at in (0, c.cache//2, *range(275, 281), (275+last)//2, last-1):
            token = max(token, page(at, True), page(at+1, False, at))
        token = max(token, page(last, True), page(last, False, 280), page(last, True, 280))
    if getattr(c, "answer_window", None) and c.cache >= c.answer_window + 4:
        token = max(token, prove(model.signature("decode"), c, weights, stand_in, c.cache-2, kernels, limit, hides["decode"], full=True, follow_up=True))
    count = 1 if front or kernels or model.source.address else parallel.workers(c, max(prompts, default=0))
    return max([token] + parallel.prompts(prompts, run_prompt, count))


def read(where, before_layers=None, original=None, *, for_draft=False):
    """`original` is needed for a looped decoder alone."""
    return OldFile(where, before_layers, original, for_draft=for_draft)
