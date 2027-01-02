"""write_graph(config, form, lengths) builds a TFLite decoder without weights. Each prefill_<T> reads T prompt tokens into the cache.
decode reads one token and returns the next scores. Matrices and gains are named "weight:<name>" as in record.py.

Some lines only keep a new graph in step with the published ones: `live_range`, and all that read a field from the last part of record.Config. Who
wants to see how a graph is built can pass over them.
"""
from dataclasses import replace

import numpy as np

from . import (alibi, basis, convolutions, delta_block, half_products, mamba_step, moe_layer, awake,
               head_gate, latent, places, kimi_delta, olmicro, sinks)
from .decoder_shapes import known
from .graph import BOOL, FLOAT32, INT32, OP, Model
from .decoder_limits import close_rotations, stretched_layers
from .operators import HIDDEN_16, activated, cache_update, cut, heads_first, heads_last, layer_norm, live_range, mask_heads, mask_rows, own_frequencies
from .operators import qkv_norm_rope, rms_norm, rope, runtime_bmm, sdpa, swiglu, turned_width
from .parts import forms_of
from .rotation import partial, waves_of_slots

STILL = [1.0, 0.0, 0.0, 0.0]  # a number that does not turn: once itself, and nothing of its partner. A GPU keeps its numbers in groups of four


def write_graph(config, form="published", lengths=(1024, 256, 64, 16, 4, 1), front=None, experts=None):
    """`form` says how the parts of the graph are written: a name, or a dictionary as in parts.py. `front` holds the operators of an old graph that
    stand in front of its layers (front.py), for a Config that speaks of them."""
    if getattr(config, "sage", False):
        from .sage_graph import write
        return write(config, lengths)
    if getattr(config, "inkling", False):
        from .inkling_graph import write
        return write(config, lengths)
    prompt, decode = forms_of(form)
    if close_rotations(config):
        prompt, decode = replace(prompt, rotation="written"), replace(decode, rotation="written")
    if config.blocks and decode.experts == "with_dense":
        from .forms import pack_dense
        config = pack_dense(config, copying=experts is not None)
    known(config, lengths, decode, front)
    if config.kv_scales and decode.cache != "operator":
        raise ValueError("an INT8 cache needs cache.operator")
    if config.parts:
        from .pass_graph import write
        return write(config, lengths)
    if config.mixture and not config.mixture.gate and config.activation != "relu2":
        raise ValueError("experts without a gate need relu2")
    if config.expert_layers and config.mixture is None and experts is None:
        raise ValueError("expert layers need a mixture or expert graphs to copy")
    if decode.router == "with_gate" and config.expert_layers and not set(config.expert_layers) <= set(config.gated_shared) & set(config.shared_layers):
        raise ValueError("router.with_gate needs a gated dense part in every expert layer")
    result = build(config, lengths, front, experts, prompt, decode)
    if prompt.awake == "awake" and config.expert_layers and max(lengths) >= awake.MIN_TOKENS:
        awake.compare(build(config, lengths, front, experts, replace(prompt, awake="off"), decode), result)
    return result


def build(config, lengths, front, experts, prompt, decode):
    model = Model()
    if config.kv_balance:
        model.schema.description = config.kv_balance
    calls = [Call(model.graph(f"prefill_{t}"), config, prompt, t, front) for t in lengths] + [Call(model.graph("decode"), config, decode, front=front)]
    for call in calls:  # all signatures are declared by now, so the bodies of their operators come behind them
        call.experts = experts
        call.build()
        kimi = getattr(decode, "kimi_products", None) == "fp16"
        if decode.products == "fp16" or kimi:
            half_products.insert_casts(call.g, config, kimi=kimi, standard=decode.products == "fp16")
        model.signature(call.g, call.inputs, call.outputs)
    return model.serialize()


class Call:
    """One signature. It reads `tokens` tokens of a prompt, or, without that number, one token and gives the scores of the next.

    Letters in the shapes: T tokens, N hidden size, H query heads, J key heads, D numbers a head, C slots in the cache."""

    def __init__(self, graph, config, form, tokens=None, front=None):
        self.g, self.c, self.form, self.decode, self.t, self.front, self.padded_cache = graph, config, form, tokens is None, tokens or 1, front, False
        if (config.sinks or config.alibi) and form.attention != "written":
            self.form = replace(form, attention="two_products")
        self.short = bool(config.blocks and self.decode and form.steps == "short")
        self.inputs, self.outputs, self.allowed, self.transformed = {}, {}, {}, {}
        self.told = bool(config.places) and not self.decode and form.input != "tokens"  # each token of a prompt brings where it stands
        self.partial = partial(config.frequencies) if config.frequency_layers and config.rope_gain == 1 and form.rotation != "written" else None
        self.stretched_layers = set(range(config.layers)) if self.told else set() if self.partial else stretched_layers(config)
        self.fuses = form.rotation in ("fused", "computed")
        self.turns_rows = not config.latent and self.fuses and config.qk_norm in ("none", "after") and not config.tables and not config.heads_per_layer and not self.told

    def build(self):
        h = self.layers(self.begin())
        if h is not None:
            self.result("logits", self.scores(h))

    def layers(self, h):
        """The hidden state behind the last layer, [1, T, N]. None where a prompt ends at the last cache."""
        g, c = self.g, self.c
        if getattr(c, "hybrid", None):
            from .hybrid_graph import layers

            return layers(self, h)
        end = c.layers
        if c.layer_width:
            groups = self.layer_inputs(h)
            if not self.decode and self.form.end == "cache":
                end = c.writers
        if c.blocks and not self.decode and self.form.end == "cache":
            end = max((i + 1 for i, block in enumerate(c.blocks) if block in "M*"), default=c.layers)
        chains = awake.Chains(self) if self.form.awake == "awake" and self.t >= awake.MIN_TOKENS else None
        modes = self.form.attention
        if isinstance(modes, tuple) and len(modes) != c.layers:
            raise ValueError("Give each layer one attention form.")
        for layer in range(end):
            if isinstance(modes, tuple):
                self.form = replace(self.form, attention=modes[layer])
                self.live = self.inputs["param_tensor"] if modes[layer] == "two_products" else self.live_with_count
            name = f"{layer}."
            self.c = replace(c, heads=c.heads_at(layer), heads_per_layer=()) if c.heads_per_layer else c
            if c.layer_width:
                self.c = replace(c, head_dim=c.width_at(layer))
            self.rotation = self.c
            if self.partial and layer in c.frequency_layers:
                self.rotation = replace(self.c, frequency_layers=(), max_timescale=self.partial[0])
            self.rotated = layer not in c.unrotated
            self.q_scale = c.q_scale if self.rotated else (c.unrotated_q_scale or c.q_scale)
            if c.inverse_layer_scale:
                self.q_scale = float(np.float32(self.q_scale)) / (layer + 1)
            self.stretched = self.rotated and layer in self.stretched_layers
            last = layer == end - 1 and not self.decode and self.form.end == "cache"
            x = self.norm_in_front(h, name + "in_norm")
            if c.blocks and c.blocks[layer] in "-E":
                shared = layer in c.expert_layers
                if shared and c.mixture.inside:
                    y = self.routed(layer, x, name)
                else:
                    up = self.linear(x, name + "up", c.shared_width if shared else c.ffn)
                    g.sub.operators[-1].builtinOptions.fusedActivationFunction = 1  # RELU
                    y = self.linear(g.each(OP.SQUARE, up), name + "down", c.hidden)
                    if shared:
                        y = g.add(y, self.routed(layer, x, name))
                h = g.add(h, y)
                self.passed(layer, h)
                continue
            parallel = c.parallel_attention
            if c.mamba_heads and layer in c.conv_layers:
                y = self.mamba_layer(layer, x, last)
                if parallel and not last:
                    other = self.linear(y, name + "mo", c.hidden)
            if c.linear_heads and layer in c.conv_layers:
                y = self.state_layer(layer, x)
            elif layer in c.conv_layers and not c.mamba_heads:
                y = self.convolution(layer, x)
            elif c.layer_width and c.owners[layer] != layer:
                q = self.query(x, name)
                k, v = (self.outputs[f"kv_cache_{part}_{c.owners[layer]}"] for part in "kv")
                y = self.attend(q, k, v, None, layer in c.window_layers)
            elif getattr(c, "dash", False):
                from .ocr_dash import attention
                y = attention(self, layer, x, last)
            elif parallel or layer not in c.conv_layers:
                q, k, v = latent.project(self, x, name, not last) if c.latent or c.query_rank else self.project(x, name, with_q=not last)
                k, v = self.remember(layer, k, v)
                if not last:
                    self.layer_name = name
                    y = self.attend(q, k, v, self.head_gate(x, name), near=layer in c.window_layers)
            self.c = c
            if last:
                return None
            if c.latent or c.query_rank and layer not in c.conv_layers:
                y = latent.contents(self, y)
            y = self.linear(y, name + "o", c.hidden, c.o_bias)
            incoming = h
            h = g.add(h, self.norm_behind(g.add(other, y) if parallel else y, name + "attn_post_norm"))
            if c.blocks:
                self.passed(layer, h)
                continue
            x = x if c.side_by_side else self.norm_in_front(incoming if c.parallel_mlp else h, name + "post_norm")
            if layer in c.expert_layers:
                y = moe_layer.with_dense(self, layer, x, chains)
            else:
                y = self.feed_forward(x, name)
            h = g.add(h, self.norm_behind(y, name + "ffn_post_norm"))
            if c.layer_width:
                part = g.slice(groups, [0, 0, layer * c.layer_width], [1, self.t, c.layer_width])
                gate = activated(g, self.linear(h, name + "layer_gate", c.layer_width), c.activation)
                out = self.linear(g.multiply(gate, part), name + "layer_out", c.hidden)
                h = g.multiply(g.add(h, self.stream_norm(out, name + "layer_norm")), g.number(c.factors[layer]))
            if layer in c.norms_between:
                h = self.stream_norm(h, "norm")
                if c.back_between:
                    h = g.add(h, self.linear(h, "back", c.hidden))
            if layer in c.vectors_between and (self.told or not c.places):
                h = g.add(h, places.extra(self, layer) if self.told else self.copied.between(layer))
            self.passed(layer, h)
        return h

    def routed(self, layer, x, name):
        if self.experts is None:
            return moe_layer.write(self, layer, x)
        branch = self.experts.parts[self.g.sub.name][layer]
        if self.short:
            return branch.short(self.experts.tables, self, layer, x)
        return branch.copy(self.experts.tables, self, x, name)

    def mamba_layer(self, layer, x, last):
        return mamba_step.layer(self, layer, x, last)

    def state_layer(self, layer, x):
        return (kimi_delta if self.c.query_rank else olmicro if self.c.channels_apart else delta_block).layer(self, layer, x)

    def passed(self, layer, h):
        """`h` stands behind `layer` now. A graph with a draft model inside keeps some of these: see drafted.py."""

    def scores(self, h, all_rows=False):
        """The scores of the token behind the last row, or behind every row."""
        g, c = self.g, self.c
        h = self.stream_norm(h, "norm")
        if self.t > 1 and not all_rows:
            h = g.slice(h, [0, self.t - 1, 0], [1, 1, c.hidden])
        if c.back_at_head:
            h = g.add(h, self.linear(h, "back", c.hidden))
        scores = self.linear(h, "head", c.vocab, c.head_bias)
        if getattr(c, "dash", False):
            from .ocr_dash import guard
            return guard(self, scores)
        if c.logit_cap:
            # Combine the output multiplier and the division before tanh.
            reduced = self.scaled(scores, c.logit_scale / c.logit_cap)
            return self.scaled(g.each(OP.TANH, reduced), c.logit_cap)
        scores = self.scaled(scores, c.logit_scale)
        if c.layer_width and c.cap:
            scores = g.multiply(g.each(OP.TANH, g.multiply(scores, g.number(1 / c.cap))), g.number(c.cap))
        return scores

    def layer_inputs(self, h):
        g, c = self.g, self.c
        size = [1, self.t, c.layers, c.layer_width]
        width = c.layers * c.layer_width
        projected = self.linear(h, "layer_projection", width)
        groups = g.reshape(g.multiply(projected, g.number(c.projection_scale)), size)
        groups = rms_norm(g, groups, g.weight("projection_norm", [c.layer_width]), c)
        mixed = g.add(groups, self.inputs["per_layer_embeddings"])
        return g.reshape(g.multiply(mixed, g.number(c.group_scale)), [1, self.t, width])

    def port(self, name, shape, type=FLOAT32):
        self.inputs[name] = self.g.tensor(shape, type, name)
        return self.inputs[name]

    def result(self, name, x):
        self.g.sub.tensors[x].name = "out_" + name
        self.outputs[name] = x

    def dense_gate(self, x, prefix):
        score = self.linear(x, prefix + "shared_gate", 1, pad=self.form.gate == "four_rows")
        return self.g.each(OP.LOGISTIC, score)

    def linear(self, x, name, rows, bias=False, pad=False):
        if self.c.basis and name.rpartition(".")[2] not in ("a", "b", "ba"):
            if x not in self.transformed:
                self.transformed[x] = basis.apply(self.g, x, self.c.basis)
            x = self.transformed[x]
        # A GPU can share a float dot product among threads for groups of four rows.
        height = rows + (-rows % 4 if pad else 0)
        weight = self.g.weight(name, [height, self.g.shapes[x][-1]])
        y = self.g.linear(x, weight, self.g.weight(name + "_bias", [height])) if bias else self.g.linear(x, weight)
        return self.g.slice(y, [0, 0, 0], [1, self.t, rows]) if height != rows else y

    def scaled(self, x, factor):
        return x if factor == 1 else self.g.multiply(x, self.g.number(factor))

    # The inputs

    def token_rows(self, ids, count, *, target=False):
        """Only lookups see the raised scales. Prompt vectors already have the original size."""
        c, g = self.c, self.g
        rows = g.op(OP.EMBEDDING_LOOKUP, [ids, g.weight("embed", [c.vocab, c.hidden])], [count, c.hidden])
        if c.token_lift:
            from .table_lift import PREFIX

            power, fold = c.token_lift
            gain = float(c.embed_scale) if target and fold else 1.
            g.sub.tensors[rows].name = f"{PREFIX}{power}_{gain}"
            rows = g.multiply(rows, g.number(gain * 2.**-power))
        return rows

    def begin(self):
        """Declares the inputs and returns the vectors of the tokens, [1, T, N]."""
        g, c, t = self.g, self.c, self.t
        as_is = c.decode_input if self.decode else c.prefill_input
        vectors = (as_is if self.form.input == "as_is" else self.form.input) == "embeddings"
        if c.input_width and not vectors:
            raise ValueError("the input `embeddings` holds more than the vector of a token, so a graph can not look it up by itself")
        h = self.port("embeddings", [1, t, places.width(c)]) if vectors else self.port("tokens", [1, t], INT32)
        if c.layer_width:
            if not vectors or self.form.rotation == "written":
                raise ValueError("use both embedding inputs and rotary operators for per-layer embeddings")
            self.port("per_layer_embeddings", [1, t, c.layers, c.layer_width])
        self.input_pos = self.port("input_pos", [t], INT32)
        self.mask = self.port("mask", [1, 1, t, c.cache], BOOL if self.form.mask == "bool" else FLOAT32)
        if self.form.cache == "operator" and not getattr(c, "hybrid", None):
            self.live = self.live_with_count = self.port("param_tensor", [1, 1, 1, 7], INT32)
            # The fourth field is only used for ring caches.
            if not self.short and self.form.attention != "two_products" and (not c.blocks or "*" in c.blocks):
                self.live = self.live_with_count = live_range(g, self.live)
        if self.form.rotation != "written" and (not c.blocks or "*" in c.blocks):
            self.positions = g.reshape(self.input_pos, [1, t])
        self.looked_up = {}  # h as the table of the tokens gives it, [T, N]: a norm over groups of channels cuts that
        if not vectors:
            rows = self.token_rows(g.reshape(h, [t]), t, target=True)
            h = g.reshape(rows, [1, t, c.hidden])
            self.looked_up[h] = rows
        if c.learned_positions:
            table = g.weight("position", [c.learned_positions, c.hidden])
            rows = g.op(OP.EMBEDDING_LOOKUP, [self.input_pos, table], [t, c.hidden])
            h = g.add(h, g.reshape(rows, [1, t, c.hidden]))
        # Cosine and sine, once for all layers of a kind: False for those that turn by theta, True for the stretched ones.
        self.waves = {}
        if getattr(c, "dash", False):
            from .ocr_dash import begin
            begin(self)
            self.vectors_in = h
            return h
        h = self.vectors_in = places.begin(self, h)
        if self.front:
            self.copied = self.front.copy(g.sub.name, g, self.inputs)
        if c.input_width:
            h = self.copied.hidden
        if vectors or not c.token_lift or not c.token_lift[1]:
            h = self.scaled(h, c.embed_scale)
        if c.embed_norm:
            h = rms_norm(g, h, g.constant(np.ones(c.hidden), [c.hidden]), c)
        if c.table_norm:
            h = self.stream_norm(h, "table_norm")
        if c.alibi:
            self.position_bias = g.constant(alibi.rows(c, np.arange(c.cache)), [1, c.heads, 1, c.cache], name="alibi")
        if self.decode and c.unrotated and (c.alibi or c.mamba_heads or c.channels_apart and not self.fuses):
            # Even without rotation the runtime writes the next position on the GPU.
            h = g.add(h, g.cast(g.op(OP.MINIMUM, [self.input_pos, g.integers([0])], [1], INT32)))  # no position is below 0
        if self.form.rotation == "written" and not c.blocks and not c.learned_positions and not c.alibi and len(self.stretched_layers) < c.layers:
            self.waves[False] = self.compute_waves(own_frequencies(c))
        if self.stretched_layers and not self.told:
            if c.given_rotation and (self.front.table is None or self.form.rotation == "computed"):
                self.waves[True] = self.given_factors() if self.turns_rows else tuple(g.reshape(x, [1, 1, t, c.head_dim]) for x in self.copied.turn)
            elif self.turns_rows:
                self.waves[True] = self.compute_factors() if self.form.rotation == "computed" else self.look_up_factors()
            elif self.form.rotation in ("written", "computed") and not c.given_rotation:
                self.waves[True] = self.compute_waves(c.frequencies, c.rope_gain)
            else:
                self.waves[True] = self.look_up_waves()
        return h

    def float_positions(self):
        """The positions of the tokens as floating point numbers, [1, T, 1]."""
        g, t = self.g, self.t
        p = g.cast(g.reshape(self.input_pos, [1, 1, t]))
        return g.reshape(p, [1, t, 1]) if t > 1 else p

    def times_row(self, p, row):
        """[1, T, 1] times a row of numbers: [1, T, as many]."""
        return self.g.op(OP.MUL, [p, self.g.constant(row, [len(row)])], [1, self.t, len(row)])

    def compute_waves(self, table, gain=1.0):
        """Cosine and sine [1, T, n] of position * frequency for the n numbers of a head that turn, for the row of frequencies `table`, or out of the
        two tables that an old file holds. Both halves of the n have the same."""
        g, c, t, half = self.g, self.c, self.t, len(table)
        if c.tables:
            rows = (g.gather(g.weight(name, [c.cache, 2 * half]), self.input_pos) for name in ("cos", "sin"))
            return tuple(g.reshape(x, [1, t, 2 * half]) for x in rows)
        angle = self.times_row(self.float_positions(), table)
        angle = g.concat([angle, angle], 2)
        return self.scaled(g.each(OP.COS, angle), gain), self.scaled(g.each(OP.SIN, angle), gain)

    def look_up_waves(self):
        """Cosine and sine [1, 1, T, n] of every position from one table."""
        g, c, t, d = self.g, self.c, self.t, turned_width(self.c, stretched=True)
        if c.tables:
            return tuple(g.reshape(x, [1, 1, t, d]) for x in self.compute_waves(c.frequencies))
        cosine, sine = waves_of_slots(self.c, self.front)
        rows = g.reshape(self.look_up([cosine, cosine, sine, sine]), [1, 1, t, 2 * d])
        return tuple(g.slice(rows, [0, 0, 0, at], [1, 1, t, d]) for at in (0, d))

    def look_up_factors(self):
        """What `turn_row` multiplies the joined row by, [1, T, (H + 2 J) D] each: cosine and sine for the numbers of q and k that turn, one
        and zero for all others."""
        cosine, sine = waves_of_slots(self.c, self.front)
        rows = self.look_up([cosine, sine, -sine, np.tile(STILL, (len(cosine), 1))])
        return self.factors(self.g.reshape(rows, [1, self.t, 3 * cosine.shape[1] + 4]))

    def given_factors(self):
        """The same from the cosine and sine that operators in front of the layers make, which are alike for both halves of a head."""
        g, t, half = self.g, self.t, self.c.head_dim // 2
        cosine, sine = (g.slice(g.reshape(x, [1, t, 2 * half]), [0, 0, 0], [1, t, half]) for x in self.copied.turn)
        return self.factors(g.concat([cosine, sine, g.multiply(sine, g.number(-1)), g.constant(np.tile(STILL, (t, 1)), [1, t, 4])], 2))

    def compute_factors(self):
        """The same with cosine and sine that the graph computes from the position. No constant may have a row for every token: the proof could not make
        the graph of a prompt shorter then, and would take several times as long."""
        g, c, t = self.g, self.c, self.t
        p = self.float_positions()
        angle = self.times_row(p, c.frequencies)
        cosine, sine = (self.scaled(g.each(x, angle), c.rope_gain) for x in (OP.COS, OP.SIN))
        still = g.constant(STILL, [1, 1, 4]) if t == 1 else g.add(self.times_row(p, [0.0] * 4), g.constant(STILL, [4]))
        return self.factors(g.concat([cosine, sine, g.each(OP.NEG, sine), still], 2))

    def factors(self, rows):
        """`rows` [1, T, 3 n + 4] hold cosine, sine and minus sine of n pairs, and STILL."""
        g, c, half = self.g, self.c, (self.g.shapes[rows][2] - 4) // 3

        def columns(first, second, rest):
            places = np.full([c.heads + 2 * c.kv_heads, c.head_dim], rest)
            places[: c.heads + c.kv_heads, : 2 * half] = np.r_[first : first + half, second : second + half]
            return g.gather(rows, g.integers(places.reshape(-1)), 2)

        return columns(0, 0, 3 * half), columns(2 * half, half, 3 * half + 1)

    def look_up(self, parts):
        """The rows of a table for the positions of the tokens, [T, width]."""
        table = np.concatenate(parts, 1)
        return self.g.op(OP.EMBEDDING_LOOKUP, [self.input_pos, self.g.constant(table, table.shape)], [self.t, table.shape[1]])

    # Norms

    def norm_in_front(self, x, name):
        return x if self.c.norms_behind else self.stream_norm(x, name)

    def norm_behind(self, x, name):
        if self.c.post_norm_eps:
            return rms_norm(self.g, x, self.g.weight(name, [self.c.hidden]), self.c, epsilon=self.c.post_norm_eps)
        return self.stream_norm(x, name) if self.c.norms_behind or self.c.extra_norms else x

    def stream_norm(self, x, name):
        """A norm on the hidden state. With groups of channels every group has a mean square of its own: the operator then gets a
        gain of ones, and the gain of all channels follows."""
        g, c = self.g, self.c
        if c.centered_norms:
            y = layer_norm(g, x, g.weight(name, [1, 1, c.hidden]), c.norm_eps)
            return g.add(y, g.weight(name + "_bias", [1, 1, c.hidden])) if c.layer_norm_bias else y
        if c.norm_groups == 1:
            return rms_norm(g, x, g.weight(name, [c.hidden]), c)
        width = c.hidden // c.norm_groups
        x = g.reshape(self.looked_up.get(x, x), [1, self.t, c.norm_groups, width])
        x = rms_norm(g, x, g.constant(np.ones(width), [width]), c)
        return g.multiply(g.reshape(x, [1, self.t, c.hidden]), g.weight(name, [1, 1, c.hidden]))

    # q, k and v: q and k leave this part turned, as [1, n, T, D], and v as the cache takes it

    def query(self, x, name):
        g, c = self.g, self.c
        self.q_has_scale = False
        row = self.linear(x, name + "q", c.heads * c.head_dim)
        if self.fuses:
            gain = g.weight(name + "qn", [c.head_dim])
            return qkv_norm_rope(g, row, self.positions, self.rotation, 1., True, [gain], query_only=True)[0]
        return self.finished(heads_first(g, row, c.head_dim), name + "qn")

    def project(self, x, name, with_q):
        """`with_q` is False in the last layer of a prompt that ends at the cache."""
        g, c, d = self.g, self.c, self.c.head_dim
        self.q_has_scale = False
        if self.form.projection == "apart" or c.layer_width and not with_q:
            return self.project_apart(x, name, with_q)
        row = self.linear(x, name + "qkv", c.joined, c.qkv_bias)
        if self.stretched and self.turns_rows:
            row, self.rotated, self.stretched = self.turn_row(row), False, False  # q and k are turned now; what follows only cuts and scales
        # The fused operator can not leave q out, turns whole heads by theta alone, and has its norms on each head. A GPU adds the squares of
        # a head half to half, which misses some of them unless the width is a power of two; that matters where the model has such a norm.
        fits = (turned_width(c) == d or not self.rotated) and (c.qk_norm == "none" or c.qk_norm != "whole" and d & (d - 1) == 0)
        if self.fuses and with_q and not self.stretched and fits:
            return self.project_fused(row, name)
        if self.fuses and with_q and c.channel_gates and c.qk_norm == "before" and d & (d - 1) == 0:
            # Only the first part of the head turns, and its pairs do not span the whole head.
            q, k, v = self.project_fused(row, name, turn=False)
            return self.turn(q), self.turn(k), v
        if self.fuses and with_q and (c.given_rotation or self.told or getattr(c, "dash", False)) and fits and c.qk_norm != "after":
            q, k, v = self.project_fused(row, name, turn=False)  # it only cuts the row and puts the norms on q and k
            return self.turn(q), self.turn(k), v
        *pair, v = cut(g, row, c, with_q)
        pair = [self.whole_norm(x, name + n) for x, n in zip(pair, ("qn", "kn"))]
        if c.rope_order == "late":  # all heads first, then the rotations
            pair = [x if x is None else heads_first(g, x, d) for x in pair]
            v = heads_last(g, v, d) if self.t > 1 else v
            return *(self.finished(x, name + n) for x, n in zip(pair, ("qn", "kn"))), self.laid_out(v)
        q, k = (x if x is None else self.finished(heads_first(g, x, d), name + n) for x, n in zip(pair, ("qn", "kn")))
        return q, k, self.laid_out(v)

    def project_fused(self, row, name, turn=None):
        g, c = self.g, self.c
        self.q_has_scale = c.qk_norm == "none"
        gains = None if self.q_has_scale else [self.head_gain(name + n) for n in ("qn", "kn")]
        q, k, v = qkv_norm_rope(g, row, self.positions, self.rotation, self.q_scale, self.rotated if turn is None else turn, gains)
        return (g.multiply(q, gains[0]), g.multiply(k, gains[1]), v) if c.qk_norm == "after" else (q, k, v)

    def project_apart(self, x, name, with_q):
        g, c, d = self.g, self.c, self.c.head_dim
        q = heads_first(g, self.whole_norm(self.linear(x, name + "q", c.heads * d, c.qkv_bias), name + "qn"), d) if with_q else None
        k = heads_first(g, self.whole_norm(self.linear(x, name + "k", c.kv_heads * d, c.qkv_bias), name + "kn"), d)
        v = self.linear(x, name + "v", c.kv_heads * d, c.qkv_bias)
        return self.finished(q, name + "qn"), self.finished(k, name + "kn"), self.laid_out(v)

    def finished(self, x, name):
        """q or k with its heads first: its norm, where the model has one, and its rotation."""
        c = self.c
        if x is None:
            return x
        if c.qk_norm == "before":
            x = self.head_norm(x, name)
        if self.rotated:
            x = self.turn(x)
        return self.head_norm(x, name) if c.qk_norm == "after" else x

    def laid_out(self, v):
        """[1, J, T, D] for the operator of the cache, [1, J, D, T] for a slice update."""
        g, d = self.g, self.c.head_dim
        if self.form.cache == "operator":
            v = heads_first(g, v, d)
            if self.c.layer_width:
                v = rms_norm(g, v, g.constant(np.ones(d), [d]), self.c)
            return v
        return g.reshape(v, [1, self.c.kv_heads, d, 1]) if self.t == 1 else g.transpose(heads_last(g, v, d), [0, 2, 3, 1])

    def head_gain(self, name):
        d = self.c.head_dim
        if self.c.unit_qk:
            # With no learned gain the composite can carry the entire query scale.
            query = name.endswith(".qn")
            self.q_has_scale |= query
            return self.g.constant(np.full(d, self.q_scale if query else 1.), [d])
        return self.g.weight(name, [d])

    def head_norm(self, x, name):
        return rms_norm(self.g, x, self.head_gain(name), self.c)

    def whole_norm(self, x, name):
        """One norm over all heads of q, or of k, at once, where the model has such."""
        return x if x is None or self.c.qk_norm != "whole" else rms_norm(self.g, x, self.g.weight(name, [self.g.shapes[x][-1]]), self.c)

    def turn(self, x):
        """Where only the first numbers of each head turn, they are cut off, turned by themselves, and put back in front of the others. The
        GPU's operators know a proportion too, but they pair number i with i + D / 2, not with the middle of the part that turns."""
        g, (*front, d), n = self.g, self.g.shapes[x], turned_width(self.c, self.stretched)
        if n < d:
            part, rest = g.slice(x, [0, 0, 0, 0], [*front, n]), g.slice(x, [0, 0, 0, n], [*front, d - n])
            return g.concat([self.turn(part), rest], 3)
        if self.form.rotation != "written" and not self.stretched:
            return rope(g, x, self.positions, self.rotation)
        cosine, sine = self.waves[self.stretched]
        half = [*front, d // 2]
        y, a, b = g.multiply(x, cosine), g.slice(x, [0, 0, 0, 0], half), g.slice(x, [0, 0, 0, half[-1]], half)
        return g.add(y, g.multiply(g.concat([g.multiply(b, g.number(-1)), a], 3), sine))

    def turn_row(self, row):
        """The joined row [1, T, (H + 2 J) D] with q and k turned: every number times its cosine, and its partner in the other half of the part
        that turns times the sine."""
        g, c, half = self.g, self.c, turned_width(self.c, stretched=True) // 2
        partners = np.arange(c.joined).reshape(-1, c.head_dim)
        q_and_k = np.s_[: c.heads + c.kv_heads, : 2 * half]  # the numbers of v stay where they are
        partners[q_and_k] = np.roll(partners[q_and_k], half, axis=1)
        cosine, sine = self.waves[True]
        return g.add(g.multiply(row, cosine), g.multiply(g.gather(row, g.integers(partners.reshape(-1)), 2), sine))

    def convolution(self, layer, x):
        g, n, length = self.g, self.c.hidden, self.c.conv_length
        port, count = f"kv_cache_c_{layer}", None
        if self.t > 1:
            if layer == self.c.conv_layers[0]:
                self.real = convolutions.real_tokens(g, self.mask, self.t)
            flags, count = self.real
            x = g.multiply(x, flags)
        row = self.linear(x, f"{layer}.abc", 3 * n)
        state = self.port(port, [1, length - 1, n])
        y, new = convolutions.step(g, row, state, g.weight(f"{layer}.filter", [1, length, n]), count)
        self.result(port, new)
        return y

    # Cache

    def remember(self, layer, k, v):
        """Writes k and v into the cache of the layer and returns the whole cache, [1, J, C, D] and [1, J, D, C]."""
        g, c, d = self.g, self.c, self.c.head_dim
        written = self.form.cache == "written"
        if not hasattr(self, "starts"):
            self.starts = self.first_places(written)
        kd, vd = (c.turned, c.kv_rank) if getattr(self.form, "kimi_cache", None) == "split" else (d, d)
        k_cache = self.port(f"kv_cache_k_{layer}", [1, c.kv_heads, c.cache, kd])
        v_cache = self.port(f"kv_cache_v_{layer}", [1, c.kv_heads, vd, c.cache])
        if c.kv_scales:
            for port, step in zip((k_cache, v_cache), c.kv_scales[layer], strict=True):
                g.cache_scale(port, step)
        if written:
            k, v = g.update(k_cache, k, self.starts[0]), g.update(v_cache, v, self.starts[1])
        else:
            k, v = cache_update(g, k, v, self.live, k_cache, v_cache, *self.starts, padded=self.padded_cache)
        self.result(f"kv_cache_k_{layer}", k)
        self.result(f"kv_cache_v_{layer}", v)
        return k, v

    def first_places(self, written):
        """Where new entries begin: [0, 0, position, 0] in the cache of k, [0, 0, 0, position] in that of v."""
        g = self.g
        first = self.input_pos if self.t == 1 else g.slice(self.input_pos, [0], [1])
        # A scalar reshape needs an empty shape vector. Keep the position as a vector here.
        m = self.c.mixture
        if written and not (self.c.query_rank and m and m.experts == 2 * m.groups):
            first, zero = g.reshape(first, []), g.constant([0], [], INT32)
            return g.pack([zero, zero, first, zero]), g.pack([zero, zero, zero, first])
        zero = g.integers([0])
        return g.concat([zero, zero, first, zero], 0), g.concat([zero, zero, zero, first], 0)

    def attend(self, q, k, v, gate, near):
        """softmax(q k^T, masked) v, as [1, T, H D], or [1, H D] for one token. `gate` [1, T, H] holds a factor for each head, or is None. `near`:
        the layer sees only the tokens in its window."""
        if isinstance(q, tuple):
            return latent.split_attention(self, q, k, v, gate)
        if self.c.query_rank and getattr(self.form, "kimi_values", None) == "latent":
            return latent.value_attention(self, q, k, v, gate)
        g, c, t, kind = self.g, self.c, self.t, self.form.attention
        h, j, d = c.heads, c.kv_heads, c.head_dim
        if not self.q_has_scale:
            q = self.scaled(q, self.q_scale)
        key = near, h // j
        if key not in self.allowed:
            self.allowed[key] = self.allowed_slots(near)
        allowed = self.allowed[key]

        def normalize(scores):
            return sinks.softmax(self, scores) if c.sinks else g.softmax(scores)

        if kind == "written":
            scores = g.product(g.reshape(q, [1, j, h // j * t, d]), k)
            if c.alibi:
                scores = alibi.add(self, scores)
            y = g.product(normalize(g.add(scores, allowed)), v)
        elif kind == "two_products":
            scores = runtime_bmm(g, g.reshape(q, [1, j, h // j * t, d]), k, self.live, values=False)
            # The mask selects. A mask that is added right behind the product would be merged into it on a GPU, and the slots behind
            # the last used one, which the product leaves out, would keep whatever they held.
            if c.alibi:
                scores = alibi.add(self, scores)
            y = runtime_bmm(g, normalize(g.select(allowed, scores, g.number(HIDDEN_16))), v, self.live, values=True)
        elif kind == "rows":
            y = sdpa(g, g.reshape(q, [1, j, h // j, d]), k, v, allowed, self.live, causal=False)
        elif c.layer_width and t == 1:
            return sdpa(g, q, k, v, allowed, self.live, causal=False, flat=True)
        else:  # told that it is causal, a GPU drops the mask, and the window with it
            y = sdpa(g, q, k, v, allowed, self.live, causal=not near and (c.decode_causal if t == 1 else c.prefill_causal))
        if t == 1:  # a norm behind the attention wants the axis of the tokens
            return g.reshape(self.gated(y, gate), [1, 1, h * d] if c.norms_behind or c.extra_norms else [1, h * d])
        y = y if kind == "one_operator" else g.reshape(y, [1, h, t, d])
        return g.reshape(self.gated(g.transpose(y, [0, 2, 1, 3]), gate), [1, t, h * d])

    def head_gate(self, x, name):
        """A factor for each head, [1, T, H], from the input of the layer; None where the model has no such gate."""
        if self.c.channel_gates:
            return self.g.each(OP.LOGISTIC, self.linear(x, name + "channel_gate", self.c.heads * self.c.head_dim))
        return head_gate.activate(self.g, self.linear(x, name + "head_gate", self.c.heads), self.c.head_activation) if self.c.head_gates else None

    def gated(self, y, gate):
        """What each head found, times its factor. The heads of a token follow each other in y, and D numbers of each lie on its last axis."""
        if self.c.channel_gates:
            return self.g.multiply(self.g.reshape(y, self.g.shapes[gate]), gate)
        return y if gate is None else self.g.multiply(y, self.g.reshape(gate, self.g.shapes[y][:-1] + [1]))

    def in_window(self):
        """True from the first slot of the window of each token on, [1, 1, T, C]; the mask hides the slots behind the token. A token lies in the slot
        that its position names. All of this is in whole numbers, which a GPU does not round. The length of the window has a constant of its own, which
        says no shape: a prompt can have as many tokens."""
        g, c, t = self.g, self.c, self.t
        before = g.subtract(g.reshape(self.input_pos, [1, 1, t, 1]), g.constant([c.window], [1, 1, 1, 1], INT32))
        return g.op(OP.GREATER, [g.constant(np.arange(c.cache), [1, 1, 1, c.cache], INT32), before], [1, 1, t, c.cache], BOOL)

    def allowed_slots(self, near):
        """The mask as the attention of this form takes it; all layers of a kind share it."""
        g, c, mask = self.g, self.c, self.mask
        if near and c.position_window:
            # These layers see every slot in the window even where the input mask hides some of them.
            at = g.reshape(self.input_pos, [1, 1, self.t, 1])
            slots = g.constant(np.arange(c.cache), [1, 1, 1, c.cache], INT32)
            mask = g.op(OP.GREATER_EQUAL, [at, slots], g.shapes[mask], BOOL)
            if self.form.attention == "written":
                mask = g.select(mask, g.number(0), g.number(HIDDEN_16))
        if self.form.attention == "written":
            group = c.heads // c.kv_heads
            mask = g.select(self.in_window(), mask, g.number(HIDDEN_16)) if near else mask
            return g.concat([mask] * group, 2) if group > 1 else mask
        if g.types[mask] == FLOAT32:
            mask = g.op(OP.EQUAL, [mask, g.number(0)], g.shapes[mask], BOOL)
        if near:
            mask = g.op(OP.LOGICAL_AND, [mask, self.in_window()], g.shapes[mask], BOOL)
        if self.form.attention == "two_products":
            if self.short or getattr(self.form, "flint_mask", None) == "broadcast":
                return mask  # SELECT_V2 broadcasts the one query row across all heads.
            return mask_rows(g, mask, c.heads // c.kv_heads)
        return mask_heads(g, mask, c.kv_heads) if self.form.attention == "rows" else mask

    def feed_forward(self, x, name, width=None):
        g, c = self.g, self.c
        width = width or c.ffn
        factor = c.gate_scale if c.mamba_heads else 1
        if c.ungated:
            y = activated(g, self.linear(x, name + "up", width, c.mlp_bias), c.activation)
        elif c.activation == "relu2":
            up = self.linear(x, name + "up", width)
            y = g.each(OP.SQUARE, g.each(OP.RELU, up))
        elif self.form.feed_forward == "joined" and c.activation in ("silu", "gelu_tanh"):
            row = self.linear(x, name + "gu", 2 * width, c.mlp_bias)
            if factor != 1:  # only the gate has it
                row = g.multiply(row, g.constant(np.repeat([factor, 1], width), [2 * width]))
            y = swiglu(g, row, gelu=c.activation == "gelu_tanh")
        else:
            gate = activated(g, self.scaled(self.linear(x, name + "gate", width, c.mlp_bias), factor), c.activation)
            y = g.multiply(gate, self.linear(x, name + "up", width, c.mlp_bias))
        out = self.linear(y, name + "down", c.hidden, c.mlp_bias)
        return self.scaled(out, c.down_scale)
