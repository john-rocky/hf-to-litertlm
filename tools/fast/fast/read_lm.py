"""Reads a finished .litertlm file: the Config of its decoder, and a Matrix for every weight.

    old = read(path)            or an https address; only the graph is read
    old.prove()                 raises Refused where the Config does not describe what the graph computes

Sizes come from the shapes, scales and frequencies from the constants on the way of the numbers, and all layers must agree. Nothing
is guessed: what is found is compared with a plain decoder, number by number (prove.py), before anything is written.
"""
import math
from dataclasses import replace

import numpy as np

from . import accounted
from .attributes import compare
from .container import Container
from .errors import Refused
from .fields import open_graph
from .flow import Flow
from .front import Front, vectors_between
from .kinds import check_notes, check_ports, check_signatures, compiled, no_decoder, section_names
from .layers import Layer, alike
from .lengths import SHORT, NotAlike, free, holds_numbers, rename, short_cache, short_sizes
from .old_graph import OUTSIDE, Model
from .padded import prove_padded
from .prove import LIMIT, PASSING, Weights, prove
from .record import Config
from .roles import Roles, hidden_values
from .rotation import COMPARES, in_config, in_pieces
from .simulate import Stacked
from .stored import StoredMatrix, StoredRow
from .tables import loses_length, table_of, with_tables  # noqa: F401

ROWS = ("norm", "qn", "kn", "_bias")  # weights that are one row of 32-bit numbers
FAR = (1 << 17) - 1  # a position near the end of the longest contexts


class OldFile:
    """What a finished file holds. `config` and `matrices` are in the terms of record.py."""

    def __init__(self, where):
        self.container = Container(where)
        self.section, self.model = self._decoder()
        self.decode = self.model.signature("decode")
        check_ports(self.decode)
        self.lengths = check_signatures(self.model.signature_names)
        for tokens in self.lengths:
            check_ports(self.model.signature(f"prefill_{tokens}"))
        self.roles = Roles(Flow(self.decode))
        self.matrices = self._matrices()
        self.config = self._config()
        c = self.config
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
        return found[0]

    def _weights(self, group, own):
        name, _, other = group.partition(":")
        return self.container.weights_of(other.lower() or own.model_type) if name == OUTSIDE else None

    def _stored(self, name, value, runs=None):
        kind = StoredRow if name.endswith(ROWS) else StoredMatrix
        return kind(self.decode.graph, self.roles.flow.tensors[value], runs)

    def _matrices(self):
        return {name: self._stored(name, value, self.roles.rows[name]) for name, value in self.roles.tensors.items()}

    def _config(self):
        roles, m, tables = self.roles, self.matrices, {}
        layers = [Layer(roles, i, tables) for i in range(roles.layers)]
        rotated = [x for x in layers if x.rotations]
        if not rotated:
            raise Refused("The heads are not turned by their positions; this tool takes models with rotary positions.")
        unrotated = [x for x in layers if not x.rotations]
        shared = {
            field: alike(some, field, words)
            for some, field, words in (
                (rotated, "q_scale", "scales its attention in another way"),
                (rotated, "given", "gets the cosine and sine of its rotation in another way"),
                (rotated, "turned", "turns another part of its heads"),
                (layers, "epsilon", "has another epsilon in its norms"),
                (layers, "norm_groups", "has norms of another width"),
                (rotated, "qk_norm", "has its norms on q and k in another place"),
            )
        }
        if unrotated:
            shared["unrotated"] = tuple(x.layer for x in unrotated)
            scale = alike(unrotated, "q_scale", "scales its attention in another way")
            shared["unrotated_q_scale"] = 0.0 if scale == shared["q_scale"] else scale
        self.passes = any(x.passes for x in layers)
        self.in_pieces = any(in_pieces(roles.flow, x._angles) for x in rotated)
        d, turned, given = roles.head_dim, shared.pop("turned"), shared.pop("given")
        shared |= {"theta": 10000.0, "given_rotation": True} if given else in_config(rotated, turned)
        if turned != d:
            shared["turned"] = turned
        hidden, vocab = m["head"].shape[1], m["head"].shape[0]
        width = self.decode.inputs["embeddings"].shape[-1] if "embeddings" in self.decode.inputs else hidden
        self.is_wide = width != hidden
        for name, x in m.items():
            want = expected(name.split(".")[-1], hidden, roles, m["0.o"].shape[1], m["0.down"].shape[1], vocab, shared["qk_norm"])
            if x.shape != want:
                raise Refused(f"The weight {name} has the size {list(x.shape)} where {list(want)} was expected; the layers are not all alike.")
        tables = self._rotation_tables(rotated)
        return Config(
            layers=roles.layers,
            hidden=hidden,
            heads=m["0.o"].shape[1] // d,
            kv_heads=roles.kv_heads,
            head_dim=d,
            ffn=m["0.down"].shape[1],
            vocab=vocab,
            cache=roles.cache,
            norm_eps=shared.pop("epsilon"),
            qkv_bias="0.q_bias" in m,
            norms_behind=roles.norms_behind,
            norms_between=roles.norms_between,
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
            for o in signature.graph.operators:
                if "is_causal" in o.attributes:
                    out[field] = bool(o.attributes["is_causal"])
        if bases := [float(o.attributes["max_timescale"]) for o in self.decode.graph.operators if "max_timescale" in o.attributes]:
            out["max_timescale"] = min(bases, key=lambda base: abs(base - theta))  # layers that turn in another way may name a base of their own
        joined = self.roles.rows["0.q"] is not None
        if joined:
            row = self.roles.steps["0.q"].outputs[0]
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
            same[name] = by_place.setdefault((x.at, x.runs), name)
        weights = Weights({n: x.shape for n, x in self.matrices.items()}, same)
        for name in {"cos", "sin"} & set(self.matrices):  # the tables of the rotation stand for themselves
            x = self.matrices[name]
            weights.made[name] = np.frombuffer(x.codes(0, x.shape[0]), "<f4").reshape(x.shape).astype(np.float64)
        parts = {}  # by the place of a tensor: (its first row, the name of the weight, the first row there, the number of rows)
        for name, x in self.matrices.items():
            if same[name] == name:
                at = 0
                for first, count in x.runs:
                    parts.setdefault(x.at, []).append((first, name, at, count))
                    at += count

        def stand_in(tensor):
            pieces = parts.get(tensor.place[0]) if tensor.place else None
            if pieces is None:
                return None
            pieces = [(weights(name), at, count) for _, name, at, count in sorted(pieces)]
            whole, _, count = pieces[0]
            if isinstance(whole, np.ndarray):
                return whole if whole.ndim == 2 else np.concatenate([x[at : at + n] for x, at, n in pieces]).reshape(tensor.shape)
            return whole if len(pieces) == 1 and count == whole.shape[0] else Stacked(pieces)

        return weights, stand_in

    def prove(self):
        """Shows that the Config describes the old graph: decode at both ends of the context, and every prompt graph.

        Some exporters give a slot that may not be read the score -10,000, which a real score can fall below. If a graph does just that, it
        is taken, and `hides` keeps the number: the new graph, which hides for any score, is the more exact one of the two. Decode and the
        prompt graphs may hide in different ways, so each is measured with its own number."""
        accounted.check(self.model)
        if self.front:
            self.front.prove()
        limit, refusals = PASSING if self.passes else LIMIT, []
        for hidden in self._ways_to_hide(limit):
            try:
                worst = prove_model(self._short_model, self.config, *self.stand_ins(), limit=limit, hidden=hidden, old=True, front=self.front)
                self.hides = max((n for n in hidden.values() if np.isfinite(n)), default=None)  # the one that a real score passes first
                self.table_ends = self._end_of_table()
                return worst
            except Refused as e:
                refusals.append(e)
        if chooses_slots(self.decode):
            raise Refused("The graph compares positions with each other, as for layers that see only a window of the last tokens; this tool writes only layers that see all of them.")
        raise min(refusals, key=lambda e: getattr(e, "difference", np.inf))  # the way that came nearest says most

    def _ways_to_hide(self, limit):
        """{graph: the score of a hidden slot}: none at all in every graph, and then for each graph a number that it holds itself. What one token
        on a short cache agrees with comes first, because everything else is only refused for good at the full length, which takes long."""
        held = {name: self._hiding_numbers(self.model.signature(name).graph) for name in self.model.signature_names}
        ways, sizes = [dict.fromkeys(held, -np.inf)], short_cache(self.config, 1)
        for number in sorted(set().union(*held.values())):
            ways.append({name: min(own, key=lambda n: abs(n - number), default=-np.inf) for name, own in held.items()})
        if len(ways) == 1 or not sizes:
            return ways
        decode, few = self._short_model(sizes).signature("decode"), replace(self.config, cache=sizes[self.config.cache])

        def agrees(hidden):
            try:
                return prove(decode, few, *self.stand_ins(), 1, limit=limit, hidden=hidden["decode"], used=True, front=self.front) <= limit
            except Refused:
                return False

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
        return Model(self.model.source, self.model.base, self.model.sections, sizes)


def proof_tokens(c, lengths):
    """The most tokens that a prompt graph may have in the proof, where no second graph shows which numbers go with its length."""
    return max(short_sizes(c, n).get(n, n) for n in lengths) if len(lengths) == 1 else SHORT


def kinds_within(graph):
    """The kinds of operators of a graph and of the bodies in it."""
    kinds, graphs = set(), [graph]
    while graphs:
        for o in graphs.pop().operators:
            if o.kind not in kinds and o.body is not None:
                graphs.append(o.outputs[0].model.graph(o.body))
            kinds.add(o.kind)
    return kinds


def chooses_slots(signature):
    """Whether a graph may work out by itself which slots a token sees: what comes out of its comparisons meets the numbers of the tokens in another way
    than as a factor, which is how cosine and sine meet them."""
    if not COMPARES & kinds_within(signature.graph):
        return False
    flow = Flow(signature)
    state = hidden_values(flow)[0]
    meets = {s.index for s in flow.steps if state.intersection(s.inputs)}
    return any(s.kind != "MUL" for s in flow.forward([x for s in flow.steps if s.kind in COMPARES for x in s.outputs], meets)[1])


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


def prove_model(open_model, config, weights, stand_in, kernels=None, limit=LIMIT, hidden=-np.inf, old=False, front=None):
    """Shows that every graph of a model computes the decoder of `config`. open_model(sizes) gives the model with other sizes in its shapes.

    Long prompts and long caches are made short (lengths.py). The positions stay those of the long cache, so a table that ends before
    the context does is noticed. What can not be run with short sizes is run with its own.
    The shortest prompt graph also gets a prompt that does not fill it (padded.py). A file that is `old` is taken as it is there, and the table
    of its rotation may end a little early, see check_rows. `hidden` is the score of a hidden slot, or {graph: its own score}.
    `front` says what the layers get from operators in front of them, for a model that has such (front.py).
    """
    model = open_model({})
    hides = hidden if isinstance(hidden, dict) else dict.fromkeys(model.signature_names, hidden)
    for name in model.signature_names:
        compare(model.signature(name), config)
    c, weights, rows = with_tables(model, config, weights, old)
    prompts = sorted(int(n.split("_")[1]) for n in model.signature_names if n != "decode")

    def run(signature, start, sizes):
        few = replace(c, cache=sizes.get(c.cache, c.cache))
        one = lambda at, used: prove(signature, few, weights, stand_in, at, kernels, limit, hides[signature.name], used, front=front)
        try:
            return one(start, False)
        except Refused as refusal:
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
        return prove(signature, few, weights, stand_in, end - len_of(signature), kernels, limit, hides[signature.name], full=True, front=front)

    def run_prompt(tokens):
        """The ways to run a prompt graph, the fastest first. A refusal counts when it comes from the graph as it is."""
        name, few = f"prefill_{tokens}", free(c, 11)

        def run_it(signature, sizes):
            worst = max(run(signature, 3, sizes), run_at_the_end(signature, sizes))
            if not old and tokens == min((n for n in prompts if n > 1), default=0):
                shorter = {c.cache: sizes[c.cache]} if c.cache in sizes else {}
                one = replace(c, cache=sizes.get(c.cache, c.cache))
                prove_padded(signature, open_model(shorter).signature("decode"), one, weights, stand_in, kernels, limit, hides[signature.name], front)
            return worst

        for others in [n for n in prompts if 1 < n != tokens][-2:] if tokens > SHORT else ():
            # a cache of the length "query heads x tokens" keeps it: only then the two graphs tell the one from the other
            sizes = {} if c.heads // c.kv_heads * tokens == c.cache else short_cache(c, few)
            signature = open_model(sizes).signature(name)
            try:
                rename(signature.graph, open_model(sizes).signature(f"prefill_{others}").graph, tokens, others, few)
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

    def run_decode(sizes):
        decode = open_model(sizes).signature("decode")
        return max(run_at_the_end(decode, sizes), *(run(decode, start, sizes) for start in starts))

    end = min(c.cache, rows or c.cache)
    starts = [1, end - 1]
    # An odd cache length such as 4,099 is a placeholder: the runtime puts the length that it is asked for in its place. It takes a length up
    # to the placeholder and no longer one, so the last position is cache - 1 (LiteRT-LM 0.21.0, GetTargetNumber in
    # runtime/executor/magic_number_configs_helper.cc). One switch of its C++ program, --allow_context_length_expansion, goes beyond. A graph
    # that computes its angles is right there too, which is proved here; one with a table ends with its table, see loses_length.
    if c.cache % 2 and rows is None:
        starts.append(FAR)
    return max([with_own_sizes(run_decode, short_cache(c, 1))] + [run_prompt(tokens) for tokens in prompts])


def expected(role, hidden, roles, wide, ffn, vocab, qk_norm):
    short = roles.kv_heads * roles.head_dim
    whole = qk_norm == "whole"
    return {
        "embed": (vocab, hidden),
        "head": (vocab, hidden),
        "q": (wide, hidden),
        "k": (short, hidden),
        "v": (short, hidden),
        "o": (hidden, wide),
        "gate": (ffn, hidden),
        "up": (ffn, hidden),
        "down": (hidden, ffn),
        "qn": (1, wide if whole else roles.head_dim),
        "kn": (1, short if whole else roles.head_dim),
        "q_bias": (1, wide),
        "k_bias": (1, short),
        "v_bias": (1, short),
    }.get(role, (1, hidden))


def read(where):
    return OldFile(where)

