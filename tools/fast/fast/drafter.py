"""Reads a published draft model: what its config.json says, and where its weights lie.

A draft model is a small decoder that guesses the next tokens of a reply, a block of them in one pass. The language model then reads the block in one pass of its own, and keeps the
tokens up to the first one that it would not have written itself. So the reply is still the one of the language model, and takes fewer of its passes. A draft model of the kinds known
here does not read the text: it reads what some layers of the language model made of it (`taps`), and it uses the token table of the language model, and its output matrix where it has none.

DSpark   every row of the block drafts the token behind it. A matrix of low rank shifts the scores of each draft by the draft in front of it
DFlash   row 0 of the block is the last token of the reply so far, and every row behind it drafts its own token
DFlash 2 mixes neighbouring rows around the attention and feed-forward parts, and lets each word help choose the next.

Their makers write config.json in several ways: with all words side by side, with those of the block under `dflash_config`, or as the library `speculators` writes it.
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import dflash2_settings as second
from . import draft_settings
from .drafter_weights import DIGIT, SMALL
from .errors import Refused, Unusable
from .look_ahead_download import table_rows
from .read_hf import Weight, read_settings as read_language, read_tensors, weight_at
from .reading import numbers_of
from .record import Config

FACTORS = (1, 4, 16, 64, 256, 1024, 4096)
LAYER = {
    "in_norm": "input_layernorm.weight",
    "q": "self_attn.q_proj.weight",
    "k": "self_attn.k_proj.weight",
    "v": "self_attn.v_proj.weight",
    "o": "self_attn.o_proj.weight",
    "qn": "self_attn.q_norm.weight",
    "kn": "self_attn.k_norm.weight",
    "post_norm": "post_attention_layernorm.weight",
    "gate": "mlp.gate_proj.weight",
    "up": "mlp.up_proj.weight",
    "down": "mlp.down_proj.weight",
}
OUTER = {"fc": "fc.weight", "context_norm": "hidden_norm.weight", "last_norm": "norm.weight"}
SHIFT = {"w1": "markov_head.markov_w1.weight", "w2": "markov_head.markov_w2.weight"}
SHORT = {"head": "lm_head.weight", "ids": "d2t", "known": "t2d"}
TABLE = "embed_tokens.weight"  # a copy of the token table of the language model
UNUSED = "confidence_head.", TABLE  # how sure it is of a draft, which the runtime does not ask; and what the file holds already


@dataclass(frozen=True)
class Drafter:
    config: Config             # its layers, in the words of a decoder. `cache` is that of the language model
    kind: str                  # dspark | dflash | dflash2
    taps: tuple                # the layers of the language model whose results it reads, counted from 0
    block: int                 # the rows of the block that it was trained with
    mask: int                  # the token whose vector stands in the rows of the drafts
    rank: int = 0              # of the matrix that shifts the scores of the next draft; 0 = there is none
    causal: tuple = ()         # for each layer: whether a row of the block sees only the rows in front of it
    windows: tuple = ()        # for each layer: how many tokens back it sees; 0 = all
    short: int = 0             # it knows so many tokens only, from a list of its own; 0 = all
    pairs: bool = False        # it turns the numbers 2 i and 2 i + 1 of a head together. The graphs here turn i and i + D / 2
    table_scale: float = 1.0   # the vectors in the token table of the file times this are those that it was trained on
    back: bool = False         # the models meet through an extra matrix, or through two for DFlash 2 with a shared head
    bases: dict = field(default_factory=dict, compare=False)  # fixed kernels of DFlash 2

    state: int = 1
    norms: int = 1
    head_scale: float = 1.0    # the scores from the output matrix of the file times this are those that it was trained on
    lifts: object = field(default=None, compare=False)  # factors for the inputs to draft.fc
    inner: int = 1             # part of the state divisor applied before o and down
    group: int = second.CHANNELS
    selector: int = second.RANK

    def __post_init__(self):
        # The high digit goes through signed bytes in a short list and through half precision for every vocabulary.
        if (self.config.vocab - 1) // DIGIT > min(128 * SMALL - 1, 2048):
            raise Refused(f"The draft graphs cannot pass every token number exactly for a vocabulary of {self.config.vocab:,} tokens. Choose a language model with a smaller vocabulary.")
        if any(0 < window < self.block for window in self.windows):
            raise Refused(f"The draft model needs a sliding window shorter than its block of {self.block} tokens. Choose a model with a window at least that long.")
        if self.state not in FACTORS or self.norms not in FACTORS or self.norms != 1 and self.kind != "dflash2":
            raise ValueError(f"invalid draft factors for {self.kind}: {self.state}, {self.norms}")
        if self.inner not in FACTORS or self.state % self.inner or self.inner != 1 and self.kind == "look_ahead":
            raise ValueError(f"invalid inner factor for {self.kind}: {self.inner} of {self.state}")

    @property
    def state_config(self):
        return replace(self.config, norm_eps=self.config.norm_eps / self.state**2)

    @property
    def front(self):
        """The rows of the block in front of the first draft."""
        return int(self.kind in ("dflash", "dflash2"))

    @property
    def most(self):
        """The most tokens that it drafts in one pass."""
        return self.block - self.front

    def with_a_last_matrix(self):
        return replace(self, back=True)

    def rows(self, drafts):
        """The rows of the block that a pass needs. Those that see nothing behind them do not miss what is left out. DFlash is run with fewer rows than in its training too."""
        return drafts + 1 if self.front else drafts if all(self.causal) else self.block

    def shapes(self):
        """{name in LAYER, OUTER, SHIFT or SHORT, with the number of the layer in front: the shape of its tensor}"""
        c = self.config
        q, k, n = c.heads * c.head_dim, c.kv_heads * c.head_dim, c.hidden
        layer = dict(in_norm=(n,), q=(q, n), k=(k, n), v=(k, n), o=(n, q), qn=(c.head_dim,), kn=(c.head_dim,), post_norm=(n,), gate=(c.ffn, n), up=(c.ffn, n), down=(n, c.ffn))
        found = {f"{i}.{role}": shape for i in range(c.layers) for role, shape in layer.items()}
        found |= dict(fc=(n, len(self.taps) * n), context_norm=(n,), last_norm=(n,))
        known = self.short or c.vocab
        if self.rank:
            found |= dict(w1=(c.vocab, self.rank), w2=(known, self.rank))
        if self.short:
            found |= dict(head=(known, n), ids=(known,), known=(c.vocab,))
        if self.kind == "dflash2":
            found |= second.shapes(self)
        return found


def tensor(name):
    """What the makers call a weight."""
    layer, _, role = name.rpartition(".")
    return f"layers.{layer}.{(LAYER | second.LAYER)[role]}" if layer else (OUTER | SHIFT | SHORT | second.SELECT)[role]


def read_settings(folder, language, table_scale=1.0):
    """The Drafter that config.json describes. `language` is the Config of the language model, and `table_scale` a factor that the token table of its file carries."""
    return configured(draft_settings.read(draft_settings.load(folder), language), language, table_scale)


def configured(s, language, table_scale=1.0, head_scale=None):
    """`head_scale` is the factor that the output matrix of the file carries, where it is another one."""
    carried = table_scale, table_scale if head_scale is None else head_scale
    s = second.settings(s) if second.recognized(s) else s
    if draft_settings.library(s):
        return known(s, s["transformer_layer_config"], language, carried)
    return flat(s, language, carried)


def flat(s, language, carried):
    """All words side by side, or some of them under `dflash_config`: as DSpark and DFlash were published first."""
    kind = "dflash2" if "selector_rank" in s else "dspark" if s.get("markov_rank") else "dflash"
    kinds = s.get("layer_types") or ["full_attention"] * asked(s, "num_hidden_layers")
    rank = s.get("markov_rank") or 0
    always = s.get("is_causal")
    causal = [not rank and (x == "sliding_attention" if always is None else always) for x in kinds]
    if s.get("draft_vocab_size") not in (None, asked(s, "vocab_size")):
        raise Refused("This draft model has a list of tokens of its own, in a form that this tool does not know.")
    return made(s, s, kinds, kind, asked(s, "target_layer_ids"), causal, s.get("sliding_window"), 0, language, carried)


def known(s, layers, language, carried):
    """As the library `speculators` writes it. That one counts the token vectors as result 0, so its number i is what layer i - 1 hands on."""
    kind = s.get("speculators_model_type")
    if (kind, s.get("sample_from_anchor")) not in (("dspark", True), ("dflash", False), ("dflash2", False)):
        raise Refused(f"This tool knows the draft models dspark, dflash and dflash2 of the library speculators, and this one is {kind!r}, with sample_from_anchor {s.get('sample_from_anchor')}.")
    kinds = layers.get("layer_types") or ["full_attention"] * asked(layers, "num_hidden_layers")
    causal = [x == "sliding_attention" and not s.get("sliding_window_non_causal") for x in kinds]
    window = layers.get("sliding_window") if layers.get("use_sliding_window") else None
    vocab = asked(layers, "vocab_size")
    short = s["draft_vocab_size"] if s.get("draft_vocab_size") not in (None, vocab) else 0
    return made(s, layers, kinds, kind, [i - 1 for i in asked(s, "aux_hidden_state_layer_ids")], causal, window, short, language, carried)


def asked(s, name):
    if s.get(name) is None:
        raise Refused(f"The config.json of the draft model has no {name}.")
    return s[name]


def made(s, layers, kinds, kind, taps, causal, window, short, language, carried):
    """`s` holds the words about the block, `layers` those about the layers, `carried` the factors of the token table and of the output matrix in the file."""
    table_scale, head_scale = carried
    rope = layers.get("rope_parameters") or {}
    count, hidden, vocab = (asked(layers, name) for name in ("num_hidden_layers", "hidden_size", "vocab_size"))
    rank = s.get("markov_rank") or 0
    if (hidden, vocab) != (language.hidden, language.vocab):
        if language.parts:
            raise Refused(f"The dory2 decoder needs DFlash 2 with hidden_size {language.hidden} and vocab_size {language.vocab}.")
        raise Refused(f"This tool has no form for the draft model: hidden_size and vocab_size say it is made for a model with {hidden} numbers a token and {vocab} tokens, "
                      f"and this one has {language.hidden} and {language.vocab}.")
    if len(set(taps)) != len(taps) or any(i < 0 or i >= language.layers for i in taps):
        if language.parts:
            raise Refused(f"DFlash 2 needs distinct taps from visit 0 to {language.layers - 1} for this dory2 decoder.")
        raise Refused(f"This tool has no form for the draft model: target_layer_ids or aux_hidden_state_layer_ids says it reads the layers {taps} of a model that has {language.layers}.")
    if language.parts and s.get("num_target_layers") is None and layers.get("num_target_layers") is None:
        print(f"look at   The draft model gives no num_target_layers. Check that it was trained for {language.layers} visits.", flush=True)
    for ok, what in (
        (layers.get("hidden_act", "silu") == "silu", f"hidden_act says its activation is {layers.get('hidden_act')}"),
        (not layers.get("attention_bias") and not layers.get("mlp_bias"), "attention_bias or mlp_bias gives its matrices biases"),
        (rope.get("rope_type", "default") == "default" and rope.get("partial_rotary_factor", 1.0) == 1.0, f"its positions turn in the way rope_parameters specifies {rope}"),
        (len(kinds) == count and set(kinds) <= {"full_attention", "sliding_attention"}, f"layer_types says its {count} layers are of the kinds {kinds}"),
        (kind != "dspark" or rank > 0 and s.get("markov_head_type", "vanilla") == "vanilla", f"its scores are shifted in the way {s.get('markov_head_type')}, with the rank {rank}"),
        (language.logit_scale == 1 or short, "it uses the output matrix of a model that multiplies its scores"),
        (head_scale == 1 or short or kind in ("dflash", "dflash2"), "it adds to the scores of an output matrix that carries a factor in this file"),
    ):
        if not ok:
            raise Refused(f"This tool has no form for the draft model: {what}.")
    block = asked(s, "block_size")
    if block <= int(kind != "dspark"):
        raise Refused("The draft setting block_size leaves no room for a draft.")
    config = Config(
        layers=count, hidden=hidden, heads=asked(layers, "num_attention_heads"), kv_heads=asked(layers, "num_key_value_heads"), head_dim=asked(layers, "head_dim"),
        ffn=asked(layers, "intermediate_size"), vocab=vocab, cache=language.cache, theta=float(rope.get("rope_theta") or asked(layers, "rope_theta")),
        norm_eps=asked(layers, "rms_norm_eps"), qk_norm="before",
    )  # fmt: skip
    windows = tuple(window if x == "sliding_attention" and window and window < max(language.cache, block) else 0 for x in kinds)
    return Drafter(config, kind, tuple(taps), block, asked(s, "mask_token_id"), rank if kind == "dspark" else 0, tuple(causal), windows, short,
                   not layers.get("rope_is_neox_style", True), 1 / table_scale, head_scale=1 / head_scale,
                   group=s.get("conv_group_size", second.CHANNELS), selector=s.get("selector_rank", second.RANK))


# The weights


class Paired(Weight):
    """Rows of q or k, with the numbers of each head in the order 0, 2, 4, ... 1, 3, 5, ...: the graphs turn number i with number i + D / 2. The products of q and k stay as they are."""

    width = 0

    def rows(self, start, count):
        order = np.r_[0 : self.width : 2, 1 : self.width : 2]
        if len(self.shape) == 1:
            return self.read(start, count)[:, order]
        at = np.arange(start, start + count)
        at = at // self.width * self.width + order[at % self.width]
        first = int(at.min()) if count else 0
        return self.read(first, int(at.max()) - first + 1)[at - first] if count else self.read(start, 0)


class Checkpoint:
    """The tensors of the draft model by the names of LAYER, OUTER, SHIFT and SHORT."""

    def __init__(self, folder, drafter):
        self.drafter, self.tensors, self.sizes = drafter, read_tensors(Path(folder)), drafter.shapes()
        if drafter.kind == "dflash2":
            self.tensors = second.standard(self.tensors)
            layers = {int(i) for name in self.tensors if name.startswith("layers.") and (i := name.split(".")[1]).isdigit()}
            if layers == set(range(len(layers))) and len(layers) != drafter.config.layers:
                raise Refused(f"The draft settings name {drafter.config.layers} layers. The weights hold {len(layers)}.")
        mine = {tensor(name) for name in self.sizes}
        if left := sorted(x for x in self.tensors if x not in mine and not x.startswith(UNUSED)):
            raise Refused(f"The draft model holds {len(left)} tensors that this tool does not know, such as {left[0]}.")
        if missing := sorted(x for x in mine if x not in self.tensors):
            raise Refused(f"The draft model has no {missing[0]}.")

    def __call__(self, name):
        """The matrix or row `name`, as 32-bit numbers when it is asked for them."""
        shape, called = self.sizes[name], tensor(name)
        w = weight_at(called, self.tensors[called], 0, shape, shape, 1.0)
        if self.drafter.pairs and name.rpartition(".")[2] in ("q", "k", "qn", "kn"):
            w.__class__, w.width = Paired, self.drafter.config.head_dim
        return w

    def row(self, name):
        x = self(name).rows(0, 1)[0]
        if not np.isfinite(x).all():
            raise Unusable(f"{tensor(name)} holds values that are not finite numbers.")
        return x

    def tokens(self):
        """The token of each row of its own output matrix. The list says how much further on each token stands."""
        path, kind, shape, at = self.tensors[SHORT["ids"]]
        other, flag_kind, flag_shape, start = self.tensors[SHORT["known"]]
        short, vocab = self.drafter.short, self.drafter.config.vocab
        types = {"I64": "<i8", "I32": "<i4"}
        if kind not in types or tuple(shape) != (short,):
            raise Refused(f"The draft model needs d2t to be a list of {short} signed 32-bit or 64-bit integers. Check the draft checkpoint.")
        if flag_kind != "BOOL" or tuple(flag_shape) != (vocab,):
            raise Refused(f"The draft model needs t2d to be a list of {vocab} booleans. Check the draft checkpoint.")
        try:
            ahead = np.fromfile(path, types[kind], short, offset=at)
            flags = np.fromfile(other, "u1", vocab, offset=start)
        except OSError as error:
            raise Unusable(f"Could not read the draft weights in {error.filename or path}. Check the draft checkpoint and try again.") from None
        if ahead.size != short or flags.size != vocab:
            raise Unusable("Could not read both token lists in full. Check the draft checkpoint and try again.")
        rows = np.arange(short)
        if (ahead < 0).any() or (ahead >= vocab - rows).any() or (flags > 1).any():
            raise Refused("The draft token lists d2t and t2d contain values outside their allowed range. Check the vocabulary and the draft checkpoint.")
        ids = rows + ahead
        listed = np.flatnonzero(flags)
        if not np.array_equal(ids, listed):
            raise Refused(f"The two lists of tokens in the draft model, {SHORT['ids']} and {SHORT['known']}, do not agree.")
        return ids


def own_table(folder, language):
    """The token table that came with the draft model, as weights that are read by rows, or None. It shows for which language model, and for which form of its table, it was trained."""
    tensors, shape = read_tensors(Path(folder)), (language.vocab, language.hidden)
    return weight_at(TABLE, tensors[TABLE], 0, shape, shape, 1.0) if TABLE in tensors else None


def same_sizes(source, language):
    """The Source of a named original, unless its settings have other sizes than the language model in OLD. An exporter can cut or add empty rows behind the last token."""
    if language.parts:
        from .read_hf import read_json

        if read_json(source.folder, "config.json").get("model_type") != "dory2":
            raise Unusable(f"{source.name} is not a dory2 model. Name the right model with --original.")
        settings, _, config = read_language(source.folder, count=language.passes)
        if config.order != language.order or config.parts != language.parts:
            raise Unusable(f"{source.name} does not match the dory2 visits in OLD. Name the right model with --original.")
    else:
        settings, _, config = read_language(source.folder)
    for key, size, apart in ("hidden_size", language.hidden, 0), ("vocab_size", language.vocab, language.vocab // 100):
        if type(theirs := settings.get(key)) is int and abs(theirs - size) > apart:
            raise Unusable(f"{source.name} is not the original of OLD: its {key} is {theirs:,}, and OLD has {size:,}. Name the right model with --original.")
    if config.layers != language.layers:
        raise Unusable(f"{source.name} is not the original of OLD: it has {config.layers} layers, and OLD has {language.layers}. Name the right model with --original.")
    return source


def head_factor(old, factor):
    """The factor that the output matrix of a file carries where its token table carries `factor`, or None where the two hold different rows and nothing shows it.
    A file of this tool keeps the factor of a model in both. In a file whose graph takes the factor of the table back, a matrix with the same rows carries it too."""
    if old.config.embed_scale == 1:
        return factor
    table, head = (np.concatenate([numbers_of(old.matrices[name], i, 1) for i in table_rows(old.config.vocab)]).astype("f8") for name in ("embed", "head"))
    used = table.any(1) & head.any(1)
    table, head = table[used], head[used]
    ratio = float(np.median((table * head).sum(1) / (table * table).sum(1))) if used.any() else 0.0
    # The rows of two different matrices stand about at right angles, and are then as far from each other as they are long.
    if ratio <= 0 or np.median(np.linalg.norm(head - ratio * table, axis=1) / np.linalg.norm(head, axis=1)) > 0.5:
        return None
    return factor * (1.0 if abs(ratio - 1) < 0.03 else float(f"{ratio:.3g}"))
