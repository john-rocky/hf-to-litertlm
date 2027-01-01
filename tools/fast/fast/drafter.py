"""Reads a published draft model: what its config.json says, and where its weights lie.

A draft model is a small decoder that guesses the next tokens of a reply, a block of them in one pass. The language model then reads the block in one pass of its own, and keeps the
tokens up to the first one that it would not have written itself. So the reply is still the one of the language model, and takes fewer of its passes. A draft model of the kinds known
here reads what some layers of the language model made of the text (`taps`). It usually shares the language model's token table, and uses its output matrix where it has none.
Spark DSpark supplies its own input table.

DSpark   every row of the block drafts the token behind it. A matrix of low rank shifts the scores of each draft by the draft in front of it
DFlash   row 0 of the block is the last token of the reply so far, and every row behind it drafts its own token
DFlash 2 mixes neighbouring rows around the attention and feed-forward parts, and lets each word help choose the next.
EAGLE 3  pairs three projected target states with the next token, then feeds each guess back to the same layer.

Their makers write config.json in several ways: with all words side by side, with those of the block under `dflash_config`, or as the library `speculators` writes it.
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import dflash2_settings as second
from . import draft_rotation, draft_settings, nvfp4, spark_draft
from .drafter_weights import DIGIT, SMALL
from .errors import Refused, Unusable
from .look_ahead_download import table_rows
from .read_hf import Weight, read_settings as read_language, read_tensors, weight_at
from .reading import numbers_of
from .record import Config, SinkConfig

FACTORS = (1, 4, 16, 64, 256, 1024, 4096)
LAYER = {
    "hidden_norm": "hidden_norm.weight",
    "in_norm": "input_layernorm.weight",
    "q": "self_attn.q_proj.weight",
    "k": "self_attn.k_proj.weight",
    "v": "self_attn.v_proj.weight",
    "o": "self_attn.o_proj.weight",
    "head_gate": "self_attn.g_proj.weight",
    "sinks": "self_attn.attention_sink_bias",
    "qn": "self_attn.q_norm.weight",
    "kn": "self_attn.k_norm.weight",
    "post_norm": "post_attention_layernorm.weight",
    "gate": "mlp.gate_proj.weight",
    "up": "mlp.up_proj.weight",
    "down": "mlp.down_proj.weight",
    **{f"{role}_bias": f"self_attn.{role}_proj.bias" for role in "qkvo"},
}
OUTER = {"fc": "fc.weight", "taps_norm": "input_norm.weight", "context_norm": "hidden_norm.weight", "last_norm": "norm.weight"}
SHIFT = {"w1": "markov_head.markov_w1.weight", "w2": "markov_head.markov_w2.weight"}
SHORT = {"head": "lm_head.weight", "ids": "d2t", "known": "t2d"}
TABLE = "embed_tokens.weight"  # independent for Spark, otherwise checked against the language model


@dataclass(frozen=True)
class Drafter:
    config: Config             # its layers, in the words of a decoder. `cache` is that of the language model
    kind: str                  # dspark | dflash | dflash2 | eagle3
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
    untied: bool = False       # explicitly separate input and output weights
    full_head: bool = False    # a draft output matrix in the target token order
    has_table: bool | None = None
    spark: bool = False        # Spark-X2.5/2.6 DSpark, with its own embedding and a shared context window
    best: int = second.BEST
    reserve_anchor: bool = False  # DSpark trained on the rows after the anchor
    own_mask: bool = False     # its vector for `mask` is not the one in the token table of the language model
    check_queries: bool = False
    has_head: bool | None = None

    @property
    def own_head(self):
        return self.full_head or bool(self.short)

    def __post_init__(self):
        # The high digit goes through signed bytes in a short list and through half precision for every vocabulary.
        if (self.config.vocab - 1) // DIGIT > min(128 * SMALL - 1, 2048):
            raise Refused(f"The draft graphs cannot pass every token number exactly for a vocabulary of {self.config.vocab:,} tokens. Choose a language model with a smaller vocabulary.")
        if self.spark:
            # The block never consumes a Spark context slot.
            if len(self.windows) != self.config.layers or any(n <= 0 for n in self.windows):
                raise Refused("Spark needs a positive dspark_sliding_window in every draft layer.")
        elif any(0 < window < self.block for window in self.windows):
            raise Refused(f"The draft setting sliding_window must be at least {self.block}, the {'most tokens that EAGLE 3 guesses here' if self.kind == 'eagle3' else 'block_size'}. Choose a model with a longer window.")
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
        return int(self.kind in ("dflash", "dflash2") or self.reserve_anchor)

    @property
    def most(self):
        """The most tokens that it drafts in one pass."""
        return self.block - self.front

    def with_a_last_matrix(self):
        return replace(self, back=True)

    def rows(self, drafts):
        """The rows of the block that a pass needs. Those that see nothing behind them do not miss what is left out. DFlash is run with fewer rows than in its training too."""
        if self.kind == "copy":
            return 0  # History records the verifier tokens only. There is no following block.
        return drafts + 1 if self.front else drafts if all(self.causal) else self.block

    def shapes(self):
        """{name in LAYER, OUTER, SHIFT or SHORT, with the number of the layer in front: the shape of its tensor}"""
        c = self.config
        q, k, n = c.heads * c.head_dim, c.kv_heads * c.head_dim, c.hidden
        layer = dict(in_norm=(n,), q=(q, n), k=(k, n), v=(k, n), o=(n, q), qn=(c.head_dim,), kn=(c.head_dim,), post_norm=(n,), gate=(c.ffn, n), up=(c.ffn, n), down=(n, c.ffn))
        if self.spark:
            del layer["qn"], layer["kn"]
            layer["head_gate"] = (c.heads, n)
        if c.sinks:
            layer["sinks"] = (c.heads,)
        if c.qkv_bias:
            layer.update(q_bias=(q,), k_bias=(k,), v_bias=(k,), o_bias=(n,))
        found = {f"{i}.{role}": shape for i in range(c.layers) for role, shape in layer.items()}
        found |= dict(fc=(n, len(self.taps) * n), context_norm=(n,), last_norm=(n,))
        if self.spark:
            found["embed"] = (c.vocab, n)
            found.update({f"fc_norm.{i}": (n,) for i in range(len(self.taps))})
        known = self.short or c.vocab
        if self.rank:
            found |= dict(w1=(c.vocab, self.rank), w2=(known, self.rank))
        if self.short:
            found |= dict(head=(known, n), ids=(known,), known=(c.vocab,))
        elif self.full_head:
            found["head"] = (c.vocab, n)
        if self.kind == "dflash2":
            found |= second.shapes(self)
        return found


def tensor(name):
    """What the makers call a weight."""
    if name == "embed":
        return TABLE
    if name.startswith("fc_norm."):
        return name + ".weight"
    layer, _, role = name.rpartition(".")
    return f"layers.{layer}.{(LAYER | second.LAYER)[role]}" if layer else (OUTER | SHIFT | SHORT | second.SELECT)[role]


def read_settings(folder, language, table_scale=1.0, *, mask_token=None):
    """The Drafter that config.json describes. `language` is the Config of the language model, and `table_scale` a factor that the token table of its file carries."""
    if getattr(language, "inkling", False):
        from .inkling_drafted import settings
        if table_scale != 1.:
            raise Refused("Use an Inkling file with the original token table scale.")
        return settings(draft_settings.load(folder), language, mask_token=mask_token)
    return configured(draft_settings.read(draft_settings.load(folder), language, mask_token=mask_token), language, table_scale)


def configured(s, language, table_scale=1.0, head_scale=None):
    """`head_scale` is the factor that the output matrix of the file carries, where it is another one."""
    from . import eagle_settings
    if eagle_settings.recognized(s):
        return eagle_settings.configured(s, language, table_scale)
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
    causal = [bool(s.get("sinks")) or not rank and (x == "sliding_attention" if always is None else always) for x in kinds]
    short = s["draft_vocab_size"] if s.get("draft_vocab_size") not in (None, asked(s, "vocab_size")) else 0
    return made(s, s, kinds, kind, asked(s, "target_layer_ids"), causal, s.get("sliding_window"), short, language, carried)


def known(s, layers, language, carried):
    """As the library `speculators` writes it. That one counts the token vectors as result 0, so its number i is what layer i - 1 hands on."""
    kind = s.get("speculators_model_type")
    if kind == "dflash" and "sample_from_anchor" not in s:
        raise Refused("DFlash needs sample_from_anchor=false or a greedy proposal for exactly block_size minus one tokens after the anchor.")
    if kind == "dspark" and s.get("sample_from_anchor") is False:
        draft_settings.check(draft_settings.reserved_anchor(s | layers), "sample_from_anchor",
                             "false for DSpark needs greedy proposals with block_size minus one speculative_tokens")
    elif (kind, s.get("sample_from_anchor")) not in (("dspark", True), ("dflash", False), ("dflash2", False)):
        raise Refused(f"Check speculators_model_type {kind!r} and sample_from_anchor {s.get('sample_from_anchor')}. Choose dspark with true or dflash or dflash2 with false.")
    kinds = layers.get("layer_types") or ["full_attention"] * asked(layers, "num_hidden_layers")
    causal = [x == "sliding_attention" and not s.get("sliding_window_non_causal") for x in kinds]
    window = layers.get("sliding_window") if layers.get("use_sliding_window") else None
    vocab = asked(layers, "vocab_size")
    short = s["draft_vocab_size"] if s.get("draft_vocab_size") not in (None, vocab) else 0
    return made(s, layers, kinds, kind, [i - 1 for i in asked(s, "aux_hidden_state_layer_ids")], causal, window, short, language, carried)


def asked(s, name):
    if s.get(name) is None:
        if name == "mask_token_id":
            raise Refused(draft_settings.NO_MASK)
        raise Refused(f"The draft settings have no {name}. Get a complete DSpark or DFlash checkpoint for this target.")
    return s[name]


def check_target(hidden, vocab, taps, looped, embed, count):
    if embed and (vocab, hidden) != embed:
        if looped:
            raise Refused(f"The dory2 decoder needs DFlash 2 with hidden_size {embed[1]} and vocab_size {embed[0]}.")
        raise Refused(f"This tool has no form for the draft model: hidden_size and vocab_size say it is made for a model with {hidden} numbers a token and {vocab} tokens, "
                      f"and this one has {embed[1]} and {embed[0]}.")
    if len(set(taps)) != len(taps) or any(i < 0 or count is not None and i >= count for i in taps):
        if count is None:
            raise Refused("Check target_layer_ids or aux_hidden_state_layer_ids. Supply distinct layers after the embedding.")
        if looped:
            raise Refused(f"DFlash 2 needs distinct taps from visit 0 to {count - 1} for this dory2 decoder.")
        raise Refused(f"This tool has no form for the draft model: target_layer_ids or aux_hidden_state_layer_ids says it reads the layers {list(taps)} of a model that has {count}.")


def made(s, layers, kinds, kind, taps, causal, window, short, language, carried):
    """`s` holds the words about the block, `layers` those about the layers, `carried` the factors of the token table and of the output matrix in the file."""
    table_scale, head_scale = carried
    spark = spark_draft.recognized(s)
    rope = layers.get("rope_parameters") or {}
    count, hidden, vocab = (asked(layers, name) for name in ("num_hidden_layers", "hidden_size", "vocab_size"))
    rank = s.get("markov_rank") or 0
    if language:
        check_target(hidden, vocab, taps, language.parts, (language.vocab, language.hidden), language.layers)
    else:
        for name, size in (("target_hidden_size", hidden), ("target_vocab_size", vocab)):
            if s.get(name, layers.get(name)) not in (None, size):
                raise Refused(f"The draft setting {name} must be {size}. Choose a draft with the same dimensions as its target.")
        check_target(hidden, vocab, taps, False, None, None)
    if language and language.parts and s.get("num_target_layers") is None and layers.get("num_target_layers") is None:
        print(f"look at   The draft model gives no num_target_layers. Check that it was trained for {language.layers} visits.", flush=True)
    if not spark and layers.get("hidden_act", "silu") != "silu":
        raise Refused(f"hidden_act says its activation is {layers.get('hidden_act')}. Choose a draft trained with SiLU.")
    if layers.get("mlp_bias") or kind != "dflash" and layers.get("attention_bias"):
        key = "mlp_bias" if layers.get("mlp_bias") else "attention_bias"
        raise Refused(f"The draft setting {key} requests unsupported biases. Choose a draft trained without them.")
    if rope.get("rope_type", "default") not in ("default", "yarn", "llama3") or rope.get("partial_rotary_factor", 1.0) != 1.0:
        raise Refused("Check how its positions turn in rope_parameters. Use full-head default, llama3 or YaRN rotation.")
    if len(kinds) != count or not set(kinds) <= {"full_attention", "sliding_attention"}:
        raise Refused(f"layer_types says its {count} layers are of the kinds {kinds}. Supply one full_attention or sliding_attention entry per layer.")
    if kind == "dspark" and (rank <= 0 or s.get("markov_head_type", "vanilla") != "vanilla"):
        raise Refused(f"Its scores are shifted in the way {s.get('markov_head_type')}, with rank {rank}. Choose markov_head_type vanilla with positive markov_rank.")
    if language and language.logit_scale != 1 and not short:
        raise Refused("The target has logit_scale other than one. Choose a draft with its own short vocabulary.")
    if head_scale != 1 and not short and kind == "dspark":
        raise Refused("The shared output matrix carries a factor in this file. Choose DSpark with its own output matrix.")
    block = asked(s, "block_size")
    if block <= int(kind != "dspark"):
        raise Refused("The draft setting block_size leaves no room for a draft. Choose a larger training block.")
    theta = float(rope.get("rope_theta") or asked(layers, "rope_theta"))
    width = asked(layers, "head_dim")
    config = (SinkConfig if s.get("sinks") else Config)(
        layers=count, hidden=hidden, heads=asked(layers, "num_attention_heads"), kv_heads=asked(layers, "num_key_value_heads"), head_dim=width,
        ffn=asked(layers, "intermediate_size"), vocab=vocab, cache=language.cache if language else block, theta=theta,
        norm_eps=asked(layers, "rms_norm_eps"), qk_norm="none" if spark else "before", qkv_bias=layers.get("attention_bias", False),
        head_gates=spark, activation="gelu" if spark else "silu", **draft_rotation.scaled(rope, theta, width),
    )  # fmt: skip
    windows = tuple(window if x == "sliding_attention" and window and (spark or window < max(config.cache, block)) else 0 for x in kinds)
    return Drafter(config, kind, tuple(taps), block, asked(s, "mask_token_id"), rank if kind == "dspark" else 0, tuple(causal), windows, short,
                   not layers.get("rope_is_neox_style", True), 1.0 if spark else 1 / table_scale, head_scale=1 / head_scale, spark=spark,
                   group=s.get("conv_group_size", second.CHANNELS), selector=s.get("selector_rank", second.RANK),
                   untied=layers.get("tie_word_embeddings") is False, has_table=s.get("has_embed_tokens"),
                   has_head=s.get("has_lm_head"), best=s.get("selector_top_k", second.BEST),
                   reserve_anchor=kind == "dspark" and s.get("sample_from_anchor") is False,
                   check_queries=s.get("attn_output_gate") is True)


# The weights


class Paired(Weight):
    """Rows of q or k, with the numbers of each head in the order 0, 2, 4, ... 1, 3, 5, ...: the graphs turn number i with number i + D / 2. The products of q and k stay as they are."""

    width = 0

    def rows(self, start, count):
        order = np.r_[0 : self.width : 2, 1 : self.width : 2]
        if len(self.shape) == 1:
            row = self.read(start, count)
            return row.reshape(-1, self.width)[:, order].reshape(row.shape)
        at = np.arange(start, start + count)
        at = at // self.width * self.width + order[at % self.width]
        first = int(at.min()) if count else 0
        return self.read(first, int(at.max()) - first + 1)[at - first] if count else self.read(start, 0)


class Checkpoint:
    """The tensors of the draft model by the names of LAYER, OUTER, SHIFT and SHORT."""

    def __init__(self, folder, drafter, tensors=None):
        self.tensors = nvfp4.joined(read_tensors(Path(folder)) if tensors is None else tensors)
        if drafter.kind == "eagle3":
            from .eagle_settings import standard
            self.tensors = standard(self.tensors)
            if (drafter.has_table is True or drafter.trained_table) and TABLE not in self.tensors:
                raise Refused("The EAGLE 3 settings require embed_tokens.weight.")
            if drafter.has_table is None:
                drafter = replace(drafter, has_table=TABLE in self.tensors)
        if drafter.has_table is False and TABLE in self.tensors:
            raise Refused("has_embed_tokens is false but embed_tokens.weight is present. Get matching settings and weights.")
        if drafter.has_head is False and SHORT["head"] in self.tensors:
            raise Refused("has_lm_head is false but lm_head.weight is present. Get matching settings and weights.")
        for setting, declared, name in (("has_embed_tokens", drafter.has_table, TABLE), ("has_lm_head", drafter.has_head, SHORT["head"])):
            if declared is True and name not in self.tensors:
                raise Refused(f"{setting} is true but {name} is missing. Get matching settings and weights.")
        if drafter.kind in ("dspark", "dflash", "dflash2") and not drafter.spark and not drafter.short and SHORT["head"] in self.tensors:
            if hasattr(drafter, "cap"):
                raise Refused("Inkling needs the shared output matrix. Choose a checkpoint without lm_head.weight.")
            if not drafter.untied or TABLE not in self.tensors:
                kind = {"dspark": "DSpark", "dflash": "DFlash", "dflash2": "DFlash 2"}[drafter.kind]
                raise Refused(f"A full {kind} lm_head.weight needs tie_word_embeddings=false and embed_tokens.weight. Supply the paired tables.")
            drafter = replace(drafter, full_head=True)
        self.drafter, self.sizes = drafter, drafter.shapes()
        if drafter.kind == "dflash2":
            self.tensors = second.standard(self.tensors)
            layers = {int(i) for name in self.tensors if name.startswith("layers.") and (i := name.split(".")[1]).isdigit()}
            if layers == set(range(len(layers))) and len(layers) != drafter.config.layers:
                raise Refused(f"The draft settings name {drafter.config.layers} layers. The weights hold {len(layers)}.")
        if SHORT["known"] not in self.tensors:  # Some makers give only the list of rows.
            self.sizes.pop("known", None)
        mine = {self.source(name)[0] for name in self.sizes}
        if left := sorted(x for x in self.tensors if x not in mine and x != TABLE and not x.startswith("confidence_head.")):
            raise Refused(f"The draft model holds {len(left)} tensors that this tool does not know, such as {left[0]}. Choose a checkpoint with the standard tensor layout.")
        if missing := sorted(x for x in mine if x not in self.tensors):
            raise Refused(f"The draft model has no {missing[0]}. Check the weights against the settings.")
        if drafter.spark:
            for name in self.sizes:
                self(name)  # Check the whole fused tensor before reading even a slice.
        if drafter.kind == "eagle3":
            for name in self.sizes.keys() - {"ids", "known"}:
                self(name)
            self.token_headers()
            if drafter.has_table:
                self.table()
        if drafter.full_head:
            self("head")
            shape = (drafter.config.vocab, drafter.config.hidden)
            weight_at(TABLE, self.tensors[TABLE], 0, shape, shape, 1.)
        if drafter.check_queries:
            for i in range(drafter.config.layers):
                self(f"{i}.q")  # a gated projection has twice this many rows

    def source(self, name):
        """The checkpoint tensor, first row and complete shape for a logical weight."""
        shape, called = self.sizes[name], tensor(name)
        if self.drafter.spark:
            layer, _, role = name.rpartition(".")
            if role in ("q", "k", "v"):
                c = self.drafter.config
                first = {"q": 0, "k": c.heads, "v": c.heads + c.kv_heads}[role] * c.head_dim
                return f"layers.{layer}.self_attn.q_k_v_proj.weight", first, (c.joined, c.hidden)
            if role == "o":
                called = f"layers.{layer}.self_attn.out_proj.weight"
        return called, 0, shape

    def table(self):
        c = self.drafter.config
        shape = (c.vocab, c.hidden)
        return weight_at(TABLE, self.tensors[TABLE], 0, shape, shape, 1.0)

    def __call__(self, name):
        """The matrix or row `name`, as 32-bit numbers when it is asked for them."""
        called, first, whole = self.source(name)
        if isinstance(self.tensors[called], nvfp4.Coded):
            if self.drafter.pairs and name.rpartition(".")[2] in ("q", "k"):
                raise Refused("4-bit NVFP4 weights whose rotation turns neighbouring numbers are not supported.")
            return self.tensors[called].checked(whole)
        w = weight_at(called, self.tensors[called], first, whole, self.sizes[name], 1.0)
        if self.drafter.pairs and name.rpartition(".")[2] in ("q", "k", "qn", "kn", "q_bias", "k_bias"):
            w.__class__, w.width = Paired, self.drafter.config.head_dim
        return w

    def row(self, name):
        x = self(name).rows(0, 1)[0]
        if not np.isfinite(x).all():
            raise Unusable(f"{tensor(name)} holds values that are not finite numbers.")
        return x

    def token_headers(self):
        """Check both declarations before reading any token numbers."""
        _, kind, shape, _ = self.tensors[SHORT["ids"]]
        short, vocab = self.drafter.short, self.drafter.config.vocab
        types = {"I64": "<i8", "I32": "<i4"}
        if kind not in types or tuple(shape) != (short,):
            raise Refused(f"The draft model needs d2t to be a list of {short} signed 32-bit or 64-bit integers. Check the draft checkpoint.")
        if SHORT["known"] in self.tensors:
            _, flag_kind, flag_shape, _ = self.tensors[SHORT["known"]]
            if flag_kind != "BOOL" or tuple(flag_shape) != (vocab,):
                raise Refused(f"The draft model needs t2d to be a list of {vocab} booleans. Check the draft checkpoint.")
        return types[kind]

    def tokens(self):
        """The token of each row of its own output matrix. The list says how much further on each token stands."""
        dtype = self.token_headers()
        path, _, _, at = self.tensors[SHORT["ids"]]
        short, vocab = self.drafter.short, self.drafter.config.vocab
        flags = None
        try:
            ahead = np.fromfile(path, dtype, short, offset=at)
            if SHORT["known"] in self.tensors:
                other, _, _, start = self.tensors[SHORT["known"]]
                flags = np.fromfile(other, "u1", vocab, offset=start)
        except OSError as error:
            raise Unusable(f"Could not read the draft weights in {error.filename or path}. Check the draft checkpoint and try again.") from None
        if ahead.size != short or flags is not None and flags.size != vocab:
            raise Unusable("Could not read the token lists in full. Check the draft checkpoint and try again.")
        rows = np.arange(short)
        if (ahead < (-rows if flags is None else 0)).any() or (ahead >= vocab - rows).any() or flags is not None and (flags > 1).any():
            raise Refused("The draft token lists d2t and t2d contain values outside their allowed range. Check the vocabulary and the draft checkpoint.")
        ids = rows + ahead
        listed = np.unique(ids) if flags is None else np.flatnonzero(flags)
        if len(listed) != short:
            raise Refused(f"The draft token list {SHORT['ids']} does not name {short} different tokens. Check the draft checkpoint.")
        if flags is not None and not np.array_equal(ids, listed):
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
    vocab = old.config.vocab
    ids = table_rows(vocab)
    table, head = (np.concatenate([numbers_of(old.matrices[name], i, 1) for i in ids]).astype("f8") for name in ("embed", "head"))
    used = table.any(1) & head.any(1)
    table, head = table[used], head[used]
    if not len(table):
        # All sampled rows can be hidden even when the two matrices are tied.
        for start in range(0, vocab, 256):
            x, y = (numbers_of(old.matrices[name], start, min(256, vocab - start)) for name in ("embed", "head"))
            take = np.flatnonzero(x.any(1) & y.any(1))[:len(ids) - len(table)]
            if len(take):
                table, head = np.concatenate((table, x[take])), np.concatenate((head, y[take]))
            if len(table) == len(ids):
                break
        if not len(table):
            return None
    ratio = float(np.median((table * head).sum(1) / (table * table).sum(1)))
    # The rows of two different matrices stand about at right angles, and are then as far from each other as they are long.
    if ratio <= 0 or np.median(np.linalg.norm(head - ratio * table, axis=1) / np.linalg.norm(head, axis=1)) > 0.5:
        return None
    return factor * (1.0 if abs(ratio - 1) < 0.03 else float(f"{ratio:.3g}"))
