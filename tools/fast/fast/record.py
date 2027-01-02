"""What a decoder is, for every part of this package: a reader fills these records in, the graph writer and the packer take them.

Config   the sizes, and the few choices in which decoders of this family differ
Matrix   where one weight matrix lies and how its numbers are stored; the numbers are read only when they are written out

Names of the weights:
    embed, norm, head
    N.in_norm  N.q  N.k  N.v  N.o  N.post_norm  N.gate  N.up  N.down      for layer N, counted from 0
    N.qn  N.kn                                                            where q and k have norms of their own
    position                                                              learned position vectors, one row for each position
    *_bias                                                                bias of a projection or a norm, one row of 32-bit numbers
    cos  sin                                                              where the file holds tables of the rotation: 32 bits, a row a position
    N.attn_post_norm  N.ffn_post_norm                                     where a norm stands behind the attention or the feed-forward part
                      without N.post_norm                                 where attention and feed-forward part read the same norm
    N.head_gate                                                           where a gate stands behind the attention: a row for each query head
    back                                                                  a correction after the last norm, including between passes, see spread.py
The graph writer may ask for two joined matrices: N.qkv holds the rows of q, then k, then v; N.gu the rows of gate, then up.
N.qkv_bias and N.gu_bias hold the corresponding biases in the same order. N.in_proj holds the rows of z, channels and dt of a Nemotron-H layer.
"""
from dataclasses import asdict, dataclass, field, fields
from typing import Literal

from .squared_relu import Factors, SQUARE


def scheduled_layers(blocks, logits):
    """A cache-only prompt stops at the last stateful block."""
    end = len(blocks) if logits else max((i for i, block in enumerate(blocks) if block in "M*"), default=0)
    return [i for i, block in enumerate(blocks[:end]) if block == "E"]


def back_mode(between, head):
    """Keep the original boolean for graphs without a correction between passes."""
    if between:
        return "both" if head else "between"
    return bool(head)


@dataclass(frozen=True)
class Mixture:
    """The routed experts of a layer and the format of their weights."""

    experts: int                     # how many a layer has
    chosen: int                      # how many of them a token goes through
    width: int                       # numbers inside an expert
    shares: str = "chosen"           # chosen or all: softmax over those scores. sigmoid: each alone. corrected: rank with bias, normalize without it
    bits: int = 8                    # of the experts' weights, 4 or 8
    block: int = 0                   # weights that share one scale, 0 = a whole row
    gate: bool = True                # False for squared ReLU on up alone
    bias: bool = False               # a correction of the scores that only the choice sees
    total: float = 0.                # what the shares of the chosen experts add up to, where they are sigmoids and made whole; 0 = as they are
    inside: int = 0                  # pieces of the dense part after the routed experts in each table
    square: Factors = field(default=SQUARE, compare=False)  # how a stored squared ReLU expert splits its scales; files with other splits stay readable
    epsilon: float = 1e-20           # added to the sum when normalizing sigmoid shares
    blocks: tuple = ()               # (layer, block) where a layer needs finer scales

    direct: bool = False  # divide selected sigmoid scores by their sum
    share_scale: float = 1.  # factor on unnormalized selected probabilities
    minimum: float = field(default=0., kw_only=True)  # floor on the sum of selected softmax probabilities

    def block_for(self, layer):
        return dict(self.blocks).get(layer, self.block)

    @property
    def padded(self):
        """Width of the routed part of the GPU tables, before any shared pieces."""
        return self.experts + (-self.experts % 4)

    def __post_init__(self):
        if self.shares == "corrected":
            if not self.bias or self.total or not self.gate or type(self.experts) is not int or self.experts % 4:
                raise ValueError("corrected softmax needs a bias and groups of four gated experts")
            if type(self.minimum) not in (int, float) or not 2**-126 <= self.minimum <= 3.4028234663852886e38:
                raise ValueError("give corrected softmax a positive finite minimum")
        elif self.minimum:
            raise ValueError("use a minimum only with corrected softmax")
        if self.share_scale != 1 and (self.shares not in ("sigmoid", "all") or self.total or not 0 < self.share_scale <= 3.4028234663852886e38):
            raise ValueError("use a positive share scale only for unnormalized shares")
        if type(self.direct) is not bool or self.direct and not (self.total and self.shares == "sigmoid"):
            raise ValueError("direct normalization needs sigmoid shares and a positive total")
        if self.epsilon == 1e-6 and not (self.bias and self.gate and self.total and not self.direct):
            raise ValueError("use 1e-6 for normalized gated experts with a ranking bias")
        for layer, block in self.blocks:
            if type(layer) is not int or type(block) is not int or block not in (32, 64) or self.width % block:
                raise ValueError("use blocks of 32 or 64 that divide the expert width")
        if any(type(n) is not int for n in (self.experts, self.chosen, self.width, self.bits, self.block, self.inside)):
            raise ValueError("expert sizes and weight formats must be integers")
        for ok, what in (
            (type(self.gate) is bool and type(self.bias) is bool, "gate and bias must be Boolean"),
            (self.epsilon in (0., 1e-20, 1e-6), "use 0, 1e-20 or 1e-6 for the router epsilon"),
            (type(self.total) in (float, int) and 0 <= self.total <= 3.4028234663852886e38, "total must be a nonnegative finite FLOAT32 number"),
            (self.shares in ("sigmoid", "corrected") or not (self.bias or self.total), "use a router correction only with sigmoid or corrected softmax shares"),
            (min(self.experts, self.chosen, self.width) > 0, "experts, chosen and width must be 1 or more"),
            (self.chosen <= self.experts, "chosen must be at most the number of experts"),
            (self.inside >= 0, "the number of dense pieces must be zero or more"),
            (self.shares != "sigmoid" or self.experts % 4 == 0, "the GPU reads sigmoid expert scores in groups of four"),
            (self.shares in ("chosen", "all", "sigmoid", "corrected"), f"unsupported shares: {self.shares!r}"),
            (self.bits in (4, 8), "expert weights must have 4 or 8 bits"),
            (self.block in (0, 32, 64, 128), "the expert block must be 0, 32, 64 or 128"),
            (not self.block or self.width % self.block == 0, "the expert block must divide the expert width"),
        ):
            if not ok:
                raise ValueError(what)


@dataclass(frozen=True)
class Latent:
    query: int | None
    rank: int
    plain: int | None
    value: int | None
    interleave: bool | None


@dataclass(frozen=True)
class Config:
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    cache: int                       # positions in the key and value cache, as the graph spells it
    theta: float                     # base of the rotary frequencies
    norm_eps: float
    q_scale: float = 0.0             # what the scores are multiplied by; 0 = 1 / sqrt(head_dim)
    max_timescale: float = 0.0       # the same base as the GPU's rotary operators carry it; 0 = theta
    frequencies: tuple = ()          # the rotary frequencies themselves, where they do not follow from theta to the last digit
    frequency_layers: tuple = ()     # the layers that turn by `frequencies`, two numbers of a head for each; the others follow theta; () = all layers (Olmo 3: every fourth)
    rope_gain: float = 1.0           # factor on cosine and sine of those layers (YaRN)
    turned: int = 0                  # how many numbers of a head the positions turn, the first ones; 0 = all (Phi-4-mini: 96 of 128)
    unrotated: tuple = ()            # layers that leave q and k unturned (SmolLM3: every fourth)
    unrotated_q_scale: float = 0.0   # what q of those layers is multiplied by; 0 = q_scale, 1 = the old file's matrix holds it already
    qk_norm: str = "none"            # none | before | after the rotation, head by head | whole: in front of it, over all heads at once
    qkv_bias: bool = False           # q, k and v have a bias each (Qwen 2)
    o_bias: bool = field(default=False, kw_only=True)
    mlp_bias: bool = field(default=False, kw_only=True)
    head_bias: bool = field(default=False, kw_only=True)
    layer_norm_bias: bool = field(default=False, kw_only=True)
    ungated: bool = field(default=False, kw_only=True)
    parallel_mlp: bool = field(default=False, kw_only=True)  # second norm reads the layer input
    table_norm: bool = field(default=False, kw_only=True)
    alibi: str = field(default="", kw_only=True)  # bloom or falcon, which scales the position bias too
    learned_positions: int = field(default=0, kw_only=True)
    inverse_layer_scale: bool = field(default=False, kw_only=True)
    head_gates: bool = False         # one projected gate per query head, before the output matrix
    window: int = 0                  # how many tokens, its own one included, a token sees in the layers `window_layers`
    window_layers: tuple = ()        # (Olmo 3: 4,096 tokens in three layers of every four); in the others a token sees all tokens up to its own
    activation: str = "silu"         # silu or gelu on a gate, gelu, gelu_tanh or relu2 on a single projection
    norms_behind: bool = False       # norms behind attention and feed-forward, none in front (Olmo 2 and 3)
    side_by_side: bool = False       # the feed-forward part reads the norm that the attention reads, so a layer has one norm (Cohere's Compass)
    centered_norms: bool = False     # a norm of the hidden state takes the mean away first, as LayerNorm does
    norms_between: tuple = ()        # layers behind which the last norm stands as well (Nanbeige 4.2 runs its 22 layers twice)
    norm_groups: int = 1             # norms of the residual stream run over groups of channels (K2 Horizon)
    embed_scale: float = 1.0         # factor behind the embedding table (Granite 4.0 and 4.1; 1 when the matrix holds it already)
    token_lift: tuple = field(default=(), kw_only=True)  # power of two on lookup scales, whether the inverse includes embed_scale
    logit_scale: float = 1.0         # factor behind the output matrix
    down_scale: float = field(default=1., kw_only=True)  # factor behind the feed-forward projection
    prefill_input: str = "embeddings"  # embeddings | tokens
    decode_input: str = "tokens"
    prefill_causal: bool = True      # what the attention operator is told about the mask
    decode_causal: bool = True
    # What operators in front of the layers give, which are copied from the old graph (front.py):
    input_width: int = 0             # numbers of a token in the input "embeddings"; 0 = hidden (WeVisOne-VL: its vector, three more and a flag)
    given_rotation: bool = False     # cosine and sine come from there too, not from the position times a frequency; theta says nothing then
    vectors_between: tuple = ()      # layers behind which one more vector of the token is added to the hidden state (WeVisOne-VL: 0, 1 and 2)
    back: bool | Literal["between", "both"] = False  # True applies n + B n only before the head
    # In step with an old file. What the model computes does not depend on the fields from here on, but for the last digits, and a graph that comes from
    # no file leaves them as they are. First the order of its operators:
    split: str = "heads"             # heads | width: q, k and v are cut out of a row of heads, or out of one row of numbers
    rope_order: str = "early"        # early | late: q is turned before k gets its heads first, or both get their heads first and turn then
    # And its arithmetic, so that a CPU gives the same bits as before:
    tables: bool = False             # cosine and sine are looked up in the weights "cos" and "sin", [cache, head_dim] each
    exact_angles: bool = False       # its table holds cosine and sine of angles in 64 bits, not of position * frequency in 32
    mean_by_sum: bool = False        # a norm takes sum(x^2) times 1 / n, not the mean
    passing_norm: bool = False       # the body of the old file's odml.qkv_norm_rope computes the constant norm as well

    parts = ()
    # How many pairs of a head the time, the row and the column of a picture's token may turn (mrope_section). With it a prompt brings four more numbers
    # for each token, see places.py. () = one position for each token
    places: tuple = field(default=(), kw_only=True)
    consecutive_places: bool = field(default=False, kw_only=True)
    heads_per_layer: tuple = ()
    head_activation: str = "sigmoid"
    latent: Latent | None = None

    @property
    def repeats(self):
        """How many query heads share a key head, for each kind of layer."""
        return {h // self.kv_heads for h in self.heads_per_layer or (self.heads,)}

    def heads_at(self, i):
        return self.heads_per_layer[i] if self.heads_per_layer else self.heads

    embed_norm, unit_qk, post_norm_eps, logit_cap = False, False, 0., 0.
    layer_width = 0

    def width_at(self, layer):
        return self.head_dim

    conv_layers, conv_length, extra_norms, position_window = (), 0, False, False
    linear_heads, channel_gates, basis = 0, False, 0
    mamba_heads, parallel_attention = 0, False
    expert_layers, shared_layers, blocks = (), (), ()
    mixture = None
    sinks = False
    query_rank = 0
    channels_apart = False  # q, k and v of a linear layer are three matrices, see olmicro.py
    kv_scales: tuple = field(default=(), kw_only=True)  # (key, value) per layer, empty for other states
    kv_balance: str = field(default="", kw_only=True)   # powers of two folded into the projections
    activation_note: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.head_activation not in ("sigmoid", "softplus") or not self.head_gates and self.head_activation != "sigmoid":
            raise ValueError("a head gate uses sigmoid or softplus")
        if min(self.heads, self.kv_heads, self.head_dim) < 1 or not self.theta > 0:
            raise ValueError("heads, kv_heads and head_dim must be 1 or more, and theta more than 0")
        if self.heads_per_layer and (len(self.heads_per_layer) != self.layers or self.heads_per_layer[0] != self.heads
                or any(type(h) is not int or h < 1 or h % self.kv_heads for h in self.heads_per_layer)):
            raise ValueError("give a valid query head count for every layer")
        if not self.q_scale:
            object.__setattr__(self, "q_scale", self.head_dim ** -0.5)
        if not self.max_timescale:
            object.__setattr__(self, "max_timescale", self.theta)
        square = self.parts or self.blocks and self.expert_layers
        pairs = (self.turned or self.head_dim) // 2
        numbered = *self.frequency_layers, *self.unrotated, *self.norms_between, *self.vectors_between, *self.window_layers
        own = range(max(self.head_dim, getattr(self, "full_width", 0)) // 2 + 1) if self.frequency_layers else (0, pairs)  # these layers may turn another part of a head than the others
        for ok, what in (
            (min(self.layers, self.hidden, self.ffn, self.vocab, self.cache) > 0, "layers, hidden, ffn, vocab and cache must be 1 or more"),
            (not self.mixture or not self.mixture.block or self.hidden % self.mixture.block == 0, "the expert block must divide hidden"),
            (not self.mixture or all(i in self.expert_layers and not self.hidden % b for i, b in self.mixture.blocks), "use blocks that divide hidden in expert layers"),
            (self.heads % self.kv_heads == 0, "heads must be a multiple of kv_heads"),
            (self.hidden % self.norm_groups == 0, "norm_groups must divide hidden"),
            (self.qk_norm in ("none", "before", "after", "whole"), f"qk_norm: {self.qk_norm!r} is not one of none, before, after, whole"),
            (self.prefill_input in ("tokens", "embeddings") and self.decode_input in ("tokens", "embeddings"), "prefill_input and decode_input are tokens or embeddings"),
            (self.split in ("heads", "width") and self.rope_order in ("early", "late"), "split is heads or width, and rope_order early or late"),
            (self.rope_gain == 1 or len(self.frequencies) > 0, "rope_gain needs frequencies"),
            (len(self.frequencies) in own, f"{max(own)} pairs of numbers turn in a head, but there are {len(self.frequencies)} frequencies"),
            (len(self.frequencies) > 0 or not self.frequency_layers, "frequency_layers needs frequencies"),
            (all(0 <= i < self.layers for i in numbered), f"the layers are numbered from 0 to {self.layers - 1}, but a list names {max(numbered, default=0)}"),
            (0 <= self.turned <= self.head_dim and self.turned % 2 == 0, "turned must be an even part of a head"),
            (self.input_width == 0 or self.input_width > self.hidden, "input_width is more than hidden, or 0"),
            (not self.given_rotation or not (self.tables or self.frequencies or self.turned), "a rotation that is given has no table, no frequencies and turns whole heads"),
            (self.alibi in ("", "bloom", "falcon"), "use bloom or falcon position bias"),
            (self.window >= 0 and (self.window > 0) == (len(self.window_layers) > 0), "window and window_layers need each other"),
            (self.back in (True, False) or self.back_between and bool(self.norms_between), "back needs a known placement and a norm there"),
            (self.activation in ("silu", "gelu") or (self.ungated or self.layer_width) and self.activation == "gelu_tanh" or square and self.activation == "relu2",
             f"activation: {self.activation!r} is not one of silu, gelu"),
        ):
            if not ok:
                raise ValueError(what)

    @property
    def back_between(self):
        return self.back in ("between", "both")

    @property
    def back_at_head(self):
        return self.back in (True, "both")

    @property
    def draft_start(self):
        return self.layers + bool(self.places)

    @property
    def place_ports(self):
        """The two ports of the cache that counts the tokens of pictures, one more behind the last layer (places.py)."""
        return (f"kv_cache_k_{self.layers}", f"kv_cache_v_{self.layers}") if self.places else ()

    @property
    def joined(self):
        """Rows of the matrix that holds q, k and v."""
        return (self.heads + 2 * self.kv_heads) * self.head_dim

    def as_dict(self):
        d = asdict(self)
        for key in ("o_bias", "mlp_bias", "head_bias", "layer_norm_bias", "ungated", "parallel_mlp", "table_norm", "alibi", "learned_positions", "inverse_layer_scale"):
            if not d[key]:
                del d[key]
        if not self.token_lift:
            del d["token_lift"]
        if not self.sinks:
            d.pop("sinks", None)
        if self.down_scale == 1 and not self.mamba_heads:
            del d["down_scale"]
        if not self.kv_scales:
            del d["kv_scales"]
        if not self.kv_balance:
            del d["kv_balance"]
        if self.activation_note is None or self.blocks:
            del d["activation_note"]
        if self.latent is None:
            del d["latent"]
        d.pop("expert_bytes", None)
        if not self.places:
            del d["places"]
        if not self.consecutive_places:
            del d["consecutive_places"]
        if not self.heads_per_layer:
            del d["heads_per_layer"]
        if self.head_activation == "sigmoid":
            del d["head_activation"]
        if self.mixture is None:
            d.pop("mixture", None)
        else:
            d["mixture"] = {k: v for k, v in d["mixture"].items() if k not in ("inside", "square")}  # placement and scale split are choices of the graph
            if not self.mixture.minimum:
                del d["mixture"]["minimum"]
            if self.mixture.share_scale == 1:
                del d["mixture"]["share_scale"]
            if not self.mixture.direct:
                del d["mixture"]["direct"]
            if self.mixture.blocks:
                d["mixture"]["blocks"] = dict(self.mixture.blocks)
            else:
                d["mixture"].pop("blocks")
            if self.mixture.epsilon == Mixture.epsilon:
                del d["mixture"]["epsilon"]
        return d

    @classmethod
    def from_dict(cls, d):
        if cls is Config and "depths" in d:
            from .sage import Sage
            return Sage.from_dict(d)
        if cls is Config and "layer_width" in d:
            return LayerInputs.from_dict(d)
        if cls is Config and "post_norm_eps" in d:
            return GlimmerConfig.from_dict(d)
        if cls is Config and "rel_clip" in d:
            from .inkling import Inkling
            return Inkling.from_dict(d)
        if cls is Config and "parts" in d:
            from .passes import Looped
            return Looped.from_dict(d)
        if cls is Config and "query_rank" in d:
            from .bailing import Bailing
            return Bailing.from_dict(d)
        if cls is Config and "beta_scale" in d:
            from .olmicro import Olmicro
            return Olmicro.from_dict(d)
        if cls is Config and "hybrid" in d:
            from .small_hybrids import Hybrid

            return Hybrid.from_dict(d)
        if cls is Config and "blocks" in d:
            return NemotronConfig.from_dict(d)
        if cls is Config and "page_id" in d:
            from .ocr_dash import Dash
            return Dash.from_dict(d)
        if cls is Config and "expert_layers" in d:
            if "mamba_heads" in d:
                return ExpertMambaConfig.from_dict(d)
            if "conv_layers" in d and "linear_heads" not in d:
                return ExpertMixedConfig.from_dict(d)
            return (ExpertLinearConfig if "linear_heads" in d else ExpertConfig).from_dict(d)
        if cls is Config and "mamba_heads" in d:
            return MambaConfig.from_dict(d)
        if cls is Config and "linear_heads" in d:
            return LinearConfig.from_dict(d)
        if cls is Config and "conv_layers" in d:
            return MixedConfig.from_dict(d)
        known = {f.name for f in fields(cls)}
        if unknown := set(d) - known:
            raise ValueError(f"unknown fields: {sorted(unknown)}")
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
        if values.get("latent"):
            values["latent"] = Latent(**values["latent"])
        if "kv_scales" in values:
            values["kv_scales"] = tuple(map(tuple, values["kv_scales"]))
        if values.get("mixture") is not None:
            mixture = dict(values["mixture"])
            blocks = tuple((int(i), b) for i, b in mixture.pop("blocks", {}).items())
            mixture_class = Mixture
            if "query_rank" in d:
                from .bailing import Groups
                mixture_class = Groups
            values["mixture"] = mixture_class(**mixture, blocks=blocks)
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class LayerInputs(Config):
    """The second table gives a group of channels to each layer."""
    layer_width: int
    full_width: int
    owners: tuple
    factors: tuple
    projection_scale: float
    group_scale: float
    table_scales: tuple
    cap: float = 0.
    extra_norms = True

    def __post_init__(self):
        super().__post_init__()
        if self.layer_width <= 0 or self.full_width <= 0 or self.cap < 0:
            raise ValueError("use positive group and head widths and a nonnegative cap")
        if len(self.owners) != self.layers or len(self.factors) != self.layers:
            raise ValueError("give one cache index and one scalar per layer")
        if any(not 0 <= owner <= i or self.owners[owner] != owner for i, owner in enumerate(self.owners)):
            raise ValueError("each layer needs its own cache or a cache written by an earlier layer")

    def width_at(self, layer):
        return self.full_width if layer in self.frequency_layers else self.head_dim

    @property
    def writers(self):
        return max(self.owners) + 1


@dataclass(frozen=True, kw_only=True)
class GlimmerConfig(Config):
    """Dense layers with a gain per channel on each side and no learned gain on Q or K."""

    post_norm_eps: float
    logit_cap: float
    embed_norm = unit_qk = extra_norms = channel_gates = True


class Matrix:
    """One weight matrix, rows first, as the FULLY_CONNECTED operator takes it. A norm's gain is a Matrix of one row with 32 bits.

    shape       (rows, columns)
    bits        2, 4 or 8 (signed, zero point 0), 16 or 32 (floating point)
    block       columns that share one scale; 0 = one scale a row
    scale_bits  16 or 32, how the scales are stored; 0 for floating point matrices
    section     the section of a file in which its numbers lie; None for one that is computed
    """

    shape: tuple
    bits: int
    block: int = 0
    scale_bits: int = 32
    section = None

    def codes(self, start, count):
        """The stored numbers of whole rows as bytes. Two or four signed codes per byte, low bits first."""
        raise NotImplementedError

    def scales(self, start, count):
        """The scales of whole rows as bytes, in the order of the rows."""
        raise NotImplementedError


@dataclass(frozen=True)
class SinkConfig(Config):
    """Attention layers with a learned score for each head that takes part in the softmax alone."""

    sinks: bool = True


@dataclass(frozen=True)
class MixedConfig(Config):
    """Layers with a short convolution in place of attention. Their weights are abc, filter (oldest row first) and o."""

    conv_layers: tuple = ()
    conv_length: int = 0
    extra_norms: bool = False  # a norm both before and after each part of a layer
    position_window: bool = False  # both ends of the window come from the position alone

    def __post_init__(self):
        super().__post_init__()
        if not self.conv_layers or self.conv_length not in (3, 7) or self.norms_behind:
            raise ValueError("a mixed decoder needs short convolutions of length 3 or 7 and norms in front")
        if not set(self.conv_layers) < set(range(self.layers)) or len(set(self.conv_layers)) != len(self.conv_layers):
            raise ValueError("list the convolution layers once each and leave at least one layer for attention")


@dataclass(frozen=True)
class LinearConfig(Config):
    """Linear attention layers keep a convolution history and a matrix for each value head.

    The projection `channels` holds q, k and v. The filter has four rows, oldest first. Some graphs
    keep four previous rows, though only three enter the product. conv_length includes the new token.
    The other weights are z, b, a, a_bias, rate (negative), out_norm and o.
    """

    conv_layers: tuple = ()
    conv_length: int = 4
    linear_heads: int = 0
    linear_keys: int = 0
    linear_value: int = 0
    state_prefix: str = ""
    channel_gates: bool = False
    gate_groups: tuple = ("z", "b", "a")
    log_rate: bool = False  # a_log in the file, with minus exp(a_log) computed in the graph
    basis: int = 0  # width of the shared change of basis, zero when there is none
    z_gain: bool = False  # a row that multiplies the input to z alone
    linear_mean: bool = False  # q and k are normalized by the mean square and scaled afterwards

    beta_scale = 1.0  # times the sigmoid that says how much of a correction counts
    unit_eps = read_eps = 0.0  # of the norms on q and k and on what a layer reads, where they are not norm_eps

    def as_dict(self):
        fields = super().as_dict()
        for name in ("log_rate", "linear_mean", "z_gain", "basis"):
            if not fields[name]:
                del fields[name]
        return fields

    def __post_init__(self):
        super().__post_init__()
        if self.conv_length not in (4, 5) or self.state_prefix not in ("", "l") or self.norms_behind:
            raise ValueError("linear attention needs three or four previous rows and norms in front")
        if not self.conv_layers or tuple(sorted(set(self.conv_layers))) != self.conv_layers or not set(self.conv_layers) < set(range(self.layers)):
            raise ValueError("list the linear layers once each in order and leave at least one layer for attention")
        if min(self.linear_heads, self.linear_keys) < 1 or self.linear_heads % self.linear_keys or self.linear_value not in self.value_widths:
            raise ValueError("the sizes of the linear attention heads do not fit the kernel")
        if self.gate_groups not in (("z", "b", "a"), ("z", "ba"), ("zba",)):
            raise ValueError("the gate projections must give z, b and a in that order")

    @property
    def key_width(self):
        from .gated_delta import KEY_WIDTH
        return KEY_WIDTH

    @property
    def value_widths(self):
        from .gated_delta import VALUE_WIDTHS
        return VALUE_WIDTHS

    @property
    def channels(self):
        return 2 * self.linear_keys * self.key_width + self.linear_heads * self.linear_value

    def states(self, layer):
        return tuple(f"kv_cache_{self.state_prefix}{kind}_{layer}" for kind in "cr")


@dataclass(frozen=True)
class ExpertConfig(Config):
    """The layers with a router. A shared layer also has a dense part, optionally gated."""

    expert_layers: tuple = ()
    shared_layers: tuple = ()
    gated_shared: tuple = ()
    shared_width: int = 0
    channel_gates: bool = False
    mixture: Mixture | None = None
    expert_bytes: int = field(default=0, compare=False, repr=False)  # Size of the copied tables is a file property.
    sinks: bool = False  # N.sinks holds one extra softmax score per query head


@dataclass(frozen=True)
class ExpertMixedConfig(MixedConfig, ExpertConfig):
    """The convolution and expert schedules are independent."""


@dataclass(frozen=True)
class ExpertLinearConfig(LinearConfig):
    expert_layers: tuple = ()
    shared_layers: tuple = ()
    gated_shared: tuple = ()
    shared_width: int = 0
    mixture: Mixture | None = None
    expert_bytes: int = field(default=0, compare=False, repr=False)  # Size of the copied tables is a file property.


@dataclass(frozen=True)
class MambaConfig(Config):
    """A Mamba projection holds z, convolution channels and time, in that order."""

    conv_layers: tuple = ()
    mamba_heads: int = 0
    mamba_width: int = 0
    state_size: int = 0
    groups: int = 1
    parallel_attention: bool = False
    mamba_norm: bool = True
    gate_scale: float = 1.
    conv_length = 4

    def __post_init__(self):
        super().__post_init__()
        layers = set(range(self.layers))
        if not self.conv_layers or tuple(sorted(set(self.conv_layers))) != self.conv_layers or not set(self.conv_layers) <= layers:
            raise ValueError("list the Mamba layers once each in order")
        if (set(self.conv_layers) == layers) != self.parallel_attention:
            raise ValueError("give attention its own layers or put it beside Mamba in every layer")
        if min(self.mamba_heads, self.groups) < 1 or self.mamba_heads % self.groups:
            raise ValueError("the number of Mamba heads must be a multiple of the number of groups")
        if any(n < 16 or n & (n-1) for n in (self.mamba_width, self.state_size)):
            raise ValueError("the two Mamba head widths must be powers of two of at least 16")

    @property
    def channels(self):
        return self.mamba_heads * self.mamba_width + 2 * self.groups * self.state_size

    @property
    def mamba_state(self):
        """gated_delta_update keeps a power of two of value columns per matrix."""
        if self.mamba_width == 80:
            return self.mamba_heads * 5, self.state_size, 16
        return self.mamba_heads, self.state_size, self.mamba_width

    def states(self, layer):
        return tuple(f"kv_cache_m{kind}_{layer}" for kind in "cr")


@dataclass(frozen=True)
class ExpertMambaConfig(MambaConfig, ExpertConfig):
    """Each layer has a state update followed by a mixture of experts."""


@dataclass(frozen=True)
class NemotronConfig(MambaConfig):
    """One block per residual addition. A dense block has no cache."""

    blocks: tuple = ()
    mixture: Mixture | None = None
    expert_layers: tuple = ()
    shared_width: int = 0
    gated_shared = ()
    activation_note: str = field(default="fp32", kw_only=True)

    @property
    def shared_layers(self):
        return self.expert_layers

    def as_dict(self):
        values = super().as_dict()
        if not self.expert_layers:
            del values["expert_layers"], values["shared_width"]
        return values

    def __post_init__(self):
        if len(self.blocks) != self.layers or set(self.blocks) - set("M*-E"):
            raise ValueError("give one Nemotron-H block for each layer")
        experts = tuple(i for i, b in enumerate(self.blocks) if b == "E")
        if experts != self.expert_layers or bool(experts) != bool(self.mixture):
            raise ValueError("give one router for every E block")
        if experts:
            if self.mixture.gate or not self.mixture.bias or not self.mixture.total or self.activation != "relu2":
                raise ValueError("use corrected, normalized sigmoid routing and squared ReLU")
            if type(self.shared_width) is not int or self.shared_width < 1:
                raise ValueError("give a positive moe_shared_expert_intermediate_size")
        if not set(self.blocks) & {"M", "*"}:
            raise ValueError("use a schedule with a Mamba or attention block so the runtime has state to carry")
        for field, kind in (("conv_layers", "M"), ("unrotated", "*")):
            indices = tuple(i for i, block in enumerate(self.blocks) if block == kind)
            object.__setattr__(self, field, indices)
        Config.__post_init__(self)
        if self.conv_layers:
            if min(self.mamba_heads, self.groups) < 1 or self.mamba_heads % self.groups:
                raise ValueError("the number of Mamba heads must be a multiple of the number of groups")
            if self.mamba_width not in (16, 32, 64, 80, 128) or not 16 <= self.state_size <= 1024 or self.state_size & (self.state_size - 1):
                raise ValueError("use a mamba_head_dim of 16, 32, 64, 80 or 128 and an ssm_state_size that is a power of two from 16 through 1024")
        if self.parallel_attention or not self.mamba_norm or self.norms_behind or self.side_by_side:
            raise ValueError("use single blocks with norms in front and gated RMS in Mamba")


def expected(role, hidden, roles, wide, ffn, vocab, qk_norm, latent=None):
    """The shape of a weight by its role in the decoder."""
    if latent and role in ("q", "qa", "kv", "o", "qn", "kn"):
        return {
            "qa": (latent.query, hidden),
            "qn": (1, latent.query),
            "q": (wide, latent.query or hidden),
            "kv": (roles.head_dim, hidden),
            "kn": (1, latent.rank),
            "o": (hidden, wide // roles.head_dim * latent.rank),
        }[role]
    short = roles.kv_heads * roles.head_dim
    whole = qk_norm == "whole"
    return {
        "embed": (vocab, hidden),
        "head": (vocab, hidden),
        "back": (hidden, hidden),
        "abc": (3 * hidden, hidden),
        "q": (wide, hidden),
        "k": (short, hidden),
        "v": (short, hidden),
        "o": (hidden, wide),
        "sinks": (1, wide // roles.head_dim),
        "head_gate": (wide // roles.head_dim, hidden),
        "shared_gate": (1, hidden),
        "channel_gate": (wide, hidden),
        "gate": (ffn, hidden),
        "up": (ffn, hidden),
        "down": (hidden, ffn),
        "qn": (1, wide if whole else roles.head_dim),
        "kn": (1, short if whole else roles.head_dim),
        "q_bias": (1, wide),
        "k_bias": (1, short),
        "v_bias": (1, short),
        "up_bias": (1, ffn),
        "gate_bias": (1, ffn),
        "head_bias": (1, vocab),
    }.get(role, (1, hidden))
