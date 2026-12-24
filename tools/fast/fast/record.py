"""What a decoder is, for every part of this package: a reader fills these records in, the graph writer and the packer take them.

Config   the sizes, and the few choices in which decoders of this family differ
Matrix   where one weight matrix lies and how its numbers are stored; the numbers are read only when they are written out

Names of the weights:
    embed, norm, head
    N.in_norm  N.q  N.k  N.v  N.o  N.post_norm  N.gate  N.up  N.down      for layer N, counted from 0
    N.qn  N.kn                                                            where q and k have norms of their own
    N.q_bias  N.k_bias  N.v_bias                                          where q, k and v have biases: 32 bits, one row
    cos  sin                                                              where the file holds tables of the rotation: 32 bits, a row a position
    N.attn_post_norm  N.ffn_post_norm                                     where a norm stands behind the attention or the feed-forward part
The graph writer may ask for two joined matrices: N.qkv holds the rows of q, then k, then v; N.gu the rows of gate, then up.
In the same order N.qkv_bias holds the three biases.
"""
from dataclasses import asdict, dataclass, fields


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
    frequency_layers: tuple = ()     # the layers that turn by `frequencies`, the others follow theta; () = all layers (Olmo 3: every fourth)
    rope_gain: float = 1.0           # factor on cosine and sine of those layers (YaRN)
    turned: int = 0                  # how many numbers of a head the positions turn, the first ones; 0 = all (Phi-4-mini: 96 of 128)
    unrotated: tuple = ()            # layers that leave q and k unturned (SmolLM3: every fourth)
    unrotated_q_scale: float = 0.0   # what q of those layers is multiplied by; 0 = q_scale, 1 = the old file's matrix holds it already
    qk_norm: str = "none"            # none | before | after the rotation, head by head | whole: in front of it, over all heads at once
    qkv_bias: bool = False           # q, k and v have a bias each (Qwen 2)
    norms_behind: bool = False       # norms behind attention and feed-forward, none in front (Olmo 2 and 3)
    norms_between: tuple = ()        # layers behind which the last norm stands as well (Nanbeige 4.2 runs its 22 layers twice)
    norm_groups: int = 1             # norms of the residual stream run over groups of channels (K2 Horizon)
    embed_scale: float = 1.0         # factor behind the embedding table (Granite 4.0 and 4.1; 1 when the matrix holds it already)
    logit_scale: float = 1.0         # factor behind the output matrix
    prefill_input: str = "embeddings"  # embeddings | tokens
    decode_input: str = "tokens"
    prefill_causal: bool = True      # what the attention operator is told about the mask
    decode_causal: bool = True
    # What operators in front of the layers give, which are copied from the old graph (front.py):
    input_width: int = 0             # numbers of a token in the input "embeddings"; 0 = hidden (WeVisOne-VL: its vector, three more and a flag)
    given_rotation: bool = False     # cosine and sine come from there too, not from the position times a frequency; theta says nothing then
    vectors_between: tuple = ()      # layers behind which one more vector of the token is added to the hidden state (WeVisOne-VL: 0, 1 and 2)
    # In step with an old file. What the model computes does not depend on the fields from here on, but for the last digits, and a graph that comes from
    # no file leaves them as they are. First the order of its operators:
    split: str = "heads"             # heads | width: q, k and v are cut out of a row of heads, or out of one row of numbers
    rope_order: str = "early"        # early | late: q is turned before k gets its heads first, or both get their heads first and turn then
    # And its arithmetic, so that a CPU gives the same bits as before:
    tables: bool = False             # cosine and sine are looked up in the weights "cos" and "sin", [cache, head_dim] each
    exact_angles: bool = False       # its table holds cosine and sine of angles in 64 bits, not of position * frequency in 32
    mean_by_sum: bool = False        # a norm takes sum(x^2) times 1 / n, not the mean
    passing_norm: bool = False       # the body of the old file's odml.qkv_norm_rope computes the constant norm as well

    def __post_init__(self):
        if min(self.heads, self.kv_heads, self.head_dim) < 1 or not self.theta > 0:
            raise ValueError("heads, kv_heads and head_dim must be 1 or more, and theta more than 0")
        if not self.q_scale:
            object.__setattr__(self, "q_scale", self.head_dim ** -0.5)
        if not self.max_timescale:
            object.__setattr__(self, "max_timescale", self.theta)
        pairs, numbered = (self.turned or self.head_dim) // 2, (*self.frequency_layers, *self.unrotated, *self.norms_between, *self.vectors_between)
        for ok, what in (
            (min(self.layers, self.hidden, self.ffn, self.vocab, self.cache) > 0, "layers, hidden, ffn, vocab and cache must be 1 or more"),
            (self.heads % self.kv_heads == 0, "heads must be a multiple of kv_heads"),
            (self.hidden % self.norm_groups == 0, "norm_groups must divide hidden"),
            (self.qk_norm in ("none", "before", "after", "whole"), f"qk_norm: {self.qk_norm!r} is not one of none, before, after, whole"),
            (self.prefill_input in ("tokens", "embeddings") and self.decode_input in ("tokens", "embeddings"), "prefill_input and decode_input are tokens or embeddings"),
            (self.split in ("heads", "width") and self.rope_order in ("early", "late"), "split is heads or width, and rope_order early or late"),
            (self.rope_gain == 1 or len(self.frequencies) > 0, "rope_gain needs frequencies"),
            (len(self.frequencies) in (0, pairs), f"{pairs} pairs of numbers turn in a head, but there are {len(self.frequencies)} frequencies"),
            (len(self.frequencies) > 0 or not self.frequency_layers, "frequency_layers needs frequencies"),
            (all(0 <= i < self.layers for i in numbered), f"the layers are numbered from 0 to {self.layers - 1}, but a list names {max(numbered, default=0)}"),
            (0 <= self.turned <= self.head_dim and self.turned % 2 == 0, "turned must be an even part of a head"),
            (self.input_width == 0 or self.input_width > self.hidden, "input_width is more than hidden, or 0"),
            (not self.given_rotation or not (self.tables or self.frequencies or self.turned), "a rotation that is given has no table, no frequencies and turns whole heads"),
        ):
            if not ok:
                raise ValueError(what)

    @property
    def joined(self):
        """Rows of the matrix that holds q, k and v."""
        return (self.heads + 2 * self.kv_heads) * self.head_dim

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        if unknown := set(d) - known:
            raise ValueError(f"unknown fields: {sorted(unknown)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


class Matrix:
    """One weight matrix, rows first, as the FULLY_CONNECTED operator takes it. A norm's gain is a Matrix of one row with 32 bits.

    shape       (rows, columns)
    bits        4 or 8 (signed, zero point 0), 16 or 32 (floating point)
    block       columns that share one scale; 0 = one scale a row
    scale_bits  16 or 32, how the scales are stored; 0 for floating point matrices
    """

    shape: tuple
    bits: int
    block: int = 0
    scale_bits: int = 32

    def codes(self, start, count):
        """The stored numbers of whole rows as bytes. 4 bits: two values a byte, the first one in the low half."""
        raise NotImplementedError

    def scales(self, start, count):
        """The scales of whole rows as bytes, in the order of the rows."""
        raise NotImplementedError
