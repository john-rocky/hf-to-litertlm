"""A decoder with a repeated middle and one part behind each layer norm."""
from dataclasses import dataclass, replace

from .errors import Refused, Unusable
from .record import Config

LINEAR, FULL, FF = "linear_attention", "full_attention", "mlp"
SIZES = dict(
    first="n_input_layers", middle="n_recurrent_layers", last="n_output_layers", budget="loop_conditioning_max_loops",
    condition="loop_conditioning_hidden_size", rank="loop_adapter_rank", linear_heads="linear_num_value_heads",
    linear_keys="linear_num_key_heads", linear_width="linear_key_head_dim", linear_value="linear_value_head_dim",
)
KEYS = " ".join(SIZES.values()) + " n_recurrent_loops linear_num_householder linear_conv_kernel_dim loop_input_mixing"


@dataclass(frozen=True)
class Looped(Config):
    parts: tuple = ()
    first: int = 0
    middle: int = 0
    last: int = 0
    passes: int = 2
    budget: int = 4
    condition: int = 0
    rank: int = 0
    linear_heads: int = 0
    linear_keys: int = 0
    linear_width: int = 0
    linear_value: int = 0
    conv_length = 4

    @property
    def order(self):
        stop = self.first + self.middle
        return (*range(self.first), *(tuple(range(self.first, stop)) * self.passes), *range(stop, len(self.parts)))

    @property
    def conv_layers(self):
        return tuple(j for j, i in enumerate(self.order) if self.parts[i] == LINEAR)

    @property
    def channels(self):
        return 3 * self.linear_heads * self.linear_value + 4 * self.linear_keys * self.linear_width

    def states(self, layer):
        return tuple(f"kv_cache_m{kind}_{layer}" for kind in "cr")

    def starts(self, j):
        return self.first <= j < self.layers - self.last and (j - self.first) % self.middle == 0

    def ends(self, j):
        return self.starts(j + 1 - self.middle)


def settings(c, context, asked):
    from .hf_config import SIZES as common, TYPES, check_class, choose_context, needed

    check_class(c, TYPES[c["model_type"]].name)
    names = {**common, **SIZES, "head_dim": "head_dim"}
    known = set(names.values()) | set(KEYS.split()) | set(
        "architectures model_type dtype torch_dtype transformers_version bos_token_id eos_token_id pad_token_id tie_word_embeddings "
        "hidden_act max_position_embeddings layer_types rope_theta initializer_range recurrent_kv_cache_mode".split()
    )
    if extra := sorted(set(c) - known):
        raise Refused(f"config.json holds {extra[0]}, which this tool does not know.")
    fixed = dict(hidden_act="relu2", linear_num_householder=3, linear_conv_kernel_dim=4, loop_input_mixing=True, tie_word_embeddings=False)
    for key, value in fixed.items():
        if type(c.get(key)) is not type(value) or c[key] != value:
            raise Refused(f"This decoder needs {key} set to {value} in config.json.")
    if (mode := c.get("recurrent_kv_cache_mode", "per_loop")) != "per_loop":
        raise Refused(f"config.json names the recurrent_kv_cache_mode {mode!r}. This tool writes only models that keep a cache for each pass (per_loop).")
    for key in (*names.values(), "n_recurrent_loops", "max_position_embeddings"):
        x = needed(c, key)
        if key == "rms_norm_eps":
            if type(x) not in (int, float) or not 0 < x < 1:
                raise Refused("config.json needs a positive rms_norm_eps below one.")
        elif type(x) is not int or x < int(key not in ("n_input_layers", "n_output_layers")):
            raise Refused(f"config.json gives an invalid size for {key}.")
    sizes = {k: c[v] for k, v in names.items()}
    parts, budget = needed(c, "layer_types"), sizes["budget"]
    if not isinstance(parts, list) or len(parts) != sizes["layers"] or len(parts) != sum(sizes[k] for k in ("first", "middle", "last")):
        raise Refused("The layer_types, layer count and three stack sizes in config.json must agree.")
    for part in parts:
        if part not in (LINEAR, FULL, FF):
            raise Refused(f"This tool does not know {part} in layer_types.")
    if c["n_recurrent_loops"] > budget or sizes["condition"] % 2 or sizes["linear_heads"] % sizes["linear_keys"] or sizes["head_dim"] % 2:
        raise Refused("The loop count, conditioning width or head sizes in config.json do not fit this decoder.")
    count = 2 if asked is None else asked
    if type(count) is not int or not 1 <= count <= budget:
        raise Unusable(f"--passes must be from 1 to {budget} for this model.")
    sizes["layers"] += sizes["middle"] * (count - 1)
    cache = choose_context(context, [(c["max_position_embeddings"], "The model was made for {} positions")])
    theta = c.get("rope_theta", 10000.0)
    if type(theta) not in (int, float) or theta != 10000:
        raise Refused("This decoder needs rope_theta 10000.")
    try:
        c = Looped(**sizes, cache=cache, theta=float(theta), passes=count, parts=tuple(parts), split="width",
                   prefill_input="tokens", activation="relu2", activation_note="fp16")
        # The published position operator leaves q and k alone in every full attention layer.
        return replace(c, unrotated=tuple(j for j, i in enumerate(c.order) if c.parts[i] == FULL))
    except ValueError as e:
        raise Refused(f"config.json describes a decoder that this tool can not write: {e}.") from None


RUNTIME = "0.21.0"


def options(args, names=()):
    from .forms import VERSION, version

    if getattr(args, "layers_from", None):
        raise Refused("--layers-from cannot reuse layers for dory2 because each pass has its own gains.")
    if args.form or names:
        raise Refused("The dory2 decoder has a fixed graph, so omit --form.")
    if args.runtime and (not VERSION.fullmatch(args.runtime) or version(args.runtime) < version(RUNTIME)):
        raise Refused(f"The dory2 decoder needs LiteRT-LM {RUNTIME} or later.")


def plan(own, args, names, settings):
    from . import open_length
    from .decoder import write_graph

    options(args, names)
    own.oldest_runtime = RUNTIME
    c = own.config
    own.notes.append(f"Using {c.passes} passes through the middle layers (config.json says {settings['n_recurrent_loops']}, "
                     f"change with --passes 1 to {c.budget}).")
    if max(own.lengths) > 1:
        own.notes.append("The prompt mask counts live tokens. Token 0 is a word like any other.")
    own.form = {part: {"decoder": "looped"} for part in ("decode", "prompt")}
    own.reasons = ["The one-part layers use the published graph with three gated delta steps."]
    own.config, own.graph = open_length.written(own.config, lambda c: write_graph(c, lengths=own.lengths))


def is_looped(path):
    """Whether the file holds a decoder that runs layers more than once. What is wrong with an unreadable file is said where it is opened."""
    from .container import Container

    try:
        return any("model_passes" in s.items for s in Container(path).sections)
    except Unusable:
        return False


needs_ynnpack = is_looped  # the older CPU delegate loses inputs when it opens the unrolled composite bodies
