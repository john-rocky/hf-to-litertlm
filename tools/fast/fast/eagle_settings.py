"""One EAGLE 3 layer, in either of the two checkpoint layouts."""
from dataclasses import dataclass

from . import draft_rotation
from . import draft_settings as settings
from .drafter import Drafter, check_target
from .errors import Refused
from .record import Config

AUX = "eagle_aux_hidden_state_layer_ids"
OLD = "EAGLE and EAGLE 2 do not project three target states. Choose a one-layer EAGLE 3 checkpoint."
OPTIONS = ("eagle_taps", "eagle_residual", "eagle_position", "draft_bits")


def recognized(s):
    arch = s.get("architectures") or []
    names = [s.get("speculators_model_type"), s.get("model_type"), *(arch if isinstance(arch, list) else [arch])]
    tagged = [v.lower() for v in names if isinstance(v, str) and "eagle" in v.lower()]
    if tagged:
        if any("eagle3" not in name for name in tagged):
            raise Refused(OLD)
        if any(name in ("dspark", "dflash", "dflash2") for name in names):
            raise Refused("The declared draft types disagree with EAGLE 3.")
        return True
    # Some original exports say only LlamaForCausalLM. Confirm with the weights.
    if (arch == ["LlamaForCausalLM"] and s.get("num_hidden_layers") == 1
            and not {"block_size", "dflash_config", "transformer_layer_config"} & s.keys()):
        if "draft_vocab_size" not in s:
            if "target_layer_ids" in s:
                return False
            raise Refused("This single layer declares no draft vocabulary. " + OLD)
        return True
    return False


def options(a):
    return {k: getattr(a, k) for k in OPTIONS if getattr(a, k, None) is not None}


def resolve(s, args):
    if not recognized(s):
        if args:
            raise Refused("These draft options require an EAGLE 3 checkpoint.")
        return s
    return settings.merge(s, args)


def validate(s):
    """Apply the common size and rotation checks in draft_settings as well."""
    layer = s.get("transformer_layer_config", {})
    nested = s.get("eagle_config", {})
    check = settings.check
    check(isinstance(nested, dict), "eagle_config", "must be an object")
    combined = settings.merge(settings.merge({k: v for k, v in s.items() if k not in ("model_type", "architectures")}, layer), nested)
    if combined.get("num_hidden_layers") != 1 or {"block_size", "markov_rank", "mask_token_id"} & combined.keys():
        raise Refused("The 'eagle3' draft needs one causal layer without a block or mask token.")
    check(combined.get("speculators_model_type", "eagle3") == "eagle3", "speculators_model_type", "disagrees with EAGLE 3")
    if "speculators_config" in combined:
        settings.proposals(combined["speculators_config"], "eagle3")
    bits = s.get("draft_bits", 4)
    check(type(bits) is int and bits in (4, 8), "draft_bits", "must be 4 or 8")
    check(s.get("eagle_position", "state") in ("state", "token"), "eagle_position", "must be state or token")
    check(s.get("eagle_residual", "raw") in ("raw", "normalized"), "eagle_residual", "must be raw or normalized")
    scale = combined.get("input_embedding_scale", 1)
    check(type(scale) in (float, int) and scale == 1, "input_embedding_scale", "must be 1")
    flags = {"norm_before_residual", "norm_output", "embed_requires_grad", "has_embed_tokens", "has_lm_head", "norm_before_fc", "fc_norm"}
    for key in ("norm_before_fc", "fc_norm"):
        if combined.get(key, False) is None:
            del combined[key]
    for key in flags & combined.keys():
        check(type(combined[key]) is bool, key, "must be a boolean")
    check(combined.get("has_lm_head", True) is True, "has_lm_head", "must be true for EAGLE 3")
    for key in ("attention_bias", "mlp_bias", "qk_norm"):
        check(combined.get(key, False) is False, key, "is unsupported for EAGLE 3")
    check(not (combined.get("norm_before_fc") and combined.get("fc_norm")), "fc_norm", "cannot be true beside norm_before_fc")
    for key in ("is_causal", "rope_is_neox_style", "use_aux_hidden_state"):
        check(combined.get(key, True) is True, key, "must be true for EAGLE 3")
    for key in ("quantization_config", "projector_type", "final_logit_softcapping"):
        check(combined.get(key) is None, key, "is unsupported for EAGLE 3")
    for key in settings.unknown(combined):
        if settings.COMPUTES.search(key) and key not in flags | {"eagle_residual", "qk_norm"}:
            check(combined[key] in (None, False), key, "is unsupported for EAGLE 3")
    check(combined.get("hidden_act", "silu") == "silu", "hidden_act", "must be silu")
    kinds = combined.get("layer_types")
    check(kinds in (None, ["full_attention"], ["sliding_attention"]), "layer_types", "needs one full or sliding attention layer")
    # The servers go by layer_types. The switch alone does not say what the layer was trained with.
    check(kinds is not None or not combined.get("use_sliding_window"), "use_sliding_window", "needs layer_types for EAGLE 3")
    check(combined.get("sliding_window_non_causal", False) is False, "sliding_window_non_causal", "is unsupported for EAGLE 3")
    check(combined.get("num_aux_hidden_states", 3) == 3, "num_aux_hidden_states", "must be three")
    for key in (*flags, AUX, "target_layer_ids", "aux_hidden_state_layer_ids", "layer_types", "sliding_window"):
        if key in combined:
            s[key] = combined[key]
    for key, value in nested.items():  # the graph reads the outer settings alone, and the two agree where both name one
        if key not in layer:
            s.setdefault(key, value)


@dataclass(frozen=True)
class Eagle(Drafter):
    norm_before_residual: bool = False
    norm_output: bool = False
    position: int = 0
    bits: int = 4
    trained_table: bool = False
    even: str = ""  # "whole": one norm over the three states before fc, "each": one for each state. Their gains are in fc
    rope: tuple = ()  # the settings of positions that do not follow from the base alone

    def rows(self, drafts):
        return 0

    def shapes(self):
        found = super().shapes()
        for role in ("context_norm", "0.qn", "0.kn"):
            del found[role]
        for role in "qkv":
            found["0." + role] = found["0." + role][0], 2 * self.config.hidden
        found["0.hidden_norm"] = self.config.hidden,
        if self.even == "whole":
            found["taps_norm"] = 3 * self.config.hidden,
        elif self.even:
            found |= {f"fc_norm.{i}": (self.config.hidden,) for i in range(3)}
        return found


def taps(s, depth):
    """Return zero-based outputs. The two explicit numbering schemes differ by one."""
    known = s.get("target_layer_ids")
    for key in ("aux_hidden_state_layer_ids", AUX):
        if (ids := s.get(key)) is None:
            continue
        if not isinstance(ids, list) or not all(type(i) is int for i in ids):
            raise Refused(f"Check {key}. Give three layer numbers.")
        values = [i - 1 for i in ids] if settings.library(s) or key != AUX else ids
        if known is not None and known != values:
            raise Refused(f"Check {key}. The target layer numbers disagree.")
        known = values
    if "eagle_taps" in s:
        try:
            values = list(map(int, s["eagle_taps"].split(",")))
        except (ValueError, AttributeError):
            raise Refused("Give three zero-based outputs with --eagle-taps I,J,K.") from None
        # Only the one key that readers count differently leaves two readings. Any other declaration settles it.
        open_reading = not settings.library(s) and s.get(AUX) is not None and s.get("target_layer_ids") is None and s.get("aux_hidden_state_layer_ids") is None
        if known is not None and known != values and not (open_reading and values == [i - 1 for i in known]):
            raise Refused("--eagle-taps disagrees with the declared target layers.")
        known = values
    elif AUX in s and s[AUX] and not settings.library(s):
        raise Refused("EAGLE 3 readers count these layers differently. Give the three zero-based outputs with --eagle-taps I,J,K.")
    if known is None:
        if depth is None:
            return ()  # Header check before OLD has been opened.
        known = [1, depth // 2 - 1, depth - 4]
    if len(known) != 3:
        raise Refused("EAGLE 3 needs three target layer outputs. Use --eagle-taps I,J,K.")
    return tuple(known)


def configured(s, language, table_scale):
    l = s.get("transformer_layer_config", s)
    for key in ("hidden_size", "vocab_size", "num_attention_heads", "num_key_value_heads", "intermediate_size", "rms_norm_eps"):
        if not l.get(key):
            raise Refused(f"The EAGLE 3 layer needs {key}.")
    n, vocab, heads = l["hidden_size"], l["vocab_size"], l["num_attention_heads"]
    if s.get("target_hidden_size") not in (None, n) or l.get("target_hidden_size") not in (None, n):
        raise Refused("EAGLE 3 needs the same hidden size as its target.")
    if language and (language.conv_layers or language.sinks or language.parts or language.prefill_input != "tokens" or language.basis):
        raise Refused("EAGLE 3 needs a text decoder with token prompts and ordinary attention layers.")
    depth = language.layers if language else s.get("num_target_layers")
    outputs = taps(s, depth)
    check_target(n, vocab, outputs, False, (language.vocab, language.hidden) if language else None, depth)
    short = s.get("draft_vocab_size")
    if type(short) is not int or not 1 < short < vocab:
        raise Refused("EAGLE 3 needs a short vocabulary with draft_vocab_size below vocab_size.")
    width = l.get("head_dim", n // heads)
    if not width or width % 8 or n % 4 or l["intermediate_size"] % 4 or ("head_dim" not in l and n % heads):
        raise Refused("Check the EAGLE 3 widths. Heads need groups of eight and projections need groups of four.")
    rope = l.get("rope_parameters") or {}
    if rope.get("rope_type", "default") not in ("default", "yarn", "llama3"):
        raise Refused("EAGLE 3 needs default, llama3 or YaRN rotary positions.")
    theta = rope.get("rope_theta", l.get("rope_theta", 10000))
    if not settings.positive_float(theta):
        raise Refused("Check the EAGLE 3 rotary base.")
    residual = s.get("norm_before_residual")
    if "eagle_residual" in s:
        selected = s["eagle_residual"] == "normalized"
        if residual is not None and residual != selected:
            raise Refused("--eagle-residual disagrees with norm_before_residual.")
        residual = selected
    if residual is None and settings.library(s):
        raise Refused("The EAGLE 3 export omits norm_before_residual. Readers disagree. Set --eagle-residual raw or normalized.")
    position = s.get("eagle_position", "token" if settings.library(s) else "state")
    config = Config(1, n, heads, l["num_key_value_heads"], width, l["intermediate_size"], vocab,
                    language.cache if language else 8, float(theta), l["rms_norm_eps"], **draft_rotation.scaled(rope, float(theta), width))
    window = s["sliding_window"] if s.get("layer_types") == ["sliding_attention"] else 0
    return Eagle(config, "eagle3", outputs, 7, 0, causal=(True,), windows=(window if not language or window < config.cache else 0,), short=short, table_scale=1 / table_scale,
                 norm_before_residual=bool(residual), norm_output=s.get("norm_output", False), position=int(position == "token"),
                 bits=s.get("draft_bits", 4), has_table=s.get("has_embed_tokens"), has_head=s.get("has_lm_head"),
                 even="whole" if s.get("norm_before_fc") else "each" if s.get("fc_norm") else "", trained_table=s.get("embed_requires_grad", False),
                 rope=tuple(sorted((k, v) for k, v in rope.items() if k != "rope_theta")) if config.frequencies else ())


def standard(tensors):
    found = {}
    for key, entry in tensors.items():
        name = key.removeprefix("model.")
        if name.startswith("midlayer."):
            name = "layers.0." + name[len("midlayer."):]
        if name in found:
            raise Refused(f"The EAGLE 3 weights give two tensors for {name}.")
        found[name] = entry
    if "layers.0.hidden_norm.weight" not in found or "fc.weight" not in found:
        raise Refused(OLD)
    return found
