"""Resolve duplicate declarations before interpreting a draft checkpoint."""
import argparse
import json
import re
from pathlib import Path

from .errors import Refused, Unusable

LFM_DRAFT = "LFM2 with experts needs a separate DSpark, DFlash or DFlash 2 checkpoint because it has no supported look-ahead layer."
NO_MASK = ("The draft model gives no mask_token_id. Give --mask-token N using the number its maker lists in the draft model's "
           "GGUF metadata or config.json. The target's padding token can be different.")

FLAGS = set("""
is_causal use_sliding_window sliding_window_non_causal rope_is_neox_style sample_from_anchor
attention_bias mlp_bias tie_word_embeddings use_cache
""".split())


def check(ok, name, why):
    if not ok:
        action = ""
        if "disagrees" in why:
            action = " Get matching settings from the checkpoint."
        elif "unsupported" in why:
            action = " Choose a draft with standard attention and rotation."
        raise Refused(f"The draft setting {name} {why}." + action)


class DraftCount(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        previous = getattr(namespace, self.dest)
        if previous is not None and values != previous:
            raise argparse.ArgumentError(self, f"choose one count, got {previous} and {values}")
        setattr(namespace, self.dest, values)


def count(asked, limit, default, kind):
    if asked and asked > limit:
        raise Unusable(f"--drafts {asked}: this draft model writes 1 to {limit} drafts for a pass.")
    default = {"eagle3": 3, "look_ahead": 3, "dflash2": 5}.get(kind, default)
    return asked or min(limit, default)


def positive_float(value):
    """The two midpoints at which rounding to float32 gives zero or infinity."""
    return type(value) in (float, int) and 2**-150 < value < 2**128 - 2**103


def merge(a, b):
    def equal(x, y):
        if type(x) is not type(y):
            return False
        if isinstance(x, list):
            return len(x) == len(y) and all(equal(i, j) for i, j in zip(x, y))
        if isinstance(x, dict):
            return x.keys() == y.keys() and all(equal(v, y[k]) for k, v in x.items())
        return x == y

    a, b = ({k: v for k, v in x.items() if k != "mask_token_id" or v is not None} for x in (a, b))  # null says no more than a missing key
    for name in sorted(a.keys() & b.keys()):
        if not equal(a[name], b[name]):
            raise Refused(f"The draft model gives two values for {name}. Get matching settings from the checkpoint.")
    return a | b


def parse(text):
    """Keep the same checks for settings read from a file or a search result."""
    def pairs(items):
        found = {}
        for name, value in items:
            if name in found:
                merge({name: found[name]}, {name: value})
            found[name] = value
        return found

    return json.loads(text, object_pairs_hook=pairs)


def load(folder):
    path = Path(folder, "config.json")
    try:
        settings = parse(path.read_text(encoding="utf-8"))
    except (ValueError, OSError, RecursionError):
        raise Unusable(f"Cannot read draft settings from {path}.") from None
    if not isinstance(settings, dict):
        raise Unusable(f"{path} must hold a JSON object.")
    return settings


def checked_settings(a, folder):
    settings = load(folder)
    if hasattr(a, "auto_settings") and settings != a.auto_settings:
        raise Refused("The draft settings changed after the search. Run the search again.")
    return settings


def library(settings):
    return "transformer_layer_config" in settings


def separate(settings):
    from .dflash2_settings import recognized

    from . import eagle_settings
    return recognized(settings) or eagle_settings.recognized(settings) or any(
        isinstance(part, dict) and {"target_layer_ids", "dflash_config", "transformer_layer_config"} & part.keys()
        for part in (settings, settings.get("native_model_kwargs"))
    )


def check_lfm_source(system, drafter):
    """The target itself cannot supply a look-ahead layer, even at another revision."""
    from .origin import named_model

    parent = named_model(system)
    if Path(drafter).is_dir():
        if not separate(load(drafter)):
            raise Refused(LFM_DRAFT)
    elif parent and drafter.split("@")[0] == parent[0]:
        raise Refused(LFM_DRAFT)


def flat_spellings(s):
    from . import dflash2_settings as second

    # SGLang writes the disabled DFlash 2 dimensions even on a Markov draft.
    if (s.get("architectures") == ["DSparkDraftModel"] and s.get("projector_type") == "dspark"
            and s.get("markov_rank") and "specforge_artifact" in s and second.BLOCK.keys() & s.keys()):
        check(s.get("model_type") == "qwen3", "model_type", "must be qwen3 for this SGLang DSpark layout")
        for key in s:
            if key.startswith("dspark_"):
                check(s[key] is None, key, "must be null when the SGLang DSpark block is specified separately")
        check(all(type(s.get(k)) is int and s[k] == 0 for k in second.BLOCK),
              "conv_kernel_size", "needs all four convolution and selector sizes set to zero for DSpark")
        check(s.get("sample_from_anchor") is True and "candidate_selector" not in s,
              "sample_from_anchor", "must be true for DSpark without a selector")
        second.optional({k: v for k, v in s.items() if k != "projector_type"})
        for key in second.BLOCK:
            del s[key]
    # Draftfit counts taps separately from the depth of the target.
    if s.get("model_type") == "qwen3_dflash2" and s.get("architectures") == ["DFlash2DraftModel"] and "target_num_hidden_layers" in s:
        taps, depth = s.get("target_layer_ids"), s.pop("target_num_hidden_layers")
        check(isinstance(taps, list) and type(s.get("num_target_layers")) is int and s["num_target_layers"] == len(taps),
              "num_target_layers", "must count the entries in target_layer_ids")
        check(type(depth) is int and depth > 0, "target_num_hidden_layers", "needs a positive integer")
        s["num_target_layers"] = depth
        check(s.pop("fc_norm", False) is False, "fc_norm", "must be false")
        tp = s.pop("pretraining_tp", 1)
        check(type(tp) is int and tp == 1, "pretraining_tp", "must be 1")
        if "is_causal" in s and s["is_causal"] is None:
            check(isinstance(s.get("layer_types"), list) and all(t == "full_attention" for t in s["layer_types"])
                  and s.get("sample_from_anchor") is False, "is_causal", "needs an explicit value outside a full-attention DFlash 2 block")
            del s["is_causal"]


def reserved_anchor(s):
    """A greedy proposal over exactly the rows after the anchor."""
    spec, block = s.get("speculators_config"), s.get("block_size")
    if type(block) is not int or block < 2 or not isinstance(spec, dict) or spec.get("algorithm") != s.get("speculators_model_type"):
        return False
    methods = spec.get("proposal_methods")
    return (spec.get("default_proposal_method") == "greedy" and isinstance(methods, list) and bool(methods)
            and all(isinstance(m, dict) and m.get("proposal_type") == "greedy"
                    and type(m.get("speculative_tokens")) is int and m["speculative_tokens"] == block - 1 for m in methods)
            and s.get("verified_anchor_tokens", 1) == 1 and s.get("prediction_tokens", block - 1) == block - 1
            and type(s.get("pure_draft_prefix_len", 1)) is int and s.get("pure_draft_prefix_len", 1) == 1
            and s.get("shift_label", False) is False)


def read(settings, language=None, *, mask_token=None):
    from . import draft_rotation, spark_draft, window_draft
    from .draft_parent import DIGESTS

    s = settings.copy()
    for key in ("native_model_kwargs", "dflash_config"):
        part = s.pop(key, {})
        check(isinstance(part, dict), key, "must be an object")
        s = merge(s, part)
    if "dspark_config" in s and s.get("markov_rank"):
        part = s.pop("dspark_config")
        check(isinstance(part, dict), "dspark_config", "must be an object")
        s = merge(s, part)
    if not library(s):
        flat_spellings(s)
    if spark_draft.recognized(s):
        s = spark_draft.settings(s, language)
    if window_draft.recognized(s):
        s = window_draft.settings(s)
    layers = s.get("transformer_layer_config", {})
    check(isinstance(layers, dict), "transformer_layer_config", "must be an object")
    if library(s):
        layers = s["transformer_layer_config"] = layers.copy()
    from . import eagle_settings
    eagle = eagle_settings.recognized(s)
    if eagle:
        if mask_token is not None:
            raise Refused("An EAGLE 3 draft model uses no mask token. Leave --mask-token out.")
        eagle_settings.validate(s)
    if not eagle and not library(s) and "target_layer_ids" not in s:
        if s.get("model_type") in ("deepseek_v3", "deepseek_v4", "deepseek_v41"):
            raise Refused(f"Unsupported draft model_type {s['model_type']}. Use a decoder and a separate draft with grouped queries.")
        if s.get("container") and "num_hidden_layers" not in s:
            raise Refused("The container settings give no num_hidden_layers. Supply draft settings and safetensors weights.")
    # A library wrapper and its transformer can have different model types.
    combined = merge({k: v for k, v in s.items() if k not in ("model_type", "architectures")}, layers)
    for found in (combined, s, layers):  # null says no more than a missing key
        if found.get("mask_token_id", 0) is None:
            del found["mask_token_id"]
    if mask_token is not None:
        check(type(mask_token) is int, "mask_token_id", "must be an integer")
        if "mask_token_id" in combined and combined["mask_token_id"] != mask_token:
            raise Refused(f"--mask-token {mask_token} disagrees with the draft model's mask_token_id ({combined['mask_token_id']}).")
        s["mask_token_id"] = combined.setdefault("mask_token_id", mask_token)
    if not eagle:
        declarations(s, combined)
    # Earlier speculators DFlash configs give the proposal span instead
    # of the anchor flag and identify windows directly in layer_types.
    if (library(s) and s.get("speculators_model_type") == "dflash" and s.get("architectures") == ["DFlashDraftModel"]
            and "sample_from_anchor" not in combined and reserved_anchor(combined)):
        s["sample_from_anchor"] = False
        if ("use_sliding_window" not in combined and type(combined.get("sliding_window")) is int
                and isinstance(combined.get("layer_types"), list) and "sliding_attention" in combined["layer_types"]):
            check(type(s.get("sliding_window_non_causal")) is bool, "sliding_window_non_causal",
                  "must specify the direction of sliding attention when use_sliding_window is missing")
            layers["use_sliding_window"] = combined["use_sliding_window"] = True
    for key in sorted(FLAGS & combined.keys()):
        check(type(combined[key]) is bool, key, "must be a boolean")
    for name, field in (("target_hidden_size", "hidden"), ("target_vocab_size", "vocab"), ("num_target_layers", "layers")):
        if combined.get(name) is not None:
            expected = getattr(language, field, None)
            check(type(combined[name]) is int and combined[name] > 0, name, "needs a positive integer")
            check(expected is None or combined[name] == expected, name, f"must match OLD ({expected})")
    for key in ("prediction_tokens", "verified_anchor_tokens"):
        if combined.get(key) is not None:
            check(type(combined[key]) is int and combined[key] >= 0, key, "needs a nonnegative integer")
    for key in ("target_layer_ids", "aux_hidden_state_layer_ids"):
        if key in combined:
            taps = combined[key]
            check(isinstance(taps, list) and taps and all(type(i) is int for i in taps), key, "needs a nonempty list of layer numbers")
    if "aux_hidden_state_layer_ids" in combined and "target_layer_ids" in combined:
        check([i - 1 for i in combined["aux_hidden_state_layer_ids"]] == combined["target_layer_ids"],
              "target_layer_ids", "disagrees with aux_hidden_state_layer_ids")
    for key in ("hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size", "block_size", "markov_rank"):
        if key in combined:
            check(type(combined[key]) is int and combined[key] >= int(key != "markov_rank"), key, "has an invalid size")
    if "num_attention_heads" in combined and "num_key_value_heads" in combined:
        check(combined["num_attention_heads"] % combined["num_key_value_heads"] == 0, "num_key_value_heads", "must divide num_attention_heads")
    if "head_dim" in combined:
        check(not combined["head_dim"] % 2, "head_dim", "must be even for rotation")
    vocab = language.vocab if language else combined.get("vocab_size")
    if "mask_token_id" in combined:
        mask = combined["mask_token_id"]
        check(type(mask) is int and 0 <= mask and (vocab is None or mask < vocab), "mask_token_id", "must be inside the token table")
    if combined.get("draft_vocab_size") is not None:
        size = combined["draft_vocab_size"]
        check(type(size) is int and 0 < size and (vocab is None or size <= vocab), "draft_vocab_size", "must fit the vocabulary")
    if "norm_eps" in combined and "rms_norm_eps" in combined:
        check(combined["rms_norm_eps"] == combined["norm_eps"], "norm_eps", "disagrees with rms_norm_eps")
    if "sample_from_anchor" in combined and not library(s):
        check(combined["sample_from_anchor"] == (bool(s.get("markov_rank")) and not s.get("sinks")), "sample_from_anchor", "disagrees with the draft type")
    mode = combined.get("attention_mode", "gqa")
    if mode != "gqa":
        raise Refused(f"The draft setting attention_mode={mode!r} is unsupported. Choose a draft with attention_mode='gqa'.")
    if combined.get("kv_lora_rank") and combined.get("qk_nope_head_dim"):
        raise Refused("The draft setting kv_lora_rank requires latent attention. Choose a draft with grouped queries.")
    if library(s):
        check(eagle or "is_causal" not in combined, "is_causal", "is unsupported with transformer_layer_config")  # EAGLE 3 has checked its own
        check(combined.get("hidden_act", "silu") == "silu", "hidden_act", "must be silu")
        check(combined.get("markov_head_type", "vanilla") == "vanilla", "markov_head_type", "must be vanilla")
    else:
        check(eagle or "sliding_window_non_causal" not in combined, "sliding_window_non_causal", "needs transformer_layer_config")
        check(not (s.get("markov_rank") and s.get("is_causal")), "is_causal", "cannot be true for this DSpark model")
    kinds = combined.get("layer_types")
    if kinds is not None:
        check(isinstance(kinds, list) and kinds and all(isinstance(x, str) for x in kinds), "layer_types", "needs a nonempty list of layer types")
        if "sliding_attention" in kinds:
            window = combined.get("sliding_window")
            check(combined.get("use_sliding_window", eagle or not library(s)) and type(window) is int and window > 0,
                  "sliding_window", "needs a positive window with use_sliding_window enabled")
    draft_rotation.normalize(s, combined, language)
    for key in ("rope_theta", "rms_norm_eps", "norm_eps"):
        value = combined.get(key)
        if value is not None:
            check(positive_float(value), key, "must be positive and finite in 32 bits")
    if library(s):
        for key in ("rope_theta", "rope_parameters", "rope_is_neox_style", "layer_types", "sliding_window", "use_sliding_window",
                    "attention_bias", "mlp_bias", "norm_eps", "rms_norm_eps", "hidden_size", "vocab_size", "num_hidden_layers",
                    "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size"):
            if key in s:
                layers[key] = s[key]
        for key in ("sliding_window_non_causal", "target_model", "mask_token_id", "aux_hidden_state_layer_ids", "sample_from_anchor",
                    "draft_vocab_size", "block_size", "markov_rank", "prediction_tokens", "verified_anchor_tokens", "speculators_config",
                    "target_revision", "base_model_name_or_path", "target_model_id", "target_model_name_or_path", *DIGESTS):
            if key in layers:
                s[key] = layers[key]
    if "norm_eps" in combined:
        s.get("transformer_layer_config", s)["rms_norm_eps"] = combined["norm_eps"]
    target(s)
    return s


# Settings of the training or of the confidence head, which the graph leaves out.
NO_EFFECT = set("""
transformer_layer_config markov_rank enable_confidence_head use_confidence_head confidence_head_alpha confidence_head_with_markov projector_type
pretraining_tp training_block_size num_anchors initial_context_length shift_label image_token_id _name_or_path _torchspec_version
rope_scaling rope_type partial_rotary_factor rotary_pct rope_interleaved attention_type attention_multiplier attn_logit_softcapping final_logit_softcapping
""".split())
COMPUTES = re.compile("bias|scal|multiplier|norm|gate|causal|softcap|lora|expert|residual|rope_interleave$|tap_mode")
READ = {"has_embed_tokens", "has_lm_head", "sinks"}  # by drafter.py
FACTOR = re.compile("scal|multiplier")  # one changes nothing here; elsewhere it can be a switch or a cap
TRAINING = re.compile("^(loss|grad|gradient|max_grad|train|training|optimizer)_")


def unknown(settings):
    """Names that no reader knows, and those of this kind that change what a layer computes."""
    from .dflash2_settings import WORDS

    return sorted(k for k in settings if k not in WORDS | READ and (k not in NO_EFFECT or k == "final_logit_softcapping"))


def declarations(s, combined):
    """Check the block type before a reader can discard a conflicting field."""
    from . import dflash2_settings as second

    scale = combined.get("input_embedding_scale", 1)
    check(type(scale) in (float, int) and scale == 1, "input_embedding_scale", "must be 1")
    if combined.get("use_sliding_window"):
        check(combined.get("layer_types") is not None, "use_sliding_window", "needs layer_types to identify windowed layers")
    if second.recognized(s):
        return  # DFlash 2 checks its own fields and proposal rules.
    rank = combined.get("markov_rank")
    for key in unknown(combined):
        value = combined[key]
        # Qwen3DSparkModel copies the target's gate flag. Its ungated
        # query width must be proved in every layer by Checkpoint.
        if (key == "attn_output_gate" and value is True and rank and not library(s)
                and s.get("architectures") == ["Qwen3DSparkModel"] and s.get("model_type") == "qwen3_5_text"
                and isinstance(s.get("layer_types"), list) and all(t == "full_attention" for t in s["layer_types"])
                and "enable_qwen35_gated_q_proj" not in s):
            continue
        if TRAINING.search(key):
            continue
        if COMPUTES.search(key) and not (value is None or value is False or FACTOR.search(key) and type(value) in (int, float) and value == 1):
            # A cap on the scores keeps their order, but the Markov head adds to them.
            check(key == "final_logit_softcapping" and not rank, key, "is unsupported")
    kind = "dspark" if rank else "dflash"
    if library(s):
        if s.get("speculators_model_type") == "dflash":
            check(not rank, "markov_rank", "disagrees with speculators_model_type")
        kind = s.get("speculators_model_type")
    else:
        check(combined.get("speculators_model_type", kind) == kind, "speculators_model_type", "disagrees with markov_rank")
        if not rank:
            check(combined.get("markov_head_type", "vanilla") == "vanilla", "markov_head_type", "must be vanilla")
    for part in (s, s.get("transformer_layer_config", {})):
        if part.get("model_type") in ("dspark", "dflash"):
            check(part["model_type"] == kind, "model_type", "disagrees with the draft type")
    if "speculators_config" in combined:
        proposals(combined["speculators_config"], kind)


def proposals(spec, kind):
    from .draft_parent import VERIFIER

    def fields(part, known, name):
        check(isinstance(part, dict), name, "must be an object")
        for field in sorted(part.keys() - known):
            check(False, f"{name}.{field}", "is unsupported")

    fields(spec, {"algorithm", "default_proposal_method", "proposal_methods", "verifier"}, "speculators_config")
    fields(spec.get("verifier", {}), {"architectures", "name_or_path"} | VERIFIER, "verifier")
    check(spec.get("algorithm", kind) == kind, "algorithm", "disagrees with the draft type")
    check(spec.get("default_proposal_method", "greedy") == "greedy", "default_proposal_method", "must be greedy")
    methods = spec.get("proposal_methods", [])
    check(isinstance(methods, list), "proposal_methods", "must be a list")
    for method in methods:
        fields(method, {"proposal_type", "accept_tolerance", "speculative_tokens", "verifier_accept_k"}, "proposal_methods")
        n = method.get("speculative_tokens", 1)
        check(type(n) is int and n > 0, "speculative_tokens", "needs a positive integer")
        check(method.get("proposal_type", "greedy") == "greedy", "proposal_type", "must be greedy")
        tolerance = method.get("accept_tolerance", 0)
        check(type(tolerance) in (int, float) and tolerance == 0, "accept_tolerance", "must be zero")
        k = method.get("verifier_accept_k", 1)
        check(type(k) is int and k == 1, "verifier_accept_k", "must be 1")


def target(settings):
    spec = settings.get("speculators_config") or {}
    verifier = spec.get("verifier") if isinstance(spec, dict) else None
    named = verifier.get("name_or_path") if isinstance(verifier, dict) else None
    direct = settings.get("target_model")
    check(not direct or not named or direct == named, "target_model", "disagrees with verifier.name_or_path")
    revision = verifier.get("revision") if isinstance(verifier, dict) else None
    tag = str(direct or named or "").partition("@")[2]
    wanted = settings.get("target_revision")
    check(not revision or not wanted or revision == wanted, "target_revision", "disagrees with verifier.revision")
    check(not tag or not (revision or wanted) or tag == (revision or wanted), "target_model", "disagrees with the declared revision")
    return direct or named


def decoder_header(old):
    """Read only port and tensor declarations. Leave foreign layouts to the full decoder reader."""
    from .skim import MOE, Skim
    from .weight_map import opened

    for section in old.sections:
        if section.kind != "TFLiteModel" or section.model_type and not section.model_type.endswith("prefill_decode"):
            continue
        model = opened(old, section)
        if "decode" not in model.signature_names:
            continue
        call = Skim(model).signatures["decode"]
        ports = dict(call.inputs)
        looped = "model_passes" in section.items
        experts = (MOE in model.codes and any(op.code == MOE for op in call.graph.operators)
                   and any(k.startswith("kv_cache_c_") for k in ports)
                   and not any(k.startswith(("kv_cache_r_", "kv_cache_lr_")) for k in ports))
        if "param_tensor" not in ports:
            # Other exporters can name tensors differently. Check their graph form first.
            return looped, experts, None, None
        names = {t.name: t.shape for t in model.signature("decode").graph.tensors}
        embed = names.get("embed")
        visits = {i for i in range(len(names)) if f"{i}.in_norm" in names}
        layers = len(visits) if visits and visits == set(range(len(visits))) else None
        if not looped and layers:
            cached = {k.rsplit("_", 1)[1] for k in ports if k.startswith(("kv_cache_k_", "kv_cache_c_"))}
            if cached != set(map(str, visits)):
                layers = None
        return looped, experts, embed if embed and len(embed) == 2 else None, layers
    return False, False, None, None


def preflight(a, folder, most, default, old=None):
    """Check all independent settings before planning OLD. Only headers are needed."""
    from . import dflash2_settings, drafter, look_ahead_weights, spark_draft
    from .container import Container

    from . import eagle_settings
    settings = eagle_settings.resolve(checked_settings(a, folder), eagle_settings.options(a))
    kind = settings.get("model_type")
    separate_model = separate(settings)
    if not separate_model and kind == "flint":
        raise Refused("Flint has no supported look-ahead layer. Give a separate DFlash, DFlash 2 or DSpark checkpoint.")
    if not separate_model and kind == "qwen3_next":
        raise Refused("This tool cannot use Qwen3 Next's own look-ahead layer (mtp.*). Give a separate DFlash checkpoint trained for this model.")
    look = not separate_model and kind in look_ahead_weights.KINDS
    mask_token = getattr(a, "mask_token", None)
    if look:
        if mask_token is not None:
            raise Unusable("Omit --mask-token for a look-ahead layer.")
        count(a.drafts, most, default, "look_ahead")
        text, _, c = look_ahead_weights.read_settings(folder)
        for part in (settings, text):
            for key, value in part.items():
                if key == "mtp_num_hidden_layers":
                    check(type(value) is int and value == 1, key, "must be 1 for the single look-ahead layer")
                elif key == "mtp_use_dedicated_embeddings":
                    check(value is False, key, "must be false to share token vectors")
                elif key.startswith("mtp_"):
                    check(False, key, "is unsupported")
    else:
        s = read(settings, mask_token=mask_token)
        d = drafter.configured(s, None)
        if d.spark:
            most = spark_draft.MAX_PROPOSALS
        if d.most <= most:
            count(a.drafts, d.most, default, d.kind)

    looped, experts, embed, layers = decoder_header(old if old is not None else Container(a.old))
    if looped and not dflash2_settings.recognized(settings):
        raise Refused("The dory2 decoder needs a DFlash 2 draft model.")
    if look:
        if experts:
            raise Refused(LFM_DRAFT)
        if embed:
            for field, size in zip(("vocab", "hidden"), embed):
                if size != getattr(c, field):
                    raise Refused(f"The look-ahead layer has another {field} size. Take a checkpoint with the same sizes as the file.")
        # Tying changes which table is read, not the layer dimensions.
        return settings, look_ahead_weights.layer(c, tied=False)
    if d.kind == "eagle3":
        most = d.most
    elif experts and not d.spark:
        most = 8
    check_header(s, d, looped, embed, layers)
    drafts = count(a.drafts, min(d.most, most), default, d.kind)
    for warning in horizon(s, d, drafts):
        print(f"look at   {warning}", flush=True)
    return settings, d


def check_header(s, d, looped=False, embed=None, layers=None):
    """Prefer the actual visit count. Fall back to the declared depth without a decoder."""
    from . import drafter

    layer = s.get("transformer_layer_config", {})
    for key, size in (("num_target_layers", layers), ("target_vocab_size", embed and embed[0]), ("target_hidden_size", embed and embed[1])):
        stated = s.get(key, layer.get(key))
        if stated is not None and size:
            setting = "target_num_hidden_layers" if d.spark and key == "num_target_layers" else key
            check(stated == size, setting, f"must match OLD ({size})")
    if layers is None:
        layers = s.get("num_target_layers", layer.get("num_target_layers"))
    drafter.check_target(d.config.hidden, d.config.vocab, d.taps, looped, embed, layers)


def horizon(settings, d, drafts):
    """DSpark can sample the anchor row. DFlash only samples rows after it."""
    if d.kind not in ("dspark", "dflash"):
        return
    layers = settings.get("transformer_layer_config") or {}
    if names := [k for k in unknown(settings | layers) if not isinstance((settings | layers)[k], dict) and not COMPUTES.search(k)]:
        yield f"The draft settings hold {', '.join(names)}, unknown to this tool. Look there first if few drafts are accepted."
    predictions = settings.get("prediction_tokens")
    anchors = settings.get("verified_anchor_tokens")
    if predictions is not None and drafts > predictions:
        yield (f"Requested {drafts} drafts with prediction_tokens={predictions}. "
               "The last drafts may exceed the trained span.")
    if predictions is not None and predictions > d.most:
        yield f"prediction_tokens={predictions} exceeds the {d.most} proposals available with block_size={d.block}."
    if anchors is not None and anchors != 1:
        yield f"verified_anchor_tokens={anchors}. Verify uses one anchor. Check the trained span."
    spec = settings.get("speculators_config")
    methods = spec.get("proposal_methods") if isinstance(spec, dict) else None
    if isinstance(methods, list):
        sizes = [m.get("speculative_tokens") for m in methods if isinstance(m, dict)]
        spans = [n for n in sizes if type(n) is int and n > 0]
        if spans and max(spans) < drafts:
            yield f"Requested {drafts} drafts. The largest listed speculative_tokens is {max(spans)}."
