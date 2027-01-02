"""Models of several parts, of which this tool takes the decoder alone: the type that config.json names, the settings beside text_config, and what the
names of the weights begin with. A setting outside that is not listed here ends the work, as it does inside (hf_config.py)."""
from dataclasses import dataclass

from .errors import Refused


@dataclass(frozen=True)
class Whole:
    """A model of several parts, of which this tool takes the decoder."""

    name: str
    keys: str
    begin: dict            # {how the names of the decoder's weights begin: how they begin in a model that is nothing but a decoder}
    others: tuple          # what the names of the other parts begin with
    note: str
    decoder: str = ""      # where only this text_config has been checked
    flat: bool = False     # its config.json has the decoder's settings beside the others, not in text_config, and names its type in text_model_type


TEXT_ONLY = "The model also looks at pictures. The file holds its language part only."
INSIDE = {"model.language_model.": "model.", "lm_head.": "lm_head."}
VISION = "image_token_id video_token_id vision_config vision_end_token_id vision_start_token_id"
QWEN2_VL = {"qwen2_vl": "Qwen2VL", "qwen2_5_vl": "Qwen2_5_VL"}
PROJECTOR = "downsample_factor image_token_id projector_bias projector_hidden_act projector_hidden_size vision_config"
SLICES = "downsample_mode image_token_id insert_layer_id video_token_id vision_config merge_kernel_size merger_times patch_size"
IDEFICS = {"idefics3": "Idefics3", "smolvlm": "SmolVLM"}
INTERNVL = ("internvl_chat", "internvl")
INTERN_TEXT = ("qwen2", "qwen3", "qwen3_moe", "llama")
LLAVA = {"llava_onevision": "LlavaOnevision", "llava_next": "LlavaNext", "llava": "Llava"}
LLAVA_KEYS = ("ignore_index image_token_id image_token_index image_seq_length multimodal_projector_bias projector_hidden_act "
              "vision_config vision_feature_layer vision_feature_select_strategy")
WHOLES = {
    "phi3_v": Whole("Phi3VForCausalLM", "embd_layer img_processor", {}, ("model.vision_embed_tokens.",), TEXT_ONLY, "phi3", flat=True),
    "kimi_vl": Whole(
        "KimiVLForConditionalGeneration", "ignore_index media_placeholder_token_id vision_config",
        {"language_model.": ""}, ("vision_tower.", "multi_modal_projector."), TEXT_ONLY, "deepseek_v3",
    ),
    "got_ocr2": Whole(
        "GotOcr2ForConditionalGeneration",
        "ignore_index image_token_index image_token_id image_seq_length vision_config",
        {"language_model.": "", **INSIDE}, ("vision_tower.", "multi_modal_projector."), TEXT_ONLY, "qwen2",
    ),
    **{kind: Whole(
        name + "ForConditionalGeneration",
        LLAVA_KEYS + (" image_grid_pinpoints use_image_newline_parameter" if kind != "llava" else "")
        + (" video_token_index vision_aspect_ratio" if kind == "llava_onevision" else ""),
        {"language_model.": "", **INSIDE}, ("vision_tower.", "multi_modal_projector.", "image_newline"),
        TEXT_ONLY + (" Video is left out." if kind == "llava_onevision" else ""),
    ) for kind, name in LLAVA.items()},
    "internvl_chat": Whole(
        "InternVLChatModel",
        "_commit_hash downsample_ratio dynamic_image_size force_image_size max_dynamic_patch min_dynamic_patch "
        "pad2square ps_version select_layer template use_backbone_lora use_llm_lora use_thumbnail vision_config",
        {"language_model.": ""}, ("vision_model.", "mlp1."), TEXT_ONLY,
    ),
    "internvl": Whole(
        "InternVLForConditionalGeneration",
        "downsample_ratio image_seq_length image_token_id projector_hidden_act vision_config vision_feature_layer vision_feature_select_strategy",
        {"language_model.": "", **INSIDE}, ("vision_tower.", "multi_modal_projector."), TEXT_ONLY,
    ),
    **{kind: Whole(
        name + "ForConditionalGeneration",
        "image_seq_len image_token_id scale_factor vision_config use_reentrant_checkpointing video_token_id video_config",
        {"model.text_model.": "model.", "lm_head.": "lm_head."},
        ("model.vision_model.", "model.connector."), TEXT_ONLY + " Video is left out.", "llama",
    ) for kind, name in IDEFICS.items()},
    "dots_ocr": Whole("DotsOCRForCausalLM", "image_token_id video_token_id vision_config", {}, ("vision_tower.",), TEXT_ONLY, "qwen2", flat=True),
    **{kind: Whole(name + "ForConditionalGeneration", VISION + " vision_token_id",
                   {"model.language_model.lm_head.": "lm_head.", **INSIDE},
                   ("visual.", "model.visual."), TEXT_ONLY, "qwen2") for kind, name in QWEN2_VL.items()},
    "muse_glimmer": Whole(
        "MuseGlimmerForConditionalGeneration",
        "image_token_id video_token_id out_hidden_size projector_hidden_size projector_hidden_act vision_config",
        INSIDE, ("model.vision_tower.", "model.vision_projection.", "model.vision_adapter."),
        TEXT_ONLY + " Video is also left out.", "muse_glimmer_text",
    ),
    "inkling2_loop": Whole(
        "Inkling2LoopForConditionalGeneration", "vision_config audio_config mtp_config quantization_config",
        {"model.llm.": ""}, ("model.visual.", "model.audio.", "model.mtp."),
        "This file holds text only. Pictures, sound and the author's separate prediction model are left out.", "inkling2_loop_text",
    ),
    "granite_docling": Whole(
        "GraniteDoclingForConditionalGeneration",
        "density_router_hidden_size density_router_loss_weight density_router_threshold image_token_id vision_config",
        {"model.text_model.": "model.", "lm_head.": "lm_head."},
        ("model.vision_model.", "model.density_router.", "mtp."),
        TEXT_ONLY + " Docling uses the checkpoint's output matrix when present, even if the settings say it shares the token table.",
        "granite_docling_text",
    ),
    "llava_onevision2_5": Whole(
        "LlavaOnevision2_5ForConditionalGeneration", VISION, INSIDE, ("model.visual.",), TEXT_ONLY, "qwen3_5_text",
    ),
    "paddleocr_vl": Whole(
        "PaddleOCRVLForConditionalGeneration", VISION, INSIDE, ("visual.", "mlp_AR.", "model.projector."), TEXT_ONLY, "paddleocr_vl_text",
    ),
    "mistral3": Whole(
        "Mistral3ForConditionalGeneration",
        "image_token_index multimodal_projector_bias projector_hidden_act spatial_merge_size vision_config vision_feature_layer",
        {"language_model.": ""},
        ("vision_tower.", "multi_modal_projector."),
        TEXT_ONLY,
    ),
    # Its config.json says mistral3 too. The class tells the two apart (kind_of).
    "lighton_ocr": Whole(
        "LightOnOCRForConditionalGeneration",
        "image_token_id multimodal_projector_bias projector_hidden_act spatial_merge_size vision_config vision_feature_layer",
        {"model.language_model.": "model.", "language_model.": ""},
        ("vision_encoder.", "vision_projection."),
        TEXT_ONLY,
        "qwen3",
    ),
    "qwen3_5": Whole(
        "Qwen3_5ForConditionalGeneration",
        VISION,
        INSIDE,
        ("model.visual.", "mtp."),
        TEXT_ONLY,
    ),
    "qwen3_5_moe": Whole("Qwen3_5MoeForConditionalGeneration", VISION, INSIDE, ("model.visual.", "mtp."), TEXT_ONLY),
    "qwen3_vl_moe": Whole("Qwen3VLMoeForConditionalGeneration", VISION, INSIDE, ("model.visual.",), TEXT_ONLY, "qwen3_vl_moe_text"),
    "qwen3_vl": Whole("Qwen3VLForConditionalGeneration", VISION, INSIDE, ("model.visual.",), TEXT_ONLY),
    "minicpmv4_6": Whole(
        "MiniCPMV4_6ForConditionalGeneration",
        SLICES + " drop_vision_last_layer image_size",
        INSIDE, ("model.vision_tower.", "model.merger."), TEXT_ONLY, "qwen3_5_text",
    ),
    "minicpmv4_7": Whole(
        "MiniCPMV4_7ForConditionalGeneration",
        SLICES + " image_end_id image_start_id mrope_mode newline_id slice_end_id slice_start_id version",
        INSIDE,
        ("model.vision_tower.", "model.merger.", "mtp."),
        TEXT_ONLY,
    ),
    "minicpm_ocr": Whole("MiniCPMOcrForConditionalGeneration", SLICES, INSIDE, ("model.vision_tower.", "model.merger.", "mtp."), TEXT_ONLY),
    "minicpmo": Whole(
        "MiniCPMO",
        "audio_chunk_length audio_config audio_pool_step batch_vision_input downsample_mode drop_vision_last_layer duplex_slot_protocol image_size init_audio init_tts init_vision "
        "insert_layer_id listen_speak_type mrope_mode query_num slice_config slice_mode stream_input text_model_type tts_config use_image_id version vision_batch_size vision_config",
        {"llm.": ""},
        ("apm.", "audio_projection_layer.", "resampler.", "tts.", "vpm."),
        "The model also sees, hears and speaks. The file holds its language part only.",
        flat=True,
    ),
    "lfm2_vl": Whole(
        "Lfm2VlForConditionalGeneration",
        PROJECTOR + " do_image_splitting do_resize encoder_patch_size freeze_language_model freeze_multi_modal_projector freeze_vision_tower keep_trainable_parameters_fp32 "
        "language_model_lr_multiplier lfm2_attention_backend lfm2_attention_fusion lfm2_flash_varlen_blhd_fastpath lfm2_frozen_input_grad_only_linear lfm2_mlp_fusion "
        "lfm2_rmsnorm_fusion lfm2_short_conv_frozen_recompute_in_proj lfm2_torch_compile_clone_outputs lfm2_torch_compile_disable_cudagraphs lfm2_torch_compile_dynamic "
        "lfm2_torch_compile_fullgraph lfm2_torch_compile_layers lfm2_torch_compile_mlp lfm2_torch_compile_mode lfm2_vl_direct_image_merge_by_shape lfm2_vl_forward_dtype "
        "lfm2_vl_frozen_vision_chunk_size lfm2_vl_grouped_image_projector lfm2_vl_grouped_vision_by_patch_count lfm2_vl_grouped_vision_by_shape lfm2_vl_inplace_image_merge "
        "lfm2_vl_siglip_packed_vision lfm2_vl_torch_compile_vision_encoder lfm2_vl_torch_compile_vision_encoder_mode lm_head_loss_mask_only max_image_tokens max_num_patches "
        "max_pixels_tolerance max_tiles min_image_tokens min_tiles projector_lr_multiplier projector_use_layernorm siglip2_layernorm_fusion tile_size use_image_special_tokens "
        "use_thumbnail vision_tower_lr_multiplier",
        INSIDE,
        ("model.vision_tower.", "model.multi_modal_projector."),
        TEXT_ONLY,
    ),
    "lfm3_vl": Whole(
        "Lfm3VlForConditionalGeneration",
        PROJECTOR + " projector_layer_norm_eps video_token_id vision_end_token_id vision_start_token_id",
        INSIDE,
        ("model.vision_tower.", "model.multi_modal_projector."),
        TEXT_ONLY,
    ),
}


def llava_image_id(outer):
    default = 151646 if outer["model_type"] == "llava_onevision" else 32000
    token = outer.get("image_token_index", outer.get("image_token_id", default))
    alias = outer.get("image_token_id", token)
    if type(token) is not int or type(alias) is not int or token != alias:
        raise Refused("Match image_token_id and image_token_index in the LLaVA settings.")
    return token


def llava_text(outer):
    """Fill the decoder defaults omitted from compact LLaVA text configs."""
    text = outer.get("text_config")
    if not isinstance(text, dict):
        raise Refused("Give LLaVA a decoder in text_config.")
    # Qwen2Config, MistralConfig and LlamaConfig omit unchanged fields when saved.
    defaults = dict(hidden_size=4096, num_attention_heads=32, num_hidden_layers=32, rms_norm_eps=1e-6)
    if text["model_type"] == "qwen2":
        defaults.update(intermediate_size=22016, max_position_embeddings=32768, num_key_value_heads=32,
                        vocab_size=151936, use_sliding_window=False, sliding_window=4096, max_window_layers=28)
    elif text["model_type"] == "mistral":
        defaults.update(intermediate_size=14336, max_position_embeddings=131072, num_key_value_heads=8, vocab_size=32000)
    else:
        defaults.update(intermediate_size=11008, max_position_embeddings=2048, vocab_size=32000)
    if not (text.get("rope_parameters") or text.get("rope_scaling")):
        defaults["rope_theta"] = 10000.
    resolved = defaults | text
    if text["model_type"] == "qwen2":
        if resolved["num_key_value_heads"] is None:
            resolved["num_key_value_heads"] = resolved["num_attention_heads"]
        if resolved["sliding_window"] is None:
            resolved["use_sliding_window"] = False
    if "rope_theta" in outer:
        rope = resolved.get("rope_parameters") or resolved.get("rope_scaling") or {}
        if outer["rope_theta"] != rope.get("rope_theta", resolved.get("rope_theta", 10000.)):
            raise Refused("Match rope_theta inside and outside text_config.")
    llava_image_id(outer)
    return resolved


def llava_ties(outer):
    # LlavaConfig and LlavaOnevisionConfig forward a true flag from the decoder.
    if outer.get("model_type") in ("llava", "llava_onevision") and outer.get("text_config", {}).get("tie_word_embeddings") is True:
        return dict(outer, tie_word_embeddings=True)
    return outer


def minicpm_defaults(outer):
    if isinstance(outer, dict) and outer.get("model_type") == "minicpmv4_6":
        text = outer.get("text_config")
        if isinstance(text, dict) and "model_type" not in text:
            return dict(outer, text_config=dict(text, model_type="qwen3_5_text"))
    return outer


FLAT_MINICPM = ("minicpmv", "minicpmo")
AUDIO_DECODERS = ("qwen3_5_text", "qwen3_5_moe_text")


def earlier_minicpm(c):
    if c.get("model_type") != "minicpmo":
        return c.get("model_type") == "minicpmv"
    if "version" in c:
        return str(c["version"]) != "5.5"
    return c.get("text_model_type") not in AUDIO_DECODERS


def minicpm_registration(c, kind):
    sound = c["model_type"] == "minicpmo"
    name = "MiniCPMO" if sound else "MiniCPMV"
    module = c["model_type"]
    config = "minicpmo" if sound and kind == "qwen3" else "minicpm"
    code = {"AutoConfig": f"configuration_{config}.{name}Config",
            "AutoModel": f"modeling_{module}.{name}", "AutoModelForCausalLM": f"modeling_{module}.{name}"}
    for key, value in (c.get("auto_map") or {}).items():
        if key != "AutoTokenizer" and (not isinstance(value, str) or value.split("--")[-1] != code.get(key)):
            raise Refused(f"Check {key} in auto_map against the original {name} checkpoint.")


def minicpm_attention(c, kind, tensors):
    # Qwen2.5 has three projection biases. Qwen3 normally has two learned norms instead.
    biased = kind == "qwen2" or kind == "llama" and bool(c.get("attention_bias"))
    normalized = kind == "qwen3" and c.get("use_qk_norm", True)
    for i in range(c["num_hidden_layers"]):
        prefix = f"llm.model.layers.{i}.self_attn."
        biases = [prefix + k + "_proj.bias" in tensors for k in "qkv"]
        norms = [prefix + k + "_norm.weight" in tensors for k in "qk"]
        if biases != [biased]*3 or norms != [normalized]*2:
            raise Refused(f"Check the {kind} attention biases and norms in MiniCPM layer {i}.")


def minicpm_text(c, tensors=None):
    """The flat wrappers changed decoders without changing their class names."""
    sound = c["model_type"] == "minicpmo"
    declared = c.get("text_model_type")
    if "text_config" in c:
        raise Refused("Use the original flat MiniCPM settings without text_config.")
    if not earlier_minicpm(c):
        if declared not in AUDIO_DECODERS:
            raise Refused("Check text_model_type for MiniCPM-o 5.5.")
        return declared
    version = str(c.get("version"))
    code = c.get("auto_map") or {}
    if not isinstance(code, dict):
        raise Refused("Give an object for auto_map.")
    if "version" not in c:
        # The two audio wrappers register different configuration modules.
        source = str(code.get("AutoConfig", "")).split("--")[-1]
        if sound and (source == "configuration_minicpm.MiniCPMOConfig" or "chunk_input" in c or declared == "qwen2"):
            version = "2.6"
        elif declared == "qwen3" or "head_dim" in c or "batch_3d_resampler" in c or source == "configuration_minicpmo.MiniCPMOConfig":
            version = "4.5"
    kind = {"4.5": "qwen3", "2.6": "qwen2"}.get(version)
    if not sound and version == "4.0":
        kind = "llama"
    if not kind or c.get("text_model_type", kind) != kind:
        raise Refused("Check version and text_model_type against the original MiniCPM checkpoint.")
    minicpm_registration(c, kind)
    if tensors is not None:
        minicpm_attention(c, kind, tensors)
    return kind


def minicpm_decoder(c):
    kind = minicpm_text(c)
    if not earlier_minicpm(c):
        return WHOLES["minicpmo"]
    sound = c["model_type"] == "minicpmo"
    name = "MiniCPMO" if sound else "MiniCPMV"
    keys = ("auto_map text_model_type batch_vision_input drop_vision_last_layer image_size patch_size query_num "
            "slice_config slice_mode use_image_id version vision_batch_size vision_config")
    if kind == "qwen3" or sound:
        keys += " batch_3d_resampler"
    other, note = ("vpm.", "resampler."), TEXT_ONLY
    if sound:
        keys += " audio_chunk_length audio_config audio_pool_step chunk_input init_audio init_tts init_vision listen_speak_type stream_input tts_config"
        other += ("apm.", "audio_projection_layer.", "tts.")
        note += " Sound and speech are left out."
    return Whole(name, keys, {"llm.": ""}, other, note, kind, flat=True)


def kind_of(c):
    """The name of a model of several parts in WHOLES."""
    kind = c.get("model_type")
    return "lighton_ocr" if kind == "mistral3" and c.get("architectures") == [WHOLES["lighton_ocr"].name] else kind


# The auto_map entries that name known model classes.
OWN_CODE = {
    "phi3_v": {"AutoConfig": "configuration_phi3_v.Phi3VConfig", "AutoModelForCausalLM": "modeling_phi3_v.Phi3VForCausalLM"},
    "kimi_vl": {
        "AutoConfig": "configuration_kimi_vl.KimiVLConfig",
        "AutoModel": "modeling_kimi_vl.KimiVLForConditionalGeneration",
        "AutoModelForCausalLM": "modeling_kimi_vl.KimiVLForConditionalGeneration",
    },
    "internvl_chat": {
        "AutoConfig": "configuration_internvl_chat.InternVLChatConfig",
        "AutoModel": "modeling_internvl_chat.InternVLChatModel",
        "AutoModelForCausalLM": "modeling_internvl_chat.InternVLChatModel",
    },
    "dots_ocr": {"AutoConfig": "configuration_dots.DotsOCRConfig", "AutoModelForCausalLM": "modeling_dots_ocr.DotsOCRForCausalLM"},
    "llava_onevision2_5": {
        "AutoConfig": "configuration_llava_onevision2_5.LlavaOnevision2_5Config",
        "AutoModel": "modeling_llava_onevision2_5.LlavaOnevision2_5ForConditionalGeneration",
        "AutoModelForCausalLM": "modeling_llava_onevision2_5.LlavaOnevision2_5ForConditionalGeneration",
        "AutoModelForImageTextToText": "modeling_llava_onevision2_5.LlavaOnevision2_5ForConditionalGeneration",
        "AutoProcessor": "processing_llava_onevision2_5.LlavaOnevision2_5Processor",
        "AutoVideoProcessor": "video_processing_llava_onevision2_5.LlavaOnevision2_5VideoProcessor",
    },
    "paddleocr_vl": {
        "AutoConfig": "configuration_paddleocr_vl.PaddleOCRVLConfig",
        "AutoModel": "modeling_paddleocr_vl.PaddleOCRVLForConditionalGeneration",
        "AutoModelForCausalLM": "modeling_paddleocr_vl.PaddleOCRVLForConditionalGeneration",
        "AutoModelForImageTextToText": "modeling_paddleocr_vl.PaddleOCRVLForConditionalGeneration",
    },
    "bailing_hybrid": {
        "AutoConfig": "configuration_bailing_moe_v3.BailingMoeV3Config",
        "AutoModel": "modeling_bailing_moe_v3.BailingMoeV3Model",
        "AutoModelForCausalLM": "modeling_bailing_moe_v3.BailingMoeV3ForCausalLM",
    },

    "olmicro": {
        "AutoConfig": "configuration_olmicro.OlmicroConfig",
        "AutoModel": "modeling_olmicro.OlmicroModel",
        "AutoModelForCausalLM": "modeling_olmicro.OlmicroForCausalLM",
    },
    "relic": {"AutoModelForCausalLM": "modeling_relic.RelicForCausalLM"},
    "phi3": {"AutoConfig": "configuration_phi3.Phi3Config", "AutoModelForCausalLM": "modeling_phi3.Phi3ForCausalLM"},
    "k2_horizon": {
        "AutoConfig": "configuration_k2_horizon.K2HorizonConfig",
        "AutoModel": "modeling_k2_horizon.K2HorizonModel",
        "AutoModelForCausalLM": "modeling_k2_horizon.K2HorizonForCausalLM",
    },
    "nanbeige": {
        "AutoConfig": "configuration_nanbeige.NanbeigeConfig",
        "AutoModel": "modeling_nanbeige.NanbeigeModel",
        "AutoModelForCausalLM": "modeling_nanbeige.NanbeigeForCausalLM",
    },
    "lfm3": {"AutoConfig": "configuration_lfm3.Lfm3Config", "AutoModel": "modeling_lfm3.Lfm3Model", "AutoModelForCausalLM": "modeling_lfm3.Lfm3ForCausalLM"},
    "minicpmo": {
        "AutoConfig": "configuration_minicpmo.MiniCPMOConfig",
        "AutoModel": "modeling_minicpmo.MiniCPMO",
        "AutoModelForCausalLM": "modeling_minicpmo.MiniCPMO",
        "AutoModelForMultimodalLM": "modeling_minicpmo.MiniCPMO",
    },
    "lfm3_vl": {
        "AutoConfig": "configuration_lfm3_vl.Lfm3VlConfig",
        "AutoModel": "modeling_lfm3_vl.Lfm3VlModel",
        "AutoModelForImageTextToText": "modeling_lfm3_vl.Lfm3VlForConditionalGeneration",
    },
}


# Older Qwen checkpoints include the generation defaults in the decoder.
INTERN_REMARKS = set("""
    _attn_implementation debug ep_size micro_forward skip_checkpoint use_deepep use_bfloat16
    bad_words_ids begin_suppress_tokens decoder_start_token_id diversity_penalty do_sample early_stopping
    encoder_no_repeat_ngram_size exponential_decay_length_penalty finetuning_task forced_bos_token_id forced_eos_token_id
    length_penalty max_length min_length no_repeat_ngram_size num_beam_groups num_beams num_return_sequences
    output_scores prefix remove_invalid_values repetition_penalty return_dict_in_generate sep_token_id suppress_tokens
    task_specific_params temperature tf_legacy_loss tokenizer_class top_k top_p torchscript typical_p
""".split())


def intern_decoder(outer):
    key = "llm_config" if outer["model_type"] == "internvl_chat" else "text_config"
    if not isinstance(outer.get(key), dict) or key == "llm_config" and "text_config" in outer:
        raise Refused(f"Give InternVL one decoder in {key}.")
    if outer.get("use_llm_lora", 0) != 0:
        raise Refused("Use an InternVL checkpoint with the language adapter merged.")
    text = {k: v for k, v in outer[key].items() if k not in INTERN_REMARKS}
    kind = text.get("model_type")
    allowed = (*INTERN_TEXT, "internlm2") if key == "llm_config" else INTERN_TEXT
    if kind not in allowed:
        raise Refused(f"Use an InternVL decoder of type {', '.join(allowed)} instead of {kind}.")
    for flag in ("add_cross_attention", "is_decoder", "tie_encoder_decoder"):
        if text.get(flag) is False:
            del text[flag]
    if text.get("pruned_heads") == {}:
        del text["pruned_heads"]
    return {k: v for k, v in outer.items() if k != key} | {"text_config": text}
