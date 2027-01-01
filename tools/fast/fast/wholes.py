"""Models of several parts, of which this tool takes the decoder alone: the type that config.json names, the settings beside text_config, and what the
names of the weights begin with. A setting outside that is not listed here ends the work, as it does inside (hf_config.py)."""
from dataclasses import dataclass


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
PROJECTOR = "downsample_factor image_token_id projector_bias projector_hidden_act projector_hidden_size vision_config"
SLICES = "downsample_mode image_token_id insert_layer_id video_token_id vision_config"
WHOLES = {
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
    "qwen3_vl": Whole("Qwen3VLForConditionalGeneration", VISION, INSIDE, ("model.visual.",), TEXT_ONLY),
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



def kind_of(c):
    """The name of a model of several parts in WHOLES."""
    kind = c.get("model_type")
    return "lighton_ocr" if kind == "mistral3" and c.get("architectures") == [WHOLES["lighton_ocr"].name] else kind


# The auto_map entries that name known model classes.
OWN_CODE = {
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
