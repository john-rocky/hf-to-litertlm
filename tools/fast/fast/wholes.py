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


TEXT_ONLY = "The model also looks at pictures. The file holds its language part only."
INSIDE = {"model.language_model.": "model.", "lm_head.": "lm_head."}
VISION = "image_token_id video_token_id vision_config vision_end_token_id vision_start_token_id"
PROJECTOR = "downsample_factor image_token_id projector_bias projector_hidden_act projector_hidden_size vision_config"
SLICES = "downsample_mode image_token_id insert_layer_id video_token_id vision_config"
WHOLES = {
    "mistral3": Whole(
        "Mistral3ForConditionalGeneration",
        "image_token_index multimodal_projector_bias projector_hidden_act spatial_merge_size vision_config vision_feature_layer",
        {"language_model.": ""},
        ("vision_tower.", "multi_modal_projector."),
        TEXT_ONLY,
    ),
    "qwen3_5": Whole(
        "Qwen3_5ForConditionalGeneration",
        VISION,
        INSIDE,
        ("model.visual.", "mtp."),
        TEXT_ONLY,
    ),
    "qwen3_vl": Whole("Qwen3VLForConditionalGeneration", VISION, INSIDE, ("model.visual.",), TEXT_ONLY),
    "minicpmv4_7": Whole(
        "MiniCPMV4_7ForConditionalGeneration",
        SLICES + " image_end_id image_start_id mrope_mode newline_id slice_end_id slice_start_id version",
        INSIDE,
        ("model.vision_tower.", "model.merger.", "mtp."),
        TEXT_ONLY,
    ),
    "minicpm_ocr": Whole("MiniCPMOcrForConditionalGeneration", SLICES, INSIDE, ("model.vision_tower.", "model.merger.", "mtp."), TEXT_ONLY),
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
