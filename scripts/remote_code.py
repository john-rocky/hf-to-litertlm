#!/usr/bin/env python3
"""Remote-code families scripts/convert.py converts, without importing the repo's Python.

A repo whose config.json declares `auto_map` for a model_type transformers does not register ships its
architecture as Python. convert.py refuses those, except the families in RECIPES: for each, this repo carries a
static writer of that architecture (a family recipe script), written from the author's code and checked against
it on the 8 questions (identical greedy ids). The recipe reads config.json, generation_config.json, the tokenizer
files and the safetensors; the repo's .py files are never downloaded.

Each entry is pinned to the git blob ids of the repo code it was written from. A repo whose code differs (a new
revision, a finetune with edited code) is refused until the writer is checked against the new code again.
`reference` maps an exact repo@revision to the author's measured float32 chat answers (verify_quality.py)
or raw-text continuations (verify_continuation.py). The exit gate selects the matching kind of reference.

    from remote_code import RECIPES, vet
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace


class Refused(Exception):
    def __init__(self, reason: str, detail: str, action: str):
        super().__init__(detail)
        self.reason, self.detail, self.action = reason, detail, action


@dataclass
class Recipe:
    script: str              # the family recipe, relative to the repo root: SNAPSHOT OUT_DIR [--recipe] [--name]
    code_blobs: dict[str, str | tuple[str, ...]]  # repo code file -> reviewed git blob id(s)
    measured: str            # where the writer was checked against the author's code
    leaves_out: str          # what the bundle does not carry of the author's model, one line
    template_sha256: str | None  # sha256 of the author's chat template the recipe's own template was proven
                                 # against (None: the repo has no chat template file)
    pipeline_tag: str        # the Hub pipeline_tag the recipe converts for (its graph is text in, text out)
    reference: dict = field(default_factory=dict)  # "repo@revision" -> reference JSON, relative to the repo root
    requires: dict = field(default_factory=dict)   # config.json key -> required value (auto_map included: the
                                                   # classes the pinned files must be the ones loaded)
    recipes: tuple = ("int8",)                     # the --recipe values whose bundle passed convert.py's check
    thinking: bool = False                         # replies open with reasoning: the exit gate gives the room a
                                                   # thinking template gets (when no template text shows it)
    chat_in_code: bool = False                     # no template file, but the author's code renders a chat: the
                                                   # recipe packs a template proven against that code, and the
                                                   # exit gate asks chat questions, not raw-text continuations


SNAPSHOT_SUFFIXES = (".safetensors", ".json", ".jinja", ".txt", ".model", ".tiktoken")


def verify_snapshot(snapshot, names, source, *, optional_prefixes=()):
    """Verify the family download set and any other local model data against the pinned tree."""
    from huggingface_hub import HfApi
    from source_files import verified_tree_files

    repo, _, revision = source.rpartition("@")
    if not repo or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected REPO@FULL_COMMIT_SHA")
    tree = {f.path: f for f in HfApi().list_repo_tree(repo, revision=revision, recursive=True)
            if hasattr(f, "size")}
    required = {n for n in tree if n.endswith(SNAPSHOT_SUFFIXES) and not n.startswith(optional_prefixes)}
    local_suffixes = (*SNAPSHOT_SUFFIXES, ".bin")
    local = {n for n in names if n.endswith(local_suffixes)}
    verified_tree_files(snapshot, revision, tree, sorted(required | local))


OLALA_BASE = "OVHaiLLM/Olala-v1.0-mini-7A1B-base@7b631f39cd160dfe396c68a8564fef178e215c86"
OLALA_BASE_TEMPLATE = "87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5"

OLALA_SUMMARISE = "OVHaiLLM/Olala-v1.0-summarise@a79a38a895fbbdf853535ad08cb516b174ebb48a"
OLALA_TRANSLATE = "OVHaiLLM/Olala-v1.0-translate@78c5e866588ecfc0a37cb8837550c11caf458ea1"
OLALA_TRANSLATION_FILE = "additional_chat_templates/translation.jinja"
OLALA_TRANSLATION_SHA256 = "77a5dcb6fdc1d124933285b223adaa552c465d87e9d0d8cd28c61824430a1a37"
OLALA_SPECIALIST_TEMPLATE = "6c51ff5a4b38aac80d1bad398a4b02854d5577ccf46b1417d8f9b7f85b481023"
OLALA_SPECIALIST_CONFIG = "6f356e43f29c7fb3bb237bb03e707d3e78d1fe21"

MINSPARK_PREFILL = 16
MINSPARK_17 = "MinimaLabs/min-spark-1.7@6164d39ccb2b0070d140cceb0ab66486ef1dbfbe"
MINSPARK_16 = "MinimaLabs/min-spark-1.6@0c3ba1aaf90da7df0ae25e52a97f0fd81e18417f"

KLM_BASE = "MinimaLabs/KLM-1.6@9290c15c1bcff3f72c23ed63d2d1305b6f1c46a6"
KLM_PLAIN_ROPE_BLOB = "6e6a29ad232bc8fa9b23766a2d918653b14ce98b"
KLM_15 = "MinimaLabs/KLM-1.5@2abc9157ca3ac36177ff76bbfcfe82d8a569b0d5"
KLM_15_MODEL = "e9f5a7abea076e445d82bd518fe20f84576627de"
KLM_CHAT = "MinimaLabs/KLM-1.6-Chat@8fb7672abf4334913d92627c1bd2b568e0c7e5c1"
KLM_GPU_INT8 = (KLM_BASE, KLM_15, KLM_CHAT)

LFM3_17B = "LiquidAI/LFM3-1.7B@f72dfe953f534820b0cbbbff63b003fd2d43ced5"
MINICO_M2 = "Mincofficial/Minico-M2-1.7B@70895d0acd87348ee0e38bd2a60c431a633ed956"
MINICO_TEMPLATE = "8f976fdf8391d24f124d6b40a90ad1ca51d8b16fd2cfc0c2750787fcbbb9b271"


AURORA2_BASE = "AuroraAI-Research/Aurora2-400M-A20M@f2e561d38b0c0c35e910c8a519f553b2831ffad4"
AURORA2_SFT = "AuroraAI-Research/Aurora2-400M-A20M-SFT@80cffeaca6cf10e26ddd252bc14ddbae67c6aa20"
AURORA2_QAT = "AuroraAI-Research/Aurora2-400M-A20M-QAT@5d93093f2a7bb849ea566d38eaf2e491144bfdf4"


RECIPES = {
    "lfm3": Recipe(
        script="lfm3_work/convert_lfm3.py",
        recipes=("int8",),  # LiteRT-LM 0.20.x lacks the width-7 GPU short-convolution kernel.
        code_blobs={"modeling_lfm3.py": "0ccffc7ed179c2e3aaa19ab93bba735abb1d124d",
                    "configuration_lfm3.py": "a3cc0e726e8f4656f8468df5c8445f26e6dc8464",
                    "lfm3_conv.py": "a1b67afdb605452f5a99751862863d5460a1fa69"},
        measured=f"{LFM3_17B}: lfm3_work/lfm3_parity.py (8 questions and one 612-token prompt, greedy ids identical)",
        leaves_out="positions beyond the 4096-token cache, packed-document resets, repetition penalty and min_p",
        template_sha256="9587f19b9e5a7bff8fb919556267f33fa886c7dce6818a68fe074175b616a094",
        pipeline_tag="text-generation",
        reference={LFM3_17B: "lfm3_work/reference_8q.json"},
        requires={"model_type": "lfm3", "architectures": ["Lfm3ForCausalLM"],
                  "auto_map": {"AutoConfig": "configuration_lfm3.Lfm3Config",
                               "AutoModel": "modeling_lfm3.Lfm3Model",
                               "AutoModelForCausalLM": "modeling_lfm3.Lfm3ForCausalLM"},
                  "vocab_size": 128000, "hidden_size": 2048, "intermediate_size": 7680,
                  "bos_token_id": 124894, "eos_token_id": 124900, "pad_token_id": 124893,
                  "num_hidden_layers": 24, "num_attention_heads": 16, "num_key_value_heads": 4,
                  "head_dim": 128, "norm_eps": 1e-5, "use_sandwich_norm": True, "tie_word_embeddings": True,
                  # the author's Lfm3Config reads tie_embedding over tie_word_embeddings; the writer always ties
                  "tie_embedding": None,
                  "conv_L_cache": 7, "conv_bias": False, "sliding_window": 256,
                  "layer_types": ["conv", "conv", "full_attention", "conv"]
                                 + ["sliding_attention", "conv", "full_attention", "conv"] * 5,
                  "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1000000.0,
                                                         "partial_rotary_factor": 0.5},
                                      "sliding_attention": {"rope_type": "default", "rope_theta": 10000}}},
    ),
    "aurora2": Recipe(
        script="aurora2_5_work/convert_aurora.py",
        recipes=("int8", "gpu"),
        code_blobs={"configuration_aurora2.py": "a5c50e826aeabb93d6bd0e60331f75886132a301",
                    "modeling_aurora2.py": "235017c0ea70912ef494922eea56c4c8b9e7df39"},
        measured=f"{AURORA2_SFT}: aurora2_5_work/aurora_parity.py",
        leaves_out="training and batched sessions",
        template_sha256="4207bec01c1a1bbba43fb309715274fb05582fc220210a2bc92bf79c93f17af8",
        pipeline_tag="text-generation",
        reference={AURORA2_SFT: "aurora2_work/reference_sft.json"},
        requires={"model_type": "aurora2", "architectures": ["Aurora2ForCausalLM"],
                  "auto_map": {"AutoConfig": "configuration_aurora2.Aurora2Config",
                               "AutoModelForCausalLM": "modeling_aurora2.Aurora2ForCausalLM"},
                  "vocab_size": 16384, "d_model": 192, "n_layers": 12, "n_heads": 6, "n_kv_heads": 2,
                  "head_dim": 32, "num_experts": 32, "ffn_dim": 1776, "ffn_shared_dim": 256,
                  "ngram_buckets": 16384, "ngram_dim": 12, "ngram_sizes": [2, 3, 4], "ngram_seed": 1337,
                  "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "max_position_embeddings": 2048,
                  "gate_dim": 12, "logit_softcap": 30.0, "tie_word_embeddings": False},
    ),
    "quark": Recipe(
        script="quark_work/convert_quark.py",
        recipes=("int8", "gpu"),
        code_blobs={"configuration_quark.py": "ec0d38ba8aea811ee72213792881f65f8f965158",
                    "modeling_quark.py": "bfaf316e7609d01b75f5d9a9dff59f19696051b0"},
        measured="empero-ai/Quark-150M-1M-RL@09fc28cd695b1e56a02e63266dff774d84ba6c31: "
                 "quark_work/quark_parity.py",
        leaves_out="positions beyond the exported 1024-token cache and native parsing of tool calls",
        template_sha256="68133a236843875dba48156dad9ff9835ed93d3eb8bc1f68a5eb66a648e38f5a",
        pipeline_tag="text-generation",
        # The pretrained checkpoints share the chat template and use raw continuations.
        reference={"empero-ai/Quark-150M-1M-Base@b6326f39ef238a82dcb43455cb30097f0b70de3d":
                   "quark_work/reference_continuations_base.json",
                   "empero-ai/Quark-150M-128K-Zero@eafc2089d4634b3d7adc37e5b5e7dd7f7c745aeb":
                   "quark_work/reference_8q_128k_zero.json",
                   "empero-ai/Quark-150M-128K-Base@37a275318ffd2deb30e1969a6b30286da591ff0b":
                   "quark_work/reference_continuations_128k_base.json",
                   "empero-ai/Quark-150M-32K-Base@3e65e88a27e2aa5203b4fc0e602e7cb17a151a61":
                   "quark_work/reference_continuations_32k_base.json",
                   "empero-ai/Quark-150M-32K-Raw@6e321f1e73a4f5dec08fba3a0fd54ff87a4e96de":
                   "quark_work/reference_continuations_32k_raw.json"},
        requires={"auto_map": {"AutoConfig": "configuration_quark.QuarkConfig",
                               "AutoModelForCausalLM": "modeling_quark.QuarkForCausalLM"},
                  "architectures": ["QuarkForCausalLM"], "tie_word_embeddings": True,
                  "num_hidden_layers": 16, "global_every": 4,
                  "layer_types": (["hybrid_sliding"] * 3 + ["full_attention"]) * 4,
                  "hidden_size": 768, "head_dim": 64, "num_attention_heads": 12,
                  "num_local_key_value_heads": 12, "num_key_value_heads": 4,
                  "sliding_window": 256, "conv_kernel_size": 4,
                  "partial_rotary_factor": 1.0, "partial_rotary_factor_local": 1.0,
                  "rope_theta_global": 4000000, "rope_theta_local": 10000.0, "rope_scaling": None,
                  "rope_parameters": {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 8.0, "mscale": 1.0,
                                      "original_max_position_embeddings": 131072, "partial_rotary_factor": 1.0,
                                      "rope_theta": 10000.0, "rope_type": "yarn", "type": "yarn"}},
    ),
    # The pinned SFT and the int8 bundle give the same eight replies (5/8).
    "aurora2_5": Recipe(
        script="aurora2_5_work/convert_aurora.py",
        recipes=("int8", "gpu"),
        code_blobs={"configuration_aurora2_5.py": "c0b707c63976f57120e7e7fdde80a4ad013e60c6",
                    "modeling_aurora2_5.py": "5df4cf0bd246f508a180724d30c41c4047b87322"},
        measured="AuroraAI-Research/Aurora2.5-400M-A20M-SFT@7d5200fd4b2af88b117dd16fd77d8b71c09f815f: "
                 "aurora2_5_work/aurora_parity.py",
        leaves_out="training and batched sessions",
        template_sha256="8bb756320cff4d863e599a971eac00f507fc37a8fe5481d4eb9b09652160dd2d",
        pipeline_tag="text-generation",
        reference={"AuroraAI-Research/Aurora2.5-400M-A20M-SFT@7d5200fd4b2af88b117dd16fd77d8b71c09f815f":
                   "aurora2_5_work/reference_8q.json"},
        requires={"model_type": "aurora2.5", "architectures": ["Aurora25ForCausalLM"],
                  "auto_map": {"AutoConfig": "configuration_aurora2_5.Aurora25Config",
                               "AutoModelForCausalLM": "modeling_aurora2_5.Aurora25ForCausalLM"},
                  "num_experts_per_tok": 2, "num_experts": 64, "num_attention_heads": 4,
                  "num_key_value_heads": 1, "num_hidden_layers": 16, "hidden_size": 192,
                  "head_dim": 64, "gate_dim": 12, "logit_softcap": 30.0,
                  "expert_intermediate_size": 664, "shared_intermediate_size": 256,
                  "vocab_size": 16384, "max_position_embeddings": 2048, "rope_base": 10000.0,
                  "rms_norm_eps": 1e-6, "tie_word_embeddings": False},
    ),
    "olala": Recipe(
        script="olala_work/convert_olala.py",
        recipes=("int8", "int4", "gpu"),
        code_blobs={"configuration_olala.py": "72d459b83032b576ce92af0f861b758aaf3fea13",
                    "modeling_olala.py": "32ec457d67dcb35a5445117d766edd6e7d07a0cc"},
        measured="OVHaiLLM/Olala-v1.0-mini-7A1B@8528ab5107fb64fd5f8e74d57cfa9d8dfa81d1d7: "
                 "olala_work/olala_parity.py",
        leaves_out="positions beyond the exported cache, packed-document resets and native parsing of XML tool calls",
        template_sha256="99a24952c060e95950aca0776f83e9d41638cc6d03f32a6a5ad3e00f692b8ef7",
        pipeline_tag="text-generation",
        requires={"auto_map": {"AutoConfig": "configuration_olala.OlalaConfig",
                               "AutoModel": "modeling_olala.OlalaModel",
                               "AutoModelForCausalLM": "modeling_olala.OlalaForCausalLM"},
                  "architectures": ["OlalaForCausalLM"], "layers_config": "MMMMV" * 7 + "M",
                  "layers_mlp_config": "", "moe": True, "moe_num_active_experts": 6,
                  "moe_num_routed_experts": 256, "moe_shared_expert_gate": False,
                  "normalization_type": "rmsnorm", "zero_centered_gamma": True, "qk_norm": True,
                  "geodesic_update": True, "final_norm": False, "normalize_embeddings_ngpt": True,
                  "normalize_embeddings": False, "normalize_lm_head": False, "tie_lm_head": False,
                  "logits_scaling_ngpt": False, "layer_norm_scaling": False, "use_completed_p": True,
                  "gate_attn": True, "gate_type": "elementwise", "gate_act": "silu", "zero_centered_gate": True,
                  "scalable_softmax": True, "token_shift_attn": True, "rope_theta": 0.0,
                  "xsa": False, "cosnet": False, "mixer_gn": False, "mamba_ngroups": 1,
                  "use_value_embedding": False, "mamba3_postgate_norm": False, "complete_slw": False,
                  "intra_doc_masking": False, "patch_level_training": False,
                  "layer_idx_map": None, "skip_mixer_layers": None, "skip_moe_layers": None},
    ),
    "nanbeige": Recipe(
        script="nanbeige_work/convert_nanbeige.py",
        code_blobs={"modeling_nanbeige.py": "b172b000f6edb119a8b748266148a7a042e0b3e3",
                    "configuration_nanbeige.py": "9441aed20bb07cd29125840a5f246f1a800b70d9"},
        measured="Nanbeige/Nanbeige4.3-3B@963be8dceaa1c122bf76d50bbc56c5eaff3c0e23: "
                 "nanbeige_work/nanbeige_parity.py (REPRODUCE.md)",
        leaves_out="positions beyond the exported 4096-token cache (source limit 524288)",
        template_sha256="f2b1e2a1be25d277e8c903a2aa4d69ca5fd8a0fcb37d4792088e72426df5b91c",
        pipeline_tag="text-generation",
        reference={"Nanbeige/Nanbeige4.3-3B@963be8dceaa1c122bf76d50bbc56c5eaff3c0e23":
                   "nanbeige_work/reference_8q.json"},
        requires={"auto_map": {"AutoConfig": "configuration_nanbeige.NanbeigeConfig",
                               "AutoModel": "modeling_nanbeige.NanbeigeModel",
                               "AutoModelForCausalLM": "modeling_nanbeige.NanbeigeForCausalLM"},
                  "architectures": ["NanbeigeForCausalLM"], "loop_loss_weights": [], "num_loops": 2,
                  "skip_loop_final_norm": False, "hidden_act": "silu", "attention_bias": False,
                  "pretraining_tp": 1, "rope_scaling": None, "tie_word_embeddings": False},
    ),
    "philolm": Recipe(
        script="philolm_work/convert_philolm.py",
        code_blobs={"modeling_philolm.py": "d00386526a40f2c72228ea03971b16bcfccc74e7",
                    "configuration_philolm.py": "904e321ff7601f7a3c4a6bb4b441ba57696ad1d0",
                    "model.py": "7e9eafc59d7ea065d83eabcf0ea19952b456e4ea",
                    "decode.py": "cdaf982e0c925507f7dd6580d964d2a21dd91e6e"},
        measured="gustavecortal/PhiloLM@0fa265bce2b06f898ff86df36c28c0205d448345: philolm_work/philolm_parity.py "
                 "(REPRODUCE.md)",
        leaves_out="the attention reset at a document start (token 0) inside one sequence, and the presence "
                   "penalty of generation_config.json (LlmMetadata has no field for it)",
        template_sha256=None,  # a base checkpoint without a chat template: convert.py's continuation gate
        pipeline_tag="text-generation",
        reference={"gustavecortal/PhiloLM@0fa265bce2b06f898ff86df36c28c0205d448345":
                   "philolm_work/reference_continuation.json"},
        requires={"auto_map": {"AutoConfig": "configuration_philolm.PhiloLMConfig",
                               "AutoModelForCausalLM": "modeling_philolm.PhiloLMForCausalLM"},
                  "architectures": ["PhiloLMForCausalLM"], "vocab_size": 32768, "eos_id": 0,
                  "model": {"blocks": 16, "width": 576, "query_heads": 9, "kv_heads": 9, "global_kv_heads": 3,
                            "head_dim": 64, "ffn_intermediate": 1512, "rmsnorm_epsilon": 1e-06, "rope_base": 10000,
                            "rope_dimensions": 32, "context_tokens": 4096, "tie_embeddings": True,
                            "linear_bias": False, "initialization_std": 0.02,
                            "residual_projection_initialization_scale": "1/sqrt(2*blocks)", "qk_norm": True,
                            "attention_gate": True, "local_window": 256, "global_every": 4, "ngram": True,
                            "ngram_orders": [2], "ngram_rows": 245760, "ngram_dim": 128, "ngram_heads": None,
                            "ngram_layers": None, "key_offset": True, "document_mask": True}},
    ),
    "minspark": Recipe(
        script="minspark_work/convert_minspark.py",
        code_blobs={"configuration_minspark.py": "630631fb13d6081105d92627020caa37b63d76bf",
                    "generate.py": "90b0a9c0b751063fff36458667ec714dc9063ef3",
                    "meiosis.py": "1a82d3a0d89fd2e9faedbe74f2d85ba6b1eccd48",
                    "modeling_minspark.py": "ca25c32af168dde499f7085eb1669c757fa2e36c",
                    "run_lmeval.py": "62ba32bcd7c13312ae90a65085d0f3430fd847bf"},
        measured=f"{MINSPARK_17}: minspark_work/minspark_parity.py",
        leaves_out="runtime effort selection and sliding-window recomputation past 512 tokens",
        template_sha256=None,
        pipeline_tag="text-generation",
        reference={MINSPARK_17: "minspark_work/reference_1_7_continuations.json"},
        requires={"architectures": ["MinSparkForCausalLM"],
                  "auto_map": {"AutoConfig": "configuration_minspark.MinSparkConfig",
                               "AutoModelForCausalLM": "modeling_minspark.MinSparkForCausalLM"},
                  "vocab_size": 4160, "dim": 288, "n_heads": 6, "n_kv_heads": 2, "ffn_hidden": 832,
                  "prelude_layers": 1, "body_blocks": 5, "coda_layers": 1, "train_loops": 3, "max_loops": 3,
                  "lora_rank": 33, "lora_targets": ["qkv", "attn_out", "ffn_in", "ffn_out"],
                  "lora_input": "normed", "qk_norm": False, "rope_base": 10000, "max_seq_len": 512,
                  "max_position_embeddings": 512, "ddl_k_eps": 0.01, "ddl_v_sigmoid_scale": 4.0,
                  "effort": "medium", "doc_mask_eos": 2, "tie_word_embeddings": True},
    ),
    "klm": Recipe(
        script="klm_work/convert_klm.py",
        code_blobs={"modeling_klm.py": ("914453dc777a93b89701deb4c6056da2f2d81fe6", KLM_PLAIN_ROPE_BLOB),
                    "configuration_klm.py": ("b529cad4fcfbdda633eb4a4d786fc9b6f4aa6948",
                                             "fb0058e2ae8f59b6d1bc928b4d4cfc08f5ad8653")},
        measured="klm_work/klm_parity.py on MinimaLabs/KLM-1.6-Chat@8fb7672a and MinimaLabs/KLM-1.6@9290c15c",
        leaves_out="document resets after <eos> inside one sequence; use one document per session",
        template_sha256="548f6325967910da34f6df2bbd2d421eb7b9318e97646bb9764ab06c337d82e3",
        pipeline_tag="text-generation",
        reference={KLM_CHAT: "klm_work/reference_8q.json",
                   KLM_BASE: "klm_work/reference_continuations.json"},
        requires={"auto_map": {"AutoConfig": "configuration_klm.KLMConfig",
                               "AutoModelForCausalLM": "modeling_klm.KLMForCausalLM"},
                  "architectures": ["KLMForCausalLM"], "attention_every": 4, "tie_word_embeddings": True},
        recipes=("int8", "int4"),
    ),
    "raon1_nano": Recipe(
        script="raon_work/convert_raon.py",
        code_blobs={"modeling_raon1_nano.py": "510e238d13328673d90910120983aa848327256b",
                    "configuration_raon1_nano.py": "4285cbbfef4489e521d4de72e6324d51a89c563e"},
        measured="KRAFTON/Raon-1-nano@b2ad9e4ba2e3462e903b9b60cb2068c5ecd63bbb: raon_work/raon_parity.py, "
                 "8 of 8 questions with identical greedy ids (REPRODUCE.md)",
        leaves_out="the presence penalty of generation_config.json (LlmMetadata has no field for it)",
        template_sha256="fea045381c5719db567f34771a4e7d1daefc33571b18898e6ff22be14522ddc8",
        pipeline_tag="text-generation",
        reference={"KRAFTON/Raon-1-nano@b2ad9e4ba2e3462e903b9b60cb2068c5ecd63bbb": "raon_work/reference_8q.json"},
        requires={"auto_map": {"AutoConfig": "configuration_raon1_nano.Raon1NanoConfig",
                               "AutoModel": "modeling_raon1_nano.Raon1NanoModel",
                               "AutoModelForCausalLM": "modeling_raon1_nano.Raon1NanoForCausalLM"},
                  "architectures": ["Raon1NanoForCausalLM"], "raon_mhc_streams": 4, "tie_word_embeddings": True,
                  # what raon_ext.py takes as given rather than reading: NoPE latent attention with an output
                  # gate, SiLU MLPs, per-layer embedding layout 2, the RDA block as released (4-tap convs,
                  # full-rank write gate, the layer split)
                  "mla_use_nope": True, "mla_use_output_gate": True, "hidden_act": "silu",
                  "per_layer_embedding_layout_version": 2,
                  "rda_config": {"num_heads": 16, "head_dim": 128, "conv_kernel_size": 4, "full_rank_gate": True,
                                 "gate_lower_bound": -5.0, "mla_layers": [4, 8, 12, 16, 20, 24],
                                 "rda_layers": [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22,
                                                23]}},
    ),
    "coatl": Recipe(
        script="coatl_work/convert_coatl.py",
        recipes=("int8", "gpu"),
        # the chat format and the tokenizer live in tokenization_coatl.py: the recipe's template and
        # tokenizer.json were checked against that file, so it is pinned with the model code
        code_blobs={"modeling_coatl.py": "6b3b5b4de658b947a9ff83e3bc7ac23a8ac7869c",
                    "configuration_coatl.py": "7a7952b1f7cdffb295e7dde83eef3f076d9f006e",
                    "tokenization_coatl.py": "01aff621fffb4f302916f48042cfa7654b60fbc6"},
        measured="Recension/Coatl-1@f479fd5eee0bde941bcf6ba5b76d3cc308556dd4: coatl_work/coatl_parity.py "
                 "(REPRODUCE.md)",
        leaves_out="tool calls, positions beyond the exported 4096-token cache, the capitals of a run of four or "
                   "more capitals in the reply (decoded in small letters), and capitals after the 24th letter of a "
                   "longer mixed-case run (encoded as small letters)",
        template_sha256=None,  # the repo has no template file: the author renders the chat in code
        pipeline_tag="text-generation",
        reference={"Recension/Coatl-1@f479fd5eee0bde941bcf6ba5b76d3cc308556dd4": "coatl_work/reference_8q.json"},
        requires={"auto_map": {"AutoConfig": "configuration_coatl.CoatlConfig",
                               "AutoModel": "modeling_coatl.CoatlModel",
                               "AutoModelForCausalLM": "modeling_coatl.CoatlForCausalLM"},
                  "architectures": ["CoatlForCausalLM"], "tie_word_embeddings": False, "block_size": 64,
                  "vocab_size": 16384},
        thinking=True,
        chat_in_code=True,
    ),
}

# The upstream config spells the family with a period.
RECIPES["aurora2.5"] = RECIPES["aurora2_5"]


def aurora2_recipe(source):
    rc = RECIPES["aurora2"]
    if source not in (AURORA2_BASE, AURORA2_QAT):
        return rc
    variant = "qat" if source == AURORA2_QAT else "base"
    rc = replace(rc, recipes=(*rc.recipes, "int4"), template_sha256=None,
                 measured=f"{source}: aurora2_5_work/aurora_parity.py",
                 reference={source: f"aurora2_work/reference_{variant}.json"})
    if source == AURORA2_QAT:
        name = "modeling_aurora2_littlebit"
        cls = "Aurora2LittleBitForCausalLM"
        rc = replace(rc, code_blobs={**rc.code_blobs, name + ".py": "db8abe95b2a854a765518ea4247724a7bf77c429"},
                     requires={**rc.requires, "architectures": [cls],
                               "auto_map": {**rc.requires["auto_map"], "AutoModelForCausalLM": f"{name}.{cls}"}})
    return rc


def quark_recipe(cfg):
    """Select the reviewed rotary configuration, including QuarkConfig's defaults."""
    rc = RECIPES["quark"]
    plain_theta = {4096: 500000, 32768: 500000, 131072: 4000000}
    context = cfg.get("max_position_embeddings")
    if "rope_parameters" in cfg or not isinstance(context, int) or context not in plain_theta:
        return rc
    requires = dict(rc.requires, rope_parameters=None, rope_theta_global=plain_theta[context])
    # A missing factor defaults to 1.0. An explicit value must still match.
    for key in ("partial_rotary_factor", "partial_rotary_factor_local"):
        if key not in cfg:
            del requires[key]
    return replace(rc, requires=requires)


def minspark_recipe(source):
    rc = RECIPES["minspark"]
    if source == MINSPARK_17:
        return rc
    if source == MINSPARK_16:
        return replace(rc, code_blobs={"configuration_minspark.py": "86a7a5a53c0f3374aadc7f563be677186da13dd7",
                                      "generate.py": "43174863d73b00a8bdb3992b20b55d46f21b1fea",
                                      "meiosis.py": "df145f67c569304782bd84cad054fa4d1905da9c",
                                      "modeling_minspark.py": "29286152fec99dbd28a0757c450119e9264160e8",
                                      "run_lmeval.py": "e2caa4d58d316546410f248299511f1c063df253"},
                       requires=dict(rc.requires, vocab_size=4096),
                       reference={source: "minspark_work/reference_1_6_continuations.json"},
                       measured=f"{source}: minspark_work/minspark_parity.py")
    raise Refused("remote_recipe_reference", f"no measured min-spark continuations for {source}",
                  "use a reviewed revision or measure its float32 continuations first")


def lfm3_recipe(source):
    rc = RECIPES["lfm3"]
    # Minico adds a reasoning-effort system line and always opens <think>.
    if source == MINICO_M2:
        return replace(rc, template_sha256=MINICO_TEMPLATE)
    return rc


def klm_recipe(source):
    rc = RECIPES["klm"]
    if source == KLM_15:
        rc = replace(rc, code_blobs={"modeling_klm.py": KLM_15_MODEL,
                                     "configuration_klm.py": "2d9b469add6a442755450e9adcbcbcf5cacec776"},
                     reference={source: "klm_work/reference_1_5_continuations.json"},
                     measured=f"{source}: klm_work/klm_parity.py --graph")
        return replace(rc, template_sha256=None, recipes=("int8",))
    if source == KLM_BASE:
        return replace(rc, template_sha256=None, recipes=("int8", "gpu"))
    if source == KLM_CHAT:
        return replace(rc, recipes=(*rc.recipes, "gpu"))
    return rc


def olala_recipe(source):
    rc = RECIPES["olala"]
    if source == OLALA_BASE:
        return replace(rc, template_sha256=OLALA_BASE_TEMPLATE,
                       measured=f"{source}: olala_work/olala_parity.py",
                       reference={source: "olala_work/reference_base_continuations.json"})
    if source in (OLALA_SUMMARISE, OLALA_TRANSLATE):
        omitted = rc.leaves_out
        if source == OLALA_TRANSLATE:
            omitted += ", named translation request formatting (the bundle embeds the default chat template)"
        return replace(rc, template_sha256=OLALA_SPECIALIST_TEMPLATE, leaves_out=omitted,
                       code_blobs={**rc.code_blobs, "configuration_olala.py": OLALA_SPECIALIST_CONFIG},
                       measured=f"{source}: olala_work/olala_parity.py")
    return rc


def author_template(names, read, source=None):
    """The chat template transformers 5.14.1 loads: chat_template.jinja when the repo has one, else
    tokenizer_config.json's chat_template. `names` = the repo's file paths; `read(name)` its text. A repo with
    named templates (a *.jinja directly in additional_chat_templates/, which transformers loads, or a dict in
    tokenizer_config.json) is refused unless its complete file set has been reviewed for the pinned revision.
    The translate checkpoint packages its default. Listed templates must be readable."""
    import json
    def need(name):
        text = read(name)
        if text is None:
            raise Refused("remote_recipe_template", f"{name} is listed in the repo but could not be read",
                          "retry; the template must be read before the repo is accepted")
        return text

    named = {n for n in names if n.startswith("additional_chat_templates/")
             and n.endswith(".jinja") and n.count("/") == 1}
    if source == OLALA_TRANSLATE:
        import hashlib
        if (named != {OLALA_TRANSLATION_FILE} or "chat_template.jinja" not in names
                or hashlib.sha256(need(OLALA_TRANSLATION_FILE).encode()).hexdigest() != OLALA_TRANSLATION_SHA256):
            raise Refused("remote_recipe_template", "the translate checkpoint's template set has changed",
                          "use the reviewed default and named translation templates from the pinned revision")
    elif named:
        raise Refused("remote_recipe_template",
                      "the repo carries named chat templates (additional_chat_templates/*.jinja)",
                      "not converted: only a single chat template was proven for the recipe")

    if "chat_template.jinja" in names:
        return need("chat_template.jinja")
    if "tokenizer_config.json" not in names:
        return None
    tc = json.loads(need("tokenizer_config.json")).get("chat_template")
    if tc is not None and not isinstance(tc, str):
        raise Refused("remote_recipe_template", "tokenizer_config.json carries named chat templates",
                      "not converted: only a single chat template was proven for the recipe")
    return tc


def vet(model_type: str, cfg: dict, code_blobs: dict, pipeline_tag, template, source=None) -> Recipe:
    """The recipe for this repo, or Refused. `code_blobs` = repo .py file -> git blob id; `pipeline_tag`
    the Hub's; `template` the author's chat template text (author_template); `source` the resolved repo@revision."""
    import hashlib
    if model_type == "aurora2":
        rc = aurora2_recipe(source)
    elif model_type == "minspark":
        rc = minspark_recipe(source)
    elif model_type == "klm":
        rc = klm_recipe(source)
    elif model_type == "lfm3":
        rc = lfm3_recipe(source)
    elif model_type == "olala":
        rc = olala_recipe(source)
    elif model_type == "quark":
        rc = quark_recipe(cfg)
    else:
        rc = RECIPES[model_type]
    if pipeline_tag != rc.pipeline_tag:
        raise Refused("remote_recipe_modality",
                      f"the Hub pipeline_tag is {pipeline_tag!r}; the {model_type} recipe writes a "
                      f"{rc.pipeline_tag} graph",
                      "not converted: a model of another modality is not converted through a text graph")
    for key, want in rc.requires.items():
        if cfg.get(key) != want:
            raise Refused("remote_recipe_config",
                          f"{key} = {cfg.get(key)!r}, the {model_type} recipe was checked with {want!r}",
                          "not converted: the recipe covers only the configuration it was checked on")
    for name, blob in rc.code_blobs.items():
        checked = (blob,) if isinstance(blob, str) else blob
        if code_blobs.get(name) not in checked:
            raise Refused(
                "remote_recipe_code_changed",
                f"{name} is blob {code_blobs.get(name)}, the {model_type} recipe was written from {', '.join(checked)} "
                f"({rc.measured})",
                "not converted: the repo code differs from the code the recipe was written from; read the new "
                "code and re-check the recipe against it before adding its blob")
    if model_type == "klm":
        if code_blobs["modeling_klm.py"] in (KLM_PLAIN_ROPE_BLOB, KLM_15_MODEL) and cfg.get("yarn_factor", 1.0) != 1.0:
            raise Refused("remote_recipe_config", "the base KLM attention ignores yarn_factor",
                          "the writer requires plain RoPE for this modeling file")
        if rc.template_sha256 is None and template is not None:
            raise Refused("remote_recipe_template", "the measured base KLM checkpoint has no chat template",
                          "use the pinned raw-text checkpoint for the continuation check")
    got = hashlib.sha256(template.encode()).hexdigest() if isinstance(template, str) else None
    if got != rc.template_sha256:
        raise Refused("remote_recipe_template",
                      f"the repo's chat template is sha256 {got}; the recipe's template was proven against "
                      f"{rc.template_sha256}",
                      "not converted: prove the recipe's template against this one first")
    return rc
