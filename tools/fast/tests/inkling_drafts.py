"""Small DFlash 2 checkpoint with its own sliding window and a padded vocabulary."""
import json

import numpy as np

from fast.drafter import tensor
from fast.inkling_drafted import settings
from inkling_fixture import checkpoint as original, settings as target_settings
from test_original import write_original



def predictable(folder):
    """Make long accepted prefixes common. Both models can predict the same repeated word."""
    data = original(folder, separated=True)
    head = data["unembed.weight"]
    direction = head[20].copy()
    head *= .001
    head[20], head[21] = 3 * direction, -3 * direction
    # Give the mask an embedding that points towards the second of those two words.
    data["embed.weight"][123] = -20 * direction
    write_original(folder, "llama", {"model.llm." + k: v for k, v in data.items()})
    s = target_settings()
    s["text_config"]["log_scaling_n_floor"] = 512
    (folder / "config.json").write_text(json.dumps(s))


def draft_settings(c):
    return dict(model_type="qwen3", architectures=["DFlash2DraftModel"], num_target_layers=len(c.order),
                hidden_size=c.hidden, head_dim=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                intermediate_size=96, layer_types=["sliding_attention"] * 2, sliding_window=9, use_sliding_window=True,
                is_causal=False, rms_norm_eps=1e-6, vocab_size=c.vocab, rope_parameters=dict(rope_type="default", rope_theta=10000.),
                dflash_config=dict(block_size=8, conv_group_size=16, conv_kernel_size=2, mask_token_id=123,
                                   final_logit_softcapping=c.cap, selector_rank=256, selector_top_k=16,
                                   selector_softcap_mode="after_correction", target_layer_ids=[1, 7, 13, len(c.order)]))


def checkpoint(folder, c):
    folder.mkdir(exist_ok=True)
    s = draft_settings(c)
    d = settings(s, c)
    rng = np.random.default_rng(99)
    data = {tensor(k): rng.normal(float(len(shape) == 1), .08, shape).astype("<f4") for k, shape in d.shapes().items()}
    write_original(folder, "llama", data)
    (folder / "config.json").write_text(json.dumps(s))
    return d
