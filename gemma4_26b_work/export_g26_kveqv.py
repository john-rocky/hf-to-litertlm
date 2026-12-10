"""Use the fused QKV composite for attention layers that share key and value weights.

A copy of the key projection supplies the value input to the fused projection.
The composite applies the unscaled value norm just as it does for a separate value input.
"""
from pathlib import Path
import copy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_g26_ring as ring  # noqa: E402  (installs the memory-mapped export hooks)

import torch  # noqa: E402
from litert_torch.generative.export_hf import export_main  # noqa: E402
from litert_torch.generative.export_hf.core import fused_linear  # noqa: E402
from litert_torch.generative.export_hf.model_ext.gemma4 import patch as g4patch  # noqa: E402

Attn = g4patch.FusedGemma4TextAttention
_orig_init = Attn.__init__


def kveqv_init(self, original_attn, fuse_qkv=False, use_rope_composite=False, use_qkv_norm_rope_composite=False):
    _orig_init(self, original_attn, fuse_qkv=fuse_qkv, use_rope_composite=use_rope_composite,
               use_qkv_norm_rope_composite=use_qkv_norm_rope_composite)
    if not (use_qkv_norm_rope_composite and self.fuse_qkv and not self.is_kv_shared_layer and self.v_proj is None):
        return
    k = self.k_proj
    if not isinstance(k, torch.nn.Linear):
        raise SystemExit(f'KVEQV layer {self.layer_idx}: k_proj is {type(k).__qualname__}, not torch.nn.Linear')
    v = copy.deepcopy(k)
    if not torch.equal(v.weight, k.weight):
        raise SystemExit(f'KVEQV layer {self.layer_idx}: copied weight differs')
    self.v_proj = v
    self.qkv_proj = fused_linear.fuse_linear_modules(
        {'q_proj': self.q_proj, 'k_proj': self.k_proj, 'v_proj': self.v_proj},
        fused_name='qkv_proj', disable_flags=fused_linear.FUSE_QKV_FLAGS)
    self.v_size = v.out_features
    width = self.q_size + self.k_size + self.v_size
    ring.log('KVEQV', self.layer_idx, 'q', self.q_size, 'k', self.k_size, 'v', self.v_size, 'qkv', width,
             'heads', self.num_heads, 'kv_heads', self.num_key_value_heads, 'head_dim', self.head_dim)


Attn.__init__ = kveqv_init
ring.log('KVEQV_PATCHED FusedGemma4TextAttention.__init__ -> k_eq_v layers get v_proj = copy of k_proj')

if __name__ == '__main__':
    export_main.main(None)
