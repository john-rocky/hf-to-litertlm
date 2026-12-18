"""Run litert-torch's composite builder functions on the exporter's static TFLite values.

Only the function definitions are loaded from the pinned checkout, without importing torch or MLIR and without running
litert-torch's own exporter. The namespace below implements the few tensor calls those functions make.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import math
import subprocess

ROOT = Path("litert-torch")
REV = "b242d0582827d96b996073b8bb6c738d6b3cee1b"

def builders(X, Composite, short_conv, gated_delta_block, cat, mm, op):
    assert subprocess.check_output(["git","-C",ROOT,"rev-parse","HEAD"],text=True).strip()==REV
    torch = SimpleNamespace(Tensor=X,float32=0,bool=6,cat=lambda xs,dim:cat(xs,dim))
    bmm_lib = SimpleNamespace(bmm_4d=lambda x,y:mm(x,y,tb=True))
    F = SimpleNamespace(softmax=lambda x,dim:op("SOFTMAX",[x],x.shape,"Softmax",beta=1.0))
    composite = SimpleNamespace(StableHLOCompositeBuilder=Composite)
    env = dict(locals(), math=math, _OUTPUT_GATE_TYPES=("silu","sigmoid"))
    for file, names in {
        "experimental/composites/short_conv.py": ["_to_channels_last_weight","_check_conv_state","apply_short_conv_step"],
        "model_ext/qwen3_5/gated_delta_rule.py": ["_check_output_gate_type","apply_gated_delta_block"],
        "experimental/composites/sdpa.py": ["_broadcast_mask_to_packed_query","scaled_dot_product_attention_transposed"],
    }.items():
        path = ROOT/"litert_torch/generative/export_hf"/file
        tree = ast.parse(path.read_text())
        tree.body = [f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in names]
        assert len(tree.body)==len(names)
        import __future__
        exec(compile(tree,str(path),"exec",flags=__future__.annotations.compiler_flag),env)
    return SimpleNamespace(**env)
