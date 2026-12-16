#!/usr/bin/env python3
"""Quantize an exported (unquantized) MiniCPM5 .litertlm and repackage it.

Per the MiniCPM5 conversion guide: export with --quantization_recipe="" first,
then quantize the tf_lite_prefill_decode tflite with a model-specific
ai-edge-quantizer recipe, then rebuild the .litertlm (metadata + HF tokenizer +
quantized tflite) with litert-lm-builder.

Modes:
  inspect <file.tflite|file.litertlm>   dump per-tensor quantization layout
  apply   <in.litertlm> <out.litertlm> [--recipe wi4b32_wi8|wi4b128_wi8|wi8|wi8fc]
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from inline_weights import inline_flags

sys.path.insert(0, os.path.dirname(__file__))


def extract_sections(litertlm_path, out_dir):
    """Dump litertlm sections; returns dict with pbtext/tokenizer/tflite paths."""
    from litert_lm_builder import peek_litertlm_file

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "peek.txt"), "w") as f:
        peek_litertlm_file(litertlm_path, out_dir, f)
    found = {}
    for name in os.listdir(out_dir):
        p = os.path.join(out_dir, name)
        if name.endswith(".pbtext"):
            found["metadata"] = p
        elif name.endswith(".zlib"):
            found["tokenizer_zlib"] = p
        elif name.endswith(".spiece"):
            found["tokenizer_sp"] = p
        elif name.endswith(".tflite"):
            found["tflite"] = p
        elif name == "model.toml":
            found["toml"] = p
    return found


def inspect_tflite(tflite_path):
    """Print per-tensor quant layout of FULLY_CONNECTED / EMBEDDING_LOOKUP weights."""
    from ai_edge_litert.interpreter import Interpreter

    ip = Interpreter(model_path=tflite_path, experimental_preserve_all_tensors=False)
    seen = {}
    for d in ip.get_tensor_details():
        name, dt = d["name"], str(d["dtype"])
        q = d.get("quantization_parameters") or {}
        scales = q.get("scales")
        nscales = 0 if scales is None else len(scales)
        if "int4" in dt.lower() or dt == "<class 'numpy.int8'>" or nscales:
            shape = list(d["shape"])
            qd = q.get("quantized_dimension")
            key = (dt, nscales and "per-axis(%d sc, dim %s)" % (nscales, qd) or "none")
            seen.setdefault(key, []).append((name, shape))
    for (dt, gran), tensors in sorted(seen.items(), key=lambda kv: -len(kv[1])):
        print(f"== dtype {dt}  {gran}  x{len(tensors)}")
        for name, shape in tensors[:6]:
            print("   ", name, shape)
        if len(tensors) > 6:
            print(f"    ... {len(tensors) - 6} more")


# The lm_head FULLY_CONNECTED in the decode subgraph. The vocab matrix is ONE
# buffer shared by the embedder and the head, so this rule + the
# EMBEDDING_LOOKUP rule must land it at the SAME quantization (int8-cw),
# matching the official file: 163 FCs int4-b32 + one vocab tensor int8-cw.
#
# ⚠ If this regex misses, the `.*` int4 FC rule claims the head while the
# embedding rule still wants int8 — one buffer, two quantizations — and
# ai-edge-quantizer resolves that by DUPLICATING the vocab table, once per
# subgraph (look for `_duplicated_` in tensor names). On granite-4.0-h-1b with
# 11 prefill signatures + decode that was 12 x 154 MB = 1.85 GB, i.e. 68% of
# the file, making the "int4" bundle (2.79 GB) LARGER than its int8 sibling
# (1.57 GiB) while the int4 linears themselves were perfectly packed.
# Verified 2026-08-17: same float export, wi8fc (no conflict) keeps ONE
# 154.1 MB vocab buffer; wi4b32_wi8 with a missing regex made twelve.
#
# `decode_logits_output` is the minicpm5 output-tensor name; `Linear_lm_head`
# is the HF module path in the op scope and is what generalises across models
# (any causal LM whose head module is named `lm_head`). Keep both.
LM_HEAD_REGEX = "(decode_logits_output|Linear_lm_head)"


def build_recipe(kind, algo="minmax"):
    """Recipe list matching the official minicpm_wi4b32_wi8_afp32 layout.

    algo: minmax | octav — applied to the int4 blockwise linears. OCTAV clips
    outliers (smaller scales) and empirically recovers most of the min-max
    int4 GSM8K gap; int8 tensors stay min-max.
    """
    from ai_edge_quantizer import recipe_manager
    from ai_edge_quantizer import qtyping
    from ai_edge_quantizer.algorithm_manager import AlgorithmName

    G = qtyping.QuantGranularity
    OP = qtyping.TFLOperationName
    alg4 = {"minmax": AlgorithmName.MIN_MAX_UNIFORM_QUANT,
            "octav": AlgorithmName.OCTAV}[algo]
    rm = recipe_manager.RecipeManager()
    if kind == "wi8":
        rm.add_dynamic_config(regex=".*", operation_name=OP.ALL_SUPPORTED, num_bits=8)
    elif kind == "wi8fc":
        # FC + embedding ONLY. For hybrid-conv models (LFM2/2.5 ShortConv):
        # ALL_SUPPORTED int8 breaks the conv layers (no output); leave convs float.
        rm.add_dynamic_config(regex=".*", operation_name=OP.FULLY_CONNECTED, num_bits=8)
        rm.add_dynamic_config(
            regex=".*", operation_name=OP.EMBEDDING_LOOKUP, num_bits=8,
            granularity=G.CHANNELWISE,
        )
    elif kind == "fp16fc_i8emb":
        rm.add_weight_only_config(
            regex=".*", operation_name=OP.FULLY_CONNECTED, num_bits=16,
            granularity=G.CHANNELWISE, algorithm_key=AlgorithmName.FLOAT_CASTING,
        )
        rm.add_dynamic_config(
            regex=".*", operation_name=OP.EMBEDDING_LOOKUP, num_bits=8,
            granularity=G.CHANNELWISE,
        )
    elif kind in ("fp16fc_i8emb_shared", "fp16fc_i8emb_shared_dynamic_head", "fp16fc_i8emb_dynhead"):
        rm.add_weight_only_config(
            regex=".*", operation_name=OP.FULLY_CONNECTED, num_bits=16,
            granularity=G.CHANNELWISE, algorithm_key=AlgorithmName.FLOAT_CASTING,
        )
        # lm_head_scope.json verifies decode (not the prompt's typo decide).
        head_config = (rm.add_weight_only_config if kind == "fp16fc_i8emb_shared"
                       else rm.add_dynamic_config)
        head_config(regex=r"^decode_logits_output;$",
                    operation_name=OP.FULLY_CONNECTED, num_bits=8,
                    granularity=G.CHANNELWISE)
        rm.add_dynamic_config(
            regex=".*", operation_name=OP.EMBEDDING_LOOKUP, num_bits=8,
            granularity=G.CHANNELWISE,
        )
    elif kind == "fc_only":
        rm.add_dynamic_config(regex=".*", operation_name=OP.FULLY_CONNECTED, num_bits=8)
    elif kind == "embed_only":
        rm.add_dynamic_config(regex=".*", operation_name=OP.EMBEDDING_LOOKUP,
                              num_bits=8, granularity=G.CHANNELWISE)
    elif kind == "fc_no_lmhead":
        rm.add_dynamic_config(regex=".*", operation_name=OP.FULLY_CONNECTED, num_bits=8)
        rm.add_dynamic_config(regex=".*", operation_name=OP.EMBEDDING_LOOKUP,
                              num_bits=8, granularity=G.CHANNELWISE)
        # Verified against the SAME float graph: decode subgraph FC op 2123,
        # output tensor 2555 named exactly decode_logits_output (vocab x 1024).
        rm.add_quantization_config(regex=r"^decode_logits_output;$",
                                   operation_name=OP.FULLY_CONNECTED,
                                   algorithm_key=AlgorithmName.NO_QUANTIZE)
    elif kind in ("wo_int8", "wfp16"):
        bits = 8 if kind == "wo_int8" else 16
        algorithm = AlgorithmName.MIN_MAX_UNIFORM_QUANT if bits == 8 else AlgorithmName.FLOAT_CASTING
        for op in (OP.FULLY_CONNECTED, OP.EMBEDDING_LOOKUP):
            rm.add_weight_only_config(regex=".*", operation_name=op, num_bits=bits,
                                      granularity=G.CHANNELWISE, algorithm_key=algorithm)
    elif kind in ("wi4b32_wi8", "wi4b128_wi8"):
        # Official card: "mixed INT4-block32(linear)/INT8(embed and lmhead)".
        # int4 blockwise for all FULLY_CONNECTED, then int8 overrides for the
        # embedder + the lm_head/logits FC (regex refined from official-tflite
        # inspection). Block size is model-dependent (b128 ships faster on 4B
        # reasoning models; b32 is the quality-conservative choice) — sweep both.
        blk = {"wi4b32_wi8": G.BLOCKWISE_32, "wi4b128_wi8": G.BLOCKWISE_128}[kind]
        rm.add_dynamic_config(
            regex=".*", operation_name=OP.FULLY_CONNECTED, num_bits=4,
            granularity=blk, algorithm_key=alg4,
        )
        rm.add_dynamic_config(
            regex=LM_HEAD_REGEX, operation_name=OP.FULLY_CONNECTED, num_bits=8,
            granularity=G.CHANNELWISE,
        )
        rm.add_dynamic_config(
            regex=".*", operation_name=OP.EMBEDDING_LOOKUP, num_bits=8,
            granularity=G.CHANNELWISE,
        )
    else:
        raise ValueError(kind)
    return rm.get_quantization_recipe()


def apply_quant(in_litertlm, out_litertlm, kind, algo="minmax"):
    from ai_edge_quantizer import quantizer

    tmp = tempfile.mkdtemp(prefix="mc5q_")
    parts = extract_sections(in_litertlm, tmp)
    print("sections:", {k: os.path.basename(v) for k, v in parts.items()})

    qt = quantizer.Quantizer(parts["tflite"], build_recipe(kind, algo))
    if qt.need_calibration:
        raise SystemExit("recipe unexpectedly needs calibration")
    res = qt.quantize()
    qpath = os.path.join(tmp, "model_quant.tflite")
    res.export_model(qpath)
    print("quantized tflite:", os.path.getsize(qpath) / 1e6, "MB")

    shutil.move(qpath, parts["tflite"])  # overwrite fp tflite in place
    if "tokenizer_zlib" in parts:
        # builder wants a plain tokenizer.json (it zlib-compresses itself)
        import zlib

        tokjson = os.path.join(tmp, "tokenizer.json")
        with open(parts["tokenizer_zlib"], "rb") as f:
            raw = f.read()
        # section payload = uint64 uncompressed-size prefix, then zlib stream
        data = zlib.decompress(raw[8:] if raw[:2] != b"\x78\x9c" else raw)
        with open(tokjson, "wb") as f:
            f.write(data)
        tok_args = ["hf_tokenizer", "--path", tokjson]
    else:
        tok_args = ["sp_tokenizer", "--path", parts["tokenizer_sp"]]

    out_abs = os.path.abspath(out_litertlm)
    builder = (os.environ.get("LITERT_LM_BUILDER")
               or shutil.which("litert-lm-builder")
               or os.path.expanduser("~/venvs/minicpm5/bin/litert-lm-builder"))
    cmd = [
        sys.executable, "-B", builder,
        "llm_metadata", "--path", parts["metadata"],
        *tok_args,
        "tflite_model", "--path", parts["tflite"], "--model_type", "prefill_decode",
        "output", "--path", out_abs,
        *inline_flags([sys.executable, "-B", builder], "output"),
    ]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print("wrote", out_abs, os.path.getsize(out_abs) / 1e6, "MB")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    pi = sub.add_parser("inspect")
    pi.add_argument("path")
    pa = sub.add_parser("apply")
    pa.add_argument("infile")
    pa.add_argument("outfile")
    pa.add_argument("--recipe", default="wi4b32_wi8",
                    choices=["wi4b32_wi8", "wi4b128_wi8", "wi8", "wi8fc", "fc_only", "embed_only", "fc_no_lmhead", "wo_int8", "wfp16", "fp16fc_i8emb", "fp16fc_i8emb_shared", "fp16fc_i8emb_shared_dynamic_head", "fp16fc_i8emb_dynhead"])
    pa.add_argument("--algo", default="minmax", choices=["minmax", "octav"])
    args = ap.parse_args()

    if args.mode == "inspect":
        path = args.path
        if path.endswith(".litertlm"):
            tmp = tempfile.mkdtemp(prefix="mc5i_")
            path = extract_sections(path, tmp)["tflite"]
        inspect_tflite(path)
    else:
        apply_quant(args.infile, args.outfile, args.recipe, args.algo)


if __name__ == "__main__":
    main()
