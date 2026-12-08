#!/usr/bin/env python3
"""A NeMo `.nemo` Parakeet checkpoint (FastConformer encoder + TDT decoder) -> the transformers ParakeetForTDT
layout that asr/export_parakeet_tdt.py reads.

    uv run python asr/nemo_to_hf.py <file.nemo> <out_dir>

Writes <out_dir>/config.json and model.safetensors (ParakeetForTDT.save_pretrained), processor_config.json (the
feature extractor fields of the NeMo preprocessor, for the export's front-end check), tokenizer.model (the
archive's SentencePiece model, which the bundle carries as its tokenizer) and nemo.json (what was read and why).

The config fields and the tensor names follow transformers' own converter, models/parakeet/convert_nemo_to_hf.py
on its main branch (2026-12-07, the TDT part: convert_encoder_config, convert_tdt_config, the NeMo -> HF name
patterns), here on transformers 5.14.1's ParakeetTDTConfig / ParakeetForTDT. The tokenizer is not converted: the
NeMo labels are the SentencePiece pieces in id order, the blank is the id after the last label, and the runtime reads
the SentencePiece model directly. A hybrid TDT-CTC checkpoint converts its TDT branch; its CTC head is left out.

Exit 0 = written, every TDT weight found and no TDT weight left over; 2 = not a checkpoint this reads (nemo.json's
"unsupported" says why); 3 = failed.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tarfile

NEMO_TO_HF = {  # transformers convert_nemo_to_hf.py NEMO_TO_HF_WEIGHT_MAPPING + NEMO_TDT_WEIGHT_MAPPING
    r"encoder\.pre_encode\.conv\.": r"encoder.subsampling.layers.",
    r"encoder\.pre_encode\.out\.": r"encoder.subsampling.linear.",
    r"encoder\.pos_enc\.": r"encoder.encode_positions.",
    r"encoder\.layers\.(\d+)\.conv\.batch_norm\.": r"encoder.layers.\1.conv.norm.",
    r"linear_([kv])": r"\1_proj",
    r"linear_out": r"o_proj",
    r"linear_q": r"q_proj",
    r"pos_bias_([uv])": r"bias_\1",
    r"linear_pos": r"relative_k_proj",
    r"decoder\.prediction\.embed\.": r"decoder.embedding.",
    r"decoder\.prediction\.dec_rnn\.lstm\.": r"decoder.lstm.",
    r"joint\.enc\.": r"encoder_projector.",
    r"joint\.pred\.": r"decoder.decoder_projector.",
    r"joint\.joint_net\.[12]\.": r"joint.head.",  # [ReLU, Dropout, Linear], or [ReLU, Linear] with dropout 0
}
ENCODER_KEYS = {  # transformers convert_encoder_config: NeMo key -> ParakeetEncoderConfig field
    "d_model": "hidden_size", "n_heads": "num_attention_heads", "n_layers": "num_hidden_layers",
    "feat_in": "num_mel_bins", "conv_kernel_size": "conv_kernel_size", "subsampling_factor": "subsampling_factor",
    "subsampling_conv_channels": "subsampling_conv_channels", "pos_emb_max_len": "max_position_embeddings",
    "dropout": "dropout", "dropout_emb": "dropout_positions", "dropout_att": "attention_dropout",
    "xscaling": "scale_input", "use_bias": "attention_bias", "stochastic_depth_drop_prob": "layerdrop",
}
ENCODER_IGNORED = {"att_context_size", "causal_downsampling", "stochastic_depth_start_layer", "feat_out", "_target_",
                   "ff_expansion_factor", "untie_biases", "att_context_style", "self_attention_model",
                   "conv_norm_type", "subsampling", "stochastic_depth_mode", "conv_context_size",
                   "dropout_pre_encoder", "reduction", "reduction_factor", "reduction_position"}
# encoder settings the transformers ParakeetEncoder computes one way only: anything else is refused (None and the
# listed values are NeMo's spellings of the same computation)
ENCODER_REQUIRED = {"self_attention_model": ("rel_pos",), "subsampling": ("dw_striding",),
                    "conv_norm_type": ("batch_norm",), "untie_biases": (True,), "causal_downsampling": (False,),
                    "reduction": (None,), "att_context_size": (None, [-1, -1], [[-1, -1]])}
CTC_PREFIXES = ("ctc_decoder.", "aux_ctc.")  # a hybrid TDT-CTC checkpoint's CTC head (not converted)


def extract(nemo, out):
    """The archive's config, weights and SentencePiece model, each read from its member and written under a fixed
    name in `out` (model_config.yaml, model_weights.ckpt, tokenizer.model), so no member name decides a path. The
    tokenizer is the member the config's tokenizer.model_path names, else the archive's only .model file."""
    import yaml
    os.makedirs(out, exist_ok=True)
    with tarfile.open(nemo, "r") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        by_base = {}
        for m in members:
            by_base.setdefault(os.path.basename(m.name), []).append(m)
        picked, files, why = {}, {}, {}
        for key, base in (("config", "model_config.yaml"), ("weights", "model_weights.ckpt")):
            if len(by_base.get(base, [])) == 1:
                picked[key] = by_base[base][0]
        want = ""
        if "config" in picked:
            cfg = yaml.safe_load(tar.extractfile(picked["config"]))
            want = str(((cfg or {}).get("tokenizer") or {}).get("model_path") or "")
            want = want.split("nemo:", 1)[-1].lstrip("./") if want else ""
        if want:  # the member the config names, by its path inside the archive (no fallback to another file)
            hit = [m for m in members if m.name.lstrip("./") == want or m.name.lstrip("./").endswith("/" + want)]
            if len(hit) == 1:
                picked["tokenizer"] = hit[0]
            else:
                why["tokenizer"] = f"the config's tokenizer.model_path {want!r} matches {len(hit)} members"
        else:
            cand = [m for m in members if m.name.endswith(".model")]
            if len(cand) == 1:
                picked["tokenizer"] = cand[0]
        for key, name in (("config", "model_config.yaml"), ("weights", "model_weights.ckpt"),
                          ("tokenizer", "tokenizer.model")):
            if key in picked:
                dst = os.path.join(out, name)
                with tar.extractfile(picked[key]) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 24)
                files[key] = dst
    return files, [m.name for m in members], {k: m.name for k, m in picked.items()}, why


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("nemo")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rec = {"nemo": os.path.abspath(a.nemo), "unsupported": []}

    def finish(code):
        json.dump(rec, open(os.path.join(a.out_dir, "nemo.json"), "w"), indent=1)
        return code

    h = hashlib.sha256()
    with open(a.nemo, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    rec["nemo_sha256"] = h.hexdigest()
    raw = os.path.join(a.out_dir, "nemo_extract")
    files, members, picked, why = extract(a.nemo, raw)
    rec["members"] = members
    rec["picked"] = picked
    for k in ("config", "weights", "tokenizer"):
        if k not in files:
            rec["unsupported"].append(why.get(k) or f"the archive has no {k} file (members: {members[:12]})")
    if rec["unsupported"]:
        return finish(2)

    import yaml
    cfg = yaml.safe_load(open(files["config"]))
    target = str(cfg.get("target") or cfg.get("_target_") or "")
    rec["target"] = target
    enc = cfg.get("encoder") or {}
    pre = cfg.get("preprocessor") or {}
    loss = cfg.get("loss") or {}
    durations = ((cfg.get("decoding") or {}).get("durations") or (cfg.get("model_defaults") or {}).get("tdt_durations")
                 or ((loss.get("tdt_kwargs") or {}).get("durations") if loss.get("loss_name") == "tdt" else None))
    # the joint's vocabulary first: NeMo's change_vocabulary() rewrites it (and the decoder's), not a top-level labels
    labels = ((cfg.get("joint") or {}).get("vocabulary") or (cfg.get("decoder") or {}).get("vocabulary")
              or cfg.get("labels"))
    if not durations:
        rec["unsupported"].append(f"no TDT durations in the config (target {target or '?'}): not a TDT model")
    if not labels:
        rec["unsupported"].append("no labels / decoder vocabulary in the config")
    # NeMo's local attention (RelPositionMultiHeadAttentionLongformer): a band of att_context_size frames around
    # each query plus global tokens. It is written to the encoder config as "nemo_local_attention" and computed by
    # asr/export_parakeet_tdt.py (its windows must fit the band); transformers' ParakeetEncoder alone would compute
    # plain full attention, so the transformers layout written here is for that export only.
    local = None
    if enc.get("self_attention_model") == "rel_pos_local_attn":
        ctx = enc.get("att_context_size")
        ctx = ctx[0] if isinstance(ctx, list) and ctx and isinstance(ctx[0], list) and len(ctx) == 1 else ctx
        g, sp = int(enc.get("global_tokens", 0) or 0), int(enc.get("global_tokens_spacing", 1) or 1)
        if not (isinstance(ctx, list) and len(ctx) == 2 and all(isinstance(c, int) and c > 0 for c in ctx)):
            rec["unsupported"].append(f"encoder.att_context_size = {ctx!r} with rel_pos_local_attn (a band of two "
                                      "positive widths is read)")
        elif ctx[0] != ctx[1]:
            # NeMo 3.0.0 adds the position terms to the band's columns as if both sides were max(left, right) wide
            # (multi_head_attention.py, RelPositionMultiHeadAttentionLongformer.forward): only an equal band is the
            # rel_pos computation inside it
            rec["unsupported"].append(f"encoder.att_context_size = {ctx!r} with rel_pos_local_attn (a band of the "
                                      "same width on each side is read)")
        elif enc.get("att_context_style", "regular") != "regular":
            rec["unsupported"].append(f"encoder.att_context_style = {enc.get('att_context_style')!r} with "
                                      "rel_pos_local_attn ('regular' is read)")
        elif g not in (0, 1) or (g == 1 and enc.get("global_attn_separate", False)):
            # NeMo 3.0.0's _compute_out_global_to_all reshapes [batch, g, heads, d] after transpose(0, 1), which
            # mixes global tokens and heads when g > 1; asr/check_nemo_local_attention.py matches NeMo for g 0 and 1.
            # The spacing places tokens after the first one only, so it does not matter for g 0 or 1.
            rec["unsupported"].append(f"encoder global attention: global_tokens {g}, spacing {sp}, separate "
                                      f"{enc.get('global_attn_separate')!r} (read: 0 or 1 global token, separate "
                                      "false)")
        else:
            local = {"context": [int(ctx[0]), int(ctx[1])], "global_tokens": g}
    rec["local_attention"] = local
    for k, allowed in ENCODER_REQUIRED.items():
        if local is not None and k in ("self_attention_model", "att_context_size"):
            continue
        if k in enc and enc[k] not in allowed:
            rec["unsupported"].append(f"encoder.{k} = {enc[k]!r} (transformers' ParakeetEncoder computes "
                                      f"{allowed[-1]!r})")
    ks = enc.get("conv_kernel_size", 31)  # NeMo's ConformerEncoder default
    if enc.get("conv_context_size") not in (None, [(ks - 1) // 2, (ks - 1) // 2]):
        rec["unsupported"].append(f"encoder.conv_context_size = {enc.get('conv_context_size')!r} (transformers' "
                                  "ParakeetEncoder convolves symmetrically)")
    unknown = sorted(k for k in enc if k not in ENCODER_KEYS and k not in ENCODER_IGNORED
                     and not ((local is not None or not enc.get("global_tokens"))
                              and k in ("global_tokens", "global_tokens_spacing", "global_attn_separate")))
    if unknown:
        rec["unsupported"].append(f"encoder keys transformers' converter does not map: {unknown}")
    act = (((cfg.get("joint") or {}).get("jointnet") or {}).get("activation") or "relu").lower()
    if act != "relu":
        rec["unsupported"].append(f"joint.jointnet.activation = {act!r} (transformers' ParakeetForTDT joint is ReLU)")
    sr = pre.get("sample_rate", 16000)
    # NeMo's framing: sample counts (n_window_size / n_window_stride) win over seconds (window_size 0.02 /
    # window_stride 0.01 by default); the export compares the result with the runtime's own framing
    def frames(n_key, s_key, default_s):
        if pre.get(n_key):
            return int(pre[n_key])
        s = pre[s_key] if s_key in pre else default_s
        return round(s * sr) if s else None
    win, hop = frames("n_window_size", "window_size", 0.02), frames("n_window_stride", "window_stride", 0.01)
    if not win or not hop:
        rec["unsupported"].append(f"preprocessor framing: window {pre.get('window_size')!r} / "
                                  f"{pre.get('n_window_size')!r}, stride {pre.get('window_stride')!r} / "
                                  f"{pre.get('n_window_stride')!r}")
    # what the runtime computes: per-feature log power mel over 0 Hz .. sr/2 (NeMo reads highfreq 0 as sr/2),
    # Slaney mel, Hann, log guard 'add' 2^-24, no frame splicing or exact padding
    if pre.get("normalize", "per_feature") != "per_feature" or pre.get("log", True) is not True or \
            pre.get("window", "hann") != "hann" or pre.get("mag_power", 2.0) != 2.0 or \
            pre.get("lowfreq") not in (None, 0) or pre.get("highfreq") not in (None, 0, sr / 2, sr // 2) or \
            pre.get("mel_norm", "slaney") != "slaney" or pre.get("log_zero_guard_type", "add") != "add" or \
            pre.get("log_zero_guard_value", 2 ** -24) != 2 ** -24 or pre.get("frame_splicing", 1) != 1 or \
            pre.get("exact_pad", False) is not False:
        rec["unsupported"].append(f"preprocessor {pre}: the runtime's front end is per-feature log power Slaney mel "
                                  "over 0 Hz to half the sample rate, Hann, log guard 'add' 2^-24")
    if labels and not rec["unsupported"]:
        # the bundle carries the SentencePiece model: its pieces must be the decoder labels, in id order
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=files["tokenizer"])
        pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
        if pieces != list(labels):
            diff = next((i for i, (x, y) in enumerate(zip(pieces, labels)) if x != y), min(len(pieces), len(labels)))
            rec["unsupported"].append(f"the SentencePiece model's {len(pieces)} pieces are not the {len(labels)} "
                                      f"decoder labels in order (first difference at id {diff})")
    if rec["unsupported"]:
        return finish(2)

    import torch
    from transformers import ParakeetEncoderConfig, ParakeetForTDT, ParakeetTDTConfig
    # transformers' converter leaves intermediate_size at ParakeetEncoderConfig's default (4096 = 4 x 1024); set it
    # from the NeMo config so a narrower encoder (d_model 512) loads with its own feed-forward width
    ec = {"layerdrop": 0.0, "intermediate_size": enc.get("d_model", 1024) * enc.get("ff_expansion_factor", 4),
          "conv_kernel_size": ks}  # NeMo's default (31) when the config leaves it out, not ParakeetEncoderConfig's
    for k, v in enc.items():
        if k in ENCODER_KEYS:
            ec[ENCODER_KEYS[k]] = v
            if k == "use_bias":
                ec["convolution_bias"] = v
    if local is not None:
        ec["nemo_local_attention"] = local
    encoder_config = ParakeetEncoderConfig(**ec)
    prednet = (cfg.get("decoder") or {}).get("prednet") or {}
    blank = len(labels)
    config = ParakeetTDTConfig(
        vocab_size=len(labels) + 1, decoder_hidden_size=prednet.get("pred_hidden", 640),
        num_decoder_layers=prednet.get("pred_rnn_layers", 2), durations=list(durations), hidden_act="relu",
        max_symbols_per_step=((cfg.get("decoding") or {}).get("greedy") or {}).get("max_symbols") or 10,
        encoder_config=encoder_config.to_dict(),
        pad_token_id=labels.index("<pad>") if "<pad>" in labels else blank, blank_token_id=blank)

    state = torch.load(files["weights"], map_location="cpu", weights_only=True)
    converted, skipped = {}, []
    for k, v in state.items():
        if k.endswith("featurizer.window") or k.endswith("featurizer.fb") or k.startswith(CTC_PREFIXES):
            skipped.append(k)
            continue
        nk = k
        for pat, rep in NEMO_TO_HF.items():
            nk = re.sub(pat, rep, nk)
        converted[nk] = v
    with torch.device("meta"):
        model = ParakeetForTDT(config)
    try:
        missing, unexpected = model.load_state_dict(converted, strict=False, assign=True)
    except RuntimeError as e:  # a tensor of another shape: the config read here does not describe the archive
        rec["unsupported"].append("weights do not fit ParakeetForTDT: " + " ".join(str(e).split())[:600])
        return finish(2)
    rec.update({"skipped": skipped[:20], "skipped_count": len(skipped), "missing": list(missing),
                "unexpected": list(unexpected)})
    if missing or unexpected:
        rec["unsupported"].append(f"weights do not map onto ParakeetForTDT: missing {list(missing)[:6]}, "
                                  f"left over {list(unexpected)[:6]}")
        return finish(2)
    # as transformers' converter writes them: start on the blank, never emit a duration class as a token
    model.generation_config.decoder_start_token_id = blank
    model.generation_config.suppress_tokens = list(range(config.vocab_size, config.vocab_size + len(durations)))
    model.save_pretrained(a.out_dir)
    shutil.copyfile(files["tokenizer"], os.path.join(a.out_dir, "tokenizer.model"))
    fe = {"feature_size": pre.get("features", enc.get("feat_in")), "sampling_rate": sr, "hop_length": hop,
          "win_length": win, "n_fft": pre.get("n_fft") or 2 ** math.ceil(math.log2(win)),  # NeMo's n_fft default
          "preemphasis": pre.get("preemph", pre.get("preemphasis", 0.97))}
    json.dump({"feature_extractor": fe, "source": "the .nemo preprocessor"},
              open(os.path.join(a.out_dir, "processor_config.json"), "w"), indent=1)
    shutil.rmtree(raw, ignore_errors=True)
    rec.update({"config": {"vocab_size": config.vocab_size, "blank_token_id": blank, "durations": list(durations),
                           "encoder_hidden": encoder_config.hidden_size, "encoder_layers": encoder_config.num_hidden_layers},
                "feature_extractor": fe})
    print(f"nemo -> transformers: vocab {config.vocab_size} (blank {blank}), encoder "
          f"{encoder_config.num_hidden_layers} x {encoder_config.hidden_size}, durations {list(durations)}; "
          f"{len(converted)} tensors, {len(skipped)} skipped", flush=True)
    return finish(0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 — exit 3 = failed
        import traceback
        traceback.print_exc()
        sys.exit(3)
