#!/usr/bin/env python3
"""A cohere_asr_v2 checkpoint (Cohere Transcribe 2) -> one .tflite that LiteRT-LM's Whisper runtime runs.

    uv run python asr/export_cohere_asr_v2.py <snapshot_dir> <work_dir> [--input-sec 30] [--decode-tokens 192]
        [--recipe int8|fp32] [--clip-npy CLIP] [--language en] [--parity NPZ]

No transformers modeling code: transformers 5.14.1 (this environment) has no cohere_asr_v2 (it is on transformers'
main branch, 2026-12-07), so the graphs are plain PyTorch modules over model.safetensors, under the checkpoint's own
tensor names. --parity checks them against an .npz written with transformers main (encoder output and decoder logits
of one clip; scripts/asr_route.py does not pass it).

The file takes the Whisper speech-to-text type of LiteRT-LM v0.19.0 (omni/speech2text/whisper.cc), whose session
runs the decoder through StatelessDecoder (stateless_decoder.cc): every step feeds the whole token buffer with a
causal mask and reads the logits at the current position. The signatures follow litert-community/whisper-tiny's
whisper_tiny_30s_i8.litertlm (read back 2026-12-08: encode args_0 [1, 80, 3000] -> output_0; decode args_0 = the
encoder output, args_1 [1, 128] i32 tokens, args_2 [1, 1, 128, 128] f32 causal mask -> output_0 [1, 128, 51865]):

  encode  args_0 [1, M, F] f32: the runtime's log-mel, mel-major, each mel bin normalized over the valid frames and
          the frames after them 0 (log_mel_spectrogram_processor.cc, norm_type NONE)
          -> output_0 [2L, H, T, Dh] f32: each decoder layer's cross-attention keys and values (precomputed once per
             window instead of in every decode step), output_1 [1, 1, 1, T] f32: 0 on the encoder frames of the
             audio, -1e9 on the padding
  decode  args_0 / args_1 the two encode outputs, args_2 [1, N] i32 tokens, args_3 [1, 1, N, N] f32 causal mask
          -> output_0 [1, N, V] f32 logits

M = 128 mel bins, F = round(input_sec * 100), T = the encoder frames after 8x subsampling, L x H x Dh = the decoder's
layers x heads x head width, N = --decode-tokens (the decoder prompt included), V = the vocabulary. The encoder
takes the clip's length as 1 + the index of the last frame with any non-zero mel value (the runtime writes exact
zeros after the clip), and masks what follows as transformers masks it with the feature extractor's attention mask:
after each subsampling convolution, in the self-attention keys, before the depthwise convolution and in the
decoder's cross-attention (the padded mel frames are zero already, as the feature extractor's mask makes them).

The feature extractor of Cohere Transcribe 2 is NeMo's (CohereAsrFeatureExtractor: 16 kHz, pre-emphasis 0.97,
512-point FFT over a centered 400-sample Hann window, 160-sample hop, power spectrum, 128 Slaney mel bins,
log(x + 2^-24), per-bin mean / std over the valid frames). The metadata states these fields, so the Whisper session's
own defaults (n_fft 400, Whisper normalization) do not apply, and the runtime computes them as it does for Parakeet.
That is close to the feature extractor, not the same: its primary path frames 512 samples without centering (a
centered 400-sample pass is a retry), and it may scale a quiet clip, trim trailing noise or skip a silent chunk. The
route's gate and the comparison with the author's model measure the transcripts; the export's own checks start from
features computed here.

Writes <work_dir>/asr_model_fp32.tflite, asr_model_<recipe>.tflite (int8 = dynamic_wi8_afp32 via litert_torch's
quantize_model, as the Parakeet export), speech2text_metadata.json and export.json (shapes, checks, timings).
Exit 0 = written and the float32 checks passed (the int8 file's tokens are recorded; the route's gate judges the
int8 file), 1 = a check failed, 2 = the checkpoint is not one this export reads (export.json's "unsupported"), 3 =
the export raised.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEL_FRAMES_PER_SECOND = 100  # 10 ms hop
NEG = -1e9  # the key mask's padded value (exp underflows to 0, no inf arithmetic)
# CohereAsrFeatureExtractor (transformers main, cohere_asr/feature_extraction_cohere_asr.py) = the runtime's
# Parakeet front end (omni/speech2text/parakeet_tdt.cc ResolveMetadata, v0.19.0)
FRONT_END = {"feature_size": 128, "sampling_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160,
             "preemphasis": 0.97}
LOG_ZERO_GUARD = 2.0 ** -24
PREFIX = "transf_decoder._decoder."


def rms_norm(x, w, eps):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def rope_tables(n, dim, theta):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    f = torch.arange(n, dtype=torch.float64)[:, None] * inv[None, :]
    emb = torch.cat([f, f], dim=-1)
    return emb.cos().float(), emb.sin().float()


def clip_frames(x):
    """[1, F, M] mel -> [1]: the clip's frames = 1 + the index of the last frame with any non-zero mel value (the
    runtime writes exact zeros after the clip; an all-zero frame inside the clip does not shorten it)."""
    nonzero = (x.abs().amax(dim=-1) > 0).float()  # [1, F]
    pos = torch.arange(1, x.shape[1] + 1, dtype=torch.float32)[None, :]
    return (nonzero * pos).amax(dim=-1)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


class Weights:
    """The checkpoint's safetensors (model.safetensors, or the shards model.safetensors.index.json lists) as float32
    tensors under the checkpoint's own names."""

    def __init__(self, snapshot):
        from safetensors import safe_open
        index = os.path.join(snapshot, "model.safetensors.index.json")
        if os.path.exists(index):
            files = sorted(set(json.load(open(index))["weight_map"].values()))
        else:
            files = ["model.safetensors"]
        self.where = {}
        for f in files:
            h = safe_open(os.path.join(snapshot, f), "pt")
            for k in h.keys():
                self.where[k] = h
        self.keys = set(self.where)

    def __call__(self, name):
        return self.where[name].get_tensor(name).float()

    def p(self, name):
        return nn.Parameter(self(name), requires_grad=False)


class Encoder(nn.Module):
    """[1, M, F] log-mel -> (cross-attention K/V [2L, H, T, Dh], key mask [1, 1, 1, T])."""

    def __init__(self, w, ec, dc, n_frames):
        super().__init__()
        self.n_layers = ec["num_hidden_layers"]
        self.heads = ec["num_attention_heads"]
        self.hd = ec.get("head_dim") or ec["hidden_size"] // self.heads
        self.eps = ec["rms_norm_eps"]
        self.ff_scale = 0.5  # transformers' CohereAsrV2EncoderBlock: a fixed 0.5 at both feed-forward residuals
        self.k = ec["subsampling_conv_kernel_size"]
        self.stride = ec["subsampling_conv_stride"]
        n_sub = int(math.log2(ec["subsampling_factor"]))
        # encoder.pre_encode.conv: [Conv2d(1, C), act, (DWConv, PWConv, act) x (n_sub - 1)] -> indices 0, 2, 3, 5, 6
        idx = [0] + [j for i in range(n_sub - 1) for j in (2 + 3 * i, 3 + 3 * i)]
        self.sub = nn.ParameterList()
        for j in idx:
            self.sub.append(w.p(f"encoder.pre_encode.conv.{j}.weight"))
            self.sub.append(w.p(f"encoder.pre_encode.conv.{j}.bias"))
        self.sub_kind = ["full"] + ["dw", "pw"] * (n_sub - 1)
        self.sub_out_w, self.sub_out_b = w.p("encoder.pre_encode.out.weight"), w.p("encoder.pre_encode.out.bias")
        t = n_frames
        for _ in range(n_sub):
            t = (t + 2 * ((self.k - 1) // 2) - self.k) // self.stride + 1
        self.t_enc = t
        cos, sin = rope_tables(t, self.hd, ec["rope_parameters"]["rope_theta"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.layers = nn.ModuleList()
        for i in range(self.n_layers):
            p = f"encoder.layers.{i}."
            m = nn.Module()
            for n in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
                setattr(m, n, w.p(p + n + ".weight"))
            for ff in ("feed_forward1", "feed_forward2"):
                for n in ("gate_proj", "up_proj", "down_proj"):
                    setattr(m, f"{ff}_{n}_w", w.p(f"{p}{ff}.{n}.weight"))
                    setattr(m, f"{ff}_{n}_b", w.p(f"{p}{ff}.{n}.bias"))
            for n in ("linear_q", "linear_k", "linear_v", "linear_out"):
                setattr(m, n, w.p(f"{p}self_attn.{n}.weight"))
            m.linear_out_b = w.p(f"{p}self_attn.linear_out.bias")
            m.q_norm, m.k_norm = w.p(f"{p}self_attn.q_norm.weight"), w.p(f"{p}self_attn.k_norm.weight")
            c = p + "conv."
            m.pw1_w, m.pw1_b = w.p(c + "pointwise_conv1.weight"), w.p(c + "pointwise_conv1.bias")
            m.dw_w, m.dw_b = w.p(c + "depthwise_conv.weight"), w.p(c + "depthwise_conv.bias")
            m.pw2_w, m.pw2_b = w.p(c + "pointwise_conv2.weight"), w.p(c + "pointwise_conv2.bias")
            # eval-mode BatchNorm1d (eps 1e-5) folded into a per-channel scale and shift
            scale = w(c + "batch_norm.weight") / torch.sqrt(w(c + "batch_norm.running_var") + 1e-5)
            m.bn_scale = nn.Parameter(scale, requires_grad=False)
            m.bn_shift = nn.Parameter(w(c + "batch_norm.bias") - w(c + "batch_norm.running_mean") * scale,
                                      requires_grad=False)
            self.layers.append(m)
        self.final_norm = w.p("encoder.final_norm.weight")
        self.bridge = w.p(PREFIX + "encoder_bridge.weight")
        self.dec_layers = dc["num_hidden_layers"]
        self.dec_heads = dc["num_attention_heads"]
        self.dec_hd = dc["head_dim"]
        self.dec_eps = dc["rms_norm_eps"]
        self.ck, self.cv, self.ckn = nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        for i in range(self.dec_layers):
            q = f"{PREFIX}layers.{i}.cross_attention."
            self.ck.append(w.p(q + "k_proj.weight"))
            self.cv.append(w.p(q + "v_proj.weight"))
            self.ckn.append(w.p(q + "k_norm.weight"))

    @staticmethod
    def _sub_len(length, k, stride):
        return torch.floor((length + 2 * ((k - 1) // 2) - k) / stride) + 1

    def hidden(self, mel):
        """The encoder's last_hidden_state [1, T, D] and the key mask [1, 1, 1, T]."""
        x = mel.transpose(1, 2)  # [1, F, M]
        length = clip_frames(x)  # [1]
        h = x.unsqueeze(1)  # [1, 1, F, M]
        cur = length
        pad = (self.k - 1) // 2
        for j, kind in enumerate(self.sub_kind):
            wgt, b = self.sub[2 * j], self.sub[2 * j + 1]
            if kind == "full":
                h = F.conv2d(h, wgt, b, stride=self.stride, padding=pad)
                cur = self._sub_len(cur, self.k, self.stride)
            elif kind == "dw":
                h = F.conv2d(h, wgt, b, stride=self.stride, padding=pad, groups=h.shape[1])
                cur = self._sub_len(cur, self.k, self.stride)
            else:
                h = F.conv2d(h, wgt, b)
            tmask = (torch.arange(h.shape[2], dtype=torch.float32)[None, :] < cur[:, None]).float()
            h = h * tmask[:, None, :, None]
            if kind != "dw":
                h = F.silu(h)
        h = h.transpose(1, 2).reshape(1, h.shape[2], -1)
        h = F.linear(h, self.sub_out_w, self.sub_out_b)  # [1, T, D]
        t = h.shape[1]
        valid = (torch.arange(t, dtype=torch.float32)[None, :] < cur[:, None]).float()  # [1, T]
        key_bias = ((1.0 - valid) * NEG)[:, None, None, :]  # [1, 1, 1, T]
        cos, sin = self.cos[None, None], self.sin[None, None]
        for m in self.layers:
            r = h
            y = rms_norm(h, m.norm_feed_forward1, self.eps)
            y = F.linear(F.silu(F.linear(y, m.feed_forward1_gate_proj_w, m.feed_forward1_gate_proj_b))
                         * F.linear(y, m.feed_forward1_up_proj_w, m.feed_forward1_up_proj_b),
                         m.feed_forward1_down_proj_w, m.feed_forward1_down_proj_b)
            h = r + self.ff_scale * y
            r = h
            y = rms_norm(h, m.norm_self_att, self.eps)
            q = rms_norm(F.linear(y, m.linear_q).view(1, t, self.heads, self.hd), m.q_norm, self.eps).transpose(1, 2)
            k = rms_norm(F.linear(y, m.linear_k).view(1, t, self.heads, self.hd), m.k_norm, self.eps).transpose(1, 2)
            v = F.linear(y, m.linear_v).view(1, t, self.heads, self.hd).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            s = torch.matmul(q, k.transpose(2, 3)) * (self.hd ** -0.5) + key_bias
            a = torch.matmul(torch.softmax(s, dim=-1), v).transpose(1, 2).reshape(1, t, -1)
            h = r + F.linear(a, m.linear_out, m.linear_out_b)
            r = h
            y = rms_norm(h, m.norm_conv, self.eps).transpose(1, 2)  # [1, D, T]
            y = F.glu(F.conv1d(y, m.pw1_w, m.pw1_b), dim=1)
            y = y * valid[:, None, :]
            y = F.conv1d(y, m.dw_w, m.dw_b, padding=(m.dw_w.shape[-1] - 1) // 2, groups=y.shape[1])
            y = F.silu(y * m.bn_scale[None, :, None] + m.bn_shift[None, :, None])
            y = F.conv1d(y, m.pw2_w, m.pw2_b).transpose(1, 2)
            h = r + y
            r = h
            y = rms_norm(h, m.norm_feed_forward2, self.eps)
            y = F.linear(F.silu(F.linear(y, m.feed_forward2_gate_proj_w, m.feed_forward2_gate_proj_b))
                         * F.linear(y, m.feed_forward2_up_proj_w, m.feed_forward2_up_proj_b),
                         m.feed_forward2_down_proj_w, m.feed_forward2_down_proj_b)
            h = r + self.ff_scale * y
        return rms_norm(h, self.final_norm, self.eps), key_bias

    def forward(self, mel):
        h, key_bias = self.hidden(mel)
        t = h.shape[1]
        e = F.linear(h, self.bridge)  # [1, T, Ddec]
        kv = []
        for i in range(self.dec_layers):
            k = rms_norm(F.linear(e, self.ck[i]).view(1, t, self.dec_heads, self.dec_hd), self.ckn[i], self.dec_eps)
            v = F.linear(e, self.cv[i]).view(1, t, self.dec_heads, self.dec_hd)
            kv += [k.transpose(1, 2)[0], v.transpose(1, 2)[0]]
        return torch.stack(kv, dim=0), key_bias


class Decoder(nn.Module):
    """(cross K/V, key mask, tokens [1, N] i32, causal mask [1, 1, N, N]) -> logits [1, N, V]."""

    def __init__(self, w, dc, n_tokens):
        super().__init__()
        self.L = dc["num_hidden_layers"]
        self.heads, self.kv_heads, self.hd = dc["num_attention_heads"], dc["num_key_value_heads"], dc["head_dim"]
        self.eps = dc["rms_norm_eps"]
        self.emb = w.p(PREFIX + "embedding.token_embedding.weight")
        self.final_norm = w.p(PREFIX + "final_norm.weight")
        cos, sin = rope_tables(n_tokens, self.hd, dc["rope_parameters"]["rope_theta"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.layers = nn.ModuleList()
        for i in range(self.L):
            p = f"{PREFIX}layers.{i}."
            m = nn.Module()
            for n in ("self_norm", "cross_norm", "ffn_norm"):
                setattr(m, n, w.p(p + n + ".weight"))
            for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
                setattr(m, "s_" + n, w.p(f"{p}self_attention.{n}.weight"))
            for n in ("q_proj", "o_proj", "q_norm"):
                setattr(m, "c_" + n, w.p(f"{p}cross_attention.{n}.weight"))
            for n in ("gate_proj", "up_proj", "down_proj"):
                setattr(m, n, w.p(f"{p}ffn.{n}.weight"))
            self.layers.append(m)

    def forward(self, cross_kv, key_bias, tokens, causal):
        n = tokens.shape[1]
        h = F.embedding(tokens.long(), self.emb)  # [1, N, D]
        cos, sin = self.cos[None, None, :n], self.sin[None, None, :n]
        rep = self.heads // self.kv_heads
        for i, m in enumerate(self.layers):
            r = h
            y = rms_norm(h, m.self_norm, self.eps)
            q = rms_norm(F.linear(y, m.s_q_proj).view(1, n, self.heads, self.hd), m.s_q_norm, self.eps).transpose(1, 2)
            k = rms_norm(F.linear(y, m.s_k_proj).view(1, n, self.kv_heads, self.hd), m.s_k_norm,
                         self.eps).transpose(1, 2)
            v = F.linear(y, m.s_v_proj).view(1, n, self.kv_heads, self.hd).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            k = k[:, :, None].expand(1, self.kv_heads, rep, n, self.hd).reshape(1, self.heads, n, self.hd)
            v = v[:, :, None].expand(1, self.kv_heads, rep, n, self.hd).reshape(1, self.heads, n, self.hd)
            s = torch.matmul(q, k.transpose(2, 3)) * (self.hd ** -0.5) + causal
            a = torch.matmul(torch.softmax(s, dim=-1), v).transpose(1, 2).reshape(1, n, -1)
            h = r + F.linear(a, m.s_o_proj)
            r = h
            y = rms_norm(h, m.cross_norm, self.eps)
            q = rms_norm(F.linear(y, m.c_q_proj).view(1, n, self.heads, self.hd), m.c_q_norm, self.eps).transpose(1, 2)
            ck, cv = cross_kv[2 * i][None], cross_kv[2 * i + 1][None]
            s = torch.matmul(q, ck.transpose(2, 3)) * (self.hd ** -0.5) + key_bias
            a = torch.matmul(torch.softmax(s, dim=-1), cv).transpose(1, 2).reshape(1, n, -1)
            h = r + F.linear(a, m.c_o_proj)
            r = h
            y = rms_norm(h, m.ffn_norm, self.eps)
            h = r + F.linear(F.silu(F.linear(y, m.gate_proj)) * F.linear(y, m.up_proj), m.down_proj)
        h = rms_norm(h, self.final_norm, self.eps)
        return F.linear(h, self.emb)


def check_config(cfg, fe, keys):
    """Reasons this export would read the checkpoint wrong (empty = supported)."""
    why = []
    ec, dc = cfg.get("encoder_config") or {}, cfg.get("decoder_config") or {}
    if ec.get("subsampler_hidden_act", "silu") != "silu":  # the transformers config's field (default silu)
        why.append(f"encoder_config.subsampler_hidden_act = {ec.get('subsampler_hidden_act')!r}, this export reads "
                   "'silu'")
    want_e = {"qk_norm": True, "hidden_act": "silu", "attention_bias": False,
              "attention_output_bias": True, "mlp_bias": True, "convolution_bias": True,
              "subsampling_factor": 8, "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2}
    for k, v in want_e.items():
        if ec.get(k) != v:
            why.append(f"encoder_config.{k} = {ec.get(k)!r}, this export reads {v!r}")
    if (ec.get("rope_parameters") or {}).get("rope_type") != "default":
        why.append("encoder rope_type is not 'default'")
    want_d = {"hidden_act": "silu", "attention_bias": False, "mlp_bias": False}
    for k, v in want_d.items():
        if dc.get(k) != v:
            why.append(f"decoder_config.{k} = {dc.get(k)!r}, this export reads {v!r}")
    if (dc.get("rope_parameters") or {}).get("rope_type") != "default" or \
            (dc.get("rope_parameters") or {}).get("partial_rotary_factor", 1.0) != 1.0:
        why.append("decoder rope is not the default full-width rope")
    if dc.get("layer_types") and any(t != "full_attention" for t in dc["layer_types"]):
        why.append("decoder has sliding-window layers")
    if not cfg.get("tie_word_embeddings", True) or "proj_out.weight" in keys:
        why.append("the output projection is not tied to the token embedding")
    if ec.get("num_mel_bins") != FRONT_END["feature_size"]:
        why.append(f"encoder num_mel_bins {ec.get('num_mel_bins')}, the runtime's front end here makes 128")
    if ec.get("hidden_size", 0) % max(ec.get("num_attention_heads", 1), 1):
        why.append("encoder hidden_size is not a multiple of its heads")
    if ec.get("num_key_value_heads", ec.get("num_attention_heads")) != ec.get("num_attention_heads"):
        why.append("encoder self-attention is grouped-query (the checkpoint form read here has full K/V)")
    for k, v in (fe or {}).items():
        if k in FRONT_END and abs(float(v) - FRONT_END[k]) > 1e-6:
            why.append(f"feature extractor {k}={v!r}, the front end here is {FRONT_END[k]}")
    if fe is None:
        why.append("no feature extractor settings (processor_config.json)")
    for name in ("encoder.pre_encode.conv.0.weight", PREFIX + "encoder_bridge.weight",
                 PREFIX + "embedding.token_embedding.weight", "encoder.final_norm.weight"):
        if name not in keys:
            why.append(f"model.safetensors has no {name} (not the checkpoint layout this export reads)")
    return why


def processor_config(snapshot):
    p = os.path.join(snapshot, "processor_config.json")
    return json.load(open(p)) if os.path.exists(p) else None


def prompt_ids(snapshot, pc, language, mode="verbatim"):
    """The decoder prompt of CohereAsrV2Processor.apply_transcription_request: the word-start token, then the chat
    template's '<|startofcontext|><|startoftranscript|><|pnc|><|{mode}|><|{language}|>' (processor_config.json's
    prompt_template lists the same tokens), each one token of tokenizer.json."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(snapshot, "tokenizer.json"))
    template = (pc or {}).get("prompt_template") or \
        ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>"]
    if language == "auto":  # the model detects the language: processor_config.json's prompt_slots.language.auto
        language = (((pc or {}).get("prompt_slots") or {}).get("language") or {}).get("auto") or "unklang"
    names = [t.replace("{transcript_mode}", mode).replace("{language}", language) for t in template]
    ids = [tok.token_to_id(n) for n in names]
    if any(i is None for i in ids):
        raise ValueError(f"tokenizer.json lacks a prompt token: {dict(zip(names, ids))}")
    return names, ids


def slaney_mel_filters(n_mels, n_fft, sr):
    """transformers' mel_filter_bank(norm='slaney', mel_scale='slaney') as [n_mels, n_fft // 2 + 1]."""
    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        m = f / (200.0 / 3)
        logstep = np.log(6.4) / 27.0
        return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / logstep, m)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        logstep = np.log(6.4) / 27.0
        return np.where(m >= 15.0, 1000.0 * np.exp(logstep * (m - 15.0)), m * (200.0 / 3))
    fft_f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    hz = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2), n_mels + 2))
    diff = np.diff(hz)
    slopes = hz[None, :] - fft_f[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0, np.minimum(down, up)) * (2.0 / (hz[2:n_mels + 2] - hz[:n_mels]))[None, :]
    return fb.T.astype(np.float32)


def features(x, n_frames):
    """CohereAsrFeatureExtractor's normalized log-mel without dither, padded with zeros to n_frames, mel-major
    [1, 128, n_frames] (for the export's own checks on a real clip; the runtime computes its own)."""
    fe = FRONT_END
    x = torch.from_numpy(np.asarray(x, np.float32))
    n = x.shape[0]
    x = torch.cat([x[:1], x[1:] - fe["preemphasis"] * x[:-1]])
    win = torch.hann_window(fe["win_length"], periodic=False)
    spec = torch.stft(x, fe["n_fft"], hop_length=fe["hop_length"], win_length=fe["win_length"], window=win,
                      return_complex=True, pad_mode="constant")
    power = spec.abs().pow(2)
    mel = torch.from_numpy(slaney_mel_filters(fe["feature_size"], fe["n_fft"], fe["sampling_rate"])) @ power
    mel = torch.log(mel + LOG_ZERO_GUARD)  # [M, frames]
    valid = min(n // fe["hop_length"], n_frames)
    m = mel[:, :valid]
    mean = m.mean(dim=1, keepdim=True)
    std = m.std(dim=1, keepdim=True)
    out = torch.zeros(fe["feature_size"], n_frames)
    out[:, :valid] = (m - mean) / (std + 1e-5)
    return out[None]


def greedy(step, prompt, n_tokens, eos):
    """LiteRT-LM v0.19.0 StatelessDecoder's loop: the prompt at the start of an N-slot buffer, then argmax at the
    current position until eos or the buffer ends."""
    ids = np.zeros((1, n_tokens), np.int32)
    ids[0, :len(prompt)] = prompt
    out = []
    for i in range(len(prompt) - 1, n_tokens - 1):
        logits = step(ids)
        t = int(np.argmax(logits[0, i]))
        if t == eos:
            break
        out.append(t)
        ids[0, i + 1] = t
    return out


def causal_mask(n):
    m = np.full((1, 1, n, n), -0.7 * np.finfo(np.float32).max, np.float32)
    m[0, 0][np.tril_indices(n)] = 0.0
    return m


def load_clip(path):
    """A clip written by asr/smoke.py --save-clip: float32 samples (.npy) and OUT.npy.json (id, sample rate,
    transcript)."""
    meta = json.load(open(path + ".json"))
    return meta["id"], np.load(path), meta["sample_rate"], meta.get("reference", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("snapshot")
    ap.add_argument("work_dir")
    ap.add_argument("--input-sec", type=float, default=30.0)
    ap.add_argument("--decode-tokens", type=int, default=192, help="N: the token buffer, prompt included")
    ap.add_argument("--recipe", choices=("int8", "fp32"), default="int8")
    ap.add_argument("--language", default="en", help="the decoder prompt's language token (the runtime's Whisper "
                    "session reads the prompt from the metadata); auto = <|unklang|>, the model detects the language")
    ap.add_argument("--clip-npy", help="the clip that drives the checks (asr/smoke.py --save-clip: the gate's first "
                    "LibriSpeech clip); without it the checks run on random features")
    ap.add_argument("--parity", help="an .npz from transformers main: input_features, enc, ids, logits")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.work_dir, exist_ok=True)
    rec = {"snapshot": a.snapshot, "input_sec": a.input_sec, "decode_tokens": a.decode_tokens, "recipe": a.recipe,
           "language": a.language, "checks": {}}
    t0 = time.time()

    def finish(code):
        rec["total_s"] = round(time.time() - t0, 1)
        json.dump(rec, open(os.path.join(a.work_dir, "export.json"), "w"), indent=1)
        return code

    cfg = json.load(open(os.path.join(a.snapshot, "config.json")))
    pc = processor_config(a.snapshot)
    fe = (pc or {}).get("feature_extractor")
    w = Weights(a.snapshot)
    why = check_config(cfg, fe, w.keys)
    try:
        names, prompt = prompt_ids(a.snapshot, pc, a.language)
    except ValueError as e:
        why.append(str(e))
    if why:
        rec["unsupported"] = why
        print("UNSUPPORTED: " + "; ".join(why), file=sys.stderr)
        return finish(2)
    ec, dc = cfg["encoder_config"], cfg["decoder_config"]
    eos = cfg.get("eos_token_id", dc.get("eos_token_id"))
    n_frames = round(a.input_sec * MEL_FRAMES_PER_SECOND)
    N = a.decode_tokens
    rec["front_end"] = {"processor_config": {k: fe.get(k) for k in FRONT_END}}
    rec["prompt"] = {"tokens": names, "ids": prompt}

    enc_m = Encoder(w, ec, dc, n_frames).eval()
    dec_m = Decoder(w, dc, N).eval()
    T = enc_m.t_enc
    rec["shapes"] = {"mel": [1, ec["num_mel_bins"], n_frames], "cross_kv": [2 * dc["num_hidden_layers"],
                     dc["num_attention_heads"], T, dc["head_dim"]], "key_mask": [1, 1, 1, T], "tokens": [1, N],
                     "causal_mask": [1, 1, N, N], "logits": [1, N, dc["vocab_size"]]}
    ok = True

    if a.parity:
        z = np.load(a.parity)
        feats_p = torch.from_numpy(z["input_features"]).transpose(1, 2)  # [1, M, frames]
        pad = n_frames - feats_p.shape[2]
        feats_p = F.pad(feats_p, (0, pad)) if pad > 0 else feats_p[:, :, :n_frames]
        with torch.no_grad():
            h, _ = enc_m.hidden(feats_p)
            t_ref = int(z["enc_mask"][0].sum())  # the reference's valid encoder frames
            enc_d = float((h[0, :t_ref] - torch.from_numpy(z["enc"][0, :t_ref])).abs().max())
            kv, kb = enc_m(feats_p)
            ids = torch.from_numpy(z["ids"].astype(np.int32))[None]
            n = ids.shape[1]
            lg = Decoder(w, dc, n).eval()(kv, kb, ids, torch.from_numpy(causal_mask(n)))
            lg_d = float((lg[0] - torch.from_numpy(z["logits"][0])).abs().max())
            arg_eq = bool((lg[0].argmax(-1) == torch.from_numpy(z["logits"][0]).argmax(-1)).all())
        rec["checks"]["parity_encoder_maxabs"] = enc_d
        rec["checks"]["parity_logits_maxabs"] = lg_d
        rec["checks"]["parity_argmax_equal"] = arg_eq
        print(f"parity vs transformers: encoder max |d| {enc_d:.2e}, logits max |d| {lg_d:.2e}, argmax "
              f"{'equal' if arg_eq else 'DIFFER'}", flush=True)
        ok = ok and arg_eq

    if a.clip_npy:
        cid, x, sr, ref_text = load_clip(a.clip_npy)
        if sr != FRONT_END["sampling_rate"]:
            raise SystemExit(f"clip sample rate {sr}")
        feats = features(x, n_frames)
        rec["check_clip"] = {"id": cid, "seconds": round(len(x) / sr, 3), "reference": ref_text}
    else:
        feats = torch.randn(1, ec["num_mel_bins"], n_frames, generator=torch.Generator().manual_seed(0))
    cm = causal_mask(N)
    with torch.no_grad():
        kv, kb = enc_m(feats)

        def step_torch(ids):
            with torch.no_grad():
                return dec_m(kv, kb, torch.from_numpy(ids), torch.from_numpy(cm)).numpy()
        tok_p = greedy(step_torch, prompt, N, eos)
    rec["checks"]["torch_tokens"] = tok_p
    print(f"torch: cross K/V {list(kv.shape)}, {len(tok_p)} tokens on the check clip", flush=True)

    import litert_torch
    from litert_torch.generative.export_hf.core.export_lib import quantize_model
    conv = litert_torch.signature("encode", enc_m, (feats,))
    conv = conv.signature("decode", dec_m, (kv, kb, torch.zeros(1, N, dtype=torch.int32), torch.from_numpy(cm)))
    t1 = time.time()
    edge = conv.convert()
    fp32_path = os.path.join(a.work_dir, "asr_model_fp32.tflite")
    edge.export(fp32_path)
    rec["convert_s"] = round(time.time() - t1, 1)
    out_path = fp32_path
    if a.recipe == "int8":
        t2 = time.time()
        q = quantize_model(fp32_path, "dynamic_wi8_afp32")
        out_path = os.path.join(a.work_dir, "asr_model_int8.tflite")
        os.replace(q, out_path)
        rec["quantize_s"] = round(time.time() - t2, 1)
    rec["tflite"] = {"fp32": fp32_path, "out": out_path, "bytes": os.path.getsize(out_path)}
    print(f"wrote {out_path} ({os.path.getsize(out_path)} bytes)", flush=True)

    from ai_edge_litert.interpreter import Interpreter
    for tag, path in (("fp32", fp32_path), (a.recipe, out_path)):
        it = Interpreter(model_path=path, num_threads=a.threads)
        sigs = {k: {"in": {n: d["shape"].tolist() for n, d in it.get_signature_runner(k).get_input_details().items()},
                    "out": {n: d["shape"].tolist() for n, d in it.get_signature_runner(k).get_output_details().items()}}
                for k in it.get_signature_list()}
        rec.setdefault("signatures", {})[tag] = sigs
        er, dr = it.get_signature_runner("encode"), it.get_signature_runner("decode")
        e = er(args_0=feats.numpy())
        kv_t, kb_t = e["output_0"], e["output_1"]
        kv_d = float(np.abs(kv_t - kv.numpy()).max())
        kb_eq = bool(np.array_equal(kb_t, kb.numpy()))

        def step_tfl(ids, _dr=dr, _kv=kv_t, _kb=kb_t):
            return _dr(args_0=_kv, args_1=_kb, args_2=ids, args_3=cm)["output_0"]
        tok_t = greedy(step_tfl, prompt, N, eos)
        rec["checks"][f"{tag}_cross_kv_maxabs"] = kv_d
        rec["checks"][f"{tag}_key_mask_equal"] = kb_eq
        rec["checks"][f"{tag}_tokens"] = tok_t
        rec["checks"][f"{tag}_tokens_equal_torch"] = tok_t == tok_p
        print(f"{tag}: cross K/V max |d| {kv_d:.2e}, key mask {'equal' if kb_eq else 'DIFFERS'}, greedy tokens "
              f"{'equal' if tok_t == tok_p else 'DIFFER'} ({len(tok_t)} vs {len(tok_p)})", flush=True)
        if tag == "fp32":
            ok = ok and kb_eq and tok_t == tok_p and kv_d < 1e-2
        if set(sigs) != {"encode", "decode"}:
            ok = False
    if a.clip_npy and not tok_p:
        ok = False  # a real clip with no tokens: the graphs are wrong somewhere

    meta = {"asr_model_type": {"whisper": {}},
            "sample_rate_hz": FRONT_END["sampling_rate"],
            "input_milliseconds": round(a.input_sec * 1000),
            "log_mel_spectrogram_config": {"n_fft": FRONT_END["n_fft"], "n_mels": FRONT_END["feature_size"],
                                           "n_frames": n_frames, "hop_length": FRONT_END["hop_length"],
                                           "preemphasis": FRONT_END["preemphasis"], "mel_floor": LOG_ZERO_GUARD,
                                           "slaney_mel": True, "power_spectrum": True,
                                           "norm_type": "NORM_TYPE_NONE"},
            "decode_start_token_ids": prompt,
            "decode_stop_token_id": eos,
            "vocab_size": dc["vocab_size"]}
    json.dump(meta, open(os.path.join(a.work_dir, "speech2text_metadata.json"), "w"), indent=1)
    rec["speech2text_metadata"] = meta
    rec["ok"] = bool(ok)
    print(f"export {'OK' if ok else 'CHECK FAILED'} in {round(time.time() - t0, 1)} s", flush=True)
    return finish(0 if ok else 1)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 — exit 3 = the export raised (1 is a failed check, 2 unsupported)
        import traceback
        traceback.print_exc()
        sys.exit(3)
