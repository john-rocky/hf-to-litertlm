"""klm_ext.py - a static KLM writer for litert-torch: a LiteRT-LM decoder graph with signatures prefill_<T> and
decode, written from the author's modeling_klm.py (MinimaLabs/KLM-1.6-Chat, blob 914453dc, Apache-2.0) in plain
TFLite ops. The layout follows kimi_linear_48b_a3b_work/tools/kimi_ext.py (its chunked delta rule, its graph
contract); KLM's Gated DeltaNet-2 is the general case of Kimi Delta Attention.

Graph contract (the LiteRT-LM executor's, as kimi_ext.py):
  inputs   tokens int32 [1, T], input_pos int32 [T], mask float32 [1, 1, T, C] (0 = attend, very negative elsewhere),
           kv_cache_* (below). Outputs: kv_cache_* (same names); decode also logits float32 [1, 1, V].
  states   attention layer L (L % 4 == 3): kv_cache_k_L / kv_cache_v_L float32 [1, 4, C, 64] (keys after QK-norm and
             RoPE; values after the value residual mix), written at input_pos[0] by DYNAMIC_UPDATE_SLICE;
           Gated DeltaNet-2 layer L: kv_cache_c_L float32 [1, 3, 1536] (the last 3 inputs of the q | k | v short
             convolutions, time-major) and kv_cache_r_L float32 [1, 4, 128, 128] (the state S[h, k, v]);
           kv_cache_h float32 [1, 1, 2]: the last two token ids (previous-but-one, previous) for the n-gram memory,
             0 where there is none (as the author's F.pad).
  pads     prefill rows past the real ids: the executor writes the pad id (0, <pad>) into tokens and 0 into
           input_pos. A row is real when input_pos[i] == input_pos[0] + i (the ids are not read, so a real <pad>
           id stays real). Pads get g = 0, an erase gate 0 and a write gate 0 (the state passes through), and the
           conv and n-gram states are taken at the last real row.

What the graph leaves out of the author's model, on purpose: the document resets after <eos> inside one sequence
(the attention mask, the delta-rule state, the conv taps). A chat never holds <eos> inside the context: the turns
end with <|im_end|> and generation stops at <eos>. The n-gram memory's reset after <eos> is kept (it is per token).

Layers (modeling_klm.py names):
  embed + NgramMemory   the token row and the n-gram row (bigram / trigram ids looked up in the sorted key banks
                        by a fixed-step binary search: GATHER, LESS, SELECT; the trigram keys exceed int32 and are
                        searched as (key // V, key % V) pairs, the same order)
  AttnRes               every mixer and FFN input, and the readout, is a softmax mix over the sources so far
                        (embed, n-gram, each block's mixer + FFN output) weighted by query . rmsnorm(source); the
                        FFN mix also sees the block's own mixer output
  Attention             GQA 8 / 4 heads of 64, per-head QK RMSNorm, RoPE with YaRN frequencies and the YaRN scale on
                        cos / sin, a value residual mix with the first attention layer's values, a sigmoid output gate
  GatedDeltaNet2        q / k / v short convs (4 taps) + SiLU, l2norm(q, k), q * 128^-0.5; log decay
                        g = max(-exp(A_log) * softplus(f(x) + dt_bias), decay_floor) per channel; erase gate
                        b = sigmoid(b_proj(x)) and write gate w = sigmoid(w_proj(x)) per channel;
                        S <- (I - k (b*k)^T) diag(exp g) S + k (w*v)^T, o = q^T S; the prefill computes it chunked
                        (chunk 16, kimi_ext.kda_chunked with the erase vector b*k on the row side and the write w*v),
                        the decode the exact step; then rmsnorm(o) * weight * sigmoid(g_proj(x)) -> o_proj
  SwiGLU, final RMSNorm, logits = x @ embed^T (tied)
"""
import math
import os

from litert_torch.generative.custom_ops import dynamic_update_slice as tfl_dus
import torch
from torch import nn
import torch.nn.functional as F

PAD_ID = 0
CHUNK = int(os.environ.get("KLM_CHUNK", "16"))
CONV = 4


def _tri(c, strict):
  return [[1.0 if (j < i if strict else j <= i) else 0.0 for j in range(c)] for i in range(c)]


def _doubling_mask(c, s):
  return [[1.0 if (i // (2 * s) == j // (2 * s) and (i // s) % 2 == 1 and (j // s) % 2 == 0) else 0.0
           for j in range(c)] for i in range(c)]


class Consts(nn.Module):
  """Small constants as buffers (python lists, never iota / eye ops)."""

  def __init__(self, prefill_lens, c):
    super().__init__()
    self.c = c
    self.register_buffer("tril_incl", torch.tensor(_tri(c, False)), persistent=False)
    self.register_buffer("tril_strict", torch.tensor(_tri(c, True)), persistent=False)
    self.register_buffer("eye", torch.tensor([[1.0 if i == j else 0.0 for j in range(c)] for i in range(c)]),
                         persistent=False)
    self.levels = []
    s = 1
    while s < c:
      self.register_buffer(f"dbl_{s}", torch.tensor(_doubling_mask(c, s)), persistent=False)
      self.levels.append(s)
      s *= 2
    self.register_buffer("r3", torch.tensor([0.0, 1.0, 2.0]), persistent=False)
    self.register_buffer("r2", torch.tensor([0.0, 1.0]), persistent=False)
    for t in prefill_lens:
      self.register_buffer(f"ar_{t}", torch.tensor(list(range(t)), dtype=torch.int32), persistent=False)
      self.register_buffer(f"p_{t}", torch.tensor([float(i) for i in range(t + 3)]), persistent=False)
      self.register_buffer(f"q_{t}", torch.tensor([float(i) for i in range(t + 2)]), persistent=False)


def rms(x, eps):
  return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)


class RMSNorm(nn.Module):

  def __init__(self, dim, eps):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(dim), requires_grad=False)
    self.eps = eps

  def forward(self, x):
    return rms(x, self.eps) * self.weight


def _lin(i, o, bias=False):
  m = nn.Linear(i, o, bias=bias)
  m.requires_grad_(False)
  return m


# ----------------------------------------------------------------------------------------------------- n-gram
def search_sorted_left(keys, q, steps):
  """First index p with keys[p] >= q (keys sorted, int32 [N]; q int32 [1, T]) by `steps` halvings."""
  n = keys.shape[0]
  lo = torch.zeros_like(q)
  hi = torch.zeros_like(q) + n
  for _ in range(steps):
    mid = torch.div(lo + hi, 2, rounding_mode="floor")
    k = torch.index_select(keys, 0, torch.clamp(mid, max=n - 1).reshape(-1)).reshape(q.shape)
    right = torch.logical_and(k < q, lo < hi)  # a converged search stays at N
    lo = torch.where(right, mid + 1, lo)
    hi = torch.where(right, hi, mid)
  return lo


def search_sorted_left_pair(hi_keys, lo_keys, qh, ql, steps):
  """The same over (hi, lo) pairs in lexicographic order."""
  n = hi_keys.shape[0]
  lo = torch.zeros_like(qh)
  hi = torch.zeros_like(qh) + n
  for _ in range(steps):
    mid = torch.div(lo + hi, 2, rounding_mode="floor")
    idx = torch.clamp(mid, max=n - 1).reshape(-1)
    kh = torch.index_select(hi_keys, 0, idx).reshape(qh.shape)
    kl = torch.index_select(lo_keys, 0, idx).reshape(qh.shape)
    right = torch.logical_and(torch.logical_or(kh < qh, torch.logical_and(kh == qh, kl < ql)), lo < hi)
    lo = torch.where(right, mid + 1, lo)
    hi = torch.where(right, hi, mid)
  return lo


class NgramMemory(nn.Module):

  def __init__(self, cfg):
    super().__init__()
    self.v = cfg["vocab_size"]
    self.eos = cfg["eos_token_id"]
    nb, nt, d, hs = cfg["n_bigrams"], cfg["n_trigrams"], cfg["ngram_dim"], cfg["hidden_size"]
    self.register_buffer("bigram_keys", torch.zeros(nb, dtype=torch.int32), persistent=False)
    self.register_buffer("trigram_hi", torch.zeros(nt, dtype=torch.int32), persistent=False)
    self.register_buffer("trigram_lo", torch.zeros(nt, dtype=torch.int32), persistent=False)
    self.bigram = nn.Embedding(nb + 1, d)
    self.trigram = nn.Embedding(nt + 1, d)
    self.bigram.requires_grad_(False)
    self.trigram.requires_grad_(False)
    self.bigram_proj, self.trigram_proj = _lin(d, hs), _lin(d, hs)
    self.steps_b = math.ceil(math.log2(nb + 1))
    self.steps_t = math.ceil(math.log2(nt + 1))

  def forward(self, tokens, prev2, prev1):
    """tokens, prev2, prev1 int32 [1, T]: the token, the one before it, the one before that (0 = none)."""
    reset = prev1 == self.eos
    zero = torch.zeros_like(prev1)
    p1 = torch.where(reset, zero, prev1)
    p2 = torch.where(torch.logical_or(reset, prev2 == self.eos), zero, prev2)
    bq = p1 * self.v + tokens
    nb = self.bigram_keys.shape[0]
    pb = torch.clamp(search_sorted_left(self.bigram_keys, bq, self.steps_b), max=nb - 1)
    hit_b = torch.index_select(self.bigram_keys, 0, pb.reshape(-1)).reshape(bq.shape) == bq
    rb = torch.where(hit_b, pb + 1, zero)
    th = p2 * self.v + p1
    nt = self.trigram_hi.shape[0]
    pt = torch.clamp(search_sorted_left_pair(self.trigram_hi, self.trigram_lo, th, tokens, self.steps_t), max=nt - 1)
    hit_t = torch.logical_and(
        torch.index_select(self.trigram_hi, 0, pt.reshape(-1)).reshape(th.shape) == th,
        torch.index_select(self.trigram_lo, 0, pt.reshape(-1)).reshape(th.shape) == tokens)
    rt = torch.where(hit_t, pt + 1, zero)
    return self.bigram_proj(self.bigram(rb)) + self.trigram_proj(self.trigram(rt))


# --------------------------------------------------------------------------------------------- Gated DeltaNet-2
def l2norm(x, eps=1e-6):
  return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gdn2_step(q, k, v, g, c, s):
  """q, k, v, g, c [1, H, 1, D] (c = erase gate * k, v = write gate * v); s [1, H, Dk, Dv] -> o, s'."""
  s = s * torch.exp(g).transpose(2, 3)
  delta = v - torch.matmul(c, s)
  s = s + torch.matmul(k.transpose(2, 3), delta)
  return torch.matmul(q, s), s


def gdn2_chunked(q, k, v, g, c, s, consts):
  """kimi_ext.kda_chunked with the erase vector c (= b * k) on the row side of the intra-chunk matrix and the write
  value v (= w * v): with D the in-chunk decay, delta = (I + A)^-1 (V - (C * gamma) S0), A_ij = sum_d c_i k_j
  exp(G_i - G_j) (j < i); o_i = (q_i * gamma_i) S0 + sum_{j <= i} (q_i . k_j exp(G_i - G_j)) delta_j;
  S_end = gamma_last S0 + sum_j k_j exp(G_last - G_j) delta_j^T. q, k, v, g, c [1, H, T, D]; T % chunk == 0."""
  cc = consts.c
  _, h, t, d = q.shape
  n = t // cc
  m = n * h

  def chunks(x):
    return x.reshape(h, n, cc, d).transpose(0, 1).reshape(1, m, cc, d)

  qc, kc, vc, gc, ec = chunks(q), chunks(k), chunks(v), chunks(g), chunks(c)
  big_g = F.linear(gc.transpose(2, 3), consts.tril_incl).transpose(2, 3)  # cumulative log decay, <= 0
  gam = torch.exp(big_g)
  g0, k0, q0, e0 = big_g.reshape(m, cc, d), kc.reshape(m, cc, d), qc.reshape(m, cc, d), ec.reshape(m, cc, d)
  diff = g0.unsqueeze(2) - g0.unsqueeze(1)  # [m, i, j, d] = G_i - G_j
  dec = torch.exp(torch.neg(F.relu(torch.neg(diff))))  # exp(min(G_i - G_j, 0))
  a = (e0.unsqueeze(2) * k0.unsqueeze(1) * dec).sum(-1) * consts.tril_strict  # [m, c, c]
  bm = (q0.unsqueeze(2) * k0.unsqueeze(1) * dec).sum(-1) * consts.tril_incl
  nmat = torch.neg(a)
  x = consts.eye + getattr(consts, "dbl_1") * nmat
  for lvl in consts.levels[1:]:
    x = x + getattr(consts, f"dbl_{lvl}") * torch.matmul(x, torch.matmul(nmat, x))
  ub = torch.matmul(x, vc.reshape(m, cc, d)).reshape(1, m, cc, d)
  wk = torch.matmul(x, (ec * gam).reshape(m, cc, d)).reshape(1, m, cc, d)
  bm = bm.reshape(1, m, cc, cc)
  qg = qc * gam
  g_last = big_g[:, :, cc - 1:cc, :]
  kd = (kc * torch.exp(g_last - big_g)).transpose(2, 3)  # [1, m, d, c]
  d_last = torch.exp(g_last).transpose(2, 3)  # [1, m, d, 1]
  outs = []
  for i in range(n):
    sl = slice(i * h, (i + 1) * h)
    u = ub[:, sl] - torch.matmul(wk[:, sl], s)
    outs.append(torch.matmul(qg[:, sl], s) + torch.matmul(bm[:, sl], u))
    s = s * d_last[:, sl] + torch.matmul(kd[:, sl], u)
  return torch.cat(outs, dim=2), s


class GatedDeltaNet2(nn.Module):

  def __init__(self, cfg):
    super().__init__()
    dim, self.h, self.d = cfg["hidden_size"], cfg["gdn_heads"], cfg["gdn_head_dim"]
    inner = self.h * self.d
    self.inner = inner
    self.floor = cfg["decay_floor"]
    self.q_proj, self.k_proj, self.v_proj = _lin(dim, inner), _lin(dim, inner), _lin(dim, inner)
    self.conv_w = nn.Parameter(torch.zeros(CONV, 3 * inner), requires_grad=False)  # tap j x input t - 3 + j
    self.f_a, self.f_b = _lin(dim, self.d), _lin(self.d, inner)
    self.dt_bias = nn.Parameter(torch.zeros(inner), requires_grad=False)
    self.a_log = nn.Parameter(torch.zeros(inner), requires_grad=False)  # A_log[h] repeated over head h's channels
    self.log_ceiling = math.log(-cfg["decay_floor"])
    self.b_proj, self.w_proj = _lin(dim, inner), _lin(dim, inner)
    self.g_a, self.g_b = _lin(dim, self.d), _lin(self.d, inner, bias=True)
    self.o_norm_weight = nn.Parameter(torch.ones(self.d), requires_grad=False)
    self.o_eps = cfg["gdn_norm_eps"]
    self.o_proj = _lin(inner, dim)

  def _heads(self, x, t):
    return x.reshape(1, t, self.h, self.d).transpose(1, 2)

  def log_decay(self, s):
    """The author's GatedDeltaNet2.log_decay in log space: g = -exp(min(A_log + log softplus(s), log 20)).
    log softplus(s) = log(log1p(e^s)); there is no LOG1P op, so for s < -4 (x = e^s < 0.019) it is the series
    s - x / 2 + 5 x^2 / 24 (next term x^3 / 8 < 1e-6), else log(relu(s) + log(1 + e^-|s|))."""
    x = torch.exp(torch.clamp(s, max=-4.0))
    small = s - 0.5 * x + (5.0 / 24.0) * x * x
    sc = torch.clamp(s, min=-4.0)
    large = torch.log(F.relu(sc) + torch.log(1.0 + torch.exp(torch.neg(torch.abs(sc)))))
    log_act = torch.where(s < -4.0, small, large)
    return torch.neg(torch.exp(torch.clamp(self.a_log + log_act, max=self.log_ceiling)))

  def forward(self, x, conv_state, rec_state, consts, valid=None, n_valid=None):
    t = x.shape[1]
    qkv = torch.cat([self.q_proj(x), self.k_proj(x), self.v_proj(x)], dim=-1)
    xc = torch.cat([conv_state, qkv], dim=1)  # [1, 3 + T, 3I]
    w = self.conv_w
    conv = F.silu((xc[:, 0:t] * w[0] + xc[:, 1:t + 1] * w[1]) + (xc[:, 2:t + 2] * w[2] + xc[:, 3:t + 3] * w[3]))
    if valid is None:
      new_conv = xc[:, 1:4]
    else:
      tgt = n_valid.reshape(1, 1, 1, 1) + consts.r3.reshape(1, 1, 3, 1)
      sel = (getattr(consts, f"p_{t}").reshape(1, 1, 1, t + 3) == tgt).to(torch.float32)
      new_conv = torch.matmul(sel, xc.reshape(1, 1, t + 3, 3 * self.inner)).reshape(1, 3, 3 * self.inner)
    q, k, v = conv[..., :self.inner], conv[..., self.inner:2 * self.inner], conv[..., 2 * self.inner:]
    q = l2norm(self._heads(q, t)) * (self.d ** -0.5)
    k = l2norm(self._heads(k, t))
    v = self._heads(v, t)
    g = self._heads(self.log_decay(self.f_b(self.f_a(x)) + self.dt_bias), t)
    b = self._heads(torch.sigmoid(self.b_proj(x)), t)
    wg = self._heads(torch.sigmoid(self.w_proj(x)), t)
    if valid is None:
      o, s = gdn2_step(q, k, wg * v, g, b * k, rec_state)
    else:
      vm = valid.reshape(1, 1, t, 1)
      o, s = gdn2_chunked(q, k, wg * v * vm, g * vm, b * k * vm, rec_state, consts)
    gate = self._heads(self.g_b(self.g_a(x)), t)
    o = rms(o, self.o_eps) * self.o_norm_weight * torch.sigmoid(gate)
    return self.o_proj(o.transpose(1, 2).reshape(1, t, self.inner)), new_conv, s


# --------------------------------------------------------------------------------------------------- attention
def yarn(head_dim, theta, factor, original, beta_fast=32, beta_slow=1):
  freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
  if factor == 1.0:
    return freqs, 1.0
  turns = lambda r: head_dim * math.log(original / (r * 2 * math.pi)) / (2 * math.log(theta))  # noqa: E731
  low, high = max(math.floor(turns(beta_fast)), 0), min(math.ceil(turns(beta_slow)), head_dim - 1)
  ramp = ((torch.arange(head_dim // 2).float() - low) / max(high - low, 1e-3)).clamp(0, 1)
  return freqs / factor * ramp + freqs * (1 - ramp), 0.1 * math.log(factor) + 1.0


class Attention(nn.Module):

  def __init__(self, cfg):
    super().__init__()
    dim = cfg["hidden_size"]
    self.nh, self.kvh = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    self.hd = dim // self.nh
    self.grp = self.nh // self.kvh
    self.q_proj, self.k_proj, self.v_proj = (_lin(dim, self.nh * self.hd), _lin(dim, self.kvh * self.hd),
                                             _lin(dim, self.kvh * self.hd))
    self.gate_proj, self.o_proj = _lin(dim, dim), _lin(dim, dim)
    self.q_norm, self.k_norm = RMSNorm(self.hd, cfg["rms_norm_eps"]), RMSNorm(self.hd, cfg["rms_norm_eps"])
    self.value_mix = nn.Parameter(torch.tensor([0.5, 0.5]), requires_grad=False)
    freqs, scale = yarn(self.hd, cfg["rope_theta"], cfg.get("yarn_factor", 1.0),
                        cfg.get("yarn_original_max_position_embeddings", 2048))
    self.register_buffer("freqs", freqs.reshape(1, -1), persistent=False)
    self.rope_scale = scale

  def _rope(self, x, cos, sin):
    half = self.hd // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

  def forward(self, x, v_first, input_pos, mask, k_cache, v_cache):
    t = x.shape[1]
    q = self.q_proj(x).reshape(1, t, self.nh, self.hd)
    k = self.k_proj(x).reshape(1, t, self.kvh, self.hd)
    v = self.v_proj(x).reshape(1, t, self.kvh, self.hd)
    if v_first is None:
      v_first = v
    values = (self.value_mix[0] * v + self.value_mix[1] * v_first).transpose(1, 2)  # [1, KVH, T, D]
    ang = input_pos.to(torch.float32).reshape(t, 1) * self.freqs  # [T, D/2]
    cos, sin = torch.cos(ang) * self.rope_scale, torch.sin(ang) * self.rope_scale
    q = self._rope(self.q_norm(q).transpose(1, 2), cos, sin)  # [1, H, T, D]
    keys = self._rope(self.k_norm(k).transpose(1, 2), cos, sin)  # [1, KVH, T, D]
    zero = torch.zeros_like(input_pos[:1])[0]
    k_cache = tfl_dus.dynamic_update_slice(k_cache, keys, [zero, zero, input_pos[0], zero])
    v_cache = tfl_dus.dynamic_update_slice(v_cache, values, [zero, zero, input_pos[0], zero])
    c = k_cache.shape[2]
    qg = q.reshape(1, self.kvh, self.grp * t, self.hd)  # head h = kv head h // grp (enable_gqa)
    sc = torch.matmul(qg, k_cache.transpose(2, 3)) * (self.hd ** -0.5)  # [1, KVH, G*T, C]
    sc = sc.reshape(1, self.kvh, self.grp, t, c) + mask.reshape(1, 1, 1, t, c)
    p = torch.softmax(sc.reshape(1, self.kvh, self.grp * t, c), dim=-1)
    out = torch.matmul(p, v_cache).reshape(1, self.nh, t, self.hd).transpose(1, 2).reshape(1, t, self.nh * self.hd)
    return self.o_proj(out * torch.sigmoid(self.gate_proj(x))), v_first, k_cache, v_cache


class SwiGLU(nn.Module):

  def __init__(self, dim, hidden):
    super().__init__()
    self.gate, self.up, self.down = _lin(dim, hidden), _lin(dim, hidden), _lin(hidden, dim)

  def forward(self, x):
    return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):

  def __init__(self, cfg, i):
    super().__init__()
    self.is_attention = i % cfg["attention_every"] == cfg["attention_every"] - 1
    self.mixer_norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
    self.mixer = Attention(cfg) if self.is_attention else GatedDeltaNet2(cfg)
    self.ffn_norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
    self.ffn = SwiGLU(cfg["hidden_size"], cfg["intermediate_size"])


def prefill_valid(tokens, input_pos, consts):
  """Real rows of a prefill window: the position continues the first row's. LiteRT-LM's executor pads a window
  with position 0, so a pad row never continues it; the token ids are not read (a real <pad> id stays real).
  Rows are a prefix; returns valid [T] float and n_valid [1]."""
  t = tokens.shape[1]
  ar = getattr(consts, f"ar_{t}")
  ok = ((input_pos - ar) == input_pos[0:1]).to(torch.float32)
  return ok, ok.sum(0, keepdim=True)


def session_state(kv_cache, input_pos):
  # The executor can reuse state buffers across Sessions on one Engine. At position zero,
  # attention overwrites its visible keys/values, but the recurrent and token histories
  # would otherwise read the previous session. A one-token prompt can start in decode.
  first = input_pos[0] == 0
  return {name: buf if name.startswith(("k_", "v_")) else torch.where(first, 0.0, buf)
          for name, buf in kv_cache.items()}


class KLMStatic(nn.Module):

  def __init__(self, cfg, prefill_lens):
    super().__init__()
    self.cfg = cfg
    self.eps = cfg["rms_norm_eps"]
    self.embed = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
    self.embed.requires_grad_(False)
    self.memory = NgramMemory(cfg)
    self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg["num_hidden_layers"])])
    self.register_buffer("queries", torch.zeros(2 * cfg["num_hidden_layers"] + 1, cfg["hidden_size"]),
                         persistent=False)  # attn_res_query * attn_res_norm
    self.norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
    self.consts = Consts(prefill_lens, CHUNK)

  def state_shapes(self, cache_len):
    out = {}
    for i, b in enumerate(self.blocks):
      if b.is_attention:
        a = b.mixer
        out[f"k_{i}"] = (1, a.kvh, cache_len, a.hd)
        out[f"v_{i}"] = (1, a.kvh, cache_len, a.hd)
      else:
        out[f"c_{i}"] = (1, 3, 3 * b.mixer.inner)
        out[f"r_{i}"] = (1, b.mixer.h, b.mixer.d, b.mixer.d)
    out["h"] = (1, 1, 2)
    return out

  def _mix(self, vals, normed, qi, partial=None):
    """Softmax mix of the sources by query . rmsnorm(source); `partial` joins as one more source."""
    q = self.queries[qi].reshape(-1, 1)  # [D, 1]
    vs, ns = list(vals), list(normed)
    if partial is not None:
      vs.append(partial)
      ns.append(rms(partial, self.eps))
    logits = torch.cat([torch.matmul(n, q) for n in ns], dim=-1)  # [1, T, n]
    w = torch.softmax(logits, dim=-1)
    out = vs[0] * w[..., 0:1]
    for j in range(1, len(vs)):
      out = out + vs[j] * w[..., j:j + 1]
    return out

  def run(self, tokens, input_pos, mask, kv_cache, decode):
    t = tokens.shape[1]
    kv_cache = session_state(kv_cache, input_pos)
    valid = n_valid = None
    hist = kv_cache["h"].reshape(1, 2)
    hist_i = hist.to(torch.int32)
    full = torch.cat([hist_i, tokens], dim=1)  # [1, T + 2]
    prev2, prev1 = full[:, 0:t], full[:, 1:t + 1]
    if decode:
      new_h = torch.cat([hist[:, 1:2], tokens.to(torch.float32)], dim=1).reshape(1, 1, 2)
    else:
      valid, n_valid = prefill_valid(tokens, input_pos, self.consts)
      tgt = n_valid.reshape(1, 1) + self.consts.r2.reshape(2, 1)  # rows n_valid, n_valid + 1 of `full`
      sel = (getattr(self.consts, f"q_{t}").reshape(1, t + 2) == tgt).to(torch.float32)  # [2, T + 2]
      new_h = torch.matmul(sel, full.to(torch.float32).reshape(t + 2, 1)).reshape(1, 1, 2)
    x0 = self.embed(tokens)
    m = self.memory(tokens, prev2, prev1)
    vals, normed = [x0, m], [rms(x0, self.eps), rms(m, self.eps)]
    new = {"h": new_h}
    v_first = None
    for i, b in enumerate(self.blocks):
      h = b.mixer_norm(self._mix(vals, normed, 2 * i))
      if b.is_attention:
        out, v_first, new[f"k_{i}"], new[f"v_{i}"] = b.mixer(h, v_first, input_pos, mask, kv_cache[f"k_{i}"],
                                                             kv_cache[f"v_{i}"])
      else:
        out, new[f"c_{i}"], new[f"r_{i}"] = b.mixer(h, kv_cache[f"c_{i}"], kv_cache[f"r_{i}"], self.consts, valid,
                                                    n_valid)
      ffn = b.ffn(b.ffn_norm(self._mix(vals, normed, 2 * i + 1, out)))
      y = out + ffn
      vals.append(y)
      normed.append(rms(y, self.eps))
    res = {"kv_cache": new}
    if decode:
      x = self.norm(self._mix(vals, normed, 2 * len(self.blocks)))
      res["logits"] = F.linear(x, self.embed.weight)
    return res

  def forward_logits(self, tokens, input_pos, mask, kv_cache):
    """All-position logits for a check against the author's model (not exported)."""
    t = tokens.shape[1]
    kv_cache = session_state(kv_cache, input_pos)
    hist_i = kv_cache["h"].reshape(1, 2).to(torch.int32)
    full = torch.cat([hist_i, tokens], dim=1)
    x0 = self.embed(tokens)
    m = self.memory(tokens, full[:, 0:t], full[:, 1:t + 1])
    vals, normed = [x0, m], [rms(x0, self.eps), rms(m, self.eps)]
    valid, n_valid = prefill_valid(tokens, input_pos, self.consts)
    v_first = None
    for i, b in enumerate(self.blocks):
      h = b.mixer_norm(self._mix(vals, normed, 2 * i))
      if b.is_attention:
        out, v_first, _, _ = b.mixer(h, v_first, input_pos, mask, kv_cache[f"k_{i}"], kv_cache[f"v_{i}"])
      else:
        out, _, _ = b.mixer(h, kv_cache[f"c_{i}"], kv_cache[f"r_{i}"], self.consts, valid, n_valid)
      y = out + b.ffn(b.ffn_norm(self._mix(vals, normed, 2 * i + 1, out)))
      vals.append(y)
      normed.append(rms(y, self.eps))
    return F.linear(self.norm(self._mix(vals, normed, 2 * len(self.blocks))), self.embed.weight)


class Prefill(nn.Module):

  def __init__(self, model):
    super().__init__()
    self.model = model

  def forward(self, tokens, input_pos, mask, kv_cache):
    return self.model.run(tokens, input_pos, mask, kv_cache, decode=False)


class Decode(nn.Module):

  def __init__(self, model):
    super().__init__()
    self.model = model

  def forward(self, tokens, input_pos, mask, kv_cache):
    out = self.model.run(tokens, input_pos, mask, kv_cache, decode=True)
    return {"logits": out["logits"], "kv_cache": out["kv_cache"]}


# ------------------------------------------------------------------------------------------------------ weights
def load(model, ckpt_dir):
  """Fill the writer from the author's model.safetensors (modeling_klm.py parameter names)."""
  from safetensors.torch import load_file
  sd = load_file(os.path.join(ckpt_dir, "model.safetensors"))
  sd = {k[len("model."):] if k.startswith("model.") else k: v.float() if v.is_floating_point() else v
        for k, v in sd.items()}
  used = set()

  def take(name):
    used.add(name)
    return sd[name]

  def put(param, value):
    assert param.shape == value.shape, (param.shape, value.shape)
    param.data.copy_(value)

  cfg = model.cfg
  v = cfg["vocab_size"]
  put(model.embed.weight, take("embed.weight"))
  mem = model.memory
  bk = take("memory.bigram_keys")
  tk = take("memory.trigram_keys").to(torch.int64)
  assert bool((bk[1:] >= bk[:-1]).all()) and bool((tk[1:] >= tk[:-1]).all()), "n-gram key banks must be sorted"
  mem.bigram_keys = bk.to(torch.int32)
  mem.trigram_hi = torch.div(tk, v, rounding_mode="floor").to(torch.int32)
  mem.trigram_lo = (tk % v).to(torch.int32)
  assert int(tk.max()) < (2 ** 31 - 1) * v
  for n in ("bigram", "trigram"):
    put(getattr(mem, n).weight, take(f"memory.{n}.weight"))
    put(getattr(mem, f"{n}_proj").weight, take(f"memory.{n}_proj.weight"))
  model.queries = (take("attn_res_query") * take("attn_res_norm")).float()
  put(model.norm.weight, take("norm.weight"))
  for i, b in enumerate(model.blocks):
    p = f"blocks.{i}."
    put(b.mixer_norm.weight, take(p + "mixer_norm.weight"))
    put(b.ffn_norm.weight, take(p + "ffn_norm.weight"))
    for n in ("gate", "up", "down"):
      put(getattr(b.ffn, n).weight, take(p + f"ffn.{n}.weight"))
    mx = b.mixer
    if b.is_attention:
      for n in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
        put(getattr(mx, n).weight, take(p + f"mixer.{n}.weight"))
      put(mx.q_norm.weight, take(p + "mixer.q_norm.weight"))
      put(mx.k_norm.weight, take(p + "mixer.k_norm.weight"))
      put(mx.value_mix, take(p + "mixer.value_mix"))
    else:
      for n in ("q_proj", "k_proj", "v_proj", "b_proj", "w_proj", "o_proj"):
        put(getattr(mx, n).weight, take(p + f"mixer.{n}.weight"))
      convs = [take(p + f"mixer.{n}_conv1d.weight").reshape(mx.inner, CONV) for n in ("q", "k", "v")]
      put(mx.conv_w, torch.cat(convs, 0).transpose(0, 1))  # [CONV, 3I], tap 0 = the oldest input
      put(mx.f_a.weight, take(p + "mixer.f_proj.0.weight"))
      put(mx.f_b.weight, take(p + "mixer.f_proj.1.weight"))
      put(mx.g_a.weight, take(p + "mixer.g_proj.0.weight"))
      put(mx.g_b.weight, take(p + "mixer.g_proj.1.weight"))
      put(mx.g_b.bias, take(p + "mixer.g_proj.1.bias"))
      put(mx.dt_bias, take(p + "mixer.dt_bias"))
      put(mx.a_log, take(p + "mixer.A_log").repeat_interleave(mx.d))
      put(mx.o_norm_weight, take(p + "mixer.o_norm.weight"))
  left = sorted(set(sd) - used)
  assert not left, f"checkpoint tensors not used: {left[:5]}"
  return model


def sample_inputs(model, t, cache_len):
  shapes = model.state_shapes(cache_len)
  return {
      "tokens": torch.zeros((1, t), dtype=torch.int32),
      "input_pos": torch.zeros((t,), dtype=torch.int32),
      "mask": torch.zeros((1, 1, t, cache_len), dtype=torch.float32),
      "kv_cache": {k: torch.zeros(v, dtype=torch.float32) for k, v in shapes.items()},
  }
