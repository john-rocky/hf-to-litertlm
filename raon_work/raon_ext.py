"""raon_ext.py - a static Raon-1-nano writer for litert-torch: a LiteRT-LM decoder graph with signatures prefill_<T>
and decode, written from the author's modeling_raon1_nano.py (KRAFTON/Raon-1-nano, Apache-2.0) in plain TFLite ops.
The delta rule is klm_work/klm_ext.py's (chunked prefill, exact decode step).

Graph contract (LiteRT-LM's executor, as klm_ext.py):
  inputs   tokens int32 [1, T], input_pos int32 [T], mask float32 [1, 1, T, C], kv_cache_* (below). Outputs:
           kv_cache_*; decode also logits float32 [1, 1, V].
  states   RDA layer L: kv_cache_c_L [1, 3, 6144] (the last 3 inputs of the q | k | v short convolutions,
             time-major) and kv_cache_r_L [1, 16, 128, 128] (the delta-rule state S[h, k, v]);
           MLA layer L (L % 4 == 3): kv_cache_k_L [1, 1, C, 512] (the normalised KV latent) and kv_cache_v_L
             [1, 1, C, 64] (the shared, never rotated "rope" key channels).
  pads     a prefill row is real when its position continues the first row's (the executor pads with position 0);
           pads leave the delta-rule state and the conv window as they were.

Model (config.json of the pinned revision): embedding; per-layer inputs p_L = (rmsnorm_256(W_mp e)_L + 16 T[token]_L)
/ sqrt(2); the residual is 4 streams (Raon_mHC); every layer: route (one linear over the 4 flattened streams, RMS
scaled: sigmoid pre-weights, 2 * sigmoid post-weights, and a 4 x 4 stream mix from a 3 x 3 chart through the Helmert
basis), branch input = rmsnorm(sum of pre-weighted streams), streams <- mix @ streams + post * branch(input), for the
mixer then the SwiGLU MLP; then the per-layer input gate adds rmsnorm(W_p (gelu_tanh(W_g mean(streams)) * p_L)) to
every stream. Final: rmsnorm(mean(streams)), logits with the tied embedding.
  RDA  (18 layers) gated delta rule: q / k / v short convs (4 taps) + SiLU, q, k l2-normalised (eps 1e-6), q * 128^-0.5;
       log decay per channel -5 * sigmoid(exp(A_log) * (f_b(f_a(x)) + dt_bias)); erase gate beta = sigmoid(b(x)); write
       gate sigmoid(b + w(x)) as the value scale; per-head RMSNorm and sigmoid(g(x)) output gate.
  MLA  (6 layers) NoPE latent attention, absorbed: q_lat = q_nope W_UK per head; scores (q_lat . c + q_pe . k_pe) /
       sqrt(192); out = W_UV (softmax @ c) per head; sigmoid(g(x)) output gate.
The author's bf16 roundings (activation dtype) are float32 here; the model is checked against the author's float32 run.
"""
import importlib.util
import math
import os

from litert_torch.generative.custom_ops import dynamic_update_slice as tfl_dus
import torch
from torch import nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("klm_ext", os.path.join(os.path.dirname(_HERE), "klm_work", "klm_ext.py"))
_ke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ke)
Consts, gdn2_chunked, gdn2_step, CHUNK = _ke.Consts, _ke.gdn2_chunked, _ke.gdn2_step, _ke.CHUNK
CONV = 4


def _lin(i, o):
  m = nn.Linear(i, o, bias=False)
  m.requires_grad_(False)
  return m


def _p(*shape, value=0.0):
  return nn.Parameter(torch.full(shape, value), requires_grad=False)


class RMSNorm(nn.Module):

  def __init__(self, dim, eps):
    super().__init__()
    self.weight = _p(dim, value=1.0)
    self.eps = eps

  def forward(self, x):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps) * self.weight


def l2n(x, eps=1e-6):
  return x / torch.clamp(torch.sqrt((x * x).sum(-1, keepdim=True)), min=eps)


def helmert(n):
  q = torch.zeros(n, n - 1)
  for k in range(1, n):
    q[:k, k - 1] = 1.0
    q[k, k - 1] = -float(k)
    q[:, k - 1] /= math.sqrt(k * (k + 1.0))
  return q


class MHC(nn.Module):
  """One Raon_mHC site: route() gives h_pre [T, n], h_post [T, n], h_res [T, n, n]."""

  def __init__(self, cfg):
    super().__init__()
    n, c = cfg["raon_mhc_streams"], cfg["hidden_size"]
    self.n, self.c = n, c
    eps, post = cfg.get("raon_mhc_selector_eps"), cfg.get("raon_mhc_post_factor")
    self.eps = 1e-5 if eps is None else eps  # configuration_raon1_nano.py: the default only when unset
    self.post = 2.0 if post is None else post
    m = (n - 1) ** 2
    self.weight = _p(2 * n + m, n * c)  # [phi_pre; phi_post; res.phi_z]
    self.alpha_pre, self.alpha_post, self.alpha_z = _p(1, value=1.0), _p(1, value=1.0), _p(1, value=1.0)
    self.b_pre, self.b_post, self.b_z = _p(n), _p(n), _p(m)
    self.eta = _p(1)
    q = helmert(n)
    eye = torch.eye(n)
    self.register_buffer("q", q, persistent=False)
    self.register_buffer("eye", eye, persistent=False)
    self.register_buffer("chart_b", 0.5 * (eye + torch.full_like(eye, 1.0 / n)), persistent=False)

  def route(self, streams):
    t = streams.shape[0]
    n = self.n
    flat = streams.reshape(t, n * self.c)
    inv = torch.rsqrt((flat * flat).mean(-1, keepdim=True) + self.eps)
    z = F.linear(flat, self.weight) * inv
    h_pre = torch.sigmoid(self.alpha_pre * z[:, 0:n] + self.b_pre)
    h_post = self.post * torch.sigmoid(self.alpha_post * z[:, n:2 * n] + self.b_post)
    tz = (self.alpha_z * z[:, 2 * n:] + self.b_z).reshape(t, n - 1, n - 1)
    # e = Q Z Q^T with the constant only on the right of each product: the quantizer stores a constant BATCH_MATMUL
    # operand int8, and the runtime takes an int8 operand on the right only (batch_matmul.cc: lhs float, rhs int8)
    a = torch.matmul(tz, self.q.t().reshape(1, n - 1, n))  # A = Z Q^T [T, n-1, n]
    e = torch.matmul(a.transpose(1, 2), self.q.t().reshape(1, n - 1, n)).transpose(1, 2)  # (A^T Q^T)^T = Q A [T, n, n]
    rho = torch.clamp(torch.neg(e / self.chart_b).reshape(t, n * n).max(-1, keepdim=True).values, min=0.0)
    phi = self.chart_b + e / (1.0 + rho).reshape(t, 1, 1)
    gamma = torch.sigmoid(self.eta)
    h_res = (1.0 - gamma) * self.eye + gamma * phi
    return h_pre, h_post, h_res

  @staticmethod
  def aggregate(streams, h_pre):
    return torch.matmul(h_pre.unsqueeze(1), streams).squeeze(1)  # [T, C]

  @staticmethod
  def mix(streams, branch_out, h_post, h_res):
    return torch.matmul(h_res, streams) + h_post.unsqueeze(-1) * branch_out.unsqueeze(1)


class RDA(nn.Module):

  def __init__(self, cfg):
    super().__init__()
    d = cfg["hidden_size"]
    rc = cfg["rda_config"]
    self.h, self.d = rc["num_heads"], rc["head_dim"]
    self.inner = self.h * self.d
    self.lower = rc["gate_lower_bound"]
    self.q_proj, self.k_proj, self.v_proj = _lin(d, self.inner), _lin(d, self.inner), _lin(d, self.inner)
    self.conv_w = _p(CONV, 3 * self.inner)  # tap j x input t - 3 + j
    rank = cfg.get("rda_decay_rank", 128)
    self.f_a, self.f_b = _lin(d, rank), _lin(rank, self.inner)
    self.b_proj, self.w_proj, self.g_proj = _lin(d, self.h), _lin(d, self.h), _lin(d, self.inner)
    self.a_exp = _p(self.inner)  # exp(A_log[h]) over head h's channels
    self.dt_bias = _p(self.inner)
    self.o_norm = RMSNorm(self.d, cfg["rms_norm_eps"])
    self.o_proj = _lin(self.inner, d)

  def _heads(self, x, t):
    return x.reshape(1, t, self.h, -1).transpose(1, 2)

  def forward(self, x, conv_state, rec_state, consts, valid=None, n_valid=None):
    t = x.shape[1]
    qkv = torch.cat([self.q_proj(x), self.k_proj(x), self.v_proj(x)], dim=-1)
    xc = torch.cat([conv_state, qkv], dim=1)
    w = self.conv_w
    conv = F.silu((xc[:, 0:t] * w[0] + xc[:, 1:t + 1] * w[1]) + (xc[:, 2:t + 2] * w[2] + xc[:, 3:t + 3] * w[3]))
    if valid is None:
      new_conv = xc[:, 1:4]
    else:
      tgt = n_valid.reshape(1, 1, 1, 1) + consts.r3.reshape(1, 1, 3, 1)
      sel = (getattr(consts, f"p_{t}").reshape(1, 1, 1, t + 3) == tgt).to(torch.float32)
      new_conv = torch.matmul(sel, xc.reshape(1, 1, t + 3, 3 * self.inner)).reshape(1, 3, 3 * self.inner)
    q = l2n(self._heads(conv[..., :self.inner], t)) * (self.d ** -0.5)
    k = l2n(self._heads(conv[..., self.inner:2 * self.inner], t))
    v = self._heads(conv[..., 2 * self.inner:], t)
    g = self._heads(self.lower * torch.sigmoid(self.a_exp * (self.f_b(self.f_a(x)) + self.dt_bias)), t)
    b_raw = self.b_proj(x)  # [1, T, H]
    beta = self._heads(torch.sigmoid(b_raw).reshape(1, t, self.h, 1), t)  # [1, H, T, 1]
    write = self._heads(torch.sigmoid(b_raw + self.w_proj(x)).reshape(1, t, self.h, 1), t)
    u, c = write * v, beta * k  # beta * (v * sigmoid(b + w) / sigmoid(b)) = sigmoid(b + w) * v
    if valid is None:
      o, s = gdn2_step(q, k, u, g, c, rec_state)
    else:
      vm = valid.reshape(1, 1, t, 1)
      o, s = gdn2_chunked(q, k, u * vm, g * vm, c * vm, rec_state, consts)
    o = self.o_norm(o) * torch.sigmoid(self._heads(self.g_proj(x), t))
    return self.o_proj(o.transpose(1, 2).reshape(1, t, self.inner)), new_conv, s


class MLA(nn.Module):

  def __init__(self, cfg):
    super().__init__()
    d = cfg["hidden_size"]
    self.nh = cfg["num_attention_heads"]
    self.nope, self.pe, self.vd = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    self.r = cfg["kv_lora_rank"]
    self.scale = (self.nope + self.pe) ** -0.5
    eps = cfg.get("mla_latent_norm_eps", 1e-6)
    self.q_a = _lin(d, cfg["q_lora_rank"])
    self.q_a_norm = RMSNorm(cfg["q_lora_rank"], eps)
    self.q_b = _lin(cfg["q_lora_rank"], self.nh * (self.nope + self.pe))
    self.kv_a = _lin(d, self.r + self.pe)
    self.kv_a_norm = RMSNorm(self.r, eps)
    self.w_uk = _p(self.nh, self.nope, self.r)  # kv_b rows of k_nope, per head
    self.w_uv = _p(self.nh, self.vd, self.r)  # kv_b rows of the value, per head
    self.g_proj = _lin(d, self.nh * self.vd)
    self.o_proj = _lin(self.nh * self.vd, d)

  def forward(self, x, input_pos, mask, c_cache, pe_cache):
    t = x.shape[1]
    q = self.q_b(self.q_a_norm(self.q_a(x))).reshape(1, t, self.nh, self.nope + self.pe).transpose(1, 2)
    q_nope, q_pe = q[..., :self.nope], q[..., self.nope:]  # [1, H, T, .]
    q_lat = torch.matmul(q_nope, self.w_uk.reshape(1, self.nh, self.nope, self.r))  # [1, H, T, R]
    kv = self.kv_a(x)
    c = self.kv_a_norm(kv[..., :self.r]).reshape(1, 1, t, self.r)
    k_pe = kv[..., self.r:].reshape(1, 1, t, self.pe)
    zero = torch.zeros_like(input_pos[:1])[0]
    c_cache = tfl_dus.dynamic_update_slice(c_cache, c, [zero, zero, input_pos[0], zero])
    pe_cache = tfl_dus.dynamic_update_slice(pe_cache, k_pe, [zero, zero, input_pos[0], zero])
    cl = c_cache.shape[2]
    sc = (torch.matmul(q_lat.reshape(1, 1, self.nh * t, self.r), c_cache.transpose(2, 3))
          + torch.matmul(q_pe.reshape(1, 1, self.nh * t, self.pe), pe_cache.transpose(2, 3)))  # [1, 1, H*T, C]
    sc = sc.reshape(1, self.nh, t, cl) * self.scale + mask
    p = torch.softmax(sc, dim=-1)
    ctx = torch.matmul(p.reshape(1, 1, self.nh * t, cl), c_cache).reshape(1, self.nh, t, self.r)
    out = torch.matmul(ctx, self.w_uv.transpose(1, 2).reshape(1, self.nh, self.r, self.vd))  # [1, H, T, V]
    out = out.transpose(1, 2).reshape(1, t, self.nh * self.vd) * torch.sigmoid(self.g_proj(x))
    return self.o_proj(out), c_cache, pe_cache


class Layer(nn.Module):

  def __init__(self, cfg, i):
    super().__init__()
    d = cfg["hidden_size"]
    self.is_rda = (i + 1) in cfg["rda_config"]["rda_layers"]
    self.in_norm, self.post_norm = RMSNorm(d, cfg["rms_norm_eps"]), RMSNorm(d, cfg["rms_norm_eps"])
    self.mixer = RDA(cfg) if self.is_rda else MLA(cfg)
    self.mhc_attn, self.mhc_mlp = MHC(cfg), MHC(cfg)
    inter = cfg["intermediate_size"]
    self.gate, self.up, self.down = _lin(d, inter), _lin(d, inter), _lin(inter, d)
    w = cfg["per_layer_embedding_dim"]
    self.ple_gate = _lin(d, w)
    self.ple_proj = _lin(w, d)
    self.ple_norm = RMSNorm(d, cfg["rms_norm_eps"])


class RaonStatic(nn.Module):

  def __init__(self, cfg, prefill_lens):
    super().__init__()
    self.cfg = cfg
    d, n = cfg["hidden_size"], cfg["raon_mhc_streams"]
    self.n = n
    self.embed = nn.Embedding(cfg["vocab_size"], d)
    self.embed.requires_grad_(False)
    self.layers = nn.ModuleList([Layer(cfg, i) for i in range(cfg["num_hidden_layers"])])
    self.nl, self.w = cfg["num_hidden_layers"], cfg["per_layer_embedding_dim"]
    self.ple_table = nn.Embedding(cfg["vocab_size"], self.nl * self.w)
    self.ple_table.requires_grad_(False)
    self.ple_mp = _lin(d, self.nl * self.w)
    self.ple_norm = RMSNorm(self.w, cfg["rms_norm_eps"])
    self.norm = RMSNorm(d, cfg["rms_norm_eps"])
    self.consts = Consts(prefill_lens, CHUNK)

  def state_shapes(self, cache_len):
    out = {}
    for i, l in enumerate(self.layers):
      m = l.mixer
      if l.is_rda:
        out[f"c_{i}"] = (1, 3, 3 * m.inner)
        out[f"r_{i}"] = (1, m.h, m.d, m.d)
      else:
        out[f"k_{i}"] = (1, 1, cache_len, m.r)
        out[f"v_{i}"] = (1, 1, cache_len, m.pe)
    return out

  def run(self, tokens, input_pos, mask, kv_cache, decode, all_logits=False):
    t = tokens.shape[1]
    valid = n_valid = None
    if not decode:
      ar = getattr(self.consts, f"ar_{t}")
      valid = ((input_pos - ar) == input_pos[0:1]).to(torch.float32)
      n_valid = valid.sum(0, keepdim=True)
    session_start = input_pos[0] == 0
    e = self.embed(tokens)  # [1, T, D]
    ple = (self.ple_norm(self.ple_mp(e).reshape(1, t, self.nl, self.w))
           + self.ple_table(tokens).reshape(1, t, self.nl, self.w) * math.sqrt(self.w)) * (1.0 / math.sqrt(2.0))
    streams = e.reshape(t, 1, -1).expand(t, self.n, e.shape[-1])  # [T, n, D]
    new = {}
    for i, l in enumerate(self.layers):
      h_pre, h_post, h_res = l.mhc_attn.route(streams)
      x = l.in_norm(MHC.aggregate(streams, h_pre)).reshape(1, t, -1)
      if l.is_rda:
        # RDA reads the entire carried state, including on the first call of a new session.
        conv = torch.where(session_start, 0.0, kv_cache[f"c_{i}"])
        recurrent = torch.where(session_start, 0.0, kv_cache[f"r_{i}"])
        y, new[f"c_{i}"], new[f"r_{i}"] = l.mixer(x, conv, recurrent, self.consts, valid, n_valid)
      else:
        y, new[f"k_{i}"], new[f"v_{i}"] = l.mixer(x, input_pos, mask, kv_cache[f"k_{i}"], kv_cache[f"v_{i}"])
      streams = MHC.mix(streams, y.reshape(t, -1), h_post, h_res)
      h_pre, h_post, h_res = l.mhc_mlp.route(streams)
      x = l.post_norm(MHC.aggregate(streams, h_pre))
      y = l.down(F.silu(l.gate(x)) * l.up(x))
      streams = MHC.mix(streams, y, h_post, h_res)
      hidden = streams.mean(1)  # [T, D]
      gated = F.gelu(l.ple_gate(hidden), approximate="tanh") * ple[0, :, i]
      streams = streams + l.ple_norm(l.ple_proj(gated)).unsqueeze(1)
    out = {"kv_cache": new}
    if decode or all_logits:
      out["logits"] = F.linear(self.norm(streams.mean(1)), self.embed.weight).reshape(1, t, -1)
    return out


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


def load(model, ckpt_dir):
  """Fill the writer from the author's safetensors (modeling_raon1_nano.py names); every tensor is used, the MTP
  head (mtp/, loaded only on request by the author's code) aside."""
  import json
  from safetensors import safe_open
  idx = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))["weight_map"]
  handles = {}
  used = set()

  def take(n):
    used.add(n)
    f = idx[n]
    if f not in handles:
      handles[f] = safe_open(os.path.join(ckpt_dir, f), "pt")
    return handles[f].get_tensor(n).to(torch.float32)

  def put(param, value):
    assert tuple(param.shape) == tuple(value.shape), (param.shape, value.shape)
    param.data.copy_(value)

  cfg = model.cfg
  put(model.embed.weight, take("model.embed_tokens.weight"))
  put(model.ple_table.weight, take("model.per_layer_inputs.table"))
  put(model.ple_mp.weight, take("model.per_layer_inputs.embedding_projection"))
  put(model.ple_norm.weight, take("model.per_layer_inputs.projection_norm.weight"))
  put(model.norm.weight, take("model.norm.weight"))
  if "lm_head.weight" in idx:  # tied: the same values as the embedding
    assert torch.equal(take("lm_head.weight"), model.embed.weight.data), "lm_head is not the embedding"
  for i, l in enumerate(model.layers):
    p = f"model.layers.{i}."
    put(l.in_norm.weight, take(p + "input_layernorm.weight"))
    put(l.post_norm.weight, take(p + "post_attention_layernorm.weight"))
    for mhc, site in ((l.mhc_attn, "self_attn_raon_mhc"), (l.mhc_mlp, "mlp_raon_mhc")):
      s = p + site + "."
      put(mhc.weight, torch.cat([take(s + "phi_pre"), take(s + "phi_post"), take(s + "res.phi_z")], 0))
      put(mhc.alpha_pre, take(s + "alpha_pre").reshape(1))
      put(mhc.alpha_post, take(s + "alpha_post").reshape(1))
      put(mhc.alpha_z, take(s + "res.alpha_z").reshape(1))
      put(mhc.b_pre, take(s + "b_pre"))
      put(mhc.b_post, take(s + "b_post"))
      put(mhc.b_z, take(s + "res.b_z"))
      put(mhc.eta, take(s + "res.eta").reshape(1))
    put(l.gate.weight, take(p + "mlp.gate_proj.weight"))
    put(l.up.weight, take(p + "mlp.up_proj.weight"))
    put(l.down.weight, take(p + "mlp.down_proj.weight"))
    put(l.ple_gate.weight, take(p + "per_layer_input_gate.gate"))
    put(l.ple_proj.weight, take(p + "per_layer_input_gate.projection"))
    put(l.ple_norm.weight, take(p + "per_layer_input_gate.output_norm.weight"))
    m = l.mixer
    a = p + "self_attn."
    if l.is_rda:
      for mine, theirs in ((m.q_proj, "q_proj"), (m.k_proj, "k_proj"), (m.v_proj, "v_proj"), (m.f_a, "f_a_proj"),
                           (m.f_b, "f_b_proj"), (m.b_proj, "b_proj"), (m.w_proj, "rda_w_proj"), (m.g_proj, "g_proj"),
                           (m.o_proj, "o_proj")):
        put(mine.weight, take(a + theirs + ".weight"))
      put(m.conv_w, torch.cat([take(a + f"{n}_conv1d.weight") for n in ("q", "k", "v")], 0).transpose(0, 1))
      put(m.a_exp, torch.exp(take(a + "A_log")).repeat_interleave(m.d))
      put(m.dt_bias, take(a + "dt_bias"))
      put(m.o_norm.weight, take(a + "o_norm.weight"))
    else:
      put(m.q_a.weight, take(a + "q_a_proj.weight"))
      put(m.q_a_norm.weight, take(a + "q_a_layernorm.weight"))
      put(m.q_b.weight, take(a + "q_b_proj.weight"))
      put(m.kv_a.weight, take(a + "kv_a_proj_with_mqa.weight"))
      put(m.kv_a_norm.weight, take(a + "kv_a_layernorm.weight"))
      kvb = take(a + "kv_b_proj.weight").reshape(m.nh, m.nope + m.vd, m.r)
      put(m.w_uk, kvb[:, :m.nope])
      put(m.w_uv, kvb[:, m.nope:])
      put(m.g_proj.weight, take(a + "g_proj.weight"))
      put(m.o_proj.weight, take(a + "o_proj.weight"))
  left = sorted(set(idx) - used)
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
