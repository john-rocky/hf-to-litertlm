"""philolm_ext.py - a static PhiloLM writer for litert-torch: a LiteRT-LM decoder graph with signatures prefill_<T>
and decode, written from the author's model.py and decode.py (gustavecortal/PhiloLM, blobs 7e9eafc5 and cdaf982e,
Apache-2.0) in plain TFLite ops. The graph contract follows klm_work/klm_ext.py.

Graph contract:
  inputs   tokens int32 [1, T], input_pos int32 [T], mask float32 [1, 1, T, C] (0 = attend, very negative elsewhere),
           kv_cache_* (below). Outputs: kv_cache_* (same names); decode also logits float32 [1, 1, V].
  states   block L: kv_cache_k_L / kv_cache_v_L float32 [1, KVH, C, 64], keys after QK-norm, partial RoPE and (global
             blocks) the key offset, written at input_pos[0] by DYNAMIC_UPDATE_SLICE; KVH = 9 in the local blocks and
             3 in the global ones (every fourth);
           global block L: kv_cache_p_L float32 [1, 3, 1, 32]: the previous position's unrotated key slice (the key
             offset), zero where there is none;
           kv_cache_h float32 [1, 1, 1]: the previous token id for the bigram rows, 0 where there is none.
  pads     prefill rows past the real ids: the executor writes the pad id (0) into tokens and 0 into input_pos. A row
           is real when input_pos[i] == input_pos[0] + i. The key-offset and bigram states are taken at the last real
           row.

Token 0 (<|endoftext|>) starts a document in the author's model (model.document_positions). Per token, the graph
keeps what that changes: at a document's first position (token 0, or input_pos 0) the bigram takes the reserved row
and a zero previous token, and the key offset takes zero. It leaves out the attention-mask reset inside one sequence:
the bundle's prompt starts with token 0 and generation stops at token 0.

Layers (model.py names):
  embedding + NgramEmbedding   the token row; the bigram row table[(36313 t ^ 27191 t_prev) % 245759] times the
                               sign row signs[(48271 t ^ 30011 t_prev) % 8192]; XOR is written as int32 bit arithmetic
                               (FLOOR_DIV, FLOOR_MOD, SUM), every operand below 2^31
  per block                    x[..., :128] += ngram.weights[block] * bigram; then
                               x + o(gate(x) * attention(rmsnorm(x))), x + down(silu(gate) * up)
  Attention                    q, k, v (no bias), per-head RMSNorm on q and k, RoPE on the first 32 of 64 dims
                               (half-split pairs, base 10000), local blocks attend to the last 256 positions (the
                               query's own included), global blocks to every earlier position with 3 KV heads (query
                               head h reads KV head h // 3); the output of each head times sigmoid(head_gate(x))
  final RMSNorm, logits = x @ embedding^T (tied)
"""
import os

from litert_torch.generative.custom_ops import dynamic_update_slice as tfl_dus
import torch
from torch import nn
import torch.nn.functional as F

PAD_ID = 0
EOS = 0
ROW_MULS = (36313, 27191)  # model.NgramEmbedding, order 2, head 0
SIGN_MULS = (48271, 30011)
SIGN_ROWS = 8192
BITS = 31
NEG = -1e9


def rms(x, eps):
  return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)


class RMSNorm(nn.Module):

  def __init__(self, dim, eps):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(dim), requires_grad=False)
    self.eps = eps

  def forward(self, x):
    return rms(x, self.eps) * self.weight


def _lin(i, o):
  m = nn.Linear(i, o, bias=False)
  m.requires_grad_(False)
  return m


class Consts(nn.Module):
  """Small constants as buffers (python lists, never iota ops)."""

  def __init__(self, prefill_lens, cache_len):
    super().__init__()
    self.register_buffer("pow2", torch.tensor([2 ** i for i in range(BITS)], dtype=torch.int32), persistent=False)
    self.register_buffer("kpos", torch.tensor([float(i) for i in range(cache_len)]), persistent=False)
    for t in prefill_lens:
      self.register_buffer(f"ar_{t}", torch.tensor(list(range(t)), dtype=torch.int32), persistent=False)
      self.register_buffer(f"arf_{t}", torch.tensor([float(i) for i in range(t)]), persistent=False)


def xor31(a, b, pow2):
  """a ^ b for int32 tensors with 0 <= a, b < 2^31, from their bits."""
  ba = torch.remainder(torch.div(a.unsqueeze(-1), pow2, rounding_mode="floor"), 2)
  bb = torch.remainder(torch.div(b.unsqueeze(-1), pow2, rounding_mode="floor"), 2)
  return (torch.remainder(ba + bb, 2) * pow2).sum(-1, dtype=torch.int32)


class Bigram(nn.Module):

  def __init__(self, cfg):
    super().__init__()
    assert cfg["ngram_orders"] == [2] and not cfg.get("ngram_heads") and not cfg.get("ngram_layers")
    self.rows, self.dim = cfg["ngram_rows"], cfg["ngram_dim"]
    self.table = nn.Embedding(self.rows, self.dim)
    self.table.requires_grad_(False)
    self.signs = nn.Embedding(SIGN_ROWS, self.dim)
    self.signs.requires_grad_(False)
    self.weights = nn.Parameter(torch.zeros(cfg["blocks"]), requires_grad=False)

  def forward(self, tokens, prev, first, pow2):
    """tokens, prev int32 [1, T] (prev = 0 at a document's first position); first bool [1, T]."""
    rows = torch.remainder(xor31(tokens * ROW_MULS[0], prev * ROW_MULS[1], pow2), self.rows - 1)
    rows = torch.where(first, torch.full_like(rows, self.rows - 1), rows)
    signs = torch.remainder(xor31(tokens * SIGN_MULS[0], prev * SIGN_MULS[1], pow2), SIGN_ROWS)
    return self.table(rows) * self.signs(signs)


class Attention(nn.Module):

  def __init__(self, cfg, window):
    super().__init__()
    d = cfg["width"]
    self.nh, self.hd, self.window = cfg["query_heads"], cfg["head_dim"], window
    self.kvh = self.nh if window else cfg["global_kv_heads"]
    self.grp = self.nh // self.kvh
    self.rope = cfg["rope_dimensions"]
    self.key_offset = bool(cfg.get("key_offset")) and not window
    self.q, self.k, self.v, self.o = (_lin(d, d), _lin(d, self.kvh * self.hd), _lin(d, self.kvh * self.hd),
                                      _lin(d, d))
    self.head_gate = _lin(d, self.nh)
    self.q_norm = RMSNorm(self.hd, cfg["rmsnorm_epsilon"])
    self.k_norm = RMSNorm(self.hd, cfg["rmsnorm_epsilon"])
    inv = 1.0 / (cfg["rope_base"] ** (torch.arange(0, self.rope, 2, dtype=torch.float32) / self.rope))
    self.register_buffer("inv", inv.reshape(1, -1), persistent=False)

  def _rotate(self, x, cos, sin):
    h = self.rope // 2
    a, b = x[..., :h], x[..., h:self.rope]
    return torch.cat([a * cos - b * sin, a * sin + b * cos, x[..., self.rope:]], dim=-1)

  def forward(self, x, input_pos, mask, first, sel, consts, k_cache, v_cache, prev_tail):
    t = x.shape[1]
    q = self.q(x).reshape(1, t, self.nh, self.hd).transpose(1, 2)
    k = self.k(x).reshape(1, t, self.kvh, self.hd).transpose(1, 2)
    v = self.v(x).reshape(1, t, self.kvh, self.hd).transpose(1, 2)
    ang = input_pos.to(torch.float32).reshape(t, 1) * self.inv  # [T, rope / 2]
    cos, sin = torch.cos(ang), torch.sin(ang)
    q = self._rotate(self.q_norm(q), cos, sin)
    k = self._rotate(self.k_norm(k), cos, sin)
    new_tail = None
    if self.key_offset:
      tail = k[..., self.rope:]  # [1, KVH, T, hd - rope]
      shifted = torch.cat([prev_tail, tail[:, :, :t - 1]], dim=2) if t > 1 else prev_tail
      keep = 1.0 - first.to(torch.float32).reshape(1, 1, t, 1)
      k = torch.cat([k[..., :self.rope], shifted * keep], dim=-1)
      new_tail = tail if sel is None else (tail * sel.reshape(1, 1, t, 1)).sum(2, keepdim=True)
    zero = torch.zeros_like(input_pos[:1])[0]
    k_cache = tfl_dus.dynamic_update_slice(k_cache, k, [zero, zero, input_pos[0], zero])
    v_cache = tfl_dus.dynamic_update_slice(v_cache, v, [zero, zero, input_pos[0], zero])
    c = k_cache.shape[2]
    m = mask.reshape(t, c)
    if self.window:  # keys older than the last `window` positions
      qpos = input_pos.to(torch.float32).reshape(t, 1)
      m = m + (consts.kpos.reshape(1, c) <= qpos - self.window).to(torch.float32) * NEG
    qg = q.reshape(1, self.kvh, self.grp * t, self.hd)
    sc = torch.matmul(qg, k_cache.transpose(2, 3)) * (self.hd ** -0.5)  # [1, KVH, G*T, C]
    sc = sc.reshape(1, self.kvh, self.grp, t, c) + m.reshape(1, 1, 1, t, c)
    p = torch.softmax(sc.reshape(1, self.kvh, self.grp * t, c), dim=-1)
    y = torch.matmul(p, v_cache).reshape(1, self.nh, t, self.hd)
    y = y * torch.sigmoid(self.head_gate(x)).transpose(1, 2).reshape(1, self.nh, t, 1)
    return self.o(y.transpose(1, 2).reshape(1, t, self.nh * self.hd)), k_cache, v_cache, new_tail


class Block(nn.Module):

  def __init__(self, cfg, window):
    super().__init__()
    d, f = cfg["width"], cfg["ffn_intermediate"]
    self.attention_norm = RMSNorm(d, cfg["rmsnorm_epsilon"])
    self.attention = Attention(cfg, window)
    self.ffn_norm = RMSNorm(d, cfg["rmsnorm_epsilon"])
    self.gate, self.up, self.down = _lin(d, f), _lin(d, f), _lin(f, d)


def prefill_valid(tokens, input_pos, consts):
  """Real rows of a prefill window (the position continues the first row's) as a one-hot [T] float of the last real
  row. LiteRT-LM's executor pads a window with position 0, so a pad row never continues it."""
  t = tokens.shape[1]
  ok = ((input_pos - getattr(consts, f"ar_{t}")) == input_pos[0:1]).to(torch.float32)
  n_valid = ok.sum(0, keepdim=True)
  return (getattr(consts, f"arf_{t}") == n_valid - 1.0).to(torch.float32)


class PhiloLMStatic(nn.Module):

  def __init__(self, config, prefill_lens, cache_len):
    super().__init__()
    cfg = config["model"]
    self.cfg = cfg
    assert cfg["query_heads"] == cfg["kv_heads"] and cfg["width"] == cfg["query_heads"] * cfg["head_dim"]
    assert cfg["tie_embeddings"] and not cfg["linear_bias"] and cfg["qk_norm"] and cfg["attention_gate"]
    assert cfg["ngram"] and cfg["document_mask"] and cfg["key_offset"] and not cfg.get("learn_key_offset")
    self.embedding = nn.Embedding(config["vocab_size"], cfg["width"])
    self.embedding.requires_grad_(False)
    self.ngram = Bigram(cfg)
    w, every = cfg["local_window"], cfg["global_every"]
    self.blocks = nn.ModuleList([Block(cfg, w if (i + 1) % every else 0) for i in range(cfg["blocks"])])
    self.final_norm = RMSNorm(cfg["width"], cfg["rmsnorm_epsilon"])
    self.consts = Consts(prefill_lens, cache_len)
    self.cache_len = cache_len

  def state_shapes(self, cache_len):
    out = {}
    for i, b in enumerate(self.blocks):
      a = b.attention
      out[f"k_{i}"] = (1, a.kvh, cache_len, a.hd)
      out[f"v_{i}"] = (1, a.kvh, cache_len, a.hd)
      if a.key_offset:
        out[f"p_{i}"] = (1, a.kvh, 1, a.hd - a.rope)
    out["h"] = (1, 1, 1)
    return out

  def run(self, tokens, input_pos, mask, kv_cache, decode, all_logits=False):
    t = tokens.shape[1]
    hist = kv_cache["h"].reshape(1, 1)
    full = torch.cat([hist.to(torch.int32), tokens], dim=1)  # [1, T + 1]
    first = (tokens == EOS) | (input_pos.reshape(1, t) == 0)
    prev = torch.where(first, torch.zeros_like(tokens), full[:, :t])
    if decode:
      sel = None
      new_h = tokens.to(torch.float32).reshape(1, 1, 1)
    else:
      sel = prefill_valid(tokens, input_pos, self.consts)
      new_h = torch.matmul(tokens.to(torch.float32), sel.reshape(t, 1)).reshape(1, 1, 1)
    x = self.embedding(tokens)
    g = self.ngram(tokens, prev, first, self.consts.pow2)
    d = g.shape[-1]
    new = {"h": new_h}
    for i, b in enumerate(self.blocks):
      x = torch.cat([x[..., :d] + self.ngram.weights[i] * g, x[..., d:]], dim=-1)
      a = b.attention
      y, new[f"k_{i}"], new[f"v_{i}"], tail = a(b.attention_norm(x), input_pos, mask, first, sel, self.consts,
                                                kv_cache[f"k_{i}"], kv_cache[f"v_{i}"], kv_cache.get(f"p_{i}"))
      if a.key_offset:
        new[f"p_{i}"] = tail
      x = x + y
      h = b.ffn_norm(x)
      x = x + b.down(F.silu(b.gate(h)) * b.up(h))
    res = {"kv_cache": new}
    if decode or all_logits:
      res["logits"] = F.linear(self.final_norm(x), self.embedding.weight)
    return res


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
  """Fill the writer from the author's model.safetensors (model.py parameter names); every tensor is used."""
  from safetensors.torch import load_file
  sd = {k: v.float() for k, v in load_file(os.path.join(ckpt_dir, "model.safetensors")).items()}
  used = set()

  def put(param, name):
    used.add(name)
    assert param.shape == sd[name].shape, (name, param.shape, sd[name].shape)
    param.data.copy_(sd[name])

  put(model.embedding.weight, "embedding.weight")
  put(model.final_norm.weight, "final_norm.weight")
  put(model.ngram.table.weight, "ngram.table.weight")
  put(model.ngram.signs.weight, "ngram.signs")
  put(model.ngram.weights, "ngram.weights")
  for i, b in enumerate(model.blocks):
    p = f"blocks.{i}."
    for n in ("attention_norm", "ffn_norm"):
      put(getattr(b, n).weight, p + n + ".weight")
    for n in ("gate", "up", "down"):
      put(getattr(b, n).weight, p + n + ".weight")
    for n in ("q", "k", "v", "o", "head_gate"):
      put(getattr(b.attention, n).weight, p + f"attention.{n}.weight")
    for n in ("q_norm", "k_norm"):
      put(getattr(b.attention, n).weight, p + f"attention.{n}.weight")
  left = sorted(set(sd) - used)
  assert not left, f"checkpoint tensors not used: {left[:5]}"
  return model


def sample_inputs(model, t, cache_len):
  return {
      "tokens": torch.zeros((1, t), dtype=torch.int32),
      "input_pos": torch.zeros((t,), dtype=torch.int32),
      "mask": torch.zeros((1, 1, t, cache_len), dtype=torch.float32),
      "kv_cache": {k: torch.zeros(v, dtype=torch.float32) for k, v in model.state_shapes(cache_len).items()},
  }
