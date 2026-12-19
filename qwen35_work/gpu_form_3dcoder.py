"""Inspect the GPU composites, cache, signatures and weight types in a bundle."""
import argparse
import json
import mmap
import os
import re
import struct
import sys


ITEMS = ("kv_composite", "attn_composite", "state_composite", "prefill_1024", "typed", "kv_len", "weights")
KV_LEN_MAX = 4160
RUNTIME_DEFAULT_MAX_NUM_TOKENS = 4096
_BOP = ("ADD AVERAGE_POOL_2D CONCATENATION CONV_2D DEPTHWISE_CONV_2D DEPTH_TO_SPACE DEQUANTIZE EMBEDDING_LOOKUP FLOOR "
        "FULLY_CONNECTED HASHTABLE_LOOKUP L2_NORMALIZATION L2_POOL_2D LOCAL_RESPONSE_NORMALIZATION LOGISTIC "
        "LSH_PROJECTION LSTM MAX_POOL_2D MUL RELU RELU_N1_TO_1 RELU6 RESHAPE RESIZE_BILINEAR RNN SOFTMAX SPACE_TO_DEPTH "
        "SVDF TANH CONCAT_EMBEDDINGS SKIP_GRAM CALL CUSTOM EMBEDDING_LOOKUP_SPARSE PAD UNIDIRECTIONAL_SEQUENCE_RNN "
        "GATHER BATCH_TO_SPACE_ND SPACE_TO_BATCH_ND TRANSPOSE MEAN SUB DIV SQUEEZE UNIDIRECTIONAL_SEQUENCE_LSTM "
        "STRIDED_SLICE BIDIRECTIONAL_SEQUENCE_RNN EXP TOPK_V2 SPLIT LOG_SOFTMAX DELEGATE BIDIRECTIONAL_SEQUENCE_LSTM "
        "CAST PRELU MAXIMUM ARG_MAX MINIMUM LESS NEG PADV2 GREATER GREATER_EQUAL LESS_EQUAL SELECT SLICE SIN "
        "TRANSPOSE_CONV SPARSE_TO_DENSE TILE EXPAND_DIMS EQUAL NOT_EQUAL LOG SUM SQRT RSQRT SHAPE POW ARG_MIN "
        "FAKE_QUANT REDUCE_PROD REDUCE_MAX PACK LOGICAL_OR ONE_HOT LOGICAL_AND LOGICAL_NOT UNPACK REDUCE_MIN FLOOR_DIV "
        "REDUCE_ANY SQUARE ZEROS_LIKE FILL FLOOR_MOD RANGE RESIZE_NEAREST_NEIGHBOR LEAKY_RELU SQUARED_DIFFERENCE "
        "MIRROR_PAD ABS SPLIT_V UNIQUE CEIL REVERSE_V2 ADD_N GATHER_ND COS WHERE RANK ELU REVERSE_SEQUENCE MATRIX_DIAG "
        "QUANTIZE MATRIX_SET_DIAG ROUND HARD_SWISH IF WHILE NON_MAX_SUPPRESSION_V4 NON_MAX_SUPPRESSION_V5 SCATTER_ND "
        "SELECT_V2 DENSIFY SEGMENT_SUM BATCH_MATMUL PLACEHOLDER_FOR_GREATER_OP_CODES CUMSUM CALL_ONCE BROADCAST_TO "
        "RFFT2D CONV_3D IMAG REAL COMPLEX_ABS HASHTABLE HASHTABLE_FIND HASHTABLE_IMPORT HASHTABLE_SIZE REDUCE_ALL "
        "CONV_3D_TRANSPOSE VAR_HANDLE READ_VARIABLE ASSIGN_VARIABLE BROADCAST_ARGS RANDOM_STANDARD_NORMAL BUCKETIZE "
        "RANDOM_UNIFORM MULTINOMIAL GELU DYNAMIC_UPDATE_SLICE RELU_0_TO_1 UNSORTED_SEGMENT_PROD UNSORTED_SEGMENT_MAX "
        "UNSORTED_SEGMENT_SUM ATAN2 UNSORTED_SEGMENT_MIN SIGN BITCAST BITWISE_XOR RIGHT_SHIFT STABLEHLO_LOGISTIC "
        "STABLEHLO_ADD STABLEHLO_DIVIDE STABLEHLO_MULTIPLY STABLEHLO_MAXIMUM STABLEHLO_RESHAPE STABLEHLO_CLAMP "
        "STABLEHLO_CONCATENATE STABLEHLO_BROADCAST_IN_DIM STABLEHLO_CONVOLUTION STABLEHLO_SLICE STABLEHLO_CUSTOM_CALL "
        "STABLEHLO_REDUCE STABLEHLO_ABS STABLEHLO_AND STABLEHLO_COSINE STABLEHLO_EXPONENTIAL STABLEHLO_FLOOR "
        "STABLEHLO_LOG STABLEHLO_MINIMUM STABLEHLO_NEGATE STABLEHLO_OR STABLEHLO_POWER STABLEHLO_REMAINDER "
        "STABLEHLO_RSQRT STABLEHLO_SELECT STABLEHLO_SUBTRACT STABLEHLO_TANH STABLEHLO_SCATTER STABLEHLO_COMPARE "
        "STABLEHLO_CONVERT STABLEHLO_DYNAMIC_SLICE STABLEHLO_DYNAMIC_UPDATE_SLICE STABLEHLO_PAD STABLEHLO_IOTA "
        "STABLEHLO_DOT_GENERAL STABLEHLO_REDUCE_WINDOW STABLEHLO_SORT STABLEHLO_WHILE STABLEHLO_GATHER "
        "STABLEHLO_TRANSPOSE DILATE STABLEHLO_RNG_BIT_GENERATOR REDUCE_WINDOW STABLEHLO_COMPOSITE STABLEHLO_SHIFT_LEFT "
        "STABLEHLO_CBRT STABLEHLO_CASE").split()
OP_FULLY_CONNECTED, OP_CUSTOM, OP_DEQUANTIZE, OP_COMPOSITE, OP_TOPK_V2 = 9, 32, 6, 206, 48
TENSOR_TYPES = ("FLOAT32 FLOAT16 INT32 UINT8 INT64 STRING BOOL INT16 COMPLEX64 INT8 FLOAT64 COMPLEX128 UINT64 RESOURCE "
                "VARIANT UINT32 UINT16 INT4 BFLOAT16 INT2 UINT4 FLOAT8_E4M3FN FLOAT8_E5M2").split()
FLOAT_WEIGHT_TYPES = {"FLOAT32", "FLOAT16", "BFLOAT16", "FLOAT64"}
BUILTIN_OPTIONS2_COMPOSITE = 21  # BuiltinOptions2.StableHLOCompositeOptions
QDETAILS_BLOCKWISE = 2           # QuantizationDetails.BlockwiseQuantization
LITERTLM_MAGIC = b"LITERTLM"
HDR_END_LOC, HDR_BEGIN = 24, 32
SECTION_TYPES = ("NONE GenericBinaryData Deprecated TFLiteModel SP_Tokenizer LlmMetadataProto HF_Tokenizer_Zlib "
                 "TFLiteWeights EmbeddingMetadataProto ExecutorMetadataProto Text2SpeechMetadataProto "
                 "Speech2TextMetadataProto Text2ImageMetadataProto Any2AnyMetadataProto").split()
VDATA_FMT = {1: "<B", 2: "<b", 3: "<H", 4: "<h", 5: "<I", 6: "<i", 7: "<f", 8: "<?", 10: "<Q", 11: "<q", 12: "<d"}
MODEL_TYPES = {1: "generic_model", 2: "gemma3n", 3: "function_gemma", 4: "gemma3", 5: "qwen3", 7: "qwen2p5",
               8: "gemma4", 9: "fast_vlm", 11: "lfm2", 12: "minicpm5", 13: "minicpmv4"}
STATE_TYPES = {0: "unspecified", 1: "global_key", 2: "global_value", 3: "local_key", 4: "local_value",
               5: "linear_attention"}

KV_COMPOSITES = ("odml.cache_update",)
STATE_OP_WORDS = ("short_conv", "gated_delta", "delta_rule", "ssm", "mamba", "selective_scan", "linear_attention",
                  "recurrent", "conv_state")
MOE_OP_WORDS = ("moe",)
MOE_WALK_DEPTH = 6
TYPED_FAMILIES = (("function_gemma", r"function-?gemma"), ("gemma3n", r"gemma-?3n"), ("gemma4", r"gemma-?4"),
                  ("gemma3", r"gemma-?3(?!n)"), ("qwen2p5", r"qwen-?2[._p]?5"), ("qwen3", r"qwen-?3"),
                  ("fast_vlm", r"fast-?vlm"), ("lfm2", r"lfm-?2"), ("minicpmv4", r"minicpm-?v-?4"),
                  ("minicpm5", r"minicpm-?5"))
TYPED_ADVICE_FAMILIES = (
    ("Qwen3.5 and later", "qwen3", r"qwen-?3(?:\.|p)?[5-9](?![0-9]*b)",
     "LiteRT-LM metadata for Qwen3.5 declares generic_model"),
    ("Qwen3-Coder", None, r"qwen-?3[-_]?coder", "the chat template uses XML tool calls"),
)
WEIGHTS_FLOAT_SHARE_MAX = 0.01
def family_type(name):
  """The LiteRT-LM model type of the family a repo / file name names, or None."""
  n = (name or "").lower()
  return next((t for t, rx in TYPED_FAMILIES if re.search(rx, n)), None)


def typed_advice(name):
  """(label, type or None, why) of the TYPED_ADVICE_FAMILIES entry a repo / file name matches, or None."""
  n = (name or "").lower()
  return next(((label, t, why) for label, t, rx, why in TYPED_ADVICE_FAMILIES if re.search(rx, n)), None)


def is_magic_number(n):
  """LiteRT-LM runtime/executor/magic_number_configs_helper.cc IsMagicNumber: a prime above 10 in a prefill length or a
  KV length is a placeholder the runtime resizes when it loads the model."""
  if not isinstance(n, int) or n < 11 or n % 2 == 0:
    return False
  i = 3
  while i * i <= n:
    if n % i == 0:
      return False
    i += 2
  return True


def magic_default_target(n):
  """GetDefaultTargetNumber of the same file: the largest multiple of 256 below a magic number above 256, else the
  largest power of two not above it (1031 -> 1024, 4099 -> 4096)."""
  if n > 256:
    return n // 256 * 256
  t = 256
  while t > n:
    t //= 2
  return t


def magic_kv_target(kl, max_num_tokens):
  """-> (KV length the runtime gives a magic KV at load, how): GetTargetNumber(magic, requested) with the requested
  context = the bundle's max_num_tokens, else the engine default (engine_settings.cc); an app may ask for another."""
  req = max_num_tokens if max_num_tokens and max_num_tokens > 0 else RUNTIME_DEFAULT_MAX_NUM_TOKENS
  how = "the bundle's max_num_tokens" if max_num_tokens and max_num_tokens > 0 else "the engine's default context"
  if 0 < req < kl:
    return req, how
  return magic_default_target(kl), f"{how} {req} is not below it, so the default target"


def advice_items(j):
  return [i for i in ITEMS if j["items"][i]["status"] == "advice"]


def is_attn_composite(name):
  n = name.lower()
  return n == "odml.runtime_bmm" or "sdpa" in n or "attention" in n and "linear_attention" not in n


def is_state_op(name):
  n = name.lower()
  return any(w in n for w in STATE_OP_WORDS)


class FBError(ValueError):
  pass


def _unpack(fmt, buf, off):
  if isinstance(buf, (bytes, bytearray, memoryview, mmap.mmap)):
    return struct.unpack_from(fmt, buf, off)
  return struct.unpack(fmt, buf[off:off + struct.calcsize(fmt)])


class FB:
  """Read-only flatbuffer access at absolute positions of a buffer (an mmap); [lo, hi) bounds the flatbuffer."""

  def __init__(self, buf, lo, hi):
    self.b, self.lo, self.hi = buf, lo, hi

  def _chk(self, p, n):
    if p < self.lo or p + n > self.hi:
      raise FBError(f"offset {p}+{n} outside [{self.lo},{self.hi})")

  def get(self, fmt, p):
    self._chk(p, struct.calcsize(fmt))
    return _unpack(fmt, self.b, p)[0]

  def root(self):
    return self.lo + self.get("<I", self.lo)

  def field(self, t, i):
    vt = t - self.get("<i", t)
    vlen = self.get("<H", vt)
    o = 4 + 2 * i
    if o + 2 > vlen:
      return 0
    fo = self.get("<H", vt + o)
    return t + fo if fo else 0

  def scalar(self, t, i, fmt, default=0):
    p = self.field(t, i)
    return self.get(fmt, p) if p else default

  def ref(self, t, i):
    p = self.field(t, i)
    return p + self.get("<I", p) if p else 0

  def vector(self, t, i):
    v = self.ref(t, i)
    return (v + 4, self.get("<I", v)) if v else (0, 0)

  def elem(self, start, k):
    p = start + 4 * k
    return p + self.get("<I", p)

  def string_at(self, s):
    n = self.get("<I", s)
    self._chk(s + 4, n)
    return bytes(self.b[s + 4:s + 4 + n]).decode("utf-8", "replace")

  def string(self, t, i):
    s = self.ref(t, i)
    return self.string_at(s) if s else None

  def ints(self, t, i, fmt="i"):
    start, n = self.vector(t, i)
    if not n:
      return []
    self._chk(start, 4 * n)
    return list(_unpack(f"<{n}{fmt}", self.b, start))


def _varint(b, i):
  shift = v = 0
  while True:
    c = b[i]
    i += 1
    v |= (c & 0x7F) << shift
    if c < 0x80:
      return v, i
    shift += 7
    if shift > 63:
      raise ValueError("varint too long")


def pb_fields(b):
  """(field number, wire type, value) of one protobuf message; value = int or bytes."""
  i, n = 0, len(b)
  while i < n:
    key, i = _varint(b, i)
    fn, wt = key >> 3, key & 7
    if wt == 0:
      v, i = _varint(b, i)
    elif wt == 1:
      v, i = b[i:i + 8], i + 8
    elif wt == 2:
      ln, i = _varint(b, i)
      v, i = b[i:i + ln], i + ln
    elif wt == 5:
      v, i = b[i:i + 4], i + 4
    else:
      raise ValueError(f"protobuf wire type {wt}")
    yield fn, wt, v


def parse_llm_metadata(b):
  out = {"llm_model_type": None, "max_num_tokens": None, "min_runtime_version": None}
  for fn, wt, v in pb_fields(b):
    if fn == 5 and wt == 0:
      out["max_num_tokens"] = v
    elif fn == 6 and wt == 2:
      for tfn, twt, _ in pb_fields(v):
        out["llm_model_type"] = MODEL_TYPES.get(tfn, f"type#{tfn}")
        break
      else:
        out["llm_model_type"] = "unset(empty)"
    elif fn == 14 and wt == 2:
      out["min_runtime_version"] = v.decode("utf-8", "replace")
  return out


def parse_executor_metadata(b):
  states = []
  for fn, wt, v in pb_fields(b):
    if fn == 1 and wt == 2:
      for fn2, wt2, v2 in pb_fields(v):
        if fn2 == 2 and wt2 == 2:
          sb = {"decode_input_name": None, "prefill_input_name": None, "type": "unspecified", "sequence_axis": None}
          for fn3, wt3, v3 in pb_fields(v2):
            if fn3 == 1 and wt3 == 2:
              sb["prefill_input_name"] = v3.decode("utf-8", "replace")
            elif fn3 == 3 and wt3 == 2:
              sb["decode_input_name"] = v3.decode("utf-8", "replace")
            elif fn3 == 6 and wt3 == 0:
              sb["type"] = STATE_TYPES.get(v3, f"type#{v3}")
            elif fn3 == 7 and wt3 == 0:
              sb["sequence_axis"] = v3
          states.append(sb)
  return {"state_buffers": states}


class NotBundle(ValueError):
  pass


def read_sections(mm):
  if bytes(mm[:8]) != LITERTLM_MAGIC:
    raise NotBundle("not a .litertlm (no LITERTLM magic)")
  hdr_end = _unpack("<Q", mm, HDR_END_LOC)[0]
  if not HDR_BEGIN < hdr_end <= len(mm):
    raise FBError(f"bad header end {hdr_end}")
  fb = FB(mm, HDR_BEGIN, hdr_end)
  root = fb.root()
  sm = fb.ref(root, 1)
  if not sm:
    raise FBError("no section metadata")
  start, n = fb.vector(sm, 0)
  out = []
  for k in range(n):
    so = fb.elem(start, k)
    items = {}
    istart, ni = fb.vector(so, 0)
    for j in range(ni):
      kv = fb.elem(istart, j)
      key = fb.string(kv, 0)
      vtype = fb.scalar(kv, 1, "<B")
      val = fb.ref(kv, 2)
      if not key or not val:
        continue
      if vtype == 9:
        items[key] = fb.string(val, 0)
      elif vtype in VDATA_FMT:
        items[key] = fb.scalar(val, 0, VDATA_FMT[vtype])
    dt = fb.scalar(so, 3, "<B")
    out.append({"type": SECTION_TYPES[dt] if dt < len(SECTION_TYPES) else f"type#{dt}",
                "begin": fb.scalar(so, 1, "<Q"), "end": fb.scalar(so, 2, "<Q"), "items": items})
  return out


def tflite_census(mm, begin, end):
  """Signature keys, and for the decode signature: inputs, op counts, composite / custom op names, FC weights."""
  if bytes(mm[begin + 4:begin + 8]) != b"TFL3":
    raise FBError("TFLite section has no TFL3 identifier")
  fb = FB(mm, begin, end)
  model = fb.root()
  oc_start, n_oc = fb.vector(model, 1)
  opcodes = []
  for k in range(n_oc):
    oc = fb.elem(oc_start, k)
    code = max(fb.scalar(oc, 0, "<b"), fb.scalar(oc, 3, "<i"))
    opcodes.append((code, fb.string(oc, 1) if code == OP_CUSTOM else None))
  sg_start, n_sg = fb.vector(model, 2)
  sigs = {}
  sd_start, n_sd = fb.vector(model, 7)
  for k in range(n_sd):
    sd = fb.elem(sd_start, k)
    key = fb.string(sd, 2) or f"sig{k}"
    sigs[key] = {"sd": sd, "subgraph": fb.scalar(sd, 4, "<I")}
  out = {"subgraphs": n_sg, "signatures": sorted(sigs, key=_sig_order), "decode": None}
  dkey = "decode" if "decode" in sigs else next((s for s in sorted(sigs) if s.startswith("decode")), None)
  if dkey is None:
    return out
  sd, sgi = sigs[dkey]["sd"], sigs[dkey]["subgraph"]
  if sgi >= n_sg:
    raise FBError(f"decode subgraph {sgi} of {n_sg}")
  sg = fb.elem(sg_start, sgi)
  t_start, n_t = fb.vector(sg, 0)

  def tensor(ti):
    if not 0 <= ti < n_t:
      raise FBError(f"tensor {ti} of {n_t}")
    return fb.elem(t_start, ti)

  def ttype(t):
    c = fb.scalar(t, 1, "<b")
    return TENSOR_TYPES[c] if 0 <= c < len(TENSOR_TYPES) else f"type#{c}"

  inputs = {}
  in_start, n_in = fb.vector(sd, 0)
  for k in range(n_in):
    tm = fb.elem(in_start, k)
    nm = fb.string(tm, 0)
    t = tensor(fb.scalar(tm, 1, "<I"))
    inputs[nm] = {"shape": fb.ints(t, 0), "dtype": ttype(t)}
  ops, comps, customs = {}, {}, {}
  fc_w, blocks = {}, {}
  producer, made_by = {}, {}
  op_list = []
  o_start, n_o = fb.vector(sg, 3)
  for k in range(n_o):
    op = fb.elem(o_start, k)
    oi = fb.scalar(op, 0, "<I")
    code, cname = opcodes[oi] if oi < len(opcodes) else (-1, None)
    name = _BOP[code] if 0 <= code < len(_BOP) else f"op#{code}"
    ops[name] = ops.get(name, 0) + 1
    c = None
    if code == OP_COMPOSITE and fb.scalar(op, 11, "<B") == BUILTIN_OPTIONS2_COMPOSITE:
      opt = fb.ref(op, 12)
      c = (fb.string(opt, 0) if opt else None) or "?"
      comps[c] = comps.get(c, 0) + 1
    elif code == OP_CUSTOM:
      c = cname or "?"
      customs[c] = customs.get(c, 0) + 1
    ins, outs = fb.ints(op, 1), fb.ints(op, 2)
    for o in outs:
      producer[o] = (code, ins)
      made_by[o] = k
    op_list.append((code, ins, outs, c))
  cand, n_moe = moe_router_candidates(op_list, made_by, lambda ti: fb.ints(tensor(ti), 0))
  fc_raw, fc_el = {}, {}
  rt_w, rt_el, rt_n = {}, {}, set()
  for k, (code, ins, _outs, _c) in enumerate(op_list):
    if code != OP_FULLY_CONNECTED or len(ins) < 2 or ins[1] < 0:
      continue
    raw = ttype(tensor(ins[1]))
    fc_raw[raw] = fc_raw.get(raw, 0) + 1
    wi, how = ins[1], ""
    if wi in producer:
      pcode, pins = producer[wi]
      if pcode == OP_DEQUANTIZE and pins and pins[0] >= 0:
        wi, how = pins[0], "dequant:"
      else:
        continue  # an activation, not a weight
    t = tensor(wi)
    key = how + ttype(t)
    fc_w[key] = fc_w.get(key, 0) + 1
    shape = fb.ints(t, 0)
    n_el = 1
    for d in shape:
      n_el *= max(d, 1)
    fc_el[key] = fc_el.get(key, 0) + n_el
    if k in cand and shape and shape[0] == cand[k]:  # output width = the expert count: a router
      rt_w[key] = rt_w.get(key, 0) + 1
      rt_el[key] = rt_el.get(key, 0) + n_el
      rt_n.add(cand[k])
    q = fb.ref(t, 4)
    if q:
      if fb.scalar(q, 4, "<B") == QDETAILS_BLOCKWISE:
        det = fb.ref(q, 5)
        bs = str(fb.scalar(det, 2, "<I")) if det else "?"
      else:
        _, ns = fb.vector(q, 2)
        bs = "per-channel" if ns > 1 else ("per-tensor" if ns == 1 else None)
      if bs:
        blocks[bs] = blocks.get(bs, 0) + 1
  out["decode"] = {"key": dkey, "n_ops": n_o, "inputs": inputs, "ops": ops, "composites": comps, "customs": customs,
                   "fc_weights": fc_w, "fc_elems": fc_el, "fc_raw": fc_raw, "fc_blocks": blocks,
                   "moe": {"ops": n_moe, "router_weights": rt_w, "router_elems": rt_el, "experts": sorted(rt_n)}
                   if n_moe else None}
  return out


def is_moe_op(name):
  n = (name or "").lower()
  return any(w in n for w in MOE_OP_WORDS)


def _walk_back(op_list, made_by, tensors, want):
  """Indices of the ops `want(code)` accepts, found by following the data flow back from `tensors` at most
  MOE_WALK_DEPTH ops. The walk stops at such an op and never goes through an FC, a composite or a custom op."""
  found, seen, frontier = [], set(), [t for t in tensors if t >= 0]
  for _ in range(MOE_WALK_DEPTH):
    nxt = []
    for t in frontier:
      k = made_by.get(t)
      if k is None or k in seen:
        continue
      seen.add(k)
      code, ins = op_list[k][0], op_list[k][1]
      if want(code):
        found.append(k)
      elif code not in (OP_FULLY_CONNECTED, OP_COMPOSITE, OP_CUSTOM):
        nxt.extend(i for i in ins if i >= 0)
    if not nxt:
      break
    frontier = nxt
  return found


def moe_router_candidates(op_list, made_by, shape):
  """-> ({FC op index: expert count}, number of moe ops) of a decode op list [(code, ins, outs, composite/custom
  name)]. A candidate is the FC whose output the TOPK_V2 feeding a moe op picks from; the expert count is that
  TOPK_V2's input width. tflite_census takes a candidate as a router when its weight's output width is that count, so
  an FC of the same width that feeds no such top-k is never one."""
  cand, n_moe = {}, 0
  for code, ins, _outs, name in op_list:
    if code not in (OP_CUSTOM, OP_COMPOSITE) or not is_moe_op(name):
      continue
    n_moe += 1
    for tk in _walk_back(op_list, made_by, ins, lambda c: c == OP_TOPK_V2):
      t_ins = op_list[tk][1]
      shp = shape(t_ins[0]) if t_ins and t_ins[0] >= 0 else []
      if not shp:
        continue
      for fk in _walk_back(op_list, made_by, t_ins[:1], lambda c: c == OP_FULLY_CONNECTED):
        cand[fk] = shp[-1]
  return cand, n_moe


def _sig_order(s):
  m = re.search(r"(\d+)$", s)
  return (re.sub(r"_?\d+$", "", s), int(m.group(1)) if m else -1)


def inspect(path):
  """The facts of one local .litertlm (dict)."""
  with open(path, "rb") as f:
    size = os.fstat(f.fileno()).st_size
    if size < 64:
      raise NotBundle(f"{size} bytes")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
      return inspect_buffer(mm, size, path)
    finally:
      mm.close()


def inspect_buffer(mm, size, path):
  """Read graph and metadata facts from the mapped bundle."""
  if size < 64:
    raise NotBundle(f"{size} bytes")
  secs = read_sections(mm)
  facts = {"path": path, "size": size, "sections": [
      {"type": s["type"], "bytes": s["end"] - s["begin"], **({"model_type": s["items"]["model_type"]}
                                                              if "model_type" in s["items"] else {}),
       **({"prefer_activation_type": s["items"]["prefer_activation_type"]}
          if "prefer_activation_type" in s["items"] else {})} for s in secs]}
  for s in secs:
    if s["end"] > size or s["begin"] > s["end"]:
      raise FBError(f"section {s['type']} [{s['begin']},{s['end']}) outside the file ({size})")
  llm = next((s for s in secs if s["type"] == "LlmMetadataProto"), None)
  facts["llm"] = parse_llm_metadata(bytes(mm[llm["begin"]:llm["end"]])) if llm else None
  ex = next((s for s in secs if s["type"] == "ExecutorMetadataProto"), None)
  facts["executor"] = parse_executor_metadata(bytes(mm[ex["begin"]:ex["end"]])) if ex else None
  tfl = [s for s in secs if s["type"] == "TFLiteModel"]
  pd = [s for s in tfl if str(s["items"].get("model_type", "")).lower() == "tf_lite_prefill_decode"]
  if not pd:
    untyped = [s for s in tfl if "model_type" not in s["items"]]
    pd = sorted(untyped, key=lambda s: s["end"] - s["begin"], reverse=True)[:1]
  facts["artisan"] = any("artisan" in str(s["items"].get("model_type", "")).lower() for s in tfl)
  facts["external_weights"] = any(s["type"] == "TFLiteWeights" for s in secs)
  if pd:
    s = pd[0]
    facts["prefill_decode"] = {"bytes": s["end"] - s["begin"],
                               "prefer_activation_type": s["items"].get("prefer_activation_type")}
    facts["graph"] = tflite_census(mm, s["begin"], s["end"])
  else:
    facts["prefill_decode"] = None
    facts["graph"] = None
  return facts


def _kv_split(facts):
  """-> (k_inputs, v_inputs, state_inputs, sources): decode input names by role."""
  dec = facts["graph"]["decode"]
  names = [n for n in dec["inputs"]]
  meta = {}
  for sb in (facts.get("executor") or {}).get("state_buffers", []):
    if sb.get("decode_input_name"):
      meta[sb["decode_input_name"]] = sb
  k, v, st = [], [], []
  for n in names:
    m = meta.get(n)
    if m:
      t = m["type"]
      if t in ("global_key", "local_key"):
        k.append(n)
      elif t in ("global_value", "local_value"):
        v.append(n)
      elif t == "linear_attention":
        st.append(n)
      elif re.match(r"kv_cache_k_", n):
        k.append(n)
      elif re.match(r"kv_cache_v_", n):
        v.append(n)
      elif n.startswith("kv_cache_"):
        st.append(n)
      continue
    if re.match(r"kv_cache_k(_|$)", n):
      k.append(n)
    elif re.match(r"kv_cache_v(_|$)", n):
      v.append(n)
    elif n.startswith("kv_cache_") or any(w in n for w in ("conv_state", "ssm_state", "recurrent_state")):
      st.append(n)
  return k, v, st, ("executor metadata" if meta else "input names")


def kv_length(facts, k_inputs):
  dec = facts["graph"]["decode"]
  mask = next((x for n, x in dec["inputs"].items() if "mask" in n.lower()), None)
  if mask and mask["shape"]:
    return mask["shape"][-1], "mask"
  meta = {sb["decode_input_name"]: sb for sb in (facts.get("executor") or {}).get("state_buffers", [])
          if sb.get("decode_input_name")}
  lens = []
  for n in k_inputs:
    shp = dec["inputs"][n]["shape"]
    ax = (meta.get(n) or {}).get("sequence_axis")
    if ax is not None and 0 <= ax < len(shp):
      lens.append(shp[ax])
    elif len(shp) > 1:
      lens.append(max(shp[1:]))
  return (max(lens), "kv input") if lens else (None, None)


def judge(facts, name=None):
  """-> {"applies": bool, "why": str, "items": {item: {"status": ok|missing|n/a|advice, "detail": str}}}

  name = the repo / path in repo (or a file name) for `typed`: a generic_model bundle misses `typed` only when the name
  marks a family the runtime has a type for (TYPED_FAMILIES); a family in TYPED_ADVICE_FAMILIES gets `advice` (never a
  stop item); None = no name known, any generic_model misses it."""
  items = {i: {"status": "n/a", "detail": ""} for i in ITEMS}
  g = facts.get("graph")
  if facts.get("artisan"):
    return {"applies": False, "why": "artisan bundle", "items": items}
  if not g:
    return {"applies": False, "why": "no tf_lite_prefill_decode section (not a text decoder)", "items": items}
  dec = g.get("decode")
  if not dec:
    return {"applies": False, "why": "no decode signature in the prefill/decode graph", "items": items}
  if any("dispatch" in c.lower() for c in dec["customs"]):
    return {"applies": False, "why": "NPU AOT graph (DISPATCH_OP)", "items": items}
  k, v, st, src = _kv_split(facts)
  kv_target = None  # the size a magic-number KV gets at load, when there is one
  comps, customs, ops = dec["composites"], dec["customs"], dec["ops"]
  n_cache = sum(n for c, n in comps.items() if c in KV_COMPOSITES)
  n_attn = sum(n for c, n in comps.items() if is_attn_composite(c))
  n_state = sum(n for c, n in comps.items() if is_state_op(c)) + sum(n for c, n in customs.items() if is_state_op(c))
  dus, bmm = ops.get("DYNAMIC_UPDATE_SLICE", 0), ops.get("BATCH_MATMUL", 0)
  if k:
    items["kv_composite"] = ({"status": "ok", "detail": f"odml.cache_update {n_cache} for {len(k)} K caches"}
                             if n_cache >= len(k) else
                             {"status": "missing", "detail": f"odml.cache_update {n_cache} for {len(k)} K caches, "
                                                            f"DYNAMIC_UPDATE_SLICE {dus}"})
    items["attn_composite"] = ({"status": "ok", "detail": f"attention composites {n_attn} for {len(k)} K caches"}
                               if n_attn >= len(k) else
                               {"status": "missing", "detail": f"attention composites {n_attn} for {len(k)} K caches, "
                                                              f"BATCH_MATMUL {bmm}"})
    kl, ksrc = kv_length(facts, k)
    if kl is not None:
      eff, how = kl, ""
      if is_magic_number(kl):
        eff, by = magic_kv_target(kl, (facts.get("llm") or {}).get("max_num_tokens"))
        kv_target = eff
        how = f"; a magic number, the runtime sizes it to {eff} at load ({by})"
      items["kv_len"] = ({"status": "ok", "detail": f"{kl} ({ksrc}{how})"} if eff <= KV_LEN_MAX else
                         {"status": "missing", "detail": f"{kl} ({ksrc}{how}) > {KV_LEN_MAX}"})
  if st:
    ops_named = ", ".join(f"{c} {n}" for c, n in sorted({**comps, **customs}.items()) if is_state_op(c)) or "none"
    items["state_composite"] = ({"status": "ok", "detail": f"state ops {n_state} for {len(st)} state inputs ({ops_named})"}
                                if n_state >= len(st) else
                                {"status": "missing", "detail": f"state ops {n_state} for {len(st)} state inputs "
                                                               f"({ops_named}; roles from {src})"})
  pre = sorted({int(m.group(1)) for s in g["signatures"] for m in [re.match(r"prefill\D*?(\d+)$", s)] if m})
  magic_pre = {n: min(magic_default_target(n), kv_target or magic_default_target(n)) for n in pre
               if is_magic_number(n)}
  if 1024 in pre:
    items["prefill_1024"] = {"status": "ok", "detail": "prefill_1024"}
  elif 1024 in magic_pre.values():
    n = next(n for n, t in magic_pre.items() if t == 1024)
    items["prefill_1024"] = {"status": "ok", "detail": f"prefill_{n} (a magic number, the runtime sizes it to 1024 "
                                                       f"at load)"}
  else:
    items["prefill_1024"] = {"status": "missing", "detail": f"prefill lengths {pre or 'none'}" + (
        "; magic numbers sized at load: " + ", ".join(f"{n} -> {t}" for n, t in magic_pre.items()) if magic_pre
        else "")}
  mt = (facts.get("llm") or {}).get("llm_model_type")
  adv = typed_advice(name) if name is not None else None
  if mt and mt not in ("generic_model", "unset(empty)"):
    items["typed"] = {"status": "ok", "detail": mt}
  elif adv:
    label, t, why = adv
    items["typed"] = {"status": "advice", "detail": f"{mt or 'unset'}; {label}: {why}"
                                                    + (f"; the fast file's type: {t}" if t else "")}
  else:
    fam = family_type(name) if name is not None else None
    if name is None or fam:
      items["typed"] = {"status": "missing", "detail": (mt or "unset") + (
          f" (the runtime has the {fam} type for this family; a type change moves three GPU-executor defaults)"
          if fam else "")}
    else:
      items["typed"] = {"status": "n/a", "detail": f"{mt or 'unset'}; no LiteRT-LM model type for this family "
                                                   f"(by name)"}
  if dec["fc_weights"]:
    items["weights"] = weights_item(dec)
  return {"applies": True, "why": "", "items": items}


def _is_float(key):
  return key.split(":")[-1] in FLOAT_WEIGHT_TYPES


def weights_item(dec):
  """The `weights` item of a decode census: float MoE routers set aside first (advice), then the float share of the
  other FC weight elements against WEIGHTS_FLOAT_SHARE_MAX."""
  fcw, fce = dec["fc_weights"], dec.get("fc_elems") or {}
  moe = dec.get("moe") or {}
  rw = {t: n for t, n in (moe.get("router_weights") or {}).items() if _is_float(t)}
  rel = {t: n for t, n in (moe.get("router_elems") or {}).items() if _is_float(t)}
  rest_w = {t: n - rw.get(t, 0) for t, n in fcw.items() if n - rw.get(t, 0) > 0}
  rest_e = {t: n - rel.get(t, 0) for t, n in fce.items()}
  fl = {t: n for t, n in rest_w.items() if _is_float(t)}
  tot = sum(rest_e.values())
  share = sum(n for t, n in rest_e.items() if _is_float(t)) / tot if tot else (1.0 if fl else 0.0)
  under = share <= WEIGHTS_FLOAT_SHARE_MAX
  if not rw:
    if not fl:
      return {"status": "ok", "detail": _fmt_counts(fcw)}
    return {"status": "ok" if under else "missing",
            "detail": f"float FC weights {_fmt_counts(fl)} of {sum(fcw.values())} ({_pct(share)} of the FC weight "
                      f"elements)"}
  r_el, all_el = sum(rel.values()), sum(fce.values())
  routers = (f"MoE routers kept float, not counted: {_fmt_counts(rw)} (width {'/'.join(map(str, moe.get('experts') or []))}"
             f" = the experts the moe op's top-k picks from; {r_el:,} elements, {_pct(r_el / all_el if all_el else 0)}"
             f" of the FC weight elements)")
  rest = (f"float FC weights {_fmt_counts(fl)} of the other {sum(rest_w.values())} ({_pct(share)} of their elements)"
          if fl else f"the other FC weights: {_fmt_counts(rest_w) or 'none'}")
  if under:
    return {"status": "advice", "detail": f"{routers}; {rest}"}
  return {"status": "missing", "detail": f"{rest}; {routers}"}


def _pct(x):
  return f"{x * 100:.3g}%"


def _fmt_counts(d):
  return " ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda x: -x[1]))


def missing_items(j):
  return [i for i in ITEMS if j["items"][i]["status"] == "missing"]


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("file")
  parser.add_argument("--json", action="store_true")
  args = parser.parse_args()
  try:
    facts = inspect(args.file)
  except Exception as error:
    print(f"{args.file}: {type(error).__name__}: {error}", file=sys.stderr)
    return 1
  result = judge(facts, name=os.path.basename(args.file))
  result.update(file=args.file, missing=missing_items(result), advice=advice_items(result))
  if args.json:
    print(json.dumps(dict(result, facts=facts), ensure_ascii=False, default=str))
  else:
    print(args.file)
    if not result["applies"]:
      print(f"  n/a: {result['why']}")
    for key, item in result["items"].items():
      print(f"  {key:16s} {item['status']:8s} {item['detail']}")
  return 2 if result["missing"] else 0


if __name__ == "__main__":
  sys.exit(main())
