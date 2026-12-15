#!/usr/bin/env python3
"""gpu_graph_moe.py clone ARGS... | cache ARGS...

Runs hf-to-litertlm's tools/gpu_graph/prefill_bucket_clone.py (`clone`, its own arguments: tflite SRC DST --lengths
1024 --source prefill_128 --report R.json) or cache_variant.py (`cache`, its own arguments: SRC DST --cache 2048 --report
R.json [--dry-run]) with what MiniCPM5-15B-A2.5B's graph needs and the tools do not handle yet. The tools are imported
from that directory and not changed on disk.

Three more ops in the length propagation (the MoE layers' router and expert call; any other op still stops the tool):
  TOPK_V2     top-k over the last (expert) dim; k is a constant. Both outputs keep the input's length structure; a
              top-k over the length dim stops the tool.
  ONE_HOT     indices -> one-hot along `axis` (-1 in this graph). The length dim moves up by one when the new axis is
              inserted before it. depth / on / off must not carry the length.
  CUSTOM moe  (hidden [1, T, D], top weights [1, T, k], top ids [1, T, k], expert weights and scales) -> [1, T, D]:
              inputs 1 and 2 must carry the length as input 0 does, the weights must not; output 0 keeps input 0's
              structure. Its custom options (activation, hidden_dim, model_dim, num_active_experts, num_experts,
              renormalized_top_weights, weight_type) hold no length, so the copy keeps them.
For `cache` only: cache_variant.py refuses every STABLEHLO_COMPOSITE, because it replaces each subgraph in place and
cannot place copies of decompositions. The author's graph carries odml.rms_norm composites whose inputs never carry the
cache length C; such a composite keeps calling its decomposition unchanged (no copy is needed). The refusal is narrowed
to composites with an input that carries C: they still stop the tool. This is done on cache_variant.py's text at load
time, and the replacement must match exactly once.
"""
import os
import sys
import types

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "gpu_graph")
sys.path.insert(0, TOOLS)
import prefill_bucket_clone as PB  # noqa: E402
import gpu_graph_retrofit as R  # noqa: E402

OP = PB.OP
NOT_HANDLED = "op type not handled by the T propagation"
_fail = PB.Propagation.fail
_composite = PB.Propagation.composite


def _custom_name(M, op):
  return R.name_of(M.m.operatorCodes[op.opcodeIndex].customCode)


def fail(self, oi, msg):
  if msg != NOT_HANDLED:
    return _fail(self, oi, msg)
  sg, M = self.sg, self.M
  op = sg.operators[oi]
  code = M.opcode(op)
  ins = list(op.inputs)
  sts = [self.st.get(t) if t >= 0 else None for t in ins]
  if code == OP.TOPK_V2:
    in0 = PB.shp(sg, ins[0])
    k = M.const(sg, ins[1])
    if k is None or sts[1] is not None:
      return _fail(self, oi, "TOPK_V2 k is not a constant")
    if sts[0] is not None and sts[0][0] == len(in0) - 1:
      return _fail(self, oi, "TOPK_V2 over the length dim")
    out = in0[:-1] + [int(k.reshape(-1)[0])]
    for t in op.outputs:
      self.check(oi, t, sts[0], out)
    self.notes["TOPK_V2"] += 1
    return None
  if code == OP.ONE_HOT:
    if any(s is not None for s in sts[1:]):
      return _fail(self, oi, "ONE_HOT depth / on / off carry the length")
    in0 = PB.shp(sg, ins[0])
    depth = M.const(sg, ins[1])
    if depth is None:
      return _fail(self, oi, "ONE_HOT depth is not a constant")
    axis = op.builtinOptions.axis
    axis = len(in0) if axis == -1 else axis
    out = in0[:axis] + [int(depth.reshape(-1)[0])] + in0[axis:]
    st = None
    if sts[0] is not None:
      j, o, i = sts[0]
      st = (j if j < axis else j + 1, o, i)
    self.check(oi, op.outputs[0], st, out)
    self.notes["ONE_HOT"] += 1
    return None
  if code == OP.CUSTOM and _custom_name(M, op) == "moe":
    if any(s is not None for s in sts[3:]):
      return _fail(self, oi, "moe weights carry the length")
    if not (sts[1] == sts[0] and sts[2] == sts[0]):
      return _fail(self, oi, f"moe routing inputs {sts[1:3]} do not carry the length as the hidden input {sts[0]}")
    if len(op.outputs) != 1:
      return _fail(self, oi, "moe with more than one output")
    self.check(oi, op.outputs[0], sts[0], PB.shp(sg, ins[0]))
    self.notes["CUSTOM:moe"] += 1
    return None
  return _fail(self, oi, msg)


def composite_c_free(self, oi, op, ins, sts):
  if all(s is None for s in sts):
    for t in op.outputs:
      self.check(oi, t, None)
    self.notes["COMPOSITE(C-free, decomposition kept):" + R.name_of(op.builtinOptions2.name)] += 1
    return None
  return self.fail(oi, "composite with an input that carries the cache length (cache_variant.py places no decomposition copies)")


def main():
  if len(sys.argv) < 2 or sys.argv[1] not in ("clone", "cache"):
    raise SystemExit(__doc__)
  mode = sys.argv.pop(1)
  PB.Propagation.fail = fail
  if mode == "clone":
    sys.argv[0] = os.path.join(TOOLS, "prefill_bucket_clone.py")
    return PB.main()
  PB.Propagation.composite = composite_c_free
  path = os.path.join(TOOLS, "cache_variant.py")
  text = open(path).read()
  old = ("            if M.opcode(op) == PB.OP.STABLEHLO_COMPOSITE:\n"
         "                raise PB.CloneError(f\"subgraph {si} has STABLEHLO_COMPOSITE ops (decompositions are not handled here)\")\n")
  if text.count(old) != 1:
    raise SystemExit("cache_variant.py: the composite refusal is not where this wrapper expects it")
  text = text.replace(old, "            pass  # composites: decided per op by gpu_graph_moe.composite_c_free\n")
  mod = types.ModuleType("cache_variant")
  mod.__file__ = path
  exec(compile(text, path + " (gpu_graph_moe)", "exec"), mod.__dict__)
  if mod.PB is not PB or not mod.PB.ALLOW_CONTRACT:
    raise SystemExit("cache_variant.py did not take the patched prefill_bucket_clone module")
  sys.argv[0] = path
  return mod.main()


if __name__ == "__main__":
  sys.exit(main())
