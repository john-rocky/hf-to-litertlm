"""Check every decoder signature for a composite that reads a constant first input.

The second argument sets the minimum number of scalar 0.001 multiplies per signature.
Use zero for the full decoder.
"""
import io
import json
import mmap
import sys

import numpy as np
from ai_edge_litert import schema_py_generated as S
from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder import litertlm_peek as peek
from litert_lm_builder import litertlm_builder as lm

if not hasattr(schema, 'VDataCreator') and hasattr(schema, 'VdataCreator'):
    schema.VDataCreator = schema.VdataCreator  # the generated object API calls a name the schema spells VdataCreator
path, need = sys.argv[1], int(sys.argv[2])
root = schema.LiteRTLMMetaDataT.InitFromObj(peek.read_litertlm_header(path, io.StringIO()))
dec = None
for s in root.sectionMetadata.objects:
    items = {}
    for raw in s.items or []:
        md = lm.Metadata.from_key_value_pair(raw)
        items[md.key] = md.value.decode() if isinstance(md.value, bytes) else md.value
    if items.get('model_type') == 'tf_lite_prefill_decode':
        dec = (s.beginOffset, s.endOffset)
if dec is None:
    sys.exit('no decoder section')
with open(path, 'rb') as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
view = memoryview(mm)[dec[0]:dec[1]]
m = S.Model.GetRootAsModel(view, 0)
OPS = {v: k for k, v in vars(S.BuiltinOperator).items() if not k.startswith('_')}
codes = [m.OperatorCodes(i) for i in range(m.OperatorCodesLength())]


def opname(op):
    c = codes[op.OpcodeIndex()]
    name = OPS.get(max(c.BuiltinCode(), c.DeprecatedBuiltinCode()), '?')
    if name == 'STABLEHLO_COMPOSITE':
        o = op.BuiltinOptions2()
        if o is not None:
            co = S.StableHLOCompositeOptions()
            co.Init(o.Bytes, o.Pos)
            return 'COMPOSITE:' + co.Name().decode()
    return name


ok = True
for i in range(m.SignatureDefsLength()):
    sd = m.SignatureDefs(i)
    g = m.Subgraphs(sd.SubgraphIndex())

    def const(t):
        b = m.Buffers(g.Tensors(t).Buffer())
        return bool(b.Size() or b.DataLength())

    def scalar(t):
        tt = g.Tensors(t)
        if tt.Type() != S.TensorType.FLOAT32 or tt.ShapeLength() > 1 or (tt.ShapeLength() == 1 and tt.Shape(0) != 1):
            return None
        b = m.Buffers(tt.Buffer())
        raw = view[b.Offset():b.Offset() + b.Size()].tobytes() if b.Size() else b.DataAsNumpy().tobytes()
        return float(np.frombuffer(raw, dtype='float32')[0]) if len(raw) == 4 else None

    bad, muls = [], 0
    for k in range(g.OperatorsLength()):
        op = g.Operators(k)
        name = opname(op)
        ins = [op.Inputs(j) for j in range(op.InputsLength())]
        if name.startswith('COMPOSITE:') and ins and ins[0] >= 0 and const(ins[0]):
            bad.append(dict(op=k, name=name, tensor=g.Tensors(ins[0]).Name().decode()[-60:]))
        if name == 'MUL' and any(t >= 0 and const(t) and scalar(t) is not None and abs(scalar(t) - 1e-3) < 1e-9
                                 for t in ins):
            muls += 1
    sig_ok = not bad and muls >= need
    ok &= sig_ok
    print(json.dumps(dict(signature=sd.SignatureKey().decode(), operators=g.OperatorsLength(), scale_muls=muls,
                          const_composite_inputs=bad, ok=sig_ok)))
print('PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
