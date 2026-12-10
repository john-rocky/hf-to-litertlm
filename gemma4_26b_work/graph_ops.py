"""Read the operator histogram for a decoder signature, followed by input diagnostics."""
import collections
import io
import json
import mmap
import sys

from ai_edge_litert import schema_py_generated as S
from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder import litertlm_peek as peek
from litert_lm_builder import litertlm_builder as lm

if not hasattr(schema, 'VDataCreator') and hasattr(schema, 'VdataCreator'):
    schema.VDataCreator = schema.VdataCreator  # the generated object API calls a name the schema spells VdataCreator
path = sys.argv[1]
want = sys.argv[2] if len(sys.argv) > 2 else 'decode'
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
sig = None
for i in range(m.SignatureDefsLength()):
    sd = m.SignatureDefs(i)
    if sd.SignatureKey().decode() == want:
        sig = sd
if sig is None:
    sys.exit(f'no signature {want}')
g = m.Subgraphs(sig.SubgraphIndex())


def opname(op):
    c = codes[op.OpcodeIndex()]
    code = max(c.BuiltinCode(), c.DeprecatedBuiltinCode())
    name = OPS.get(code, str(code))
    if name == 'CUSTOM':
        return 'CUSTOM:' + c.CustomCode().decode()
    if name == 'STABLEHLO_COMPOSITE':
        o = op.BuiltinOptions2()
        if o is not None:
            co = S.StableHLOCompositeOptions()
            co.Init(o.Bytes, o.Pos)
            return 'COMPOSITE:' + co.Name().decode()
    return name


def has_data(t):
    b = m.Buffers(g.Tensors(t).Buffer())
    return bool(b.Size() or b.DataLength())


inputs = {g.Inputs(i) for i in range(g.InputsLength())}
produced = set()
count = collections.Counter()
odd = []
for k in range(g.OperatorsLength()):
    op = g.Operators(k)
    name = opname(op)
    count[name] += 1
    ins = [op.Inputs(i) for i in range(op.InputsLength())]
    for pos, t in enumerate(ins):
        if t < 0:
            odd.append(dict(op=k, name=name, input=pos, why='index -1'))
        elif t not in inputs and t not in produced and not has_data(t):
            odd.append(dict(op=k, name=name, input=pos, tensor=g.Tensors(t).Name().decode(), why='not produced'))
    for i in range(op.OutputsLength()):
        produced.add(op.Outputs(i))
print(json.dumps(dict(bundle=path, signature=want, subgraph=sig.SubgraphIndex(), operators=g.OperatorsLength(),
                      tensors=g.TensorsLength())))
print(json.dumps(dict(count=dict(sorted(count.items())))))
for o in odd:
    print(json.dumps(o))
TYPES = {v: k for k, v in vars(S.TensorType).items() if not k.startswith('_')}
for want_op in sys.argv[3:]:  # optional op names to dump with their inputs
    for k in range(g.OperatorsLength()):
        op = g.Operators(k)
        if opname(op) != want_op:
            continue
        ins = []
        for i in range(op.InputsLength()):
            t = op.Inputs(i)
            if t < 0:
                ins.append(None)
                continue
            tt = g.Tensors(t)
            shp = [tt.Shape(j) for j in range(tt.ShapeLength())]
            item = dict(name=tt.Name().decode()[-60:], type=TYPES.get(tt.Type()), shape=shp, const=has_data(t))
            if has_data(t) and tt.Type() == S.TensorType.FLOAT32 and not shp:
                b = m.Buffers(tt.Buffer())
                raw = (view[b.Offset():b.Offset() + b.Size()].tobytes() if b.Size() else b.DataAsNumpy().tobytes())
                item['value'] = float(__import__('numpy').frombuffer(raw, dtype='float32')[0])
            ins.append(item)
        outs = [g.Tensors(op.Outputs(i)).Name().decode()[-60:] for i in range(op.OutputsLength())]
        print(json.dumps(dict(op=k, name=want_op, inputs=ins, outputs=outs)))
