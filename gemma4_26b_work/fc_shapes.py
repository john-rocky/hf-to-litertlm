"""fc_shapes.py <bundle.litertlm> [signature] [max_fc]: every FULLY_CONNECTED of one signature (default decode) of the
decoder section, in op order, with its weight shape and dtype and the ops that read its output (by name). Answers
whether q/k/v (and gate/up) are one FC each layer. Reads in place (graph_ops.py's section code). JSON lines; exit 0."""
import io
import json
import mmap
import sys

from ai_edge_litert import schema_py_generated as S
from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder import litertlm_peek as peek
from litert_lm_builder import litertlm_builder as lm

if not hasattr(schema, 'VDataCreator') and hasattr(schema, 'VdataCreator'):
    schema.VDataCreator = schema.VdataCreator
path = sys.argv[1]
want = sys.argv[2] if len(sys.argv) > 2 else 'decode'
max_fc = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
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
TYPES = {v: k for k, v in vars(S.TensorType).items() if not k.startswith('_')}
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


readers = {}
for i in range(g.OperatorsLength()):
    op = g.Operators(i)
    for k in range(op.InputsLength()):
        t = op.Inputs(k)
        if t >= 0:
            readers.setdefault(t, []).append(f'{i}:{opname(op)}')
n = 0
for i in range(g.OperatorsLength()):
    op = g.Operators(i)
    if opname(op) != 'FULLY_CONNECTED':
        continue
    w = g.Tensors(op.Inputs(1))
    out = op.Outputs(0)
    print(json.dumps({'op': i, 'weight': w.Name().decode(), 'shape': w.ShapeAsNumpy().tolist(),
                      'dtype': TYPES.get(w.Type(), w.Type()), 'out_shape': g.Tensors(out).ShapeAsNumpy().tolist(),
                      'read_by': readers.get(out, [])}))
    n += 1
    if n >= max_fc:
        break
