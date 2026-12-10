"""Inspect bundle sections and quantify physical TFLite buffers without loading weights."""
from collections import Counter
import hashlib
import io
import json
import mmap
from pathlib import Path
import sys
import zlib
import numpy as np
from flatbuffers import flexbuffers
from ai_edge_litert import schema_py_generated as tfl
from litert_lm_builder import litertlm_peek as peek
from litert_lm_builder import litertlm_header_schema_py_generated as lm


def enum_names(enum_type):
    return {v:k for k,v in vars(enum_type).items() if isinstance(v,int)}


types = enum_names(tfl.TensorType)
op_names = enum_names(tfl.BuiltinOperator)


def describe(graph, idx):
    if idx < 0:
        return {'index':idx,'type':'ABSENT'}
    t = graph.Tensors(idx)
    q = t.Quantization()
    desc = dict(index=idx, name=t.Name().decode(), shape=[t.Shape(j) for j in range(t.ShapeLength())],
                type=types[t.Type()], buffer=t.Buffer(), granularity='none')
    if q is None:
        return desc
    if q.DetailsType()==tfl.QuantizationDetails.BlockwiseQuantization:
        b = tfl.BlockwiseQuantization()
        d = q.Details()
        b.Init(d.Bytes, d.Pos)
        desc.update(granularity='blockwise', block_size=b.BlockSize(),
                    block_shape=[b.BlockShape(j) for j in range(b.BlockShapeLength())],
                    scale_index=b.Scales(),scale_type=types[graph.Tensors(b.Scales()).Type()],
                    axis=q.QuantizedDimension())
    elif q.ScaleLength():
        desc.update(granularity='per-channel' if q.ScaleLength()>1 else 'per-tensor',
                    scale_type='FLOAT32',scales=q.ScaleLength(),axis=q.QuantizedDimension())
    return desc


def inspect_model(mm, base, section):
    model=tfl.Model.GetRootAs(mm,base)
    weights, scales={}, {}
    scale_minima={}
    matrix_uses={}
    def record(store, tensor):
        b=model.Buffers(tensor.Buffer())
        # Offsets/lengths identify shared physical buffers within a section.
        length=b.Size() or b.DataLength()
        if length:
            pos=b.Offset() or b._tab.Vector(b._tab.Offset(4))
            store[pos]=length
            return pos, length
    for gi in range(model.SubgraphsLength()):
        graph=model.Subgraphs(gi)
        for ti in range(graph.TensorsLength()):
            t=graph.Tensors(ti)
            if t.Type()!=tfl.TensorType.INT4: continue
            record(weights,t)
            desc=describe(graph,ti)
            if 'scale_index' in desc:
                scale=graph.Tensors(desc['scale_index'])
                location=record(scales,scale)
                if location and location not in scale_minima:
                    pos,length=location
                    dtype={tfl.TensorType.FLOAT16:'<f2',tfl.TensorType.FLOAT32:'<f4'}.get(scale.Type())
                    if dtype:
                        offset=pos + base if model.Buffers(scale.Buffer()).Offset() else pos
                        raw=np.frombuffer(mm,dtype=dtype,count=length//np.dtype(dtype).itemsize,offset=offset)
                        scale_minima[location]=float(raw.min())
        for oi in range(graph.OperatorsLength()):
            op=graph.Operators(oi)
            code=model.OperatorCodes(op.OpcodeIndex())
            name=op_names[max(code.BuiltinCode(),code.DeprecatedBuiltinCode())]
            if name=='CUSTOM': name=code.CustomCode().decode()
            slots={'FULLY_CONNECTED':[1],'GATHER':[0],'EMBEDDING_LOOKUP':[1],'moe':([3,5,7] if op.InputsLength()==10 else [3,4,5])}.get(name,[])
            for slot in slots:
                desc=describe(graph,op.Inputs(slot))
                if len(desc.get('shape',[]))<2 or not desc.get('buffer'): continue
                b=model.Buffers(desc['buffer'])
                if b.Size() or b.DataLength():
                    matrix_uses.setdefault((name,desc['buffer']),desc)
    section['constant_matrix_uses']=[dict(op_kind=n,**d) for (n,_),d in matrix_uses.items()]
    section['min_int4_block_scale']=min(scale_minima.values(),default=None)
    section['scale_buffers_below_floor']=sum(v<2**-14 for v in scale_minima.values())
    section.update(int4_bytes=sum(weights.values()),int4_scale_tensor_bytes=sum(scales.values()))
    results=[]
    for si in range(model.SignatureDefsLength()):
        sig=model.SignatureDefs(si)
        key=sig.SignatureKey().decode()
        if 'decode' not in key.lower(): continue
        graph=model.Subgraphs(sig.SubgraphIndex())
        counts=Counter()
        moe,fc=[],[]
        for oi in range(graph.OperatorsLength()):
            op=graph.Operators(oi)
            code=model.OperatorCodes(op.OpcodeIndex())
            name=op_names[max(code.BuiltinCode(),code.DeprecatedBuiltinCode())]
            if name=='CUSTOM': name=code.CustomCode().decode()
            counts[name]+=1
            if name=='moe':
                inputs=[describe(graph,op.Inputs(j)) for j in range(op.InputsLength())]
                moe.append(dict(op=oi,inputs=inputs,weight_type=flexbuffers.Loads(bytes(op.CustomOptionsAsNumpy())).get('weight_type')))
            elif name=='FULLY_CONNECTED':
                fc.append(dict(op=oi,weight=describe(graph,op.Inputs(1))))
        results.append(dict(signature=key,subgraph=sig.SubgraphIndex(),ops=counts,moe=moe,fc=fc))
    section['decode']=results


def main():
    path,tokenizer=sys.argv[1:]
    reference=Path(tokenizer).read_bytes()
    header=peek.read_litertlm_header(path,io.StringIO()).SectionMetadata()
    sections=[]
    with open(path,'rb') as src, mmap.mmap(src.fileno(),0,access=mmap.ACCESS_READ) as mm:
        for i in range(header.ObjectsLength()):
            section=header.Objects(i)
            begin,end=section.BeginOffset(),section.EndOffset()
            kind=enum_names(lm.AnySectionDataType)[section.DataType()]
            row=dict(index=i,model_type=peek.get_model_type(section),type=kind,offset=begin,size=end-begin)
            if kind=='TFLiteModel':
                inspect_model(mm,begin,row)
            if kind in ('HF_Tokenizer_Zlib','SP_Tokenizer'):
                data=mm[begin:end]
                if kind=='HF_Tokenizer_Zlib':
                    size=int.from_bytes(data[:8],'little')
                    data=zlib.decompress(data[8:])
                    assert len(data)==size
                row.update(unpacked_sha256=hashlib.sha256(data).hexdigest(),matches_reference=data==reference,
                           reference_sha256=hashlib.sha256(reference).hexdigest())
            sections.append(row)
    print(json.dumps(dict(path=path,sections=sections,
                          int4_bytes=sum(r.get('int4_bytes',0) for r in sections),
                          int4_scale_tensor_bytes=sum(r.get('int4_scale_tensor_bytes',0) for r in sections)),indent=2))


if __name__=='__main__':
    main()
