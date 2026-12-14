"""Write the streaming graph interface with signature maps in tensor ordinal order."""


def signature(model, sg, schema):
    def maps(indices):
        result = []
        for index in indices:
            entry = schema.TensorMapT()
            entry.name = sg.tensors[index].name
            entry.tensorIndex = index
            result.append(entry)
        return result

    sig = schema.SignatureDefT()
    sig.signatureKey = "serving_default"
    sig.subgraphIndex = 0
    sig.inputs = maps(sg.inputs)
    sig.outputs = maps(sg.outputs)
    model.signatureDefs = [sig]
