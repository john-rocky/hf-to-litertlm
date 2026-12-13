"""Adapt GPT-2's multi-head cache and transposed projections for LiteRT export."""
from contextlib import contextmanager, nullcontext
from unittest.mock import patch


STAT_SCALE = 2.0 ** -6


def gpt2_layer_norm(torch_module):
    """Build a LayerNorm whose variance is measured on activations scaled by 2**-6.

    GPT-2 keeps a few residual channels in the thousands on its first token, so
    the squared deviation of the stock lowering exceeds 65504 in half precision.
    The scale is a power of two, hence exact, and the variance is restored before
    epsilon is added.
    """
    class ScaledStatsLayerNorm(torch_module.nn.Module):
        def __init__(self, source):
            super().__init__()
            self.weight, self.bias, self.eps = source.weight, source.bias, source.eps

        def forward(self, x):
            small = x * STAT_SCALE
            mean = small.mean(-1, keepdim=True)
            var = (small - mean).square().mean(-1, keepdim=True)
            inv = torch_module.rsqrt(var * STAT_SCALE ** -2 + self.eps)
            return (x - mean * STAT_SCALE ** -1) * inv * self.weight + self.bias

    return ScaledStatsLayerNorm


@contextmanager
def gpt2_export(*, gpu):
    import torch
    from litert_torch.generative.export_hf.core import export_lib
    from transformers.pytorch_utils import Conv1D

    load = export_lib.load_model

    def load_gpt2(*args, **kwargs):
        source = load(*args, **kwargs)
        config = source.text_model_config
        if gpu or not hasattr(config, "num_key_value_heads"):
            config.num_key_value_heads = config.num_attention_heads
        if not gpu:
            return source
        # Conv1D in GPT-2 stores dense kernels in [input, output] order.
        # F.linear exposes the projection and bias as a single quantizable FC.
        model = source.model
        for name, layer in list(model.named_modules()):
            if isinstance(layer, Conv1D):
                kernel = layer.weight.detach().T.contiguous()
                linear = torch.nn.Linear(kernel.shape[1], kernel.shape[0], device="meta")
                linear.weight = torch.nn.Parameter(kernel, requires_grad=False)
                linear.bias = layer.bias
                model.set_submodule(name, linear)
        norm = gpt2_layer_norm(torch)
        for name, layer in list(model.named_modules()):
            if isinstance(layer, torch.nn.LayerNorm):
                model.set_submodule(name, norm(layer))
        head = model.get_output_embeddings()
        padding = -head.out_features % 4
        if padding:
            # Only the sampler head needs four-channel alignment. Keep the
            # input embeddings and source vocabulary intact for tokenization.
            weight = torch.nn.functional.pad(head.weight.detach(), (0, 0, 0, padding))
            aligned = torch.nn.Linear(head.in_features, weight.shape[0], bias=False, device="meta")
            aligned.weight = torch.nn.Parameter(weight, requires_grad=False)
            model.set_output_embeddings(aligned)
        return source

    from litert_torch.generative.export_hf.experimental.composites import sdpa
    # A finite attention floor survives FP16 even on wholly masked rows.
    with (patch.object(sdpa, "MASK_FILL_VALUE", -65504.) if gpu else nullcontext(),
          patch.object(export_lib, "load_model", load_gpt2)):
        yield


def prepare_gpu_graph(model):
    """Canonicalize GPT-2's lowered LayerNorm and attention operands for the delegate."""
    from ai_edge_litert import schema_py_generated as fb
    from gpu_graph_retrofit import add_tensor, is_const, make_op, opcode_index

    ops = fb.BuiltinOperator
    broadcast = {ops.ADD, ops.MUL, ops.SUB, ops.EQUAL, ops.GREATER, ops.SELECT_V2}
    for entry in {sig.subgraphIndex for sig in model.signatureDefs}:
        graph = model.subgraphs[entry]
        ordered = []
        singleton = set()
        for op in graph.operators:
            code = model.operatorCodes[op.opcodeIndex].builtinCode
            for index in op.inputs:
                if index < 0 or graph.tensors[index].shape is None or len(graph.tensors[index].shape):
                    continue
                if code not in broadcast or not is_const(model, graph, index):
                    raise ValueError(f"unexpected GPT-2 scalar operand on builtin {code}")
                singleton.add(index)

            if code == ops.SUB and is_const(model, graph, op.inputs[0]):
                # LayerNorm lowers to bias - x. Keep the activation first and
                # carry any fused output activation to the equivalent add.
                bias, value = op.inputs
                tensor = graph.tensors[value]
                if tensor.type != fb.TensorType.FLOAT32:
                    raise ValueError("unexpected GPT-2 LayerNorm operand type")
                neg = add_tensor(model, graph, b"neg_norm_" + str(value).encode(),
                                 tensor.type, tensor.shape, signature=tensor.shapeSignature)
                ordered.append(make_op(model, ops.NEG, [value], [neg]))
                opts = fb.AddOptionsT()
                opts.fusedActivationFunction = op.builtinOptions.fusedActivationFunction
                op.opcodeIndex = opcode_index(model, ops.ADD)
                op.builtinOptionsType = fb.BuiltinOptions.AddOptions
                op.builtinOptions = opts
                op.inputs = [neg, bias]
            ordered.append(op)
        for idx in singleton:
            graph.tensors[idx].shape = [1]
            graph.tensors[idx].shapeSignature = [1]
        graph.operators = ordered
