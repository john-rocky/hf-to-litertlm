"""The graph check must inspect unused tensors and every model subgraph."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import flatbuffers
from ai_edge_litert import schema_py_generated as fb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_gpu_graph import inspect_graph


class GraphCheck(unittest.TestCase):
    @unittest.expectedFailure
    def test_olala_router_matches_author_on_ties(self):
        import litert_torch
        import torch
        from ai_edge_litert.interpreter import Interpreter
        from olala_work.olala_model import MoE

        config = dict(hidden_size=1, moe_num_routed_experts=256, moe_routed_input_dim=1,
                      moe_routed_intermediate_size=1, moe_num_active_experts=6,
                      moe_routed_scaling_factor=1., moe_shared_intermediate_size=1)
        moe = MoE(config, quantized=False, gpu=True).eval()
        with torch.no_grad():
            for parameter in moe.parameters():
                parameter.zero_()
            moe.down_proj.weight.fill_(1)
            moe.up_proj.weight.fill_(1)
            moe.expert_bias.zero_()
            moe.expert_bias[1:11] = 1
            moe.experts.experts.weight.fill_(1)
            moe.experts.output_experts.weight.zero_()
            moe.experts.output_experts.weight[10] = 1
            token = torch.ones(1, 1)
            scores = moe.moe_gate(token).sigmoid()
            selected = torch.topk(scores + moe.expert_bias, k=6, dim=1).indices
            probabilities = scores.gather(1, selected)
            probabilities = probabilities / (probabilities.sum(1, keepdim=True) + 1e-20)
            expected = (probabilities * (selected == 10)).sum(1, keepdim=True)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "router.tflite"
            litert_torch.convert(moe, (token,)).export(str(path))
            run = Interpreter(model_path=str(path)).get_signature_runner()
            input_name, = run.get_input_details()
            actual, = run(**{input_name: token.numpy()}).values()
        torch.testing.assert_close(torch.from_numpy(actual), expected)

    def test_both_checkers_accept_scalar_constants_in_either_slot(self):
        from test_gpu_recipe_limits import model
        from tools.gpu_graph.check_gpu_graph import inspect_graph as standalone

        for slot in (0, 1):
            shapes = [[1, 4], [1, 4], [1, 4]]
            shapes[slot] = []
            data = model(fb.BuiltinOperator.MAXIMUM, [1, 4], [],
                         operand_types=[fb.TensorType.FLOAT32] * 3,
                         operand_shapes=shapes, literal=(slot, "inline"))
            for check in (inspect_graph, standalone):
                with self.subTest(slot=slot, checker=check.__module__), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(check(fb.Model.GetRootAsModel(data, 0)), 0)

    def test_only_read_only_fp16_weights_bypass_dequantize(self):
        f = fb.TensorType
        ops = fb.BuiltinOperator
        for dtype, readonly, slot, expected in ((f.FLOAT16, True, 1, 0), (f.FLOAT16, False, 1, 1),
                                                (f.INT8, True, 1, 1), (f.FLOAT16, True, 0, 1)):
            with self.subTest(dtype=dtype, readonly=readonly, slot=slot):
                inputs = [0, 0]
                inputs[slot] = 2
                graph = fb.SubGraphT(tensors=[fb.TensorT(shape=[1, 4], type=t) for t in
                                              (f.FLOAT32, dtype, f.FLOAT32, f.FLOAT32)],
                                     inputs=[0], outputs=[3], operators=[
                                         fb.OperatorT(opcodeIndex=0, inputs=[1], outputs=[2]),
                                         fb.OperatorT(opcodeIndex=1, inputs=inputs, outputs=[3])])
                graph.tensors[1].buffer = int(readonly)
                model = fb.ModelT(subgraphs=[graph], buffers=[fb.BufferT(), fb.BufferT(data=[0] * 8)],
                                  operatorCodes=[fb.OperatorCodeT(builtinCode=op) for op in
                                                 (ops.DEQUANTIZE, ops.FULLY_CONNECTED)])
                builder = flatbuffers.Builder(512)
                builder.Finish(model.Pack(builder))
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(inspect_graph(fb.Model.GetRootAsModel(builder.Output(), 0)), expected)

    def test_refused_forms_in_second_subgraph(self):
        model = fb.ModelT()
        model.buffers = [fb.BufferT()]
        empty, graph = fb.SubGraphT(), fb.SubGraphT()
        model.subgraphs = [empty, graph]
        graph.tensors = [fb.TensorT() for _ in range(6)]
        graph.tensors[4].type = fb.TensorType.INT64
        graph.tensors[5].shapeSignature = [1] * 5
        graph.operators, model.operatorCodes = [], []
        for name, inputs, outputs in [
            ("DEQUANTIZE", [0], [1]), ("FULLY_CONNECTED", [0, 1], [2]),
            ("EMBEDDING_LOOKUP", [0, 1], [3]), ("BITWISE_XOR", [2, 3], [0]),
            ("GATHER_ND", [0, 2], [3]),
        ]:
            code = fb.OperatorCodeT()
            code.builtinCode = getattr(fb.BuiltinOperator, name)
            model.operatorCodes.append(code)
            op = fb.OperatorT()
            op.opcodeIndex = len(model.operatorCodes) - 1
            op.inputs, op.outputs = inputs, outputs
            graph.operators.append(op)

        builder = flatbuffers.Builder(2048)
        builder.Finish(model.Pack(builder))
        report = io.StringIO()
        with contextlib.redirect_stdout(report):
            errors = inspect_graph(fb.Model.GetRootAsModel(builder.Output(), 0))
        self.assertEqual(errors, 6)
        for error in ("tensor 4 is INT64", "tensor 5 exceeds rank 4", "DEQUANTIZE feeds FULLY_CONNECTED",
                      "DEQUANTIZE feeds EMBEDDING_LOOKUP", "ERROR op 3 BITWISE_XOR", "ERROR op 4 GATHER_ND"):
            self.assertIn(error, report.getvalue())
