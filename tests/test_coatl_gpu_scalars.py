"""Exercise the GPU scalar rewrite on a cache position and its packed offsets."""
import contextlib
import io
import unittest

import numpy as np
from ai_edge_litert import schema_py_generated as fb
from ai_edge_litert.interpreter import Interpreter

from coatl_work.coatl_weights import promote_gpu_scalars, structure
from tools.gpu_graph.check_gpu_graph import inspect_graph


class CoatlGpuScalars(unittest.TestCase):
    def test_position_and_offsets(self):
        builtin = fb.BuiltinOperator
        codes = [builtin.RESHAPE, builtin.ADD, builtin.PACK, builtin.CONCATENATION]
        # Squeeze a [1] position, double it, and pack the two offsets. The last
        # scalar is unused and must not contribute a checker violation.
        graph = fb.SubGraphT(
            inputs=[0], outputs=[3],
            tensors=[fb.TensorT(shape=s, hasRank=True, type=fb.TensorType.INT32)
                     for s in ([1], [], [], [2], [])],
            operators=[
                fb.OperatorT(opcodeIndex=0, inputs=[0], outputs=[1], builtinOptionsType=fb.BuiltinOptions.ReshapeOptions,
                             builtinOptions=fb.ReshapeOptionsT(newShape=[])),
                fb.OperatorT(opcodeIndex=1, inputs=[1, 1], outputs=[2], builtinOptionsType=fb.BuiltinOptions.AddOptions,
                             builtinOptions=fb.AddOptionsT()),
                fb.OperatorT(opcodeIndex=2, inputs=[1, 2], outputs=[3], builtinOptionsType=fb.BuiltinOptions.PackOptions,
                             builtinOptions=fb.PackOptionsT(axis=0, valuesCount=2)),
            ])
        model = fb.ModelT(version=3, subgraphs=[graph], buffers=[fb.BufferT()],
                          operatorCodes=[fb.OperatorCodeT(builtinCode=c, deprecatedBuiltinCode=c) for c in codes])
        for promoted, violations in ((False, 6), (True, 0)):
            with self.subTest(promoted=promoted):
                if promoted:
                    promote_gpu_scalars(model, graph)
                data = bytes(structure(model))
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(inspect_graph(fb.Model.GetRootAsModel(data, 0), coatl=True), violations)
                vm = Interpreter(model_content=data)
                vm.allocate_tensors()
                vm.set_tensor(0, np.array([7], dtype=np.int32))
                vm.invoke()
                np.testing.assert_array_equal(vm.get_tensor(3), [7, 14])
