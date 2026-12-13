"""Exercise the GPU recipe on tiny local bundles, including subgraphs without signatures."""
import sys
import tempfile
import unittest
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from ai_edge_litert import schema_py_generated as fb
from litert_lm_builder import litertlm_builder as lm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gpu_recipe import check_graph_limits, export_checked


def model(op, shape, signature, composite=None, expose_body=False, operand_types=None, literal=None, rowwise=False, operand_shapes=None, scale=0.5):
    graph = fb.SubGraphT()
    graph.name = "body"
    tensor = fb.TensorT()
    tensor.shape, tensor.shapeSignature = shape, signature
    graph.tensors = [tensor, fb.TensorT(shape=shape)]
    graph.inputs, graph.outputs = [0], [1]
    graph.operators = [fb.OperatorT(inputs=[0, 0], outputs=[1])]
    code, unused = fb.OperatorCodeT(), fb.OperatorCodeT()
    code.deprecatedBuiltinCode = min(op, 127)
    code.builtinCode = op if op > 127 else 0  # also exercise the legacy opcode field
    unused.builtinCode = fb.BuiltinOperator.BROADCAST_TO
    unused.version = 2
    graph_model = fb.ModelT(version=3, buffers=[fb.BufferT()])
    if operand_types:
        graph.tensors = [fb.TensorT(shape=shape, type=t) for t in operand_types]
        if operand_shapes:
            for tensor, dims in zip(graph.tensors, operand_shapes, strict=True):
                tensor.shape = dims
        graph.inputs = list(range(len(operand_types) - 1))
        graph.outputs = [len(operand_types) - 1]
        graph.operators = [fb.OperatorT(inputs=graph.inputs.copy(), outputs=graph.outputs)]
        if literal:
            index, storage = literal
            tensor = graph.tensors[index]
            graph.inputs.remove(index)
            tensor.buffer = 1
            if rowwise:
                tensor.quantization = fb.QuantizationParametersT(scale=[scale], zeroPoint=[0], quantizedDimension=0)
            buffer = fb.BufferT()
            if storage == "inline":
                buffer.data = [0, 0, 0, 0]
            elif storage == "offset":
                buffer.offset, buffer.size = 1024, 4
            elif storage == "external":
                tensor.externalBuffer = 1
            graph_model.buffers.append(buffer)
    graph_model.subgraphs = [fb.SubGraphT(tensors=[], inputs=[], outputs=[], operators=[]), graph]
    graph_model.operatorCodes = [code, unused]
    if composite:
        code_index = len(graph_model.operatorCodes)
        graph_model.operatorCodes.append(fb.OperatorCodeT(
            builtinCode=fb.BuiltinOperator.STABLEHLO_COMPOSITE, deprecatedBuiltinCode=127))
        parent = graph_model.subgraphs[0]
        parent.tensors = [fb.TensorT(shape=[1, 4]) for _ in range(2)]
        parent.inputs, parent.outputs = [0], [1]
        options = fb.StableHLOCompositeOptionsT(name=composite, decompositionSubgraphIndex=1)
        parent.operators = [fb.OperatorT(
            opcodeIndex=code_index, inputs=[0], outputs=[1],
            builtinOptions2Type=fb.BuiltinOptions2.StableHLOCompositeOptions, builtinOptions2=options)]
    if expose_body:
        graph_model.signatureDefs = [fb.SignatureDefT(
            signatureKey="decode", subgraphIndex=1, inputs=[fb.TensorMapT(name="x", tensorIndex=0)],
            outputs=[fb.TensorMapT(name="logits", tensorIndex=1)])]
    buf = flatbuffers.Builder(512)
    buf.Finish(graph_model.Pack(buf), file_identifier=b"TFL3")
    return buf.Output()


def bundle(directory, op, shape, signature, *, decoder_op=fb.BuiltinOperator.ADD, decoder_options=None, **kwargs):
    builder = lm.LitertLmFileBuilder()
    decoder = {"shape": [1], "signature": [], **(decoder_options or {})}
    for kind, data in ((lm.TfLiteModelType.PREFILL_DECODE, model(decoder_op, **decoder)),
                       (lm.TfLiteModelType.EMBEDDER, model(op, shape, signature, **kwargs))):
        path = directory / f"{kind.value}.tflite"
        path.write_bytes(data)
        builder.add_tflite_model(str(path), kind)
    result = directory / "model.litertlm"
    with result.open("wb") as f:
        builder.build(f)
    return result


class GpuRecipeLimits(unittest.TestCase):
    def test_remote_gpu_refusal_preserves_previous_bundle_and_build_record(self):
        import json
        from subprocess import CompletedProcess
        from types import SimpleNamespace
        from unittest.mock import patch
        from convert import convert_via_remote_recipe

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            final = out / "sample_gpu.litertlm"
            record = out / "build.json"
            final.write_bytes(b"previous export")
            record.write_text('{"old": true}')
            report = {"output_dir": tmp, "decisions": {"remote_recipe": {"model_type": "klm"}}}
            recipe = SimpleNamespace(script="klm_work/convert_klm.py", template_sha256=None)
            def writer(cmd, **kwargs):
                target = Path(cmd[3])
                path = target / final.name
                bundle(target, kind, [1], [], decoder_options=dict(expose_body=True, shape=[4])).replace(path)
                (target / record.name).write_text(json.dumps({"bundle": str(path)}))
                return CompletedProcess(cmd, 0)

            with patch("huggingface_hub.snapshot_download", return_value=tmp), \
                    patch("convert.subprocess.run", side_effect=writer):
                kind = fb.BuiltinOperator.GATHER_ND
                try:
                    convert_via_remote_recipe(report, recipe, "test/klm", "a" * 40, out, "sample", "gpu")
                except SystemExit as err:
                    self.assertEqual(err.code, 2)
                self.assertEqual(final.read_bytes(), b"previous export")
                self.assertEqual(record.read_text(), '{"old": true}')
                self.assertEqual(report["refusal"]["reason"], "gpu_form_incomplete")
                kind = fb.BuiltinOperator.ADD
                self.assertEqual(convert_via_remote_recipe(report, recipe, "test/klm", "a" * 40,
                                                          out, "sample", "gpu"), final)
                check_graph_limits(final)
                self.assertEqual(json.loads(record.read_text())["bundle"], str(final))
                self.assertFalse(any(p.is_dir() for p in out.iterdir()))

    def test_second_section_and_subgraph_without_signature(self):
        for op, shape, signature, problem in (
            ("BROADCAST_TO", [1], [], "op 0 BROADCAST_TO"),
            ("GATHER_ND", [1], [], "op 0 GATHER_ND"),
            ("ADD", [1] * 5, [1], "tensor 0 has rank 5"),
        ):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                existing = out / "model.litertlm"
                existing.write_bytes(b"previous export")

                def export(model, output_dir, **kwargs):
                    bundle(Path(output_dir), getattr(fb.BuiltinOperator, op), shape, signature)

                def refuse(report, reason, detail, action):
                    self.assertEqual(reason, "gpu_form_incomplete")
                    self.assertIn(f"section 1 subgraph 1 (body): {problem}", detail)
                    raise SystemExit(2)

                with self.assertRaises(SystemExit):
                    export_checked(export,
                                   "fixture", out, dict(cache_length=8, prefill_lengths=[2]), {}, refuse, config={})
                self.assertEqual(existing.read_bytes(), b"previous export")

    def test_ernie_rejects_decoder_lookup_and_dequantize(self):
        for name in ("EMBEDDING_LOOKUP", "DEQUANTIZE"):
            op = getattr(fb.BuiltinOperator, name)
            with self.subTest(op=name), tempfile.TemporaryDirectory() as tmp:
                def export(model, output_dir, **kwargs):
                    bundle(Path(output_dir), op, [1], [], decoder_op=op)

                def refuse(report, reason, detail, action):
                    self.assertEqual(reason, "gpu_form_incomplete")
                    raise ValueError(detail)

                with self.assertRaisesRegex(ValueError, rf"section 0 subgraph 1 .*op 0 {name}"):
                    export_checked(export, "fixture", Path(tmp), dict(cache_length=8, prefill_lengths=[2]),
                                   {}, refuse, config={"model_type": "ernie4_5"})

    def test_lookup_and_dequantize_in_embedder_or_stock_control(self):
        for op in (fb.BuiltinOperator.EMBEDDING_LOOKUP, fb.BuiltinOperator.DEQUANTIZE):
            with self.subTest(op=op), tempfile.TemporaryDirectory() as tmp:
                options = {}
                if op == fb.BuiltinOperator.EMBEDDING_LOOKUP:
                    options = dict(operand_types=(fb.TensorType.INT32, fb.TensorType.INT8, fb.TensorType.FLOAT32),
                                   literal=(1, "inline"), rowwise=True)
                path = bundle(Path(tmp), op, [1, 4], [], **options)
                check_graph_limits(path, model_type="ernie4_5")
                path = bundle(Path(tmp), op, [1], [], decoder_op=op)
                check_graph_limits(path, model_type="qwen3")

    def test_ernie_requires_rowwise_weights_in_decoder_and_embedder(self):
        for op in (fb.BuiltinOperator.FULLY_CONNECTED, fb.BuiltinOperator.EMBEDDING_LOOKUP):
            with self.subTest(op=op), tempfile.TemporaryDirectory() as tmp:
                # A direct float weight must fail in either section.
                input_type = fb.TensorType.INT32 if op == fb.BuiltinOperator.EMBEDDING_LOOKUP else fb.TensorType.FLOAT32
                operands = dict(operand_types=(input_type, fb.TensorType.FLOAT32, fb.TensorType.FLOAT32),
                                literal=(1, "inline"))
                if op == fb.BuiltinOperator.EMBEDDING_LOOKUP:
                    path = bundle(Path(tmp), op, [1, 1], [], **operands)
                    section = 1
                else:
                    path = bundle(Path(tmp), fb.BuiltinOperator.ADD, [1], [],
                                  decoder_op=op, decoder_options=dict(shape=[1, 1], **operands))
                    section = 0
                with self.assertRaisesRegex(ValueError, rf"section {section} .*direct symmetric rowwise INT8"):
                    check_graph_limits(path, model_type="ernie4_5")

    def test_row_scales_must_be_positive_and_finite(self):
        with tempfile.TemporaryDirectory() as tmp:
            for scale in (np.inf, np.nan, -np.inf, 0., -1., 0.25):
                for family in ("phi", "ernie4_5"):
                    with self.subTest(scale=scale, family=family):
                        path = bundle(Path(tmp), fb.BuiltinOperator.EMBEDDING_LOOKUP, [1, 4], [],
                                      operand_types=(fb.TensorType.INT32, fb.TensorType.INT8, fb.TensorType.FLOAT32),
                                      literal=(1, "inline"), rowwise=True, scale=scale)
                        if scale == 0.25:
                            check_graph_limits(path, model_type=family)
                        else:
                            with self.assertRaisesRegex(ValueError, "direct symmetric rowwise INT8"):
                                check_graph_limits(path, model_type=family)

    def test_int64_cast_in_either_direction_is_rejected_only_in_decoder(self):
        op = fb.BuiltinOperator.CAST
        for types in ((fb.TensorType.INT64, fb.TensorType.FLOAT32), (fb.TensorType.INT32, fb.TensorType.INT64)):
            with self.subTest(types=types), tempfile.TemporaryDirectory() as tmp:
                options = dict(operand_types=types)
                path = bundle(Path(tmp), op, [1], [], decoder_op=op, decoder_options=options, **options)
                with self.assertRaisesRegex(ValueError, r"section 0 subgraph 1 .*CAST.*INT64"):
                    check_graph_limits(path, model_type="qwen3")
                path = bundle(Path(tmp), op, [1], [], decoder_op=op, **options,
                              decoder_options=dict(operand_types=(fb.TensorType.INT32, fb.TensorType.FLOAT32)))
                check_graph_limits(path, model_type="granitemoe")

    def test_decoder_select_value_shapes_and_condition(self):
        typ = fb.TensorType
        with tempfile.TemporaryDirectory() as tmp:
            for rows in (1, 128):
                full = [rows, 32]
                for side in (1, 2):
                    for cond, dims, constant, valid in (
                        (typ.BOOL, [rows, 1], False, False),
                        (typ.BOOL, [1, 1], True, False),
                        (typ.FLOAT16, full, False, True),
                        (typ.FLOAT32, [], True, True),
                        (typ.BOOL, [1], True, True),
                        (typ.BOOL, [], False, True),
                        (typ.BOOL, [1], False, True),
                        (typ.INT32, full, False, False),
                    ):
                        with self.subTest(rows=rows, side=side, cond=cond, dims=dims, constant=constant):
                            shapes = [full] * 4
                            shapes[side] = dims
                            for op in (fb.BuiltinOperator.SELECT, fb.BuiltinOperator.SELECT_V2):
                                path = bundle(Path(tmp), fb.BuiltinOperator.ADD, [1], [],
                                              decoder_op=op,
                                              decoder_options=dict(operand_shapes=shapes,
                                                                   operand_types=(cond, typ.FLOAT32, typ.FLOAT32, typ.FLOAT32),
                                                                   literal=(side, "inline") if constant else None))
                                if valid:
                                    check_graph_limits(path, model_type="granitemoe")
                                else:
                                    with self.assertRaisesRegex(ValueError, "op 0 SELECT"):
                                        check_graph_limits(path, model_type="granitemoe")

    def test_granite_equal_checks_both_input_buffers(self):
        op = fb.BuiltinOperator.EQUAL
        operands = dict(operand_types=(fb.TensorType.INT32, fb.TensorType.INT32, fb.TensorType.BOOL))
        with tempfile.TemporaryDirectory() as tmp:
            for side in (0, 1):
                for storage in ("inline", "offset", "external"):
                    with self.subTest(side=side, storage=storage):
                        options = dict(**operands, literal=(side, storage))
                        path = bundle(Path(tmp), op, [1], [], **options, decoder_op=op, decoder_options=options)
                        with self.assertRaisesRegex(ValueError, r"section 0 subgraph 1 .*EQUAL.*constant"):
                            check_graph_limits(path, model_type="granitemoe")
                        for family in ("qwen3", "ernie4_5"):
                            check_graph_limits(path, model_type=family)
            path = bundle(Path(tmp), op, [1], [], **options, decoder_op=op, decoder_options=operands)
            check_graph_limits(path, model_type="granitemoe")

    def test_granite_rejects_decoder_lookup_and_dequantize(self):
        for name in ("EMBEDDING_LOOKUP", "DEQUANTIZE"):
            op = getattr(fb.BuiltinOperator, name)
            with self.subTest(op=name), tempfile.TemporaryDirectory() as tmp:
                path = bundle(Path(tmp), op, [1], [], decoder_op=op)
                with self.assertRaisesRegex(ValueError, rf"section 0 subgraph 1 .*{name}"):
                    check_graph_limits(path, model_type="granitemoe")
                check_graph_limits(bundle(Path(tmp), op, [1], []), model_type="granitemoe")

    def test_rank_four_and_unused_opcode_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = bundle(Path(tmp), fb.BuiltinOperator.ADD, [1] * 4, [-1] * 4)
            check_graph_limits(path)

    def test_longer_signature_does_not_change_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            check_graph_limits(bundle(Path(tmp), fb.BuiltinOperator.ADD, [1], [-1] * 6, expose_body=True))
            embedder = Path(tmp) / f"{lm.TfLiteModelType.EMBEDDER.value}.tflite"
            interpreter = Interpreter(model_path=str(embedder), num_threads=1)
            run = interpreter.get_signature_runner("decode")
            details = run.get_input_details()["x"]
            self.assertEqual(details["shape"].tolist(), [1])
            self.assertEqual(details["shape_signature"].tolist(), [-1] * 6)
            np.testing.assert_array_equal(run(x=np.array([3.0], dtype=np.float32))["logits"], [6.0])

    def test_composite_decomposition(self):
        with tempfile.TemporaryDirectory() as tmp:
            def build(name, expose_body=False):
                return bundle(Path(tmp), fb.BuiltinOperator.GATHER_ND, [1] * 5, [],
                              composite=name, expose_body=expose_body)

            check_graph_limits(build("odml.rms_norm"))
            for name, exposed in (("unknown", False), ("odml.rms_norm", True)):
                with self.subTest(name=name, exposed=exposed), self.assertRaisesRegex(
                        ValueError, r"subgraph 1 .*GATHER_ND"):
                    check_graph_limits(build(name, exposed))

    def test_install_rollback_on_final_rename(self):
        import json
        import convert
        from unittest.mock import patch
        from test_gpu_suppress_tokens import write_logits_graph

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            final = out / "decoder.litertlm"
            final.write_bytes(b"old")
            record = out / "build.json"
            record.write_text('{"version":"old"}')

            def writer(report, rc, model, revision, stage, *args):
                graph = stage / "new-sidecar.tflite"
                write_logits_graph(graph)
                builder = lm.LitertLmFileBuilder()
                builder.add_tflite_model(str(graph), lm.TfLiteModelType.PREFILL_DECODE)
                bundle = stage / final.name
                with bundle.open("wb") as f:
                    builder.build(f)
                (stage / record.name).write_text(json.dumps({"version": "new", "bundle": str(bundle)}))
                return bundle

            replace = Path.replace
            def fail_bundle(path, target):
                if target == final:
                    raise OSError("injected final rename failure")
                return replace(path, target)
            with patch.object(convert, "run_remote_writer", writer), patch.object(Path, "replace", fail_bundle), \
                    self.assertRaisesRegex(OSError, "final rename"):
                convert.convert_via_remote_recipe({"decisions": {}}, None, "test/model", "ref", out, "test", "gpu")
            self.assertEqual(final.read_bytes(), b"old")
            self.assertEqual(record.read_text(), '{"version":"old"}')
            self.assertFalse((out / "new-sidecar.tflite").exists())

    def test_final_gpu_check_refuses_unaligned_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = bundle(Path(tmp), fb.BuiltinOperator.ADD, [1], [],
                          decoder_options=dict(shape=[1, 1, 9], expose_body=True))
            with self.assertRaisesRegex(ValueError, "width divisible by 4"):
                check_graph_limits(path, require_decode=True)

    def test_remote_install_requires_decoder_with_callable_logits(self):
        from unittest.mock import patch
        import convert
        from test_gpu_suppress_tokens import write_logits_graph

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            final = out / "sample_gpu.litertlm"
            final.write_bytes(b"previous bundle")
            for section, name in ((lm.TfLiteModelType.EMBEDDER, b"logits"),
                                  (lm.TfLiteModelType.PREFILL_DECODE, b"state")):
                def writer(report, rc, model, revision, stage, *args):
                    graph = stage / "decoder.tflite"
                    write_logits_graph(graph, output_name=name)
                    builder = lm.LitertLmFileBuilder()
                    builder.add_tflite_model(str(graph), section)
                    bundle = stage / final.name
                    with bundle.open("wb") as f:
                        builder.build(f)
                    return bundle
                with patch.object(convert, "run_remote_writer", writer), self.assertRaises(SystemExit):
                    convert.convert_via_remote_recipe({"output_dir": tmp, "decisions": {}},
                                                      None, "test/model", "ref", out, "sample", "gpu")
                self.assertEqual(final.read_bytes(), b"previous bundle")
