"""Exercise the Qwen2 GPU recipe on a local checkpoint with tied and padded vocabulary rows."""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from ai_edge_litert import schema_py_generated as fb
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_gpu_graph import inspect_graph
from convert import packed_llm_metadata, stock_gpu_options
from gpu_recipe import export_checked, model_sections
from qwen2_gpu import scaled_rms_norm
from tools.gpu_graph.check_gpu_graph import inspect_graph as inspect_mobile


class Qwen2Gpu(unittest.TestCase):
    def test_scaled_norm(self):
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

        norm = Qwen2RMSNorm(4)
        x = torch.tensor([[0., 0., 0., 0.], [0.01, 0., 0.002, -0.001], [2000., 3., -16000., 7.]])
        torch.testing.assert_close(scaled_rms_norm(norm, x), norm(x))
        torch.testing.assert_close(scaled_rms_norm(norm.half(), x.half()).float(), norm.float()(x),
                                   atol=0.002, rtol=0.002)

    def test_source_splits_with_serialized_batch_options(self):
        from types import SimpleNamespace
        from litert_torch.generative.export_hf.core import export_lib
        from tokenizers import pre_tokenizers
        from transformers import AutoTokenizer, Qwen2Tokenizer
        from qwen2_gpu import qwen2_gpu_export

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            work = Path(tmp) / "work"
            work.mkdir()
            tok = Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "1": 1, "2": 2, "12": 3}, merges=[("1", "2")])
            tok.save_pretrained(source)
            (source / "config.json").write_text('{"model_type":"qwen2"}')
            path = source / "tokenizer.json"
            trained = Tokenizer.from_file(str(path))
            trained.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
            trained.enable_padding(length=2, pad_id=0, pad_token="<|endoftext|>")
            trained.enable_truncation(max_length=2)
            trained.save(str(path))
            original = path.read_bytes()
            report = {"decisions": {}}
            with qwen2_gpu_export(report):
                result = export_lib.export_tokenizer(
                    SimpleNamespace(tokenizer=AutoTokenizer.from_pretrained(source)),
                    SimpleNamespace(work_dir=str(work)), export_lib.ExportedModelArtifacts())
            packed = Tokenizer.from_file(str(result.tokenizer_model_path))
            self.assertEqual(packed.encode("12").ids, [3])
            self.assertEqual(packed.encode("121212").ids, [3, 3, 3])
            self.assertEqual(report["decisions"]["tokenizer_batch_options_cleared"], ["padding", "truncation"])
            self.assertEqual(path.read_bytes(), original)

    def test_gpu_export(self):
        from litert_torch.generative.export_hf.export import export

        cfg = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
                          tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=0)
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            source = Path(tmp) / "source"
            torch.manual_seed(17)
            net = Qwen2ForCausalLM(cfg)
            biases = set()
            for name, bias in net.named_parameters():
                if name.endswith("_proj.bias"):
                    bias.detach().normal_()
                    biases.add(bias.detach().numpy().tobytes())
            net.generation_config.do_sample = True
            net.generation_config.suppress_tokens = [4]
            net.save_pretrained(source)
            vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "unused": 4, "yes": 5}
            PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
                                    pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                                    unk_token="<unk>").save_pretrained(source)

            def refuse(report, reason, detail, action):
                self.fail(detail)

            report = {"decisions": {}}
            export_checked(export, source, Path(tmp), dict(cache_length=16, prefill_lengths=[4],
                           **stock_gpu_options("qwen2")), report, refuse, config=cfg.to_dict())
            bundle = Path(tmp) / "model.litertlm"
            metadata = packed_llm_metadata(bundle)
            self.assertFalse(metadata.HasField("sampler_params"))
            self.assertFalse(metadata.HasField("suppress_tokens"))
            self.assertEqual(metadata.max_num_tokens, 16)
            data = bundle.read_bytes()

        (_, section, model), = model_sections(data)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(inspect_graph(model), 0)
            self.assertEqual(inspect_mobile(model), 0)

        def payload(tensor):
            buf = model.Buffers(tensor.Buffer())
            if buf.Size():
                start = section.BeginOffset() + buf.Offset()
                return data[start:start + buf.Size()]
            return buf.DataAsNumpy().tobytes()

        prefill, = (s for i in range(model.SignatureDefsLength())
                    if (s := model.SignatureDefs(i)).SignatureKey() == b"prefill_4")
        outputs = [prefill.Outputs(i).Name() for i in range(prefill.OutputsLength())]
        self.assertTrue(outputs)
        self.assertTrue(all(name.startswith(b"kv_cache_") for name in outputs), outputs)
        sig, = (s for i in range(model.SignatureDefsLength()) if (s := model.SignatureDefs(i)).SignatureKey() == b"decode")
        graph = model.Subgraphs(sig.SubgraphIndex())
        ops = [graph.Operators(i) for i in range(graph.OperatorsLength())]
        fc = [op for op in ops if model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() == fb.BuiltinOperator.FULLY_CONNECTED]
        lookup, = (op for op in ops if model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() == fb.BuiltinOperator.EMBEDDING_LOOKUP)
        self.assertEqual(biases, {payload(graph.Tensors(op.Inputs(2))) for op in fc if op.Inputs(2) >= 0})
        table, head = (graph.Tensors(op.Inputs(1)) for op in (lookup, fc[-1]))
        self.assertEqual(head.Type(), fb.TensorType.INT8)
        self.assertEqual(payload(table), payload(head))
        np.testing.assert_array_equal(head.Quantization().ScaleAsNumpy(), table.Quantization().ScaleAsNumpy())
        mask = ops[-1]
        self.assertEqual(model.OperatorCodes(mask.OpcodeIndex()).BuiltinCode(), fb.BuiltinOperator.SELECT_V2)
        allowed = np.frombuffer(payload(graph.Tensors(mask.Inputs(0))), dtype=np.bool_)
        np.testing.assert_array_equal(allowed, [True] * 4 + [False, True] + [False] * 26)
        np.testing.assert_array_equal(np.frombuffer(payload(graph.Tensors(mask.Inputs(2))), dtype="<f4"), [-np.inf])
