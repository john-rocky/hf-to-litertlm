"""Phi GPU signatures must share the checkpoint's fp16 matrices and affine parameters."""
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch
from ai_edge_litert import schema_py_generated as fb
from tokenizers import Tokenizer, models
from transformers import PhiConfig, PhiForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gpu_recipe import export_checked, model_sections


class PhiGpuWeights(unittest.TestCase):
    def test_prefill_and_decode_store_each_parameter_once(self):
        from litert_torch.generative.export_hf.export import export

        config = PhiConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                           max_position_embeddings=64, bos_token_id=1, eos_token_id=2, pad_token_id=0)
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(716)
            model = PhiForCausalLM(config)
            # Default identity LayerNorms would hide the signature-dependent fold.
            with torch.no_grad():
                for param in model.parameters():
                    if param.ndim == 1:
                        param.add_(0.04 * torch.randn_like(param))
            expected = Counter(p.detach().half().numpy().tobytes() for p in model.parameters())

            source = Path(tmp) / "phi"
            model.save_pretrained(source)
            vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
            PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
                                    pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                                    unk_token="<unk>").save_pretrained(source)
            kwargs = dict(cache_length=64, prefill_lengths=[16, 4], apply_gpu_composites=True,
                          quantization_recipe=str(ROOT / "recipes" / "fp16_gpu.json"))
            export_checked(export, source, Path(tmp), kwargs, {"decisions": {}},
                           lambda report, reason, message, hint: self.fail(message), config=config.to_dict())

            data = (Path(tmp) / "model.litertlm").read_bytes()
            actual = Counter()
            for _, section, graph_model in model_sections(data):
                buffers = set()
                for i in range(graph_model.SubgraphsLength()):
                    graph = graph_model.Subgraphs(i)
                    for j in range(graph.TensorsLength()):
                        tensor = graph.Tensors(j)
                        if tensor.Type() == fb.TensorType.FLOAT16 and tensor.Buffer():
                            buffers.add(tensor.Buffer())
                for index in buffers:
                    buf = graph_model.Buffers(index)
                    if buf.Size():
                        start = section.BeginOffset() + buf.Offset()
                        payload = data[start:start + buf.Size()]
                    else:
                        payload = buf.DataAsNumpy().tobytes()
                    actual[payload] += 1
            self.assertEqual(actual, expected)
