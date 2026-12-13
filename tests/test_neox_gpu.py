"""Export a local GPT-NeoX checkpoint and compare cached decoder logits to its source."""
from pathlib import Path
import sys
import tempfile
import unittest

from ai_edge_litert.interpreter import Interpreter
import numpy as np
from tokenizers import Tokenizer, models
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convert import packed_llm_metadata, stock_gpu_options
from gpu_recipe import export_checked, is_decoder_section, model_sections


class NeoXGPU(unittest.TestCase):
    def test_cached_logits_and_padded_vocabulary(self):
        from litert_torch.generative.export_hf.export import export

        config = GPTNeoXConfig(hidden_size=32, intermediate_size=64, num_attention_heads=2,
                               num_hidden_layers=2, max_position_embeddings=32, vocab_size=35,
                               bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
                               use_parallel_residual=True, rotary_pct=0.25)
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            source = Path(tmp) / "source"
            torch.manual_seed(11)
            checkpoint = GPTNeoXForCausalLM(config).eval()
            checkpoint.generation_config.suppress_tokens = [6]
            checkpoint.save_pretrained(source)
            words = {"<unk>": 0, "<s>": 1, "</s>": 2, **{f"word{i}": i for i in range(3, 33)}}
            tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(words, unk_token="<unk>")),
                                          unk_token="<unk>", bos_token="<s>", eos_token="</s>")
            tok.save_pretrained(source)
            opts = dict(cache_length=32, prefill_lengths=[4], **stock_gpu_options("gpt_neox"))
            report = {"decisions": {}}
            export_checked(export, source, Path(tmp), opts, report, lambda r, why, msg, hint: self.fail(msg),
                           config=config.to_dict())
            bundle = Path(tmp) / "model.litertlm"
            self.assertFalse(packed_llm_metadata(bundle).HasField("suppress_tokens"))
            data = bundle.read_bytes()
            section, = [s for _, s, _ in model_sections(data) if is_decoder_section(s)]
            runner = Interpreter(model_content=data[section.BeginOffset():section.EndOffset()],
                                 num_threads=1).get_signature_runner("decode")
            inputs = {name: np.zeros(d["shape"], dtype=d["dtype"]) for name, d in runner.get_input_details().items()}
            ids = [1, 10, 7, 19]
            with torch.no_grad():
                expected = checkpoint(torch.tensor([ids])).logits[0].numpy()
            for pos, token in enumerate(ids):
                inputs["tokens"].fill(token)
                inputs["input_pos"].fill(pos)
                inputs["mask"][..., :pos+1] = True
                inputs["param_tensor"].flat[:3] = [pos, pos+1, pos+1]
                result = runner(**inputs)
                scores = result.pop("logits").reshape(-1)
                self.assertEqual(scores.shape, (36,))
                # Explicit suppression, two tokenizer holes, one GPU alignment lane.
                np.testing.assert_array_equal(scores[[6, 33, 34, 35]], -np.inf)
                allowed = [i for i in range(33) if i != 6]
                np.testing.assert_allclose(scores[allowed], expected[pos, allowed], atol=0.012, rtol=0.02)
                inputs.update(result)
