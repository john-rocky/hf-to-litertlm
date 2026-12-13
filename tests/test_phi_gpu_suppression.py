"""Exercise the stock checkpoint, graph packager and greedy sampler offline."""
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from litert_lm import Backend, Engine, SamplerConfig
from litert_torch.generative.export_hf.export import export
from tokenizers import Tokenizer, models
from transformers import PhiConfig, PhiForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from convert import packed_llm_metadata, stock_gpu_options
from gpu_recipe import export_checked


class PhiGpuSuppression(unittest.TestCase):
    def test_greedy_answer_is_no(self):
        vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "yes": 4, "no": 5}
        vocab.update({f"word{i}": i for i in range(6, 32)})
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
                                            pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>")
        config = PhiConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                           num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
                           max_position_embeddings=64, bos_token_id=1, eos_token_id=2, pad_token_id=0)
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = PhiForCausalLM(config).eval()
            with torch.no_grad():
                model.lm_head.bias[4] = 20
                model.lm_head.bias[5] = 10
                scores = model(torch.tensor([[1, 6]])).logits[0, -1]
                self.assertEqual(scores.topk(2).indices.tolist(), [4, 5])
            model.generation_config.suppress_tokens = [4]
            source = Path(tmp) / "phi"
            model.save_pretrained(source)
            tokenizer.save_pretrained(source)
            kwargs = dict(cache_length=64, prefill_lengths=[4], **stock_gpu_options("phi"))
            export_checked(export, source, Path(tmp), kwargs, {"decisions": {}},
                           lambda report, reason, message, hint: self.fail(message), config=config.to_dict())
            bundle = Path(tmp) / "model.litertlm"
            self.assertFalse(packed_llm_metadata(bundle).HasField("suppress_tokens"))
            with Engine(str(bundle), backend=Backend.CPU(), cache_dir=":nocache") as engine:
                with engine.create_session(apply_prompt_template=False, sampler_config=SamplerConfig(top_k=1),
                                           max_output_tokens=1) as session:
                    session.run_prefill(["word6"])
                    answer, = session.run_decode().texts
            self.assertEqual(answer.strip(), "no")

    def test_hot_full_vocabulary_draws_exclude_banned_id(self):
        words = ["pad", "start", "end", "unknown", "allowed4", "allowed5", "banned6", "allowed7"]
        vocab = {word: i for i, word in enumerate(words)}
        tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="unknown")),
                                      pad_token="pad", bos_token="start", eos_token="end", unk_token="unknown")
        config = PhiConfig(vocab_size=8, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                           num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
                           bos_token_id=1, eos_token_id=2, pad_token_id=0)
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = PhiForCausalLM(config).eval()
            with torch.no_grad():
                model.lm_head.weight.zero_()
                model.lm_head.bias.fill_(-32768)
                model.lm_head.bias[4] = -32752
                model.lm_head.bias[6] = 65504
            model.generation_config.suppress_tokens = [6]
            src = Path(tmp) / "phi"
            model.save_pretrained(src)
            tok.save_pretrained(src)
            export_checked(export, src, Path(tmp), dict(cache_length=32, prefill_lengths=[4], **stock_gpu_options("phi")),
                           {"decisions": {}}, lambda r, why, msg, hint: self.fail(msg), config=config.to_dict())
            bundle = Path(tmp) / "model.litertlm"
            self.assertFalse(packed_llm_metadata(bundle).HasField("suppress_tokens"))
            with Engine(str(bundle), backend=Backend.CPU(thread_count=1), cache_dir=":nocache") as engine:
                for temperature in (32, 100):
                    for seed in range(64):
                        params = SamplerConfig(top_k=8, top_p=1, temperature=temperature, seed=seed)
                        with engine.create_session(apply_prompt_template=False, max_output_tokens=1,
                                                   sampler_config=params) as session:
                            session.run_prefill(["allowed4"])
                            self.assertNotIn("banned6", session.run_decode().texts)
