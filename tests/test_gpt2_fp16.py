"""A GPT-2 GPU decoder keeps every activation finite in half precision."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch
from tokenizers import Tokenizer, models
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import stock_gpu_options
from fp16_replay import DecodeReplay
from gpt2_export import gpt2_export
from gpu_recipe import export_checked

# The squared deviation (about 1e6) overflows half precision; the variance (about 3e4) does not.
OUTLIER = 1000.


class GPT2Fp16Test(unittest.TestCase):
    def test_first_token_outlier_channel_does_not_overflow_layer_norm(self):
        """GPT-2 holds a few residual channels in the thousands on its first token.

        A squared deviation of such a channel exceeds 65504, so a half-precision
        variance becomes infinite, the normalized row becomes zero and the decoder
        loses its attention anchor.
        """
        from litert_torch.generative.export_hf.export import export

        vocab = {"pad": 0, "start": 1, "end": 2, "unknown": 3, "good": 4, "bad": 5}
        tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="unknown")),
                                      pad_token="pad", bos_token="start", eos_token="end", unk_token="unknown")
        cfg = GPT2Config(vocab_size=7, n_layer=2, n_head=2, n_embd=32, n_positions=32,
                         bos_token_id=1, eos_token_id=2, pad_token_id=0)
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            folder = Path(tmp)
            src = folder / "source"
            checkpoint = GPT2LMHeadModel(cfg).eval()
            with torch.no_grad():
                checkpoint.transformer.wte.weight[1, 5] = OUTLIER
            tok.save_pretrained(src)
            checkpoint.save_pretrained(src)
            with gpt2_export(gpu=True):
                export_checked(export, src, folder, dict(cache_length=32, prefill_lengths=[4],
                               **stock_gpu_options("gpt2")), {"decisions": {}},
                               lambda _, reason, detail, hint: self.fail(detail), config=cfg.to_dict())
            prompt = [1, 4, 5, 4]
            reference = DecodeReplay(folder / "model.litertlm", torch.float32).generate(prompt)
            seen = []

            replay = DecodeReplay(folder / "model.litertlm", torch.float16)

            def observe(index, op, tensor):
                if replay.outputs["logits"] in replay.ops[index][2]:
                    self.assertTrue(torch.isneginf(tensor[..., len(vocab):]).all())
                    tensor = tensor[..., :len(vocab)]
                if not torch.isfinite(tensor.float()).all():
                    seen.append((index, op))

            half = replay.generate(prompt, observe)
        self.assertEqual(seen, [])
        spread = float(reference[:len(vocab)].max() - reference[:len(vocab)].min())
        self.assertLess(float((half.float() - reference)[:len(vocab)].abs().max()), 0.05 * spread)


if __name__ == "__main__":
    unittest.main()
