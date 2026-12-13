"""Export a local GPT-2 and inspect the packed decode and the two graph contracts."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from tokenizers import Tokenizer, models
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from convert import packed_llm_metadata, stock_gpu_options
from gpt2_export import gpt2_export
from gpu_recipe import export_checked, model_sections


class GPT2GpuTest(unittest.TestCase):
    def test_local_gpt2_masks_banned_missing_and_padded_ids(self):
        from importlib.util import module_from_spec, spec_from_file_location
        from litert_torch.generative.export_hf.export import export

        vocab = {"pad": 0, "start": 1, "end": 2, "unknown": 3, "good": 4, "bad": 5}
        tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="unknown")),
                                      pad_token="pad", bos_token="start", eos_token="end", unk_token="unknown")
        cfg = GPT2Config(vocab_size=7, n_layer=1, n_head=2, n_embd=32, n_positions=32,
                         bos_token_id=1, eos_token_id=2, pad_token_id=0)
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            folder = Path(tmp)
            src = folder / "source"
            checkpoint = GPT2LMHeadModel(cfg).eval()
            checkpoint.generation_config.suppress_tokens = [5]
            checkpoint.save_pretrained(src)
            tok.save_pretrained(src)
            report = {"decisions": {}}
            with gpt2_export(gpu=True):
                export_checked(export, src, folder, dict(cache_length=32, prefill_lengths=[4],
                               **stock_gpu_options("gpt2")), report,
                               lambda _, reason, detail, hint: self.fail(detail), config=cfg.to_dict())
            bundle = folder / "model.litertlm"
            self.assertFalse(packed_llm_metadata(bundle).HasField("suppress_tokens"))
            form, = report["decisions"]["gpu_form"].values()
            self.assertEqual((form["cache_update"], form["runtime_bmm"], form["direct_int8_fc"]), (1, 2, 5))
            _, _, model = next(model_sections(bundle.read_bytes()))
            for path in ("scripts/check_gpu_graph.py", "tools/gpu_graph/check_gpu_graph.py"):
                spec = spec_from_file_location("graph_checker", ROOT / path)
                checker = module_from_spec(spec)
                spec.loader.exec_module(checker)
                with redirect_stdout(io.StringIO()) as log:
                    violations = checker.inspect_graph(model)
                self.assertEqual(violations, 0, log.getvalue())
            sig, = (model.SignatureDefs(i) for i in range(model.SignatureDefsLength())
                    if model.SignatureDefs(i).SignatureKey() == b"decode")
            graph = model.Subgraphs(sig.SubgraphIndex())
            allowed, = (graph.Tensors(i) for i in range(graph.TensorsLength())
                        if graph.Tensors(i).Name() == b"allowed_tokens")
            values = np.frombuffer(model.Buffers(allowed.Buffer()).DataAsNumpy(), np.bool_)
            np.testing.assert_array_equal(values, [True] * 5 + [False] * 3)
