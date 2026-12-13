"""Lower a local LFM2 with both mixer types through the GPU recipe."""
import io
import mmap
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from ai_edge_litert import schema_py_generated as fb
from tokenizers import Tokenizer, models
from transformers import Lfm2Config, Lfm2ForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_gpu_graph import inspect_graph
from convert import check_gpu_family, stock_gpu_options, stock_lfm2_conv
from gpu_recipe import export_checked, header, litertlm_core
from tools.gpu_graph.check_gpu_graph import inspect_graph as inspect_mobile_graph


class Lfm2Gpu(unittest.TestCase):
    def test_hybrid_export(self):
        cfg = Lfm2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, layer_types=["conv", "full_attention"],
                         num_attention_heads=4, num_key_value_heads=2, conv_L_cache=3,
                         block_multiple_of=16, bos_token_id=1, eos_token_id=2, pad_token_id=0)
        report = {"decisions": {}}
        check_gpu_family(report, cfg.to_dict())

        def refuse(report, reason, message, hint):
            self.fail(message)

        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            source = Path(tmp) / "source"
            torch.manual_seed(17)
            Lfm2ForCausalLM(cfg).save_pretrained(source)
            vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
            PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
                                    pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                                    unk_token="<unk>").save_pretrained(source)
            opts = dict(cache_length=32, prefill_lengths=[8], **stock_gpu_options("lfm2"))
            with stock_lfm2_conv(cfg.to_dict(), gpu=True) as export:
                export_checked(export, source, Path(tmp), opts, report, refuse, config=cfg.to_dict())
            forms = {key.split("/")[-1]: value for key, value in report["decisions"]["gpu_form"].items()}
            self.assertEqual(set(forms), {"decode", "prefill_8"})
            self.assertEqual(forms["decode"]["cache_update"], 1)
            self.assertEqual(forms["decode"]["runtime_bmm"], 2)
            self.assertGreater(forms["decode"]["direct_int8_fc"], 0)
            path = Path(tmp) / "model.litertlm"
            with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                sections = header.LiteRTLMMetaData.GetRootAs(data, litertlm_core.HEADER_BEGIN_BYTE_OFFSET).SectionMetadata()
                for i in range(sections.ObjectsLength()):
                    sec = sections.Objects(i)
                    if sec.DataType() == header.AnySectionDataType.TFLiteModel:
                        model = fb.Model.GetRootAs(data, sec.BeginOffset())
                        for check in (inspect_graph, inspect_mobile_graph):
                            with redirect_stdout(io.StringIO()) as log:
                                errors = check(model)
                            self.assertEqual(errors, 0, '\n'.join(s for s in log.getvalue().splitlines() if 'ERROR' in s))
