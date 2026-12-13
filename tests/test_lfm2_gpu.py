"""Lower a local LFM2 with both mixer types through the GPU recipe."""
import io
import mmap
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter
from ai_edge_litert import schema_py_generated as fb
from litert_lm_builder.runtime.proto import executor_metadata_pb2 as em
from tokenizers import Tokenizer, models
from transformers import Lfm2Config, Lfm2ForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_gpu_graph import inspect_graph
from convert import check_gpu_family, stock_gpu_options, stock_lfm2_conv
from gpu_recipe import export_checked, header, is_decoder_section, litertlm_core, model_sections
from tools.gpu_graph.check_gpu_graph import inspect_graph as inspect_mobile_graph


def skipped_state_inputs(signature, optimized, states):
    local = {em.StateBuffer.TYPE_LOCAL_KEY_CACHE, em.StateBuffer.TYPE_LOCAL_VALUE_CACHE}
    return {state.decode_input_name.encode() for state in states
            if optimized and not (signature.startswith(b"prefill") and state.type in local)}


def device_reads(bundle):
    """Predict live device inputs after the v0.19.0 GPU parsers omit in-place operands."""
    with bundle.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        sections = header.LiteRTLMMetaData.GetRootAs(data, litertlm_core.HEADER_BEGIN_BYTE_OFFSET).SectionMetadata()
        metadata = em.ExecutorMetadata()
        for i in range(sections.ObjectsLength()):
            section = sections.Objects(i)
            if section.DataType() == header.AnySectionDataType.ExecutorMetadataProto:
                metadata.ParseFromString(data[section.BeginOffset():section.EndOffset()])
            if is_decoder_section(section):
                model = fb.Model.GetRootAs(data, section.BeginOffset())

        states = metadata.llm_executor_metadata.state_buffers
        assert states
        sigs = {s.SignatureKey(): s for i in range(model.SignatureDefsLength()) if (s := model.SignatureDefs(i))}
        decode = sigs[b"decode"]
        optimized = any(decode.Inputs(i).Name() == b"param_tensor" for i in range(decode.InputsLength()))
        incompatible = {}
        for name, sig in sigs.items():
            skipped = skipped_state_inputs(name, optimized, states)
            graph = model.Subgraphs(sig.SubgraphIndex())
            required = set()
            for i in range(graph.OperatorsLength()):
                op = graph.Operators(i)
                read = list(op.InputsAsNumpy())
                if model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() == fb.BuiltinOperator.STABLEHLO_COMPOSITE:
                    opts = fb.StableHLOCompositeOptions()
                    table = op.BuiltinOptions2()
                    opts.Init(table.Bytes, table.Pos)
                    if opts.Name() == b"odml.cache_update":
                        read = read[:3]
                    elif opts.Name() == b"odml.short_conv_step":
                        del read[1]
                required.update(read)
            incompatible[name.decode()] = sorted(arg.Name().decode() for i in range(sig.InputsLength())
                                                if (arg := sig.Inputs(i)).Name() in skipped
                                                and arg.TensorIndex() in required)
        return incompatible


class Lfm2Gpu(unittest.TestCase):
    def test_skipped_state_inputs(self):
        states = [em.StateBuffer(decode_input_name=name, type=kind) for name, kind in (
            ("local", em.StateBuffer.TYPE_LOCAL_KEY_CACHE), ("global", em.StateBuffer.TYPE_GLOBAL_VALUE_CACHE),
            ("conv", em.StateBuffer.TYPE_LINEAR_ATTENTION))]
        self.assertEqual(skipped_state_inputs(b"prefill_128", True, states), {b"conv", b"global"})
        self.assertEqual(skipped_state_inputs(b"decode", True, states), {b"conv", b"global", b"local"})
        self.assertFalse(skipped_state_inputs(b"decode", False, states))

    def test_hybrid_export(self):
        cfg = Lfm2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=3, layer_types=["conv", "full_attention", "conv"],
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
            for form in forms.values():
                self.assertEqual(form["short_conv_step"], 2)
            self.assertEqual(forms["decode"]["cache_update"], 1)
            self.assertEqual(forms["decode"]["runtime_bmm"], 2)
            self.assertGreater(forms["decode"]["direct_int8_fc"], 0)
            path = Path(tmp) / "model.litertlm"
            self.assertEqual(device_reads(path), {"prefill_8": [], "decode": []})
            with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                decoder = next(sec for _, sec, _ in model_sections(data) if is_decoder_section(sec))
                runner = Interpreter(model_content=data[decoder.BeginOffset():decoder.EndOffset()],
                                     num_threads=1).get_signature_runner("decode")
                inputs = {k: np.zeros(v["shape"], v["dtype"]) for k, v in runner.get_input_details().items()}
                for key, array in inputs.items():
                    if key.startswith("kv_cache_c_"):
                        array.fill(np.nan)
                for pos, token in enumerate([1, 0]):
                    inputs["tokens"].fill(token)
                    inputs["input_pos"].fill(pos)
                    inputs["mask"][..., :pos + 1] = True
                    inputs["param_tensor"].flat[:3] = (pos, pos + 1, pos + 1)
                    outputs = runner(**inputs)
                    logits = outputs.pop("logits").flatten()
                    self.assertTrue(np.isfinite(logits[:len(vocab)]).all())
                    self.assertTrue(np.isneginf(logits[len(vocab):]).all())
                    self.assertTrue(np.isfinite(outputs["kv_cache_c_0"]).all())
                    inputs.update(outputs)
                sections = header.LiteRTLMMetaData.GetRootAs(data, litertlm_core.HEADER_BEGIN_BYTE_OFFSET).SectionMetadata()
                for i in range(sections.ObjectsLength()):
                    sec = sections.Objects(i)
                    if sec.DataType() == header.AnySectionDataType.TFLiteModel:
                        model = fb.Model.GetRootAs(data, sec.BeginOffset())
                        for check in (inspect_graph, inspect_mobile_graph):
                            with redirect_stdout(io.StringIO()) as log:
                                errors = check(model)
                            self.assertEqual(errors, 0, '\n'.join(s for s in log.getvalue().splitlines() if 'ERROR' in s))
