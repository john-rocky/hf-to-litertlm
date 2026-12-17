"""Regression checks for graph and metadata preservation on repack."""
import re
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch

import flatbuffers
import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as fb
from litert_lm_builder import LitertLmFileBuilder, unpack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bundle_types import build_bundle
from convert import drop_start_token_in_process, packed_llm_metadata
import set_activation_type
import set_prompt_template


def decoder(tmp_path):
    # A real, externalizable matrix above the builder's 256-element threshold.
    model = fb.ModelT(version=3)
    weights = np.arange(1024, dtype=np.float32).view(np.uint8)
    model.buffers = [fb.BufferT(), fb.BufferT(data=weights)]
    model.operatorCodes = [fb.OperatorCodeT(builtinCode=fb.BuiltinOperator.FULLY_CONNECTED,
                                            deprecatedBuiltinCode=fb.BuiltinOperator.FULLY_CONNECTED)]
    graph = fb.SubGraphT(name="decode", inputs=[0], outputs=[2])
    graph.tensors = [fb.TensorT(name="x", shape=[1, 32]), fb.TensorT(name="w", shape=[32, 32], buffer=1),
                     fb.TensorT(name="y", shape=[1, 32])]
    graph.operators = [fb.OperatorT(inputs=[0, 1, -1], outputs=[2],
                                   builtinOptionsType=fb.BuiltinOptions.FullyConnectedOptions,
                                   builtinOptions=fb.FullyConnectedOptionsT())]
    model.subgraphs = [graph]
    buf = flatbuffers.Builder(4096)
    buf.Finish(model.Pack(buf), file_identifier=b"TFL3")
    path = tmp_path / "decoder.tflite"
    path.write_bytes(buf.Output())
    return path


def sections(bundle, dest):
    manifest = unpack(str(bundle), str(dest))
    return [(s["section_type"], (dest / s["data_path"]).read_bytes())
            for s in tomllib.loads(Path(manifest).read_text())["section"]]


def test_bos_and_prompt_repacks_keep_weights(tmp_path):
    graph = decoder(tmp_path)
    meta = tmp_path / "llm.pbtext"
    meta.write_text('start_token { token_ids { ids: 1 } }\nmax_num_tokens: 64\n')
    writer = LitertLmFileBuilder().add_llm_metadata(str(meta)).add_tflite_model(str(graph), "prefill_decode")
    bundle = tmp_path / "source.litertlm"
    with bundle.open("wb") as stream:
        build_bundle(writer, stream)
    assert drop_start_token_in_process(bundle)
    assert not packed_llm_metadata(bundle).HasField("start_token")
    assert sections(bundle, tmp_path / "bos")[1:] == [("TFLiteModel", graph.read_bytes())]
    template = tmp_path / "prompt.jinja"
    template.write_text("{{ messages }}")
    updated = tmp_path / "prompt.litertlm"
    with patch.object(sys, "argv", ["set_prompt_template", str(bundle), str(updated), str(template)]):
        set_prompt_template.main()
    assert packed_llm_metadata(updated).jinja_prompt_template == template.read_text()
    assert sections(updated, tmp_path / "prompt")[1:] == [("TFLiteModel", graph.read_bytes())]


@pytest.mark.parametrize("version", ["0.18.0", ""])
def test_activation_repack_preserves_external_weights_and_old_metadata(tmp_path, version):
    graph = decoder(tmp_path)
    meta = tmp_path / "llm.pbtext"
    meta.write_text("max_num_tokens: 64\n" + (f'min_runtime_version: "{version}"\n' if version else ""))
    writer = LitertLmFileBuilder().add_llm_metadata(str(meta)).add_tflite_model(str(graph), "prefill_decode")
    src = tmp_path / "external.litertlm"
    dst = tmp_path / "fp32.litertlm"
    # Simulate a bundle externalized before the builder added the version bump.
    with src.open("wb") as stream, patch.object(writer, "_with_external_weights_min_runtime_version", lambda s: s):
        writer.build(stream, weights_in_model_graph=False)
    before = sections(src, tmp_path / "before")
    assert [kind for kind, _ in before] == ["LlmMetadata", "TFLiteModel", "TFLiteWeights"]
    assert packed_llm_metadata(src).min_runtime_version == version
    with patch.object(sys, "argv", ["set_activation_type", str(src), str(dst)]):
        set_activation_type.main()
    assert sections(dst, tmp_path / "after") == before
    assert set_activation_type.read_unpacked(tmp_path / "after")[1][1]["items"]["prefer_activation_type"] == "fp32"


def test_direct_export_preserves_source_settings():
    from litert_torch.generative.export_hf.export import export
    from bundle_types import export_bundle

    with patch(f"{export.__module__}.export") as hf_export:
        export_bundle(model="source", output_dir="out", cache_length=64)
    hf_export.assert_called_once()
    kwargs = hf_export.call_args.kwargs
    assert kwargs["externalize_weights"] is False
    assert kwargs["apply_gpu_composites"] is False
    assert kwargs["prefill_logits"] is False
    assert kwargs["litert_lm_llm_metadata_override"] is None
    assert kwargs["llm_metadata_max_num_tokens_override"] == 0
    assert kwargs["use_jinja_template"] is True


def test_remote_family_writers_keep_weights(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "quark_work"))
    from philolm_work import convert_philolm
    from raon_work import convert_raon
    from quark_work import convert_quark

    graph = decoder(tmp_path)
    cfg = dict(bos_token_id=1, eos_token_id=convert_philolm.pe.EOS, eos_id=convert_philolm.pe.EOS,
               pad_token_id=convert_philolm.pe.PAD_ID)
    for filename in ("config.json", "generation_config.json"):
        (tmp_path / filename).write_text(json.dumps(cfg))
    (tmp_path / "tokenizer.json").write_text("{}")
    states = ["k_0", "v_0"]
    model = SimpleNamespace(state_shapes=lambda cache: states)
    philolm = tmp_path / "philo.litertlm"
    raon = tmp_path / "raon.litertlm"
    quark = tmp_path / "quark.litertlm"
    convert_philolm.bundle(str(tmp_path), cfg, model, str(graph), 32, str(philolm))
    convert_raon.bundle(str(tmp_path), model, str(graph), 32, "prompt", str(raon))
    convert_quark.pack(tmp_path, graph, states, 32, "prompt", tmp_path, quark)
    for path in (philolm, raon, quark):
        unpacked = sections(path, tmp_path / path.stem)
        assert len(unpacked) == 4
        assert unpacked[-1] == ("TFLiteModel", graph.read_bytes())


def test_retrofit_updates_hash_without_externalizing(tmp_path):
    from tools.gpu_graph import gpu_graph_retrofit as retrofit

    src = tmp_path / "source.litertlm"
    dst = tmp_path / "updated.litertlm"
    graph = decoder(tmp_path)
    writer = LitertLmFileBuilder().add_tflite_model(str(graph), "prefill_decode")
    with src.open("wb") as stream:
        build_bundle(writer, stream)

    # Exercise the real CLI and header verification with a changed graph.
    replacement = graph.read_bytes() + bytes(8)

    def change_graph(old, new):
        assert Path(old).read_bytes() == graph.read_bytes()
        Path(new).write_bytes(replacement)
        return {}

    with patch.object(retrofit, "retrofit_tflite", change_graph):
        report = retrofit.retrofit_bundle(str(src), str(dst), str(tmp_path))
    row, = report["bundle_sections"]
    assert row["items_src"]["sha256"] != row["items_dst"]["sha256"]
    assert row["items_dst"]["sha256"] == row["sha256_dst"]
    assert sections(dst, tmp_path / "readback") == [("TFLiteModel", replacement)]


ROOT = Path(__file__).resolve().parents[1]


def weighted_bundle(directory):
    graph = decoder(directory)
    meta = directory / "model.pbtext"
    meta.write_text('max_num_tokens: 64\nstop_tokens { token_ids { ids: 248044 } }\n')
    tok = directory / "tokenizer.json"
    tok.write_text("{}")
    src = directory / "weighted.litertlm"
    writer = LitertLmFileBuilder().add_llm_metadata(str(meta)).add_hf_tokenizer(str(tok))
    writer.add_tflite_model(str(graph), "prefill_decode")
    with src.open("wb") as stream:
        build_bundle(writer, stream)
    return src, graph


def test_isolated_activation_and_mage_repack(tmp_path):
    import subprocess

    src, graph = weighted_bundle(tmp_path)
    declared = tmp_path / "declared.litertlm"
    edited = tmp_path / "edited.litertlm"
    swapped = tmp_path / "swapped.litertlm"
    for tool, args in [
        ("scripts/set_activation_type.py", [src, declared, "--type", "fp32"]),
        ("magevlcowork_work/set_section_act.py", [declared, edited, "--type", "fp16"]),
    ]:
        subprocess.run([sys.executable, "-I", ROOT / tool, *args], check=True, cwd=tmp_path)
        dest = tmp_path / args[1].stem
        assert sections(args[1], dest)[2:] == [("TFLiteModel", graph.read_bytes())]
        assert set_activation_type.read_unpacked(dest)[1][2]["items"]["prefer_activation_type"] == args[-1]
    graph.write_bytes(graph.read_bytes() + bytes(8))
    subprocess.run([sys.executable, "-I", ROOT / "magevlcowork_work/swap_section.py", edited, graph,
                    swapped, "--model-type", "prefill_decode", "--report", tmp_path / "report.json"],
                   check=True, cwd=tmp_path)
    assert sections(swapped, tmp_path / "swap")[2:] == [("TFLiteModel", graph.read_bytes())]


def test_paddleocr_four_inline_models(tmp_path, monkeypatch):
    monkeypatch.setenv("OUT", str(tmp_path))
    from paddleocr_work import build_paddleocr_bundle as paddle
    from tools.gpu_graph.gpu_graph_retrofit import bundle_sections

    graph = decoder(tmp_path)
    (tmp_path / "sp.model").write_bytes(b"fixture")
    monkeypatch.setattr(paddle, "fixed_spm", lambda dst: str(tmp_path / "sp.model"))
    monkeypatch.setattr(paddle, "DEC", str(tmp_path))
    monkeypatch.setattr(paddle, "VIS", str(tmp_path))
    for name in ("embedder", "vision_encoder", "vision_adapter"):
        (tmp_path / f"{name}.tflite").write_bytes(graph.read_bytes())
    paddle.main()
    out = tmp_path / "PaddleOCR-VL-1.6.litertlm"
    assert sections(out, tmp_path / "unpacked")[2:] == [("TFLiteModel", graph.read_bytes())] * 4
    assert [s["items"]["model_type"] for s in bundle_sections(out)[2:]] == [
        "tf_lite_embedder", "tf_lite_prefill_decode", "tf_lite_vision_encoder", "tf_lite_vision_adapter"]


def test_s1mini_export_and_repack(tmp_path, monkeypatch):
    import shutil
    from s1mini_work import convert_s1mini as s1
    from litert_torch.generative.export_hf.export import export

    src, graph = weighted_bundle(tmp_path)
    (tmp_path / "s1mini_bundle.jinja").write_text("{{ messages }}")
    model = tmp_path / "src_models/s1-mini"
    model.mkdir(parents=True)
    (model / "tokenizer_config.json").write_text("{}")
    out = tmp_path / "model.litertlm"
    monkeypatch.setattr(s1, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["s1mini", str(tmp_path)])
    with patch("huggingface_hub.snapshot_download"), patch(
            f"{export.__module__}.export", side_effect=lambda **kwargs: shutil.copyfile(src, out)) as hf:
        s1.main()
    assert hf.call_args.kwargs["externalize_weights"] is False
    assert hf.call_args.kwargs["prefill_logits"] is False
    assert sections(out, tmp_path / "readback")[2:] == [("TFLiteModel", graph.read_bytes())]
    assert [s.token_ids.ids[0] for s in packed_llm_metadata(out).stop_tokens][-2:] == list(s1.STOP_IDS)


def test_agents_quantize_and_template_pack(tmp_path, monkeypatch):
    import subprocess
    from minicpm5_work import quantize_minicpm5
    monkeypatch.syspath_prepend(str(ROOT / "agents_a1_work"))
    from agents_a1_work import build_bundles

    src, _ = weighted_bundle(tmp_path)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    quant = tmp_path / "quant.litertlm"
    quantize_minicpm5.apply_quant(str(src), str(quant), "wi8fc")
    before = sections(quant, tmp_path / "quant")
    assert [kind for kind, data in before] == ["LlmMetadata", "HF_Tokenizer", "TFLiteModel"]
    unpacked = tmp_path / "unpacked"
    unpack(str(quant), str(unpacked))
    build_bundles.rewrite_metadata(unpacked, "{{ messages }}")
    dest = tmp_path / "repack.litertlm"
    subprocess.run(build_bundles.pack_command("litert-lm", unpacked, dest), check=True)
    assert sections(dest, tmp_path / "repack")[1:] == before[1:]


def test_docling_decoder_prefill(tmp_path):
    from docling_v2_work import decoder as docling

    (tmp_path / "config.json").write_text('{"hidden_size": 32}')
    with patch.object(docling, "install_classes"), patch.object(docling, "export") as export, \
            patch.object(docling, "find_tflites", side_effect=FileNotFoundError("end of export")):
        with pytest.raises(FileNotFoundError, match="end of export"):
            docling.main(tmp_path, tmp_path / "out", None, 3)
    assert export.call_args.kwargs["prefill_logits"] is False
    assert export.call_args.kwargs["externalize_embedder"] is True


def test_streaming_builder_hashes_the_graph(tmp_path):
    import subprocess
    from tools.gpu_graph.gpu_graph_retrofit import bundle_sections

    _, graph = weighted_bundle(tmp_path)
    out = tmp_path / "stream.litertlm"
    subprocess.run([sys.executable, "-I", ROOT / "gpt_oss_120b_work/tools/make_bundle.py", "--stream",
                    "--copy-mib", "1", "--tflite", graph, "--tokenizer", tmp_path / "tokenizer.json",
                    "--tokenizer-sha256", "any", "--pbtext", tmp_path / "model.pbtext", "--out", out], check=True)
    row = bundle_sections(out)[-1]
    assert row["items"]["sha256"] == row["sha256"]
    assert sections(out, tmp_path / "readback")[2:] == [("TFLiteModel", graph.read_bytes())]


def test_docling_quantizers(tmp_path, monkeypatch):
    from qwen35vl_work.vision_quant_ab import quant_fp16
    from docling_v2_work.decoder import quant_wi8fc

    src = decoder(tmp_path)
    monkeypatch.delenv("QWEN35_FLOAT_FC_REGEX", raising=False)
    for fn, expected in [(quant_wi8fc, fb.TensorType.INT8), (quant_fp16, fb.TensorType.FLOAT16)]:
        dst = tmp_path / f"{fn.__name__}.tflite"
        fn(str(src), str(dst))
        graph = fb.ModelT.InitFromObj(fb.Model.GetRootAsModel(dst.read_bytes(), 0))
        assert any(t.type == expected and list(t.shape) == [32, 32] for t in graph.subgraphs[0].tensors)


def test_image_decoder_int4_keeps_the_head_int8(tmp_path, monkeypatch):
    from qwen35vl_work.export_qwen35vl_decoder import quant_decoder
    from vlm_route import DECODER_RECIPES

    def weight_types(path):
        graph = fb.ModelT.InitFromObj(fb.Model.GetRootAsModel(Path(path).read_bytes(), 0))
        out = {}
        for sub in graph.subgraphs:
            for op in sub.operators:
                if graph.operatorCodes[op.opcodeIndex].builtinCode == fb.BuiltinOperator.FULLY_CONNECTED:
                    out[sub.tensors[op.outputs[0]].name.decode()] = sub.tensors[op.inputs[1]].type
        return out

    src = decoder(tmp_path)
    names = weight_types(src)
    assert names and set(names.values()) == {fb.TensorType.FLOAT32}
    monkeypatch.delenv("QWEN35_FLOAT_FC_REGEX", raising=False)
    for recipe, expected in (("int8", fb.TensorType.INT8), ("int4", fb.TensorType.INT4)):
        form, algo, _ = DECODER_RECIPES[recipe]
        dst = tmp_path / f"{recipe}.tflite"
        quant_decoder(str(src), str(dst), form, algo)
        assert set(weight_types(dst).values()) == {expected}
    name = next(iter(names))
    monkeypatch.setattr("quantize_minicpm5.LM_HEAD_REGEX", re.escape(name))
    dst.unlink()
    quant_decoder(str(src), str(dst), *DECODER_RECIPES["int4"][:2])
    assert weight_types(dst)[name] == fb.TensorType.INT8
    monkeypatch.setattr("quantize_minicpm5.LM_HEAD_REGEX", "nothing")
    monkeypatch.setenv("QWEN35_FLOAT_FC_REGEX", re.escape(name + ";"))
    dst.unlink()
    quant_decoder(str(src), str(dst), *DECODER_RECIPES["int4"][:2])
    assert weight_types(dst)[name] == fb.TensorType.FLOAT32


def tiny_checkpoint(path, model_cls, config_cls, **options):
    import torch
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    config = config_cls(vocab_size=128, hidden_size=64, intermediate_size=128,
                        num_attention_heads=4, num_key_value_heads=2,
                        bos_token_id=1, pad_token_id=0, eos_token_id=2, **options)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        model = model_cls(config).eval()
    model.save_pretrained(path)
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
        pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    tokenizer.save_pretrained(path)
    (path / "chat_template.jinja").write_text("{{ messages }}")
    return config


def test_docling_exported_cache_and_signatures(tmp_path, monkeypatch):
    import torch
    from ai_edge_litert.interpreter import Interpreter
    from transformers import GraniteConfig, GraniteForCausalLM
    from docling_v2_work import decoder as docling
    from granite_docling_route import check_decoder_shapes

    source, out = tmp_path / "source", tmp_path / "out"
    config = tiny_checkpoint(source, GraniteForCausalLM, GraniteConfig, num_hidden_layers=1)
    # Use smaller groups to exercise projection splitting, including the
    # final FC whose output is named after the decode signature.
    monkeypatch.setattr(docling, "decoder_group_width", lambda width: 32)
    orders = tmp_path / "orders.pt"
    channels = {(0, name): torch.arange(64) for name in ("q_proj", "o_proj", "up_proj")}
    channels[0, "down_proj"] = torch.arange(128)
    channels["lm_head"] = torch.arange(64)
    torch.save(channels, orders)
    docling.main(source, out, orders, num_taps=1)
    embed = Interpreter(model_path=str(out / "embedder_wi8.tflite"))
    dec = Interpreter(model_path=str(out / "prefill_decode_wi8.tflite"))
    inputs = {}
    for name, signature in dec.get_signature_list().items():
        assert ("logits" in signature["outputs"]) == (name == "decode")
        details = dec.get_signature_runner(name).get_input_details()
        inputs[name] = {key: tensor["shape"] for key, tensor in details.items()}
        assert inputs[name]["kv_cache_k_0"][2] == inputs[name]["kv_cache_v_0"][3] == 4096
    check_decoder_shapes(embed.get_output_details()[0]["shape"], inputs, config.to_dict(), num_taps=1)


def test_s1mini_qwen3_checkpoint(tmp_path, monkeypatch):
    import shutil
    from transformers import GenerationConfig, Qwen3Config, Qwen3ForCausalLM
    from s1mini_work import convert_s1mini as s1

    source = tmp_path / "src_models/s1-mini"
    tiny_checkpoint(source, Qwen3ForCausalLM, Qwen3Config, num_hidden_layers=1,
                    head_dim=16, tie_word_embeddings=True)
    GenerationConfig(eos_token_id=list(s1.STOP_IDS)).save_pretrained(source)
    template = tmp_path / "s1mini_bundle.jinja"
    shutil.copyfile(s1.HERE / template.name, template)
    monkeypatch.setattr(s1, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["s1mini", str(tmp_path / "out")])
    with patch("huggingface_hub.snapshot_download"):
        s1.main()

    bundle = tmp_path / "out/model.litertlm"
    md = packed_llm_metadata(bundle)
    assert md.jinja_prompt_template == template.read_text()
    assert md.max_num_tokens == 4096
    assert sorted(tuple(s.token_ids.ids) for s in md.stop_tokens) == sorted((i,) for i in s1.STOP_IDS)
    parts = sections(bundle, tmp_path / "unpacked")
    assert [kind for kind, _ in parts] == ["LlmMetadata", "ExecutorMetadata", "HF_Tokenizer", "TFLiteModel"]
    graph = fb.ModelT.InitFromObj(fb.Model.GetRootAs(parts[-1][1]))
    types = {t.type for sub in graph.subgraphs for t in sub.tensors}
    assert fb.TensorType.INT8 in types and fb.TensorType.INT4 not in types


def test_dory_float_export_to_launcher_pack(tmp_path):
    import os
    import subprocess
    from dory_work.dory_modeling import DoryConfig, DoryForCausalLM

    work = ROOT / "dory_work"
    name = "NVIDIA-Nemotron-Labs-Dory1.0-4B"
    source = (tmp_path / "hf_cache" / f"models--nvidia--{name}-BF16" / "snapshots"
              / "b366b87f762ea334ba3eb55912031baba1515810")
    tiny_checkpoint(source, DoryForCausalLM, DoryConfig, num_hidden_layers=3, head_dim=16,
                    n_recurrent_loops=2, layer_types=["full_attention", "mlp", "sliding_attention"])
    shifts = tmp_path / "shift.json"
    shifts.write_text('{"shift":{"L1":3}}')
    floats = tmp_path / "float"
    subprocess.run([sys.executable, work / "export_dory.py", source, floats, shifts, "4"], check=True)
    assert not (floats / "model.litertlm").exists()
    # No calibration or GPTQ on this tiny checkpoint. Feed the quantized
    # graphs directly to the launcher's GPU retrofit and both final packs.
    env = dict(os.environ, EPY=sys.executable, GPY=sys.executable, CPY=sys.executable)
    subprocess.run(["bash", work / "convert_dory_4b.sh", tmp_path, "quantize", "gpu", "pack"],
                   env=env, check=True)
    for recipe in ("int4", "int8"):
        bundle = tmp_path / f"{name}_{recipe}.litertlm"
        md = packed_llm_metadata(bundle)
        assert md.max_num_tokens == 2048
        assert not md.HasField("start_token")
        assert md.jinja_prompt_template == (work / "dory_runtime.jinja").read_text()
        parts = sections(bundle, tmp_path / f"read-{recipe}")
        assert [kind for kind, _ in parts] == [
            "LlmMetadata", "ExecutorMetadata", "HF_Tokenizer", "TFLiteModel", "TFLiteModel"]
        folder = tmp_path / ("int4_gpu" if recipe == "int4" else "int8")
        assert parts[-2][1] == (folder / "model_quantized.tflite").read_bytes()
        assert parts[-1][1] == (folder / "embedder_quantized.tflite").read_bytes()
