"""Small, offline checks of the reproduction and swap launchers."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from textwrap import dedent
from unittest.mock import patch

import flatbuffers
import pytest
from litert_lm_builder import LitertLmFileBuilder, litertlm_core as core, unpack

from test_bundle_compat import ROOT, decoder, sections, weighted_bundle
from bundle_types import build_bundle
from tools.gpu_graph import litertlm_section_swap as swap


def remove_hashes(path):
    """Repack just the header like 1.7.0, sliding the sections down by one block."""
    raw = path.read_bytes()
    meta = swap.read_header(path)
    for obj in meta.sectionMetadata.objects:
        obj.items = [item for item in obj.items if item.key != b"sha256"]
        obj.beginOffset -= core.BLOCK_SIZE
        obj.endOffset -= core.BLOCK_SIZE
    builder = flatbuffers.Builder(core.BLOCK_SIZE)
    builder.Finish(meta.Pack(builder))
    header = bytearray(raw[:core.HEADER_BEGIN_BYTE_OFFSET]) + builder.Output()
    header[12:16] = (7).to_bytes(4, "little")
    header[core.HEADER_END_LOCATION_BYTE_OFFSET:core.HEADER_BEGIN_BYTE_OFFSET] = len(header).to_bytes(8, "little")
    assert len(header) <= core.BLOCK_SIZE == meta.sectionMetadata.objects[0].beginOffset
    path.write_bytes(header.ljust(core.BLOCK_SIZE, b"\0") + raw[2 * core.BLOCK_SIZE:])


@pytest.mark.parametrize("vision", [True, False])
@pytest.mark.parametrize("move", [True, False])
def test_clone_keeps_or_copies_prefix(tmp_path, vision, move):
    from litert_lm_builder import Metadata, DType

    graph = decoder(tmp_path)
    writer = LitertLmFileBuilder()
    writer.add_system_metadata(Metadata(key="padding", value="x" * 15500, dtype=DType.STRING))
    for kind in ("prefill_decode", "vision_encoder", "vision_adapter"):
        writer.add_tflite_model(str(graph), kind)
    src = tmp_path / "src.litertlm"
    with src.open("wb") as stream:
        build_bundle(writer, stream)
    if move:
        remove_hashes(src)
    original = src.read_bytes()
    graph.write_bytes(graph.read_bytes() + b"replacement")
    if vision:
        tool = "litertlm_vision_swap.py"
        flags = ["--venc", graph, "--vadp", graph]
    else:
        tool = "litertlm_section_swap.py"
        flags = ["--section", f"tf_lite_vision_adapter={graph}"]
    # Linux lacks cp -c. Simulate the identical starting bytes, leaving the
    # actual builder, offset checks, padding, hashes and verification intact.
    cp = tmp_path / "cp"
    cp.write_text('#!/bin/sh\n[ "$1" = "-c" ] || exit 2\nexec /bin/cp "$2" "$3"\n')
    cp.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"])
    expected, actual = tmp_path / "copy", tmp_path / "clone"
    report = tmp_path / "checks.json"
    for out, extra in ((expected, []), (actual, ["--clone", "--json", report])):
        subprocess.run([sys.executable, "-I", ROOT / "tools/gpu_graph" / tool, src, out,
                        "--ids-from", src, *flags, *extra], check=True, env=env)
    assert json.loads(report.read_text())["clone"] is (not move)
    assert actual.read_bytes() == expected.read_bytes()
    assert src.read_bytes() == original


@pytest.mark.parametrize("missing", [True, False])
def test_reject_missing_or_stale_section_hash(tmp_path, missing):
    from tools.gpu_graph import gpu_graph_retrofit as retrofit
    from tools.chat_template_parts import swap_template as template

    src, _ = weighted_bundle(tmp_path)
    dst = tmp_path / "new.litertlm"
    old = retrofit.bundle_sections(src)
    new = retrofit.bundle_sections(src)
    if missing:
        del new[-1]["items"]["sha256"]
    else:
        new[-1]["items"]["sha256"] = "0" * 64
    with patch.object(retrofit, "bundle_sections", side_effect=[old, new]), \
            patch.object(retrofit, "retrofit_tflite", side_effect=lambda a, b: shutil.copyfile(a, b) and {}):
        with pytest.raises(RuntimeError, match="section items changed" if missing else "wrong section hash"):
            retrofit.retrofit_bundle(str(src), str(dst), str(tmp_path))

    before = template.bundle_sections(src)
    after = template.bundle_sections(src)
    items = after[0]["sections"][-1]["metadata"]
    checksum = next(item for item in items if item["key"] == "sha256")
    if missing:
        items.remove(checksum)
    else:
        checksum["value"] = "0" * 64
    with patch.object(template, "bundle_sections", side_effect=[before, after]):
        if missing:
            result = template.verify_sections(src, src, "", tmp_path)
            assert not result["PASS"]
            assert not result["sections"][-1]["section_metadata_unchanged"]
        else:
            with pytest.raises(ValueError, match="Wrong section hash"):
                template.verify_sections(src, src, "", tmp_path)


def test_legacy_header_can_gain_a_verified_digest():
    from tools.gpu_graph.gpu_graph_retrofit import section_items_match
    from section_checks import same_section_items

    digest = hashlib.sha256(b"data").hexdigest()
    assert same_section_items([], [{"key": "sha256", "value": digest}], digest, digest)
    assert section_items_match({"items": {}}, {"items": {"sha256": digest}, "sha256": digest})
    assert not same_section_items([{"key": "other", "value": "x"}], [], digest, digest)
    assert not section_items_match({"items": {"other": "x"}}, {"items": {}})


def test_web_final_pack_leaves_selected_inline_weights(tmp_path):
    src, graph = weighted_bundle(tmp_path)
    toml = unpack(str(src), str(tmp_path / "unpacked"))
    dst = tmp_path / "web.litertlm"
    script = ROOT / "tools/externalize/externalize_repo.sh"
    # Exercise the final invocation without downloading or running the Web tools.
    lines = script.read_text().splitlines()
    pack = next(i for i, line in enumerate(lines) if line.startswith('run "$LG/pack.log"'))
    commands = 'run() { shift; "$@"; }\nfail() { exit 1; }\n' + "\n".join(lines[pack-1:pack+1])
    env = dict(os.environ, PY=sys.executable, LIB=str(script.parent / "lib"), LG=str(tmp_path),
               TIMEL="", BUILDER="litert-lm-builder", PACK_TOML=str(toml), OUT=str(dst))
    subprocess.run(["bash", "-eu", "-c", commands], check=True, env=env)
    assert sections(dst, tmp_path / "after")[2:] == [("TFLiteModel", graph.read_bytes())]


def test_qwen3_export_flags():
    import shlex
    text = (ROOT / "qwen3_work/export_qwen3_06b_wi4b32.sh").read_text()
    command = text.split("set -x\n", 1)[1].split("set +x", 1)[0]
    args = shlex.split(command.replace("\\\n", ""))
    assert "--externalize_weights=False" in args
    assert "--prefill_logits=True" in args
    assert "--apply_gpu_composites=True" in args


def test_stock_source_metadata_changes():
    from types import SimpleNamespace
    from litert_torch.generative.export_hf.core import export_lib, litert_lm_builder as hf
    from litert_torch.generative.export_hf.core.exportable_module_config import ExportableModuleConfig
    from transformers import Qwen2Config

    config = Qwen2Config()
    model = SimpleNamespace(config=config, generation_config=SimpleNamespace(eos_token_id=[2, 11]))
    source = export_lib.SourceModelArtifacts(model, config, config, SimpleNamespace())
    template = """{% generation %}{{ message.get('role') }}{{ message.get("text") }}{% endgeneration %}"""
    with patch.object(hf, "parse_chat_template", return_value=None):
        metadata = hf.build_llm_metadata(source, ExportableModuleConfig(model="fixture"), template, None, "qwen2")
    assert [s.token_ids.ids[0] for s in metadata.stop_tokens] == [11, 2]
    assert metadata.jinja_prompt_template == """{{ message['role'] }}{{ message["text"] }}"""


@pytest.mark.parametrize("family", ["granite_embedding_r2", "lfm25_embedding", "nemotron3_embed"])
def test_embedding_launchers(family, tmp_path):
    graph = decoder(tmp_path)
    tok = tmp_path / "tokenizer.json"
    tok.write_text("{}")
    out = tmp_path / "embedding.litertlm"
    tool = ROOT / "embedding_engine_work" / f"pack_{family}.sh"
    subprocess.run(["bash", tool, tmp_path, graph, graph, tok, out], check=True,
                   cwd=tmp_path, env=dict(os.environ, BUILDER_PY=sys.executable))
    assert sections(out, tmp_path / "after")[1:3] == [("TFLiteModel", graph.read_bytes())] * 2


def test_historical_export_and_cli_probes():
    from inline_weights import inline_export_options, inline_export_flags, inline_flags
    from litert_torch.generative.export_hf import export as hf

    assert inline_export_options() == {"externalize_weights": False}
    assert inline_export_flags() == ["--externalize_weights=False"]
    with patch.object(hf, "export", lambda model, output_dir: None):
        assert inline_export_options() == {}
        assert inline_export_flags() == []
    for subcommand in ("pack", "output"):
        prefix = ["old-python", "-B", "old-cli"]
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "old help")) as run:
            assert inline_flags(prefix, subcommand) == []
        assert run.call_args.args[0] == [*prefix, subcommand, "--help"]


def test_family_bundle_writers_use_inline_helpers():
    """Cover long-running and pinned launchers that cannot run with tiny checkpoints."""
    import ast

    unchecked = []
    patterns = ("*_work/*.py", "*_work/tools/*.py", "*_work/scripts/*.py", "*_work/vision/*.py",
                "qwen3_asr17_work/speed/scripts/*.py", "asr/pack_speech2text.py")
    for path in (p for glob in patterns for p in ROOT.glob(glob)):
        source = path.read_text()
        if not any(k in source for k in ("LitertLmFileBuilder", "pack_litertlm_file", "--output", "tflite_model")):
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call):
                if (isinstance(node.func, ast.Attribute) and node.func.attr == "build"
                        and "LitertLmFileBuilder" in source):
                    unchecked.append((path.name, node.lineno))
                if isinstance(node.func, ast.Name) and node.func.id == "pack_litertlm_file":
                    unchecked.append((path.name, node.lineno))
            if isinstance(node, ast.List):
                strings = {v.value for v in node.elts if isinstance(v, ast.Constant)}
                if ({"pack", "--output"} <= strings or {"tflite_model", "output", "--path"} <= strings):
                    if not any(isinstance(v, ast.Starred) and isinstance(v.value, ast.Call)
                               and ast.unparse(v.value.func) in ("inline_flags", "inline_pack_flags", "builder_flags")
                               for v in node.elts):
                        unchecked.append((path.name, node.lineno))
    assert unchecked == []


@pytest.mark.parametrize("legacy", [False, True], ids=["spark", "vibevoice"])
def test_simple_template_launcher_imports(tmp_path, legacy):
    driver = ROOT / ("scripts/export_simple_template.py" if legacy else "spark_work/convert_spark.py")
    template = tmp_path / "template.jinja"
    template.write_text("{{ messages }}")
    program = dedent("""
        import runpy
        import sys
        from unittest.mock import patch

        import litert_quantizer
        from litert_quantizer import recipe

        legacy = sys.argv.pop(1) == "True"
        driver = sys.argv.pop(1)
        with patch("litert_torch.generative.export_hf.export.export") as export:
            if legacy:
                # Model the historical package name using the installed recipe module.
                sys.modules["ai_edge_quantizer"] = litert_quantizer
                sys.modules["ai_edge_quantizer.recipe"] = recipe
                sys.modules["litert_quantizer"] = None
            runpy.run_path(driver, run_name="__main__")
        export.assert_called_once()
        options = export.call_args.kwargs
        if legacy:
            assert options["quantization_recipe"] == "BMIX4_128"
            assert options["externalize_embedder"] is True
            assert "externalize_weights" not in options
        else:
            assert options["use_jinja_template"] is True
            assert options["externalize_weights"] is False
    """)
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    if legacy:
        env.update(EXTERNALIZE_EMBEDDER="1", CACHE="2048", PREFILL="512,128,32")
    recipe = "BMIX4_128" if legacy else "dynamic_wi8_afp32"
    subprocess.run([sys.executable, "-I", "-c", program, str(legacy), driver,
                    "local-model", "out", template, recipe], cwd=tmp_path, env=env, check=True)


@pytest.mark.parametrize("case", [
    "legacy", "hashed", "newer", "embedding", "drop-item", "change-item",
    "change-proto", "change-tokenizer", "stale-hash", "duplicate-hash", "misplaced-hash",
    "downgrade", "no-weights",
])
def test_web_sections_after_repack(tmp_path, case):
    import tomllib
    from litert_lm_builder import DType, Metadata
    from litert_lm_builder.runtime.proto.embedding_metadata_pb2 import EmbeddingMetadata
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

    src, dst = tmp_path / "original.litertlm", tmp_path / "web.litertlm"
    proto = tmp_path / "source.pbtext"
    tok = tmp_path / "tokenizer.json"
    tok.write_text("{}")
    writer = LitertLmFileBuilder()
    if case == "legacy":
        # Cross the header boundary so remove_hashes can make a 1.7.0 input.
        writer.add_system_metadata(Metadata(key="padding", value="x" * 15500, dtype=DType.STRING))
    version = "0.20.0" if case in ("newer", "downgrade") else "0.18.0" if case == "hashed" else ""
    if case == "embedding":
        kind, message = "text_encoder", EmbeddingMetadata
        proto.write_text("max_input_length: 64\n")
        writer.add_embedding_metadata(str(proto))
    else:
        kind, message = "prefill_decode", LlmMetadata
        proto.write_text("max_num_tokens: 64\n" + (f'min_runtime_version: "{version}"\n' if version else ""))
        writer.add_llm_metadata(str(proto))
    item = Metadata(key="keep", value="original", dtype=DType.STRING)
    writer.add_hf_tokenizer(str(tok), additional_metadata=[item])
    writer.add_tflite_model(str(decoder(tmp_path)), kind)
    with src.open("wb") as stream:
        build_bundle(writer, stream)
    if case == "legacy":
        remove_hashes(src)

    # Produce a real externalized graph and blob locally. The Web tools hand
    # the final pack a TOML with those files and the original metadata.
    intermediate = tmp_path / "external.litertlm"
    with intermediate.open("wb") as stream:
        writer.build(stream, weights_in_model_graph=case == "no-weights")
    unpacked = tmp_path / "unpacked"
    toml = Path(unpack(str(intermediate), str(unpacked)))
    parts = tomllib.loads(toml.read_text())["section"]
    paths = [unpacked / s["data_path"] for s in parts]
    paths[0].write_text(proto.read_text())
    weights = "" if case == "no-weights" else paths[3]
    results = tmp_path / "results.tsv"
    results.write_text("section_index\tmodel_type\tmodel_path\tweights_path\n"
                       f"2\t{kind}\t{paths[2]}\t{weights}\n")
    if case == "drop-item":
        toml.write_text("\n".join(line for line in toml.read_text().splitlines() if 'key = "keep"' not in line))
    elif case == "change-item":
        toml.write_text(toml.read_text().replace('"original"', '"changed"'))
    elif case == "change-proto":
        paths[0].write_text("max_num_tokens: 65\n")
    elif case in ("downgrade", "no-weights"):
        paths[0].write_text('max_num_tokens: 64\nmin_runtime_version: "0.19.0"\n')
    elif case == "change-tokenizer":
        paths[1].write_bytes(paths[1].read_bytes() + b"x")

    subprocess.run(["litert-lm-builder", "toml", "--path", toml, "output", "--path", dst,
                    "--weights-in-model-graph=true"], check=True)
    if case == "stale-hash":
        digest = hashlib.sha256(paths[1].read_bytes()).hexdigest().encode()
        assert digest in dst.read_bytes()
        dst.write_bytes(dst.read_bytes().replace(digest, b"0" * 64))
    elif case in ("duplicate-hash", "misplaced-hash"):
        # Alter the packed header so the builder cannot normalize these items.
        raw = dst.read_bytes()
        header = swap.read_header(dst)
        objects = header.sectionMetadata.objects
        items = objects[1].items
        assert items[-1].key == b"sha256" and items[0].key == b"keep"
        if case == "duplicate-hash":
            items.append(items[-1])
        else:
            items.insert(0, items.pop())
        builder = flatbuffers.Builder(core.BLOCK_SIZE)
        builder.Finish(header.Pack(builder))
        start = core.HEADER_BEGIN_BYTE_OFFSET
        end = start + len(builder.Output())
        first_payload = objects[0].beginOffset
        assert end <= first_payload
        prefix = raw[:core.HEADER_END_LOCATION_BYTE_OFFSET] + end.to_bytes(8, "little")
        dst.write_bytes((prefix + builder.Output()).ljust(first_payload, b"\0") + raw[first_payload:])

    report = tmp_path / "sections.json"
    run = subprocess.run([sys.executable, "-I", ROOT / "tools/externalize/lib/sections_check.py",
                          "--orig", src, "--new", dst, "--results", results,
                          "--out", tmp_path / "sections.md", "--json", report])
    checked = json.loads(report.read_text())
    valid = case in ("legacy", "hashed", "newer", "embedding")
    assert run.returncode == (0 if valid else 1), checked["reasons"]
    assert checked["verdict"] == ("PASS" if valid else "FAIL")
    if case in ("duplicate-hash", "misplaced-hash"):
        assert any("sha256 must appear at most once, as the final item" in reason
                   for reason in checked["reasons"])
    if valid:
        new = checked["new"]["secs"]
        assert new[-1]["type"] == "TFLiteWeights"
        assert all(any(i["key"] == "sha256" and i["value"] == s["sha"] for i in s["items"]) for s in new)
        if case == "legacy":
            assert not any(i["key"] == "sha256" for s in checked["orig"]["secs"] for i in s["items"])
        data = dst.read_bytes()[new[0]["begin"]:new[0]["end"]]
        assert message.FromString(data).min_runtime_version == ("0.20.0" if case == "newer" else "0.19.0")
