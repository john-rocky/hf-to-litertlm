"""Offline command dispatch and CPU continuation gate boundaries."""

import datetime
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert

BASE = "thinkingmachines/Inkling-2-Mini"
CONFIG = dict(
    model_type="inkling2_loop",
    architectures=["Inkling2LoopForConditionalGeneration"],
    eos_token_id=8,
    text_config=dict(
        model_max_length=256,
        num_hidden_layers=1,
        hidden_size=2,
        head_dim=2,
        num_attention_heads=1,
        intermediate_size=4,
        n_routed_experts=3,
        vocab_size=16,
    ),
)
PLAIN = {"config.json", "tokenizer.json", "model.safetensors"}
PACKED = dict(quantization_config={"quant_method": "modelopt", "quant_algo": "NVFP4"})


ADAPTER_FILES = {"adapter_model.safetensors", "adapter_config.json"}
LORA = dict(peft_type="LORA", base_model_name_or_path=BASE, r=1, lora_alpha=1, target_modules="all-linear")


def entry(
    out, files=PLAIN, config=CONFIG, adapter=None, extra=None, flags=(), *, base_extra=None, shapes=None
):
    base_extra = base_extra or {}
    if shapes is None:
        shapes = {
            "language_model.layers.0.mlp.experts.w2.lora_A.weight": [3, 1, 4],
            "language_model.layers.0.mlp.experts.w2.lora_B.weight": [1, 2, 1],
        }
    header = SimpleNamespace(tensors={k: SimpleNamespace(shape=v, dtype="F32") for k, v in shapes.items()})

    def info(repo, **kwargs):
        names = PLAIN | set(base_extra) if repo == BASE else files
        return SimpleNamespace(
            sha=("a" if repo == BASE else "b") * 40,
            gated=False,
            last_modified=datetime.datetime.now(datetime.timezone.utc),
            siblings=[SimpleNamespace(rfilename=n) for n in names],
        )

    def read(repo, name, rev):
        if repo == BASE:
            data = {"config.json": CONFIG | PACKED, **base_extra}
            return json.dumps(data[name]) if name in data else None
        data = {"config.json": config, "adapter_config.json": adapter, **(extra or {})}
        return json.dumps(data[name]) if name in files and data.get(name) else None

    with (
        patch("huggingface_hub.HfApi.model_info", side_effect=info),
        patch("huggingface_hub.HfApi.parse_safetensors_file_metadata", return_value=header),
        patch.object(convert, "hub_text", side_effect=read),
        patch.object(convert, "_REPORT", None),
        patch.object(convert, "download_source") as fetch,
        patch.object(sys, "argv", ["convert.py", "example/fork", "--out", str(out), "--check", *flags]),
        pytest.raises(SystemExit) as stop,
    ):
        convert.main()
    fetch.assert_not_called()
    return stop.value.code, json.loads((out / "convert_report.json").read_text())


@pytest.mark.parametrize(
    "config,flags",
    [
        (CONFIG, []),
        (CONFIG | PACKED, ["--task", "text"]),
        (CONFIG | {"dtype": "float16"}, ["--recipe", "int4"]),
    ],
)
def test_dispatch(tmp_path, config, flags):
    code, report = entry(tmp_path, config=config, flags=flags)
    assert code == 0 and report["status"] == "accepted"
    assert report["decisions"]["route"] == "inkling2_loop"
    assert report["decisions"]["text_only"] is True


def test_index_selects_only_declared_shards(tmp_path):
    idx = "model.safetensors.index.json"
    weights = {
        "model.llm.embed.weight": "a.safetensors",
        **{
            f"model.llm.layers.0.mlp.experts.{w}{suffix}": "b.safetensors"
            for w in ("w13_weight", "w2_weight")
            for suffix in ("", "_scale", "_amax", "_outer_scale_denominator")
        },
    }
    files = (PLAIN - {"model.safetensors"}) | {idx, "mtp.safetensors", *weights.values()}
    code, report = entry(tmp_path, files, CONFIG | PACKED, extra={idx: {"weight_map": weights}})
    assert code == 0
    assert set(report["decisions"]["source_files"]) == files - {"mtp.safetensors"}


@pytest.mark.parametrize(
    "files,changes,reason",
    [
        (PLAIN | {"file.gguf"}, {}, "gguf"),
        (PLAIN, {"quantization": {"bits": 4, "group_size": 64}}, "mlx"),
        (
            {"config.json", "extras.safetensors", "packed/experts/L00.safetensors", "decode.py"},
            PACKED,
            "layout",
        ),
        ({"config.json", "custom_adapter.json", "custom_adapter.safetensors"}, {}, "adapter"),
        (PLAIN - {"tokenizer.json"}, {}, "tokenizer"),
        (PLAIN | {"model.safetensors.index.json"}, {}, "layout"),
        (PLAIN, {"architectures": ["WrongClass"]}, "architecture"),
        (PLAIN, {"dtype": "float32"}, "dtype"),
        (PLAIN, {"quantization_config": {"quant_method": "modelopt", "quant_algo": "INT4"}}, "quantization"),
        *[
            (PLAIN, {"quantization_config": {"quant_method": method}}, "quantization")
            for method in ("bitsandbytes", "gptq", "awq", "compressed-tensors")
        ],
    ],
)
def test_refusal(tmp_path, files, changes, reason):
    code, report = entry(tmp_path, files, CONFIG | changes)
    assert code == 2 and report["refusal"]["reason"] == "inkling2_" + reason
    assert report["failure"]["line"].startswith("FAIL gate:")


@pytest.mark.parametrize("kind", ["LORA", "IA3"])
def test_adapter_dispatch(tmp_path, kind):
    code, report = entry(
        tmp_path,
        {"adapter_model.safetensors", "adapter_config.json"},
        adapter=LORA | {"peft_type": kind},
    )
    if kind == "LORA":
        assert code == 0 and report["decisions"]["adapter_base_revision"] == "a" * 40
        assert report["decisions"]["route"] == "inkling2_loop"
    else:
        assert code == 2 and report["refusal"]["reason"] == "inkling2_adapter"


def results(matches=128):
    rows = []
    for i in range(4):
        prefix = [5, i]
        steps = []
        for k in range(32):
            token = k % 2
            steps.append(
                dict(
                    position=k,
                    input_ids=prefix.copy(),
                    reference=token,
                    margin=0.25,
                    top5=[token, 1 - token, 2, 3, 4],
                    litert=token if i * 32 + k < matches else 4,
                )
            )
            prefix.append(token)
        rows.append(
            dict(
                input_ids=[5, i],
                positions=steps,
                free=dict(input_ids=[5, i], tokens=[0, 1] * 16, text="ab" * 16),
            )
        )
    return rows


@pytest.mark.parametrize("matches", [119, 120, 121])
def test_boundary(matches):
    from inkling2_route import score

    result = score(results(matches))
    assert result["pass"] is (matches >= 120)
    assert result["replay"] == matches and result["free"] == 128
    assert result["first_equal_run"] == [32] * 4
    assert len(result["misses"]) == 128 - matches and result["misses"][0]["margin"] == 0.25


@pytest.mark.parametrize(
    "damage", ["rank6", "repeat", "bang", "empty", "missing", "duplicate", "prefix", "short"]
)
def test_gate_fails_closed(damage):
    from inkling2_route import score

    rows = results()
    free = rows[1]["free"]
    steps = rows[2]["positions"]
    if damage == "rank6":
        steps[0]["litert"] = 5
    elif damage == "repeat":
        free.update(tokens=[8] * 32, text="x" * 32)
    elif damage == "bang":
        free["text"] = "!"
    elif damage == "empty":
        free["text"] = ""
    elif damage == "missing":
        steps.pop()
    elif damage == "duplicate":
        steps[1] = steps[0]
    elif damage == "prefix":
        steps[7]["input_ids"][-1] = 99
    else:
        free["tokens"].pop()
    assert not score(rows)["pass"]


def test_side_projects_packaged():
    import runpy

    root = Path(__file__).resolve().parents[1]
    files = set(runpy.run_path(str(root / "pypi/build.py"))["PAYLOAD"])
    assert {"scripts/inkling2_route.py", "inkling2/reference/uv.lock", "inkling2/uv.lock"} <= files
    assert all(str(p.relative_to(root)) in files for p in (root / "inkling2").glob("*.py"))


def test_replay_pins_base():
    from verify_lock import conversion_args

    command = convert.lock_command("test/fork", "a" * 40, "text", "int8")
    assert conversion_args(command + " --inkling-base-revision " + "b" * 40)[-2:] == [
        "--inkling-base-revision",
        "b" * 40,
    ]


@pytest.mark.parametrize("extra", ["ignored", "layer.lora_B.weight"])
def test_no_unused_adapter_keys(extra):
    from inkling2.merge import pairs

    tensors = {"first.lora_A.weight": 1, "first.lora_B.weight": 2, extra: 3}
    with pytest.raises(ValueError):
        pairs(tensors)


def test_broadcast_experts():
    import torch

    from inkling2.merge import broadcast_merge

    experts = SimpleNamespace(gate_up_proj=torch.zeros(2, 4, 2), down_proj=torch.zeros(2, 2, 2))
    layer = SimpleNamespace(mlp=SimpleNamespace(experts=experts))
    model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=[layer])))
    a = torch.tensor([[[1.0, 2.0]]])
    b = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]])
    prefix = "language_model.layers.0.mlp.experts."
    modules = {
        prefix + "w1": dict(A=a, B=b),
        prefix + "w3": dict(A=a, B=-b),
        prefix + "w2": dict(A=b.mT, B=a.mT),
    }
    broadcast_merge(model, modules, dict(target_modules="all-linear", r=1, lora_alpha=2))
    assert torch.equal(experts.gate_up_proj, torch.cat([2 * b @ a, -2 * b @ a], dim=1))
    assert torch.equal(experts.down_proj, 2 * a.mT @ b.mT)


def test_caveling_native_class(tmp_path):
    cfg = json.loads((Path(__file__).parent / "fixtures/caveling-2-mini.json").read_text())
    code, report = entry(tmp_path, PLAIN | {"modeling_caveling_loopcd.py"}, cfg)
    assert code == 0
    decisions = report["decisions"]
    assert decisions["auto_map"]["config.json"] == cfg["auto_map"]
    assert (
        decisions["comparison"]
        == "The comparison is against the native Transformers class Inkling2LoopForConditionalGeneration."
    )
    assert "modeling_caveling_loopcd.py" not in decisions["source_files"]


def test_constant_replay():
    from inkling2_route import score

    rows = results()
    prefix = rows[0]["input_ids"].copy()
    for k, step in enumerate(rows[0]["positions"]):
        token = int(k == 31)
        step.update(input_ids=prefix.copy(), reference=token, top5=[token, 1 - token, 2, 3, 4], litert=0)
        prefix.append(token)
    result = score(rows)
    assert result["replay"] == 127 and not result["pass"]


@pytest.mark.parametrize("direct", [False, True])
def test_ambiguous_output(monkeypatch, direct):
    from unittest.mock import MagicMock

    from tokenizers import Tokenizer, decoders, models

    from inkling2 import evaluate

    tok = Tokenizer(models.BPE({"a": 0, "b": 1, "c": 2}, []))
    tok.decoder = decoders.Replace("b", "a")
    assert tok.decode([0]) == tok.decode([1]) == "a"
    engine = MagicMock(bos_token_id=None)
    engine.tokenize.side_effect = lambda s: tok.encode(s).ids
    engine.__enter__.return_value = engine
    session = engine.create_session.return_value.__enter__.return_value
    session.get_benchmark_info.return_value = SimpleNamespace(
        last_prefill_token_count=1, last_decode_token_count=1
    )
    session.run_decode_stream.return_value = [SimpleNamespace(texts=["a"], token_ids=[[1]] if direct else [])]
    monkeypatch.setattr(evaluate.lm, "Engine", lambda **kwargs: engine)
    if direct:
        assert evaluate.predict("", "", tok, 32, [2], 1)["tokens"] == [1]
    else:
        with pytest.raises(ValueError, match="ambiguous"):
            evaluate.predict("", "", tok, 32, [2], 1)


@pytest.mark.parametrize("collision", ["unrelated", "duplicate"])
def test_restore_destinations(tmp_path, monkeypatch, collision):
    import hashlib
    from unittest.mock import Mock

    import torch

    from inkling2 import experts

    edge = experts.EDGE
    data = torch.ones(edge)
    raw = data.numpy().tobytes()
    sparse = raw[:edge] + bytes(2 * edge) + raw[-edge:]
    other = raw[:edge] + b"x" * (2 * edge) + raw[-edge:]
    file = tmp_path / "decoder"
    file.write_bytes(sparse + other)
    model = Mock()
    model.BuffersLength.return_value = 2
    model.Buffers.side_effect = lambda i: Mock(
        **{"Size.return_value": len(raw), "Offset.return_value": i * len(raw), "DataLength.return_value": 0}
    )
    graph = model.Subgraphs.return_value
    model.SubgraphsLength.return_value = graph.OperatorsLength.return_value = 1
    model.OperatorCodes.return_value.CustomCode.return_value = b"moe"
    op = graph.Operators.return_value
    op.InputsLength.return_value = 6
    op.Inputs.side_effect = lambda i: i
    graph.Tensors.side_effect = lambda i: Mock(
        **{"Buffer.return_value": int(i == 4 and collision == "duplicate")}
    )
    monkeypatch.setattr(experts.schema.Model, "GetRootAs", lambda *args: model)
    obj = experts.Experts()
    obj.loader = Mock(return_value=data)
    obj.entries[(len(raw), raw[:edge], raw[-edge:])] = ("weight", hashlib.sha256(raw).digest())
    if collision == "duplicate":
        with pytest.raises(ValueError, match="ambiguous"):
            obj.restore(file)
        assert file.read_bytes() == sparse + other
    else:
        obj.restore(file)
        assert file.read_bytes() == raw + other


def merge_expert(weight, a, b):
    from inkling2.merge import broadcast_merge

    experts = SimpleNamespace(down_proj=weight)
    model = SimpleNamespace(
        model=SimpleNamespace(
            language_model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(experts=experts))])
        )
    )
    modules = {"language_model.layers.0.mlp.experts.w2": {"A": a, "B": b}}
    return broadcast_merge(model, modules, dict(target_modules="all-linear", r=1, lora_alpha=1))[1]


def test_round_once():
    import torch

    weight = torch.ones(1, 1, 1, dtype=torch.bfloat16)
    merge_expert(weight, torch.tensor([[[1.0078125]]]), torch.tensor([[[-0.9921875]]]))
    assert weight.item() == 2**-14


@pytest.mark.parametrize("a_count,b_count", [(None, 3), (3, None), (1, 1), (2, 3), (3, 4)])
def test_shared_layout(a_count, b_count):
    import torch

    weight = torch.zeros(3, 2, 4)
    a = torch.ones(1, 4) if a_count is None else torch.ones(a_count, 1, 4)
    b = torch.ones(2, 1) if b_count is None else torch.ones(b_count, 2, 1)
    if a_count == 2 or b_count == 4:
        with pytest.raises(ValueError, match="incompatible"):
            merge_expert(weight, a, b)
    else:
        check = merge_expert(weight, a, b)
        assert torch.equal(weight, torch.ones_like(weight))
        assert check["skipped"] and check["layout"]["checked_factors"] == 2


def test_eos_from_base(tmp_path):
    gen = "generation_config.json"
    code, report = entry(
        tmp_path,
        ADAPTER_FILES | {gen},
        adapter=LORA,
        extra={gen: {"do_sample": True}},
        base_extra={gen: {"eos_token_id": [11, 12]}},
    )
    assert code == 0 and report["decisions"]["eos_token_id"] == [11, 12]


def test_reject_padded_eos(tmp_path):
    config = CONFIG | {"text_config": CONFIG["text_config"] | {"unpadded_vocab_size": 8, "vocab_size": 16}}
    code, report = entry(tmp_path, config=config)
    assert code == 2 and report["refusal"]["reason"] == "inkling2_eos"


@pytest.mark.parametrize(
    "missing",
    ["layer", "w2_weight", "w13_weight_scale", "w2_weight_amax", "w13_weight_outer_scale_denominator"],
)
def test_incomplete_index(tmp_path, missing):
    idx = "model.safetensors.index.json"
    keys = {
        f"model.llm.layers.0.mlp.experts.{proj}{suffix}": "model.safetensors"
        for proj in ("w13_weight", "w2_weight")
        for suffix in ("", "_scale", "_amax", "_outer_scale_denominator")
        if proj + suffix != missing
    }
    cfg = (
        CONFIG
        | PACKED
        | {"text_config": CONFIG["text_config"] | {"num_hidden_layers": 24 if missing == "layer" else 1}}
    )
    code, report = entry(tmp_path, PLAIN | {idx}, cfg, extra={idx: {"weight_map": keys}})
    assert code == 2 and report["refusal"]["reason"] == "inkling2_layout"


@pytest.mark.parametrize("bad", ["scaling", "pair", "axis", "count", "target", "rank", "native_pair"])
def test_header_refusal(tmp_path, bad):
    name = "language_model.layers.0.mlp.experts.w2"
    cfg = LORA.copy()
    a, b = [3, 1, 4], [1, 2, 1]
    if bad == "scaling":
        cfg["use_dora"] = True
    elif bad == "axis":
        a = [3, 4, 1]
    elif bad == "count":
        b = [2, 2, 1]
    elif bad == "target":
        name += "extra"
    elif bad == "rank":
        cfg["r"] = 0
    elif bad == "native_pair":
        name = "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear"
    shapes = {name + ".lora_A.weight": a}
    if bad not in ("pair", "native_pair"):
        shapes[name + ".lora_B.weight"] = b
    code, report = entry(tmp_path, ADAPTER_FILES, adapter=cfg, shapes=shapes)
    assert code == 2 and report["refusal"]["reason"] == "inkling2_adapter"


@pytest.mark.parametrize("filename", ["example.gguf", "other_adapter.safetensors"])
def test_generic_configless(tmp_path, filename):
    code, report = entry(tmp_path, {filename})
    assert code == 2
    if filename.endswith(".gguf"):
        assert report["refusal"] == dict(
            reason="no_weights",
            detail="no safetensors/bin weight files in the repo",
            action="point at a repo with full PyTorch weights",
        )
    else:
        assert report["status"] == "failed" and "could not fetch config.json" in report["failure"]["line"]
    assert "inkling" not in report["failure"]["line"].lower()

    # The same filename gets a family-specific reason only after identification.
    code, identified = entry(tmp_path / "identified", PLAIN | {filename})
    reason = "inkling2_gguf" if filename.endswith(".gguf") else "inkling2_adapter"
    assert code == 2 and identified["refusal"]["reason"] == reason


@pytest.mark.parametrize("damage", ["input_ids", "reference", "top5", "margin"])
def test_gate_uses_saved_reference(damage):
    from inkling2_route import score

    rows = results()
    reference = [
        dict(
            input_ids=r["input_ids"].copy(),
            positions=[{k: s[k] for k in ("reference", "top5", "margin")} for s in r["positions"]],
        )
        for r in rows
    ]
    row = rows[0]
    last = row["positions"][-1]
    if damage == "input_ids":
        row["input_ids"][0] = row["free"]["input_ids"][0] = 9
        for s in row["positions"]:
            s["input_ids"][0] = 9
    elif damage == "reference":
        last.update(reference=7, litert=7, top5=[7, 1, 2, 3, 4])
    elif damage == "top5":
        last.update(top5=[1, 0, 2, 3, 9], litert=9)
    else:
        last["margin"] = 1.25
    assert not score(rows, reference)["pass"]


@pytest.mark.parametrize(
    "adapter,expected",
    [
        ({}, "file"),
        ({"tokenizer_config.json": "inline"}, "inline"),
        ({"chat_template.jinja": "adapter", "tokenizer_config.json": "old"}, "adapter"),
    ],
)
def test_source_template(tmp_path, adapter, expected):
    from inkling2_route import source_template

    def write(folder, files):
        folder.mkdir()
        for k, v in files.items():
            (folder / k).write_text(json.dumps(dict(chat_template=v)) if k.endswith(".json") else v)
        return folder

    source = write(tmp_path / "source", {"tokenizer_config.json": "stale", "chat_template.jinja": "file"})
    override = write(tmp_path / "adapter", adapter)
    assert source_template(convert, source, override) == expected


@pytest.mark.parametrize("damage", ["all_int4", "one_int8", "up", "down", "missing_pass", "wrong_layer"])
def test_recipe_graph(damage):
    from unittest.mock import Mock

    from litert_lm_builder import tflite_schema_py_generated as schema

    from inkling2.export_model import expert_types

    text = dict(num_hidden_layers=24, loop_config=dict(core_start=6, core_end=18, num_passes=3))
    layers = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    recipe = "int8" if damage == "one_int8" else "int4"
    model = Mock()
    model.SignatureDefsLength.return_value = 1
    model.SignatureDefs.return_value.SignatureKey.return_value = b"decode"
    graph = model.Subgraphs.return_value
    model.OperatorCodes.return_value.CustomCode.return_value = b"moe"
    tensors = []
    ops = []
    for index, layer in enumerate(layers):
        op = Mock()
        offset = len(tensors)
        op.Inputs.side_effect = lambda i, n=offset: n + i
        op.InputsLength.return_value = 10
        op.Outputs.return_value = len(tensors)
        ops.append(op)
        tensors.extend(Mock() for _ in range(10))
        tensors[-10].Name.return_value = f"model.Inkling2LoopStaticDecoderLayer_{layer}/mlp".encode()
        for i in (3, 5, 7):
            tensors[-10 + i].Type.return_value = (
                schema.TensorType.INT8 if recipe == "int8" or layer >= 20 else schema.TensorType.INT4
            )
    graph.Operators.side_effect = ops.__getitem__
    graph.Tensors.side_effect = tensors.__getitem__
    if damage == "all_int4":
        for t in tensors:
            t.Type.return_value = schema.TensorType.INT4
    elif damage == "one_int8":
        del ops[1:]
    elif damage == "missing_pass":
        del ops[18:30]
    elif damage == "wrong_layer":
        tensors[180].Name.return_value = b"model.Inkling2LoopStaticDecoderLayer_7/mlp"
    else:
        tensors[185 if damage == "up" else 187].Type.return_value = schema.TensorType.INT8
    graph.OperatorsLength.return_value = len(ops)
    with pytest.raises(ValueError):
        expert_types(model, text, recipe)


def test_safe_merge_decides():
    from inkling2_route import score

    forward = dict(
        merged_peft_exact=True,
        unmerged_peft_exact=False,
        merged_token=1,
        peft_token=2,
        max_abs_logit_difference=0.1,
    )
    assert score(results(), merge={"forward": forward})["pass"]
    assert not score(results(), merge={"forward": forward | {"merged_peft_exact": False}})["pass"]
    assert not score(results(), merge={"forward": {"skipped": "unbound"}})["pass"]


def test_native_projection_header(tmp_path):
    name = "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear"
    shapes = {name + ".lora_A.weight": [1, 7], name + ".lora_B.weight": [2, 1]}
    code, report = entry(
        tmp_path, ADAPTER_FILES, adapter=LORA | {"target_modules": ["linear"]}, shapes=shapes
    )
    assert code == 2 and report["refusal"]["reason"] == "inkling2_adapter"


def test_unknown_class_with_auto_map(tmp_path):
    cfg = CONFIG | {"model_type": "custom_unsupported_type", "auto_map": {"AutoModel": "repo.Model"}}
    code, report = entry(tmp_path, config=cfg)
    assert code == 2 and report["refusal"]["reason"] == "remote_code"
    native_code, native = entry(tmp_path, config=CONFIG | {"auto_map": cfg["auto_map"]})
    assert native_code == 0 and native["decisions"]["auto_map"]["config.json"] == cfg["auto_map"]


@pytest.mark.parametrize("valid", [True, False])
def test_quantizer_exits_before_cleanup(tmp_path, valid):
    from inkling2.export_model import isolated_quantize

    source = tmp_path / "model.tflite"
    source.write_bytes(b"float")
    result = tmp_path / "model_quantized.tflite"

    def child(command, *, check):
        assert check and command[0] == sys.executable
        assert command[2:5] == ["--quantize", str(source), "recipe.json"]
        assert source.read_bytes() == b"float"
        result.write_bytes(b"\x08\x00\x00\x00TFL3" if valid else b"")
        Path(command[5]).write_text(str(result))

    with patch("subprocess.run", side_effect=child):
        if valid:
            assert isolated_quantize(str(source), "recipe.json") == str(result)
        else:
            with pytest.raises(ValueError, match="quantized"):
                isolated_quantize(str(source), "recipe.json")
    assert source.read_bytes() == b"float"  # The caller owns cleanup.
