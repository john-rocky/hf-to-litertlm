"""Check small files with routed experts against independent checkpoint arrays."""
import json
import unittest
from contextlib import redirect_stdout
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_original, metadata, moe_layer, pack, read_hf
from fast.check import tell_lines
from fast.check_file import File, Line
from fast.check_model import AgainstTheOriginal
from fast.check_rounding import compare_with_original
from fast.decoder import write_graph
from fast.graph import INT32, OP
from fast.grouped_experts import grouped
from fast.plain_experts import plain
from fast.record import Matrix, Mixture
from fast.reference import ACTIVATIONS
from tests.test_original import FEED, Folder, OWN, tensors, write_original

KIND = "qwen3_5_moe_text"
N, K, H, S = 8, 2, 64, 96
CONTEXT, LENGTHS, THREADS = 112, (16, 4, 1), 2
FORM = {"prompt": {"input": "tokens"}, "decode": {"input": "tokens"}}
ROLES = {
    "input_layernorm": "in_norm", "post_attention_layernorm": "post_norm", "self_attn.q_norm": "qn", "self_attn.k_norm": "kn",
    "self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.o_proj": "o",
    "linear_attn.in_proj_qkv": "channels", "linear_attn.in_proj_z": "z", "linear_attn.in_proj_b": "b", "linear_attn.in_proj_a": "a",
    "linear_attn.out_proj": "o", "linear_attn.conv1d": "filter", "linear_attn.A_log": "a_log", "linear_attn.dt_bias": "a_bias", "linear_attn.norm": "out_norm",
    "mlp.shared_expert.gate_proj": "gate", "mlp.shared_expert.up_proj": "up", "mlp.shared_expert.down_proj": "down",
    "mlp.shared_expert_gate": "shared_gate", "mlp.gate": "expert_router",
}
PARTS = "gate", "up", "down"


class Array(Matrix):
    def __init__(self, value, path, bits=32, shape=None):
        self.path, self.value, self.bits = path, value, bits
        self.shape = (len(value), value.shape[-1])
        self.scale_bits = 0
        if shape:
            self.inside, self.tensor = True, SimpleNamespace(shape=shape)
            self.shape = (int(np.prod(shape[:-1])), shape[-1])

    def rows(self, start, count):
        return self.value[start:start + count]

    def codes(self, start, count):
        return self.rows(start, count).tobytes()


class Bank:
    def __init__(self, values):
        self.values = values
        self.experts, *each = values.shape
        self.each = tuple(each)
        self.shape = (self.experts * self.each[0], self.each[1])

    def expert(self, index):
        return self.values[index]


def table(values, bits, block):
    """Round one test bank and transpose its first two axes into file order."""
    n, rows, width = values.shape
    blocks = values.reshape(n, rows, -1, block or width)
    most = 7 if bits == 4 else 127
    scale = np.maximum(np.abs(blocks).max(-1) / most, 2.0**-14).astype("<f2")
    codes = np.rint(blocks / scale[..., None]).clip(-most - (bits == 4), most).astype("i1").reshape(n, rows, width)
    return codes.transpose(1, 0, 2).copy(), scale.transpose(1, 0, 2).copy()


def byte_tokenizer(path):
    # A byte vocabulary can round-trip the agreement passage through the released runtime.
    data = json.loads(path.read_text())
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    symbols = [chr(i) for i in visible] + [chr(256 + i) for i in range(256 - len(visible))]
    data["model"] = dict(type="BPE", vocab={**{t["content"]: t["id"] for t in data["added_tokens"]},
                                          **{s: i for i, s in enumerate(symbols, 3)}}, merges=[])
    data["version"] = "1.0"
    data["pre_tokenizer"] = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=True, use_regex=True)
    data["decoder"] = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=True, use_regex=True)
    path.write_text(json.dumps(data))


def original(folder, bits, block, f, fused, whole):
    folder.mkdir()
    random = np.random.default_rng(42)
    source = tensors("qwen3_5_text")
    source["model.embed_tokens.weight"] = random.normal(0, .1, (259, H)).astype("f4")
    source["lm_head.weight"] = random.normal(0, .1, (259, H)).astype("f4")
    weights, vectors = {}, {}
    path = folder / "model.safetensors"

    def array(x):
        return Array(np.asarray(x, "<f4").reshape(-1, x.shape[-1]), path)

    for i in range(4):
        prefix = f"model.layers.{i}."
        for key in FEED:
            source[prefix + key.replace("mlp.", "mlp.shared_expert.")] = source.pop(prefix + key)
        for key, shape in (("mlp.gate.weight", (N, H)), ("mlp.shared_expert_gate.weight", (1, H))):
            source[prefix + key] = random.normal(0, .1, shape).astype("f4")
        banks = [random.normal(0, .09, shape).astype("f4") for shape in ((N, f, H), (N, f, H), (N, H, f))]
        for part, values in zip(PARTS, banks, strict=True):
            weights[f"{i}.expert_{part}"] = Bank(values)
            if not fused:
                for e, value in enumerate(values):
                    source[prefix + f"mlp.experts.{e}.{part}_proj.weight"] = value
        if fused:
            source[prefix + "mlp.experts.gate_up_proj"] = np.concatenate(banks[:2], axis=1)
            source[prefix + "mlp.experts.down_proj"] = banks[-1]

    for key, value in source.items():
        fields = key.split(".")
        if "experts" in fields:
            continue
        if fields[1] == "layers":
            role = ROLES[".".join(fields[3:]).removesuffix(".weight")]
            name = fields[2] + "." + role
        else:
            role = name = {"model.norm.weight": "norm", "model.embed_tokens.weight": "embed", "lm_head.weight": "head"}[key]
        if role in ("in_norm", "post_norm", "qn", "kn", "norm"):
            vectors[name] = array(value + np.float32(1))
        elif role == "filter":
            vectors[name] = array(value[:, 0].T.copy().ravel())
        elif role in ("a_log", "a_bias", "out_norm"):
            vectors[name] = array(value)
        elif role == "q":
            q, gate = value.reshape(4, 2, 16, H).transpose(1, 0, 2, 3).reshape(2, H, H)
            weights[name], weights[name.replace(".q", ".channel_gate")] = array(q), array(gate)
        else:
            weights[name] = array(value)

    if whole:
        source = {key.replace("model.", "model.language_model.", 1) if key.startswith("model.") else key: value for key, value in source.items()}
    write_original(folder, KIND, source, **(OWN["qwen3_5_text"] | dict(
        num_experts=N, num_experts_per_tok=K, moe_intermediate_size=f, shared_expert_intermediate_size=S, intermediate_size=None, vocab_size=259,
    )))
    if whole:
        config_path = folder / "config.json"
        config_path.write_text(json.dumps(dict(model_type="qwen3_5_moe", architectures=["Qwen3_5MoeForConditionalGeneration"],
                                               text_config=json.loads(config_path.read_text()))))
    byte_tokenizer(folder / "tokenizer.json")
    _, _, config = read_hf.read_settings(folder, CONTEXT)
    config = replace(config, mixture=replace(config.mixture, bits=bits, block=block))
    return read_hf.Original(KIND, config, weights, vectors, [], folder)


def graph_fault(fault):
    write = moe_layer.write

    def wrong(call, layer, x):
        if layer != 1:
            return write(call, layer, x)
        c = call.c
        if fault in ("count", "shares"):
            changed = {"chosen": K - 1} if fault == "count" else {"shares": "all"}
            call.c = replace(c, mixture=replace(c.mixture, **changed))
            try:
                return write(call, layer, x)
            finally:
                call.c = c
        y = write(call, layer, x)
        g = call.g
        moe = g.sub.operators.pop()
        ids = moe.inputs[2]
        last = g.constant([N - 1], [], INT32)
        moe.inputs[2] = g.op(OP.SUB, [last, ids], g.shapes[ids], INT32)
        g.sub.operators.append(moe)
        return y

    return wrong


def write(path, author, fault=None, prompt_logits=False):
    c, bits, block = author.config, author.config.mixture.bits, author.config.mixture.block
    matrices = {**author.vectors, **{k: w for k, w in author.weights.items() if not isinstance(w, Bank)}}
    for matrix, other in (("0.shared_gate", "1.shared_gate"), ("0.up", "1.up")):
        if fault == matrix.split(".")[1]:
            matrices[matrix] = matrices[other]
    if fault == "router":
        router = matrices["0.expert_router"]
        matrices["0.expert_router"] = Array(np.roll(router.value, 1, axis=0), path)
    for i in c.expert_layers:
        for part in PARTS:
            layer = 1 if i == 0 and fault == "tables" else i
            role = {"gate": "up", "up": "gate"}.get(part, part) if i == 0 and fault == "gate up" else part
            bank = author.weights[f"{layer}.expert_{role}"]
            values = bank.values.copy()
            if i == 0 and fault == "exchanged":
                values[[0, 1]] = values[[1, 0]]
            if i == 0 and part == "down" and fault == "rows":
                values[0] = np.roll(values[0], 1, axis=0)
            codes, scales = table(values, bits, block)
            if i == 0 and part == "down" and fault == "scale":
                scales[0, 0, 0] *= 1.3
            if i == 0 and part == "down" and fault == "code":
                codes[0, 0, 0] += 2 if codes[0, 0, 0] <= 0 else -2
            shape = (*codes.shape[:2], 1, values.shape[-1])
            if bits == 4:
                codes = (codes[:, :, ::2] & 15) | (codes[:, :, 1::2] << 4)
            for name, data, data_bits, full in (
                ("codes", codes, bits, shape), ("scales", scales, 16, (*shape[:3], scales.shape[-1])),
            ):
                matrices[f"{i}.expert_{part}_{name}"] = Array(data.reshape(-1, data.shape[-1]), path, data_bits, full)
    form = FORM | {"prompt": FORM["prompt"] | {"end": "logits"}} if prompt_logits else FORM
    if fault in ("count", "shares", "ids"):
        with patch.object(moe_layer, "write", graph_fault(fault)):
            graph = write_graph(c, form, lengths=LENGTHS)
    else:
        graph = write_graph(c, form, lengths=LENGTHS)
    sections, _, chat = metadata.describe(author.weights["embed"].path.parent, c)
    pack.write_file(path, graph, matrices, sections)
    return chat


def graph_lines(path, author):
    """Run the graph checks with the stand-in Original at the process boundary."""
    output = StringIO()
    with redirect_stdout(output):
        tell_lines(lambda: AgainstTheOriginal(File(path), author, THREADS), alone=True)
    for line in output.getvalue().splitlines():
        if line.startswith("["):
            name, *fields = json.loads(line)
            yield name, Line(*fields)


class Checks(Folder):
    def all_lines(self, bits, block, f, fused, whole=False):
        author = original(self.folder / "author", bits, block, f, fused, whole)
        path = self.folder / "right.litertlm"
        chat = write(path, author, prompt_logits=block == 64)
        with patch.object(check_original, "run_lines", lambda module, path, *args: graph_lines(path, author)):
            return dict(check_original.checks(path, chat, author, THREADS))

    def test_int4_blocks_and_fused_checkpoint(self):
        self.assert_lines(self.all_lines(4, 32, 32, True))

    def test_int8_rows_and_separate_checkpoint(self):
        self.assert_lines(self.all_lines(8, 0, 32, False, whole=True), sums=False)

    def test_blocks_of_64(self):
        lines = self.all_lines(4, 64, 64, True)
        self.assert_lines(lines)
        self.assertIn("lowest_score", lines["limits"].details)

    def assert_lines(self, lines, sums=True):
        self.assertEqual(list(lines), ("weights kernels logits control limits prompts agreement " + ("sums " if sums else "") + "answers").split(), lines)
        for name, line in lines.items():
            with self.subTest(check=name):
                self.assertTrue(line.passed, line)
        self.assertEqual(lines["weights"].details["expert_matrices"], 12)
        self.assertGreaterEqual(lines["agreement"].details["places"], 30)
        self.assertTrue(lines["prompts"].details["second_question_fits"])
        self.assertTrue(lines["answers"].details["tasks"])

    def test_tied_router_scores(self):
        author = original(self.folder / "author", 8, 0, 32, True, False)
        router = author.weights["0.expert_router"].value
        router[:] = router[0]
        router[-1, 0] = np.nextafter(router[-1, 0], np.float32(np.inf))
        path = self.folder / "ties.litertlm"
        write(path, author)
        logits, control = AgainstTheOriginal(File(path), author, THREADS).run()
        self.assertTrue(logits.passed, logits)
        self.assertTrue(control.passed, control)

    def test_wrong_weights(self):
        folder = self.folder / "author"
        author = original(folder, 4, 32, 32, True, False)
        for fault in ("exchanged", "gate up", "rows", "scale", "code", "router", "shared_gate", "up", "tables"):
            with self.subTest(fault=fault):
                path = self.folder / f"{fault}.litertlm"
                write(path, author, fault)
                line = compare_with_original(File(path), folder, THREADS)
                self.assertFalse(line.passed, line)

    def test_wrong_routing_without_weights(self):
        author = original(self.folder / "author", 8, 0, 32, False, False)
        for fault in ("ids", "count", "shares"):
            with self.subTest(fault=fault):
                path = self.folder / f"{fault}.litertlm"
                write(path, author, fault)
                lines = dict(graph_lines(path, author))
                self.assertIn("logits", lines, lines)
                self.assertFalse(lines["logits"].passed, lines)


class Grouped(unittest.TestCase):
    def test_one_token_and_many_with_different_choices(self):
        random = np.random.default_rng(6)
        for n, k, tokens, shares in ((4, 1, 1, "chosen"), (8, 2, 5, "chosen"), (8, 8, 6, "chosen"), (8, 3, 5, "all"), (8, 3, 2, "sigmoid")):
            with self.subTest(experts=n, chosen=k, tokens=tokens, shares=shares):
                mixture = Mixture(n, k, 6, shares=shares)
                config = SimpleNamespace(activation="silu", mixture=mixture)
                x, router = random.normal(size=(tokens, 12)), random.normal(size=(n, 12))
                banks = {p: random.integers(-7, 8, shape, dtype="i1") for p, shape in zip(PARTS, ((6, n, 1, 12), (6, n, 1, 12), (12, n, 1, 6)))}
                weights = {"expert_router": router}
                for part, bank in banks.items():
                    weights["expert_" + part + "_codes"] = bank
                    weights["expert_" + part + "_scales"] = random.uniform(.01, .1, (*bank.shape[:-1], 1))
                requests = []

                def matrix(part, e):
                    requests.append((part, e))
                    scales = weights["expert_" + part + "_scales"]
                    return banks[part][:, e, 0] * scales[:, e, 0]

                scores = x @ router.T
                with ThreadPoolExecutor(THREADS) as pool:
                    result = grouped(x, scores, mixture, ACTIVATIONS["silu"], matrix, pool)
                np.testing.assert_allclose(result, plain(config, weights.__getitem__, "", x), rtol=1e-12, atol=1e-12)
                chosen = set(np.argsort(-scores, axis=-1)[:, :k].ravel())
                self.assertCountEqual(requests, [(p, e) for p in PARTS for e in chosen])


if __name__ == "__main__":
    unittest.main()
