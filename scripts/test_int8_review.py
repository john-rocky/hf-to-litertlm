"""Offline regressions for the finer int8 retry."""
import ast
import hashlib
from pathlib import Path
import re
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import transformers
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

import test_finer_int8 as fixture
from test_finer_int8 import MODEL, SHA, cv, sensitivity as sens
from bundle_types import export_bundle
import int8_picked as picked


def tokenizer():
    backend = Tokenizer(WordLevel({"pad": 0, "bos": 1, "eos": 2, "unk": 3,
                                   "hello": 4, "answer": 5}, unk_token="unk"))
    backend.pre_tokenizer = Whitespace()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="pad", bos_token="bos",
                                               eos_token="eos", unk_token="unk")
    tok.chat_template = ("{% for m in messages %}{{ m.content }} {% endfor %}"
                         "{% if add_generation_prompt %}answer{% endif %}")
    return tok


def tiny(family="Llama", tied=False):
    config = getattr(transformers, family + "Config")(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
        tie_word_embeddings=tied, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        return getattr(transformers, family + "ForCausalLM")(config).eval()


class PolicyTest(unittest.TestCase):
    def test_decode_only_pick(self):
        name, = fixture.LAYERS
        layers = {name: dict(fixture.LAYERS[name], stock_subgraphs=[1])}
        down = dict(kind="FULLY_CONNECTED", scope="down;", shape=(32, 64), subgraph=1, op=1,
                    dtype="float32", stored=True, sha256="source")
        other = dict(down, subgraph=0, op=2, scope="up;", dtype="int8", scales=32, dequantized=False)
        def validate(rows):
            return picked.validate_picked(rows, set(), layers, {name: "source"})
        self.assertEqual(validate([other, down]), {(1, 1)})
        for rows in ([other], [other, down, dict(down, subgraph=0)], [other, down, dict(down, op=2)],
                     [other, dict(down, sha256="wrong")]):
            with self.assertRaises(ValueError):
                validate(rows)

    def test_exported_fused_owners(self):
        for family in ("Llama", "Qwen2", "Qwen3", "Mistral"):
            with self.subTest(family=family), TemporaryDirectory() as tmp:
                src, out = Path(tmp) / "src", Path(tmp) / "out"
                model = tiny(family, tied=family == "Qwen3")
                if family == "Qwen3":
                    self.assertTrue(hasattr(model.model.layers[0].self_attn, "q_norm"))
                    self.assertTrue(hasattr(model.model.layers[0].self_attn, "k_norm"))
                model.save_pretrained(src)
                tokenizer().save_pretrained(src)
                export_bundle(model=str(src), output_dir=str(out), prefill_lengths=[32], cache_length=128,
                              quantization_recipe=cv.RECIPES["int8"], keep_temporary_files=True)
                rows, heads = picked.inspect_weights(out / "model.litertlm", bundle=True)
                raw, _ = picked.inspect_weights(out / "model.tflite", hash_float_fc=True)
                emu = sens.Emulation(model)
                owners = {hashlib.sha256(layer.weight.detach().numpy()).hexdigest(): name
                          for name, layer in emu.layers.items()}
                query = "model.layers.0.self_attn.q_proj"
                fused = []
                for row in raw:
                    if row["kind"] != "FULLY_CONNECTED":
                        continue
                    owner = owners[row["sha256"]]
                    if owner == query and ";;" in row["scope"]:
                        fused.append(row["subgraph"])
                    matches = [name for name, meta in emu.metadata.items() if re.search(meta["regex"], row["scope"])]
                    self.assertEqual(matches, [owner])
                self.assertIn(0, fused)
                picked.bind_stock_subgraphs(rows, heads, emu.metadata)
                down = "model.layers.1.mlp.down_proj"
                self.assertEqual(emu.metadata[down]["stock_subgraphs"], [1])
                self.assertEqual(emu.metadata[query]["stock_subgraphs"], [0, 1])
                names = [query, down, emu.head]
                data = dict(identity=dict(model=MODEL, revision=SHA), layers=emu.metadata,
                            budgets={"0.1": dict(float_layers=names)})
                sens.write_recipes(out, data)
                recipe = out / cv.FINER_RECIPE
                layers = picked.load_picked_layers(recipe, MODEL, SHA)
                from litert_quantizer import quantizer
                from quant_recipes import legacy_quantization
                graph = out / "picked.tflite"
                with legacy_quantization():
                    quantizer.Quantizer(str(out / "model.tflite"), str(recipe)).quantize().export_model(str(graph))
                actual, heads = picked.inspect_weights(graph, hash_float_fc=True)
                hashes = {name: digest for digest, name in owners.items() if name in names}
                self.assertEqual(picked.picked_source_hashes(src, layers), hashes)
                self.assertEqual(len(picked.validate_picked(actual, heads, layers, hashes)), 4)
                self.assertEqual(picked.count_weights(actual)["EMBEDDING_LOOKUP"], {"int8": 2})

    def test_unidentifiable_before_generation(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp)
            model = tiny()
            model.save_pretrained(src)
            tokenizer().save_pretrained(src)
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            with (patch.object(sens, "inspect_weights", return_value=([], set())),
                  patch.object(sens, "generate") as generate,
                  self.assertRaisesRegex(ValueError, "cannot identify")):
                sens.measure(MODEL, SHA, src, src, stock=src / "stock.litertlm")
            generate.assert_not_called()

    def test_payload_imports(self):
        repo = Path(__file__).resolve().parents[1]
        payload = runpy.run_path(str(repo / "pypi/build.py"))["PAYLOAD"]
        needed = set()
        pending = ["convert", "int8_sensitivity", "verify_lock"]
        while pending:
            module = pending.pop()
            path = f"scripts/{module}.py"
            if path in needed or not (repo / path).is_file():
                continue
            needed.add(path)
            for node in ast.walk(ast.parse((repo / path).read_text())):
                if isinstance(node, ast.Import):
                    pending.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    pending.append(node.module)
        self.assertEqual(needed.difference(payload), set())

    @torch.inference_mode()
    def test_lookup_with_float_head(self):
        ids = torch.tensor([1, 3, 5])
        for tied in (True, False):
            with self.subTest(tied=tied):
                model = tiny(tied=tied)
                study = sens.Study(sens.Progress(None, {}), model, None)
                emu = study.emulation
                lookup = model.get_input_embeddings()
                before = lookup(ids)
                x = torch.randn(2, 32)
                head = model.get_output_embeddings()
                for quantized in (study.names, study.names - {emu.head}):
                    with emu.arm(quantized):
                        torch.testing.assert_close(lookup(ids), sens.weight_qdq(before))
                        want = (torch.nn.functional.linear(sens.input_qdq(x), sens.weight_qdq(head.weight))
                                if emu.head in quantized else torch.nn.functional.linear(x, head.weight))
                        torch.testing.assert_close(head(x), want)
                torch.testing.assert_close(lookup(ids), before)

    def test_parts_template(self):
        tok = tokenizer()
        tok.chat_template = ("{% for m in messages %}{% if m.content is string %}{{ raise_exception('parts only') }}"
                             "{% endif %}{{ m.content[0].text }} {% endfor %}"
                             "{% if add_generation_prompt %}answer{% endif %}")
        progress = sens.Progress(None, dict(content_form="parts", prompts=[dict(label="one", prompt="hello")]))
        with patch.object(sens, "generate", return_value={}):
            sens.source_rows(progress, None, tok, {}, {})
        self.assertEqual(progress.data["source"]["one"]["prompt_ids"], [4, 5])

    def test_fixed_rescue_scan(self):
        def run(seconds):
            study = sens.Study(sens.Progress(None, {}), tiny(), None)
            study.emulation.layers = {f"layer{i:02}": None for i in range(41)}
            study.names = set(study.emulation.layers)
            study.cost = dict.fromkeys(study.names, 1)
            arm = dict(seconds=seconds, metrics={"choose": {"kl": 1}}, split_seconds={"choose": 1})
            with patch.object(study, "measure", return_value=arm):
                return study.scan(arm)
        self.assertEqual(run(1), run(200))
        self.assertEqual(len(run(1)), 40)


class RetryTest(unittest.TestCase):
    setUp = fixture.ConversionTest.setUp
    convert = fixture.ConversionTest.convert
    export = fixture.ConversionTest.export
    download = fixture.ConversionTest.download
    source = fixture.ConversionTest.source
    child = fixture.ConversionTest.child

    def test_parts_child_and_rss(self):
        def prepare(report, *args):
            record = dict(form="original", basis=dict(c1="parts"))
            report["decisions"]["template"] = record
            return record, None
        with (patch.object(cv, "prepare_template", prepare),
              patch.object(cv.subprocess, "run", wraps=self.child) as run, patch("builtins.print") as log):
            report = self.convert()
        cmd = next(c.args[0] for c in run.call_args_list if "int8_sensitivity.py" in str(c.args[0]))
        self.assertIn("--content", cmd)
        self.assertEqual(cmd[cmd.index("--content") + 1], "parts")
        self.assertIn(report["bundle"], cmd)
        self.assertIn("peak_rss_bytes", report["finer_int8"])
        self.assertIn("peak RSS", str(log.call_args_list))

    def check_stock(self, report):
        bundle = self.out / "Tiny_int8.litertlm"
        self.assertEqual(list(self.out.glob("*.litertlm")), [bundle])
        self.assertEqual(bundle.read_bytes(), b"stock")
        self.assertEqual(report["bundle"], str(bundle))
        self.assertEqual(report["bundle_sha256"], cv.sha256_file(bundle))
        gate = self.out / "gate.json"
        self.assertEqual(picked.read_json(gate)["model"], str(bundle))
        lock = picked.read_json(self.out / "Tiny.lock.json")
        self.assertEqual(lock["bundle"]["sha256"], cv.sha256_file(bundle))
        self.assertEqual(lock["gate"]["sha256"], cv.sha256_file(gate))

    def test_validation_keeps_stock(self):
        self.validate.side_effect = ValueError("rejected")
        self.check_stock(self.convert(code=3))

    def test_timeout_keeps_stock(self):
        self.timeout = True
        report = self.convert(code=1)
        self.check_stock(report)
        self.assertIn("timed out", report["finer_int8"]["failure"]["line"])

    def test_measurement_crash_keeps_stock(self):
        def crash(cmd, **kwargs):
            if "int8_sensitivity.py" in str(cmd):
                raise subprocess.CalledProcessError(1, cmd, stderr="cannot identify stock FC")
            return self.child(cmd, **kwargs)
        with patch.object(cv.subprocess, "run", crash):
            report = self.convert(code=3)
        self.check_stock(report)
        self.assertIn("cannot identify stock FC", report["finer_int8"]["failure"]["line"])

    def test_missing_rebuilt_gate_restores_stock(self):
        def crash(cmd, **kwargs):
            if self.gates and cmd[1] == str(cv.VERIFY):
                return subprocess.CompletedProcess(cmd, 1)
            return self.child(cmd, **kwargs)
        with patch.object(cv.subprocess, "run", crash):
            self.check_stock(self.convert(code=1))

    def test_child_peak_excludes_larger_previous_child(self):
        def child(cmd, **kwargs):
            result = self.child(cmd, **kwargs)
            if "int8_sensitivity.py" in str(cmd):
                result.stderr = "measurement_ru_maxrss=321\n"
            return result
        with (patch.object(cv.subprocess, "run", child),
              patch("resource.getrusage", return_value=fixture.SimpleNamespace(ru_maxrss=800))):
            report = self.convert()
        self.assertEqual(report["finer_int8"]["peak_rss_bytes"], 321 if sys.platform == "darwin" else 321 * 1024)

    def test_partial_export_keeps_stock(self):
        def broken(**kwargs):
            self.export(**kwargs)
            if len(self.exports) == 2:
                raise RuntimeError("interrupted export")
        with patch.object(cv, "export_bundle", side_effect=broken):
            self.check_stock(self.convert(code=3))

    def test_failed_gate_reuses_source(self):
        self.still_fails = True
        report = self.convert(code=1)
        self.check_stock(report)
        self.assertEqual(report["status"], "converted_gate_failed")
        self.assertEqual(report["lock"], str(self.out / "Tiny.lock.json"))
        self.assertNotIn("picked", picked.read_json(Path(report["lock"]))["recipe"])
        self.assertEqual(report["gate"]["score"], 4)
        retry = report["finer_int8"]
        self.assertFalse(retry["gate"]["passed"])
        self.assertEqual(retry["gate"]["score"], 4)
        self.assertIn("4/8", retry["failure"]["line"])
        self.assertIn(retry["failure"]["line"], self.stderr.getvalue())
        self.assertEqual(cv.source_reference.call_count, 1)

    def test_failed_rebuild_checks_keep_stock(self):
        for check in ("echo", "chat"):
            with self.subTest(check=check):
                self.gates.clear()
                echo = self.echo.return_value
                self.echo.side_effect = [echo, {**echo, "pass": check != "echo"}]
                self.chat.return_value = dict(passed=False, error="chat failed")
                report = self.convert(code=1)
                self.check_stock(report)
                self.assertEqual(report["status"], "converted_gate_failed")
                self.assertEqual(report["gate"]["score"], 4)
                self.assertTrue(report["check"]["pass"])
                retry = report["finer_int8"]
                self.assertTrue(retry["gate"]["passed"])
                self.assertEqual(retry["gate"]["score"], 8)
                self.assertIn(check, retry["failure"]["line"])
                self.assertIn(retry["failure"]["line"], self.stderr.getvalue())

    def test_publication_order(self):
        moves = []
        replace = cv.os.replace
        def observe(path, target):
            if Path(path).parent.parent == self.out and Path(target).parent == self.out:
                path, target = Path(path), Path(target)
                moves.append(target.name)
                if target.name == "Tiny_int8.litertlm":
                    for original in (target, self.out / "Tiny.lock.json"):
                        self.assertTrue(original.samefile(str(original) + ".stock"))
                    digest = cv.sha256_file(path)
                    self.assertEqual(picked.read_json(path.parent / "publish.json")["bundle_sha256"], digest)
                    self.assertTrue((path.parent / "Tiny.lock.json").is_file())
                    self.assertEqual(picked.read_json(path.parent / "Tiny.lock.json")["bundle"]["sha256"], digest)
                    self.assertEqual(picked.read_json(self.out / "Tiny.lock.json")["bundle"]["sha256"],
                                     cv.sha256_file(Path(str(target) + ".stock")))
            return replace(path, target)
        with patch.object(cv.os, "replace", observe):
            self.convert()
        self.assertEqual(moves, ["Tiny_int8.litertlm", "gate.json", "Tiny.lock.json", "convert_report.json"])

    def test_half_published(self):
        names = ["Tiny_int8.litertlm", "gate.json", "Tiny.lock.json", "convert_report.json"]
        replace = cv.os.replace
        for index, failed in enumerate(names):
            with self.subTest(failed=failed):
                self.gates.clear()
                attempts = []
                def interrupt(path, target):
                    if Path(path).parent.parent == self.out and Path(target).parent == self.out:
                        attempts.append(target.name)
                        if target.name == failed:
                            raise PermissionError("blocked")
                    return replace(path, target)
                with patch.object(cv.os, "replace", interrupt):
                    report = self.convert(code=3)
                self.assertEqual(attempts, names[:index + 1])
                self.assertIn("half-published", self.stderr.getvalue())
                self.assertIn(failed, self.stderr.getvalue().splitlines()[-1])
                self.assertEqual((self.out / names[0]).read_bytes(), b"rebuilt" if index else b"stock")
                self.assertEqual(picked.read_json(self.out / names[1])["passed"], index > 1)
                self.assertEqual("picked" in picked.read_json(self.out / names[2])["recipe"], index > 2)
                self.assertNotIn("finer_int8", report)

    def test_template_failure_keeps_lock(self):
        cv.check_runtime_template.side_effect = [None, RuntimeError("bad template")]
        report = self.convert(code=3)
        self.check_stock(report)
        self.assertEqual(report["lock"], str(self.out / "Tiny.lock.json"))
        self.assertIn("bad template", report["finer_int8"]["failure"]["line"])


if __name__ == "__main__":
    unittest.main()
