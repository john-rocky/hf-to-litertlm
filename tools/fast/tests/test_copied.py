"""Draft from earlier tokens with no other decoder."""
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from tests.test_drafted import LANGUAGE, proved, made, shapes, Read, Source, Weights, contract
from tests.draft_fixture import DraftCase, command, drafter_at, original_at
from tests.test_original import tensors
from tests.tiny_file import write_tiny_file
from fast import check_draft_source, metadata
from fast.check_file import File
from fast.container import Container
from fast.errors import Refused
from fast.copied import lookup
from fast.prove_drafts import Passes


class Copy(unittest.TestCase):
    def test_graph(self):
        for n in (1, 3, 15):
            with self.subTest(n=n):
                c = replace(LANGUAGE, cache=512)
                graph, worst = proved(c, lookup(c), n, 'max', 'one_operator', (4, 16, 64))
                self.assertLess(worst, 1e-12)
                self.assertEqual(contract.broken(Read(Source(graph))), [])

    def test_history_uses_only_the_context(self):
        from unittest.mock import patch
        from fast import prove_verify

        c, d = LANGUAGE, lookup(LANGUAGE)
        # Exercise the lookup and its boundary proof with extra storage after the history.
        with patch("fast.drafted.scratch", return_value=4):
            graph = Read(Source(made(c, d, 3)))
        port = graph.signature("verify").inputs[f"kv_cache_k_{c.draft_start}"]
        self.assertEqual(port.shape[2], c.cache + 4)
        self.assertLess(prove_verify.trials(graph, c, d, 3, Weights(shapes(c)), 1e-12), 1e-12)

    def test_linear_attention(self):
        from tests.test_late import BASE, prove

        prove(BASE, lookup(BASE), 3, "pairs", (4, 16))

    def test_linear_copy_with_longer_prompts(self):
        from tests.test_late import prove
        from tests.test_original import BASE, OWN, TYPES
        from fast.hf_config import to_config

        kind = "qwen3_5_text"
        c = to_config(BASE | OWN[kind] | dict(model_type=kind, architectures=[TYPES[kind].name]))
        c = replace(c, cache=128, prefill_input="tokens", decode_input="tokens")
        self.assertLess(prove(c, lookup(c), 3, "pairs", (48, 12)), 3e-6)

    def test_across_prompt(self):
        c, d = LANGUAGE, lookup(LANGUAGE)
        weights = Weights(shapes(c))
        p = Passes(Read(Source(made(c, d, 3))), "prefill_16", c, d, 3, weights)
        prompt = list(range(12, 23)) + [12]
        p.call("prefill_16", prompt + [72, 73, 74, 75], 0, len(prompt))

        def verify(at, tokens, choices, expected):
            scores = np.zeros((4, c.vocab))
            scores[np.arange(4), choices] = 1
            weights.made["head"] = SimpleNamespace(shape=weights.shapes["head"], times=lambda x: scores)
            result = p.call("verify", tokens, at, 4)
            p.words(at, result, np.array(expected))

        # 12 ends the prompt. 13 and the decoder's 14 complete a triple.
        verify(12, [13, 72, 73, 74], [14, 0, 0, 0], [15, 16, 17])
        verify(13, [14, 15, 16, 17], [15, 16, 17, 18], [19, 20, 21])
        # Cut back to the first pass. Neither 73 in the padding nor the one
        # in the rejected suffix may be used for a later guess.
        verify(12, [13, 72, 73, 74], [14, 0, 0, 0], [15, 16, 17])
        verify(13, [14, 72, 73, 74], [73, 0, 0, 0], [0, 0, 0])

    def test_window(self):
        with self.assertRaisesRegex(ValueError, "sliding window"):
            lookup(replace(LANGUAGE, window=8, window_layers=(0,)))

    def test_search_in_half(self):
        from fast.copied import Copied
        from fast.graph import Model, INT32
        from fast.parts import forms_of
        from fast.simulate import run

        size = 32768
        c = replace(LANGUAGE, cache=size, vocab=200000)
        model = Model()
        g = model.graph("search")
        call = Copied(g, c, forms_of("max")[0], "verify", 5, lookup(c), 4, "one_operator")
        pair = [call.port("high", [1, 1, size, 1]), call.port("low", [1, 1, 1, size])]
        last, anchor = (call.port(name, [1], INT32) for name in ("last", "anchor"))
        ids, length = call.search(pair, last, anchor)
        call.result("activations", call.digits(ids))
        call.result("length", length)
        model.signature(g, call.inputs, call.outputs)
        graph = Read(Source(model.serialize())).signature("search").graph

        def check(prefix, bonus, expected, length):
            # Poison every future slot, including one after a rejected draft.
            high, low = divmod(np.asarray(prefix + [bonus] * (size - len(prefix))), 512)
            inputs = [high, low, np.array([len(prefix) - 1]), np.array([bonus])]
            results, match = run(graph, [x.reshape(t.shape) for x, t in zip(inputs, graph.inputs)], lambda t: None, half_width=True)
            self.assertEqual(match.item(), length)
            rows = results.reshape(5, 4, 2)
            np.testing.assert_array_equal(rows[:, :, 0] * 512 + rows[:, :, 1], [expected] * 5)

        x, y, z = 131073, 131074, 199999
        check([x, y, z, 7, 8, 9, 10, y, z, 11, x, y], z, [7, 8, 9, 10], 3)
        check([x, y, x, y, x], y, [x, y, x, y], 3)
        check([x], x, [x] * 4, 1)
        check([x, y], z, [0] * 4, 0)
        history = [3] * size
        for offset in (2049, 31001, 31009):
            history[offset:offset+7] = [x, y, z, offset, x, y, 0]
        history[-2:] = [x, y]
        check(history, z, [31009, x, y, 0], 3)


def caches(path):
    c = Container(path)
    data = next(c.data(s) for s in c.sections if s.kind == "ExecutorMetadataProto")
    return metadata.ExecutorMetadata.FromString(bytes(data)).llm_executor_metadata.state_buffers


class CopyFile(DraftCase):
    def short_file(self):
        source, old = (self.work / f"{name}.litertlm" for name in ("source", "old"))
        write_tiny_file(source, cache=64, prompts=(16, 4))
        self.ended(command(self.work, "file", source, old, "--no-test", "--threads", 1), 0)
        return old

    def test_end_of_context(self):
        import json
        import litert_lm as lm
        from unittest.mock import patch

        new, report, _ = self.write(self.short_file(), "copy", "--no-test")
        n = report["drafts"]["for_each_pass"]
        sampler = lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1)
        results = {}
        self.enterContext(patch.object(lm.ExperimentalFlags, "enable_debugger", True))
        for mode in (lm.SpeculativeDecodingMode.OFF, lm.SpeculativeDecodingMode.ON):
            drafts = lm.SpeculativeDecodingConfig(mode=mode)
            with lm.Engine(str(new), backend=lm.Backend.CPU(thread_count=1), max_num_tokens=64, enable_benchmark=True,
                           enable_ynnpack=False, cache_dir=str(self.work), speculative_decoding_config=drafts) as engine:
                for left in range(1, n + 3):
                    with self.subTest(mode=mode, left=left), engine.create_conversation(sampler_config=sampler) as talk:
                        question = "a" * (64 - left - 8)
                        reply = talk.send_message(question, max_output_tokens=left)
                        info = talk.get_benchmark_info()
                        self.assertEqual(info.last_prefill_token_count, 64 - left)
                        trace = talk.get_debug_artifacts()
                        ids = [t for line in trace.trace_log_path.read_text().splitlines() for t in json.loads(line)["token_ids"][0]]
                        self.assertEqual(len(ids), left)
                        result = ids, reply.finish_reason, info.last_decode_token_count
                        self.assertEqual(results.setdefault(left, result), result)

    def test_fifteen_drafts(self):
        self.write(self.short_file(), "copy", "--drafts", 15, "--no-test")

    def test_copy_checkpoint_folder(self):
        old = self.build(original_at(self.work, "language"), "old.litertlm", "--bits", 8)
        drafter_at(self.work, "copy")
        self.refused("Write ./copy for the folder.", old=old, drafter="copy", code=2)
        _, report, _ = self.write(old, "./copy", "--no-test")
        self.assertEqual(report["drafts"]["kind"], "dspark")

    def test_copy_refuses_int8_cache(self):
        original = original_at(self.work, "language")
        old = self.build(original, "old.litertlm", "--bits", 4, "--kv-cache", "int8")
        self.refused("Copy cannot use a file that keeps keys and values in 8 bits.", old=old, drafter="copy")
        help_text = command(self.work, "draft", "--help")
        self.ended(help_text, 0)
        self.assertIn("without an 8-bit cache", help_text.stdout)

    def test_variable_context(self):
        from fast.ask_engine import room_of

        # 521 is a prime, so it stands for any length, and the runtime opens 512. The metadata of the second file names the length, too.
        for name, more in (("plain", {}), ("named", dict(values_like_keys=True))):
            with self.subTest(name):
                old, fast, new = (self.work / f"{name}.{part}.litertlm" for part in ("old", "fast", "new"))
                write_tiny_file(old, cache=521, **more)
                self.ended(command(self.work, "file", old, fast, "--no-gpu", "--threads", 1), 0)
                self.assertEqual(File(fast).decoder.slots(), 521)
                done = command(self.work, "draft", fast, "copy", new, "--no-gpu", "--threads", 1)
                self.ended(done, 0)
                self.assertIn("The draft graph fixes the context at 512 tokens.", done.stdout)
                self.assertEqual(File(new).decoder.slots(), 512)
                self.assertEqual(room_of(new), 512)
                if more:
                    lengths = {s.maximum_sequence_length for s in caches(new)}
                    self.assertEqual(lengths, {512})

    def test_variable_context_is_the_one_that_the_file_names(self):
        """The runtime takes the length of the metadata, where the graph allows more. 1031 is a prime, and 1024 the most that it stands for."""
        from fast.given import by_itself

        self.assertEqual([by_itself(1031, asked) for asked in (512, 1024, 0, 1031, 4096, 510)], [512, 1024, 1024, 1024, 1024, 1024])
        self.assertEqual([by_itself(32771, asked) for asked in (0, 4096, 32768)], [4096, 4096, 32768])
        self.assertEqual(by_itself(4096, 1024), 4096)  # a fixed length stays
        old, fast, new = (self.work / f"{part}.litertlm" for part in ("old", "fast", "new"))
        write_tiny_file(old, cache=1031, asked=512, values_like_keys=True)
        self.ended(command(self.work, "file", old, fast, "--no-gpu", "--no-test", "--threads", 1), 0)
        self.assertEqual(File(fast).decoder.slots(), 1031)
        done = command(self.work, "draft", fast, "copy", new, "--no-gpu", "--threads", 1)
        self.ended(done, 0)
        self.assertIn("fixes the context at 512 tokens. OLD can take up to 1,024 where an app asks for them.", done.stdout)
        self.assertEqual(File(new).decoder.slots(), 512)
        self.assertEqual({s.maximum_sequence_length for s in caches(new)}, {512})

    def test_variable_context_must_be_the_runtime_default(self):
        old, fast, new = (self.work / f"{part}.litertlm" for part in ("old", "fast", "new"))
        write_tiny_file(old, cache=521, values_like_keys=True)
        self.ended(command(self.work, "file", old, fast, "--no-gpu", "--no-test", "--threads", 1), 0)
        self.ended(command(self.work, "draft", fast, "copy", new, "--no-gpu", "--no-test", "--threads", 1), 0)
        before, after = File(fast), File(new)
        check_draft_source.compare_sections(before, after, 521)
        with self.assertRaisesRegex(Refused, "did not use the runtime context length"):
            check_draft_source.compare_sections(before, after, 1031)
        parts = after.others()
        key = next(k for k in parts if k[0] == "LlmMetadataProto")
        notes = metadata.LlmMetadata.FromString(parts[key].tobytes())
        notes.max_num_tokens = 521
        parts[key] = np.frombuffer(notes.SerializeToString(), "u1")
        after.others = lambda: parts
        with self.assertRaisesRegex(Refused, "max_num_tokens"):
            check_draft_source.compare_sections(before, after, 521)

    def test_round_trip(self):
        import json

        # Give every input the same winning token so the runtime must accept
        # whole blocks even after the initial round of empty guesses.
        weights = tensors("llama")
        weights["model.embed_tokens.weight"][:, 0] = 2
        weights["lm_head.weight"][:] = 0
        weights["lm_head.weight"][16, 0] = 2
        for name, value in weights.items():
            if name.startswith("model.layers.") and value.ndim == 2:
                value[:] = 0
        original = original_at(self.work, "language", weights=weights)
        old = self.build(original, "old.litertlm", "--bits", 8)
        new, report, done = self.write(old, "copy", "--no-gpu")
        self.assertEqual(report["drafts"]["kind"], "copy")
        self.assertEqual(report["drafts"]["for_each_pass"], 3)
        self.assertEqual(report["test"]["not_run"], ["opens"])
        self.assertFalse(report["test"]["complete"])
        self.assertGreater(report["test"]["checks"][-1]["tokens_for_each_pass"], 3)
        look = command(self.work, "look", new, "--json")
        self.ended(look, 0)
        self.assertEqual(json.loads(look.stdout)["drafts"]["kind"], "copy")
        checked = command(self.work, "test", old, new, "--no-gpu", "--threads", 1, "--json")
        self.ended(checked, 0)
        self.assertIn("with drafts off and on", json.loads(checked.stdout)["verdict"])
        out = self.work / "answers.jsonl"
        self.ended(command(self.work, "ask", new, out, "--cpu", "--threads", 1, "--sets", "sums", "--tokens", 16, "--first", 1, "--drafts"), 0)
        header, answer, _ = map(json.loads, out.read_text().splitlines())
        self.assertTrue(header["drafts"])
        self.assertGreater(answer["kept"], answer["passes"])
