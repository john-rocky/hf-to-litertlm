"""The original weights read several questions as they read one by itself."""
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from fast.errors import Unusable
from fast import ask_prompt, asking, chat_template, metadata, questions, plain_decoder, plain_replies, reference, right  # noqa: E402
from fast.read_hf import read_model  # noqa: E402
from test_library import TOKENS, weights  # noqa: E402
from test_original import Folder, WIDTH, write_original  # noqa: E402


class Matrix:
    def __init__(self, rows):
        self.rows = rows

    def times(self, x):
        return x @ self.rows.T


def whole(original, tokens):
    """Every score of a whole text, computed in 64 bits."""
    weight = {name: Matrix(w.rows(0, w.shape[0]).astype("f8")) for name, w in original.weights.items()}
    weight.update({name: np.frombuffer(w.codes(0, 1), "<f4").astype("f8") for name, w in original.vectors.items()})
    c, n = original.config, len(tokens)
    vectors = np.stack([original.weights["embed"].rows(token, 1)[0].astype("f8") for token in tokens])
    places = np.arange(n)
    empty = lambda *args: np.zeros((c.kv_heads, n, c.head_dim), "f8")
    def history(layer):
        state = reference.before_a_text(c)(layer)
        return tuple(value.astype("f8") for value in state) if isinstance(state, tuple) else state.astype("f8")

    for scores in reference.decoder(c, weight.__getitem__, vectors, places, places, np.tri(n, dtype=bool),
                                    empty, empty, history=history):
        pass
    return scores


class Plain(Folder):
    def test_small_files_before_weights(self):
        from fast.errors import Refused

        folder = write_original(self.folder, "llama")
        source = mock.Mock(folder=folder, revision="revision", read=["model.safetensors"])
        template = folder / "chat_template.jinja"
        override = folder / "other.jinja"
        template.rename(override)
        with mock.patch.object(plain_replies, "find_model", return_value=source):
            with self.assertRaisesRegex(Refused, "no chat template"):
                plain_replies.Plain("owner/model")
            source.get_weights.assert_not_called()
            with mock.patch.object(plain_replies.Plain, "worker", side_effect=Unusable("ready to ask")):
                with self.assertRaisesRegex(Unusable, "ready to ask"):
                    asking.ask("owner/model", folder / "out", ["sums"], first=1, template=override)
            source.get_weights.assert_called_once()
            source.get_weights.reset_mock()
            (folder / "config.json").write_text('{"model_type":"unsupported"}')
            with self.assertRaisesRegex(Refused, "not supported"):
                plain_replies.Plain("owner/model")
            source.get_weights.assert_not_called()

    def test_processor_start_token(self):
        folder = write_original(self.folder, "llama", eos_token_id=2)
        config = read_model(folder).config
        path = folder / "tokenizer.json"
        path.write_text(path.read_text().replace('"word0"', '"<|im_end|>"').replace('"word1"', '"</s>"'))
        (folder / "tokenizer_config.json").write_text(json.dumps(dict(bos_token="<|start|>", add_bos_token=True)))
        (folder / "chat_template.jinja").write_text("{% for m in messages %}{{ m.content }}{% endfor %}")
        for kind in ("phi3_v", "minicpmv"):
            (folder / "config.json").write_text(json.dumps(dict(model_type=kind, version="4.0", eos_token_id=2)))
            with self.subTest(kind=kind):
                _, _, converted = metadata.describe(folder, config)
                tokenizer, chat, start, _ = plain_replies.prepare_prompt(folder, config, None, False)
                self.assertEqual(start, tokenizer.ids[converted.start])
                self.assertEqual(chat.template, converted.template)

    def test_override_adds_to_the_authors_stops(self):
        folder = write_original(self.folder, "llama", eos_token_id=4)
        config = read_model(folder).config
        override = chat_template.read(folder).replace("<|end|>", "<|start|>")
        settings = dict(chat_template=override, think=False)
        with (mock.patch.object(plain_replies, "small_model"), mock.patch.object(plain_replies, "_own_process"),
              mock.patch.object(plain_replies.reply_channels, "decoded_marks", return_value=None),
              plain_replies.prompt_reader(folder, config, settings) as (_, _, _, stops)):
            self.assertEqual(stops, {1, 2, 4})

    def test_thinking_switch_required(self):
        folder = write_original(self.folder, "llama")
        config = read_model(folder).config
        body = ("{% if enable_thinking is undefined %}{{ raise_exception('choose a mode') }}{% endif %}"
                "{% for m in messages %}{{ m.content }}{% endfor %}{{ 'think' if enable_thinking else 'direct' }}")
        (folder / "chat_template.jinja").write_text(body)
        for think in (True, False, None):
            settings = dict(chat_template=None, think=think)
            with (self.subTest(think=think), mock.patch.object(plain_replies, "small_model"), mock.patch.object(plain_replies, "_own_process"),
                  plain_replies.prompt_reader(folder, config, settings) as (_, chat, _, _)):
                asked = plain_replies.reply_channels.ask_mode(think, bool(chat.text_content), chat.can_think)
                text = chat_template.render(chat.template, chat_template.parts([chat_template.USER]), add_generation_prompt=True, enable_thinking=asked)
                self.assertEqual(text, chat_template.QUESTION + ("think" if think else "direct"))

    def test_thinking_switch_required_with_named_channels(self):
        from test_reply_channels import NAMED, WITH, tokenizer

        folder = write_original(self.folder, "llama")
        tokenizer(folder, WITH)
        config = read_model(folder).config
        guard = "{% if enable_thinking is undefined %}{{ raise_exception('choose a mode') }}{% endif %}"
        for think in (True, False, None):
            with self.subTest(think=think):
                _, chat, _, _ = plain_replies.prepare_prompt(folder, config, guard + NAMED, think)
                self.assertTrue(chat.text_content)
                asked = plain_replies.reply_channels.ask_mode(think, True, chat.can_think)
                self.assertIs(asked, bool(think))
                text = chat_template.render(chat.template, chat_template.parts([chat_template.USER]), add_generation_prompt=True, enable_thinking=asked)
                self.assertIn(chat_template.QUESTION, text)

    def test_mamba_refused_before_getting_weights(self):
        from test_nemotron import settings

        for pattern in ("M", "M-*-"):
            (self.folder / "config.json").write_text(json.dumps(settings(pattern)))
            source = mock.Mock(folder=self.folder)
            with (self.subTest(pattern=pattern), mock.patch.object(plain_replies, "find_model", return_value=source),
                  self.assertRaisesRegex(Unusable, "Mamba")):
                plain_replies.Plain("owner/model")
            source.get_weights.assert_not_called()

    def test_changed_chat_template_json(self):
        folder = write_original(self.folder, "llama")
        path = folder / "chat_template.json"
        path.write_text(json.dumps({"chat_template": "first"}))
        before = plain_replies.Plain(str(folder)).about["sha256"]
        path.write_text(json.dumps({"chat_template": "other"}))
        self.assertNotEqual(before, plain_replies.Plain(str(folder)).about["sha256"])

    def test_changed_local_weights_with_same_size_and_time(self):
        import os
        folder = write_original(self.folder, "llama")
        path = folder / "model.safetensors"
        stamp = path.stat()
        before = plain_replies.Plain(str(folder)).about
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertNotEqual(before, plain_replies.Plain(str(folder)).about)

    def test_ernie_experts(self):
        from fast.check_agreement import next_scores
        from three_checkpoints import ERNIE, small

        small(self.folder, ERNIE)
        original = read_model(self.folder, 256)
        texts = [[1, 2, 3], [4, 5, 6]]
        with ThreadPoolExecutor(2) as pool:
            batch = plain_decoder.Batch(plain_decoder.Decoder(original, pool), 2, 3)
            actual = batch.step([0, 1], 0, texts, [0, 1])
        expected = [next_scores(original, text, 1)[-1] for text in texts]
        np.testing.assert_allclose(actual, expected, atol=1e-5)

    def test_sliding_window_inside_a_step_of_several_tokens(self):
        original = read_model(write_original(self.folder, "olmo3", weights("olmo3"), head_dim=WIDTH), 64)
        original = replace(original, config=replace(original.config, window=5, window_layers=(0, 2)))
        text = TOKENS[:13]
        with ThreadPoolExecutor(2) as pool:
            batch = plain_decoder.Batch(plain_decoder.Decoder(original, pool), 1, len(text))
            batch.step([0], 0, [text[:6]], [])
            found = batch.step([0], 6, [text[6:]], [0])
        np.testing.assert_allclose(found[0], whole(original, text)[-1], rtol=0, atol=1e-4)

    def test_every_step_of_texts_of_different_lengths(self):
        texts = [TOKENS[:13], TOKENS[4:22], TOKENS[::-1]]
        for kind in ("llama", "olmo3", "lfm3", "qwen3_5_text"):
            with self.subTest(kind=kind), ThreadPoolExecutor(2) as pool:
                original = read_model(write_original(self.folder, kind, weights(kind), head_dim=WIDTH), 64)
                if kind == "olmo3":
                    original = replace(original, config=replace(original.config, window=5, window_layers=(0, 2)))
                expected = [whole(original, text) for text in texts]
                decoder = plain_decoder.Decoder(original, pool)
                batch = plain_decoder.Batch(decoder, len(texts), max(map(len, texts)))
                for pos in range(max(map(len, texts))):
                    active = [i for i, text in enumerate(texts) if pos < len(text)]
                    found = batch.step(active, pos, [[texts[i][pos]] for i in active], list(range(len(active))))
                    self.assertEqual(found.dtype, np.dtype("f4"))
                    np.testing.assert_allclose(found, [expected[i][pos] for i in active], rtol=0, atol=1e-4)

    def test_the_same_reply_alone_and_in_a_group(self):
        prompts, limits = [TOKENS[:5], TOKENS[9:17], TOKENS[::-1]], [3, 5, 6]
        for kind in ("llama", "lfm3", "qwen3_5_text"):
            with self.subTest(kind=kind), ThreadPoolExecutor(2) as pool:
                original = read_model(write_original(self.folder, kind, weights(kind), head_dim=WIDTH), 64)
                decoder = plain_decoder.Decoder(original, pool)
                found = decoder.replies(prompts, limits, set())
                stops = {found[1][0][0]}
                found = decoder.replies(prompts, limits, stops)
                for i, (prompt, limit) in enumerate(zip(prompts, limits, strict=True)):
                    alone, = decoder.replies([prompt], [limit], stops)
                    self.assertEqual(found[i], alone)
                self.assertEqual(found[1], ([next(iter(stops))], False))

    def test_stop_at_the_limit_counts_as_cut(self):
        original = read_model(write_original(self.folder, "llama", weights("llama"), head_dim=WIDTH), 64)
        prompt = TOKENS[:5]
        with ThreadPoolExecutor(2) as pool:
            decoder = plain_decoder.Decoder(original, pool)
            (words, _), = decoder.replies([prompt], [1], set())
            stop, = words
            self.assertEqual(decoder.replies([prompt, prompt], [1, 2], {stop}), [([stop], True), ([stop], False)])

    def test_default_lengths_and_large_singletons(self):
        c = replace(read_model(write_original(self.folder, "llama")).config, layers=32, heads=32, kv_heads=8, head_dim=128)
        count = lambda text: len(text.split())
        problems = "\n".join(json.dumps({"question": "word " * n, "answer": "#### " + answer})
                             for n, answer in enumerate(questions.PROBLEM_ANSWERS, 1))
        with mock.patch.object(questions, "fetch", return_value=problems):
            rows = questions.questions(questions.DEFAULTS, copies=questions.copies(count, 4096))
        lengths = [count(row["question"]) + ask_prompt.allowance(row, None) for row in rows]
        self.assertEqual((len(lengths), max(lengths)), (2397, 3960))
        largest = plain_decoder.sizes(c, max(lengths))
        self.assertEqual(largest, 1038090240)
        with mock.patch.object(plain_decoder.parallel, "available", return_value=largest):
            ranges = list(plain_decoder.groups(c, lengths))
        self.assertEqual([i for start, end in ranges for i in range(start, end)], list(range(len(rows))))
        for start, end in ranges:
            self.assertLess(start, end)
            if end - start > 1:
                self.assertLessEqual((end - start) * plain_decoder.sizes(c, max(lengths[start:end])), plain_decoder.CACHE_BYTES)
        with mock.patch.object(plain_decoder.parallel, "available", return_value=largest - 1):
            with self.assertRaisesRegex(Unusable, f"{largest} bytes.*{largest - 1} bytes"):
                next(plain_decoder.groups(c, lengths))

    def test_group_sizes_include_states_and_the_longest_text(self):
        original = read_model(write_original(self.folder, "qwen3_5_text", head_dim=WIDTH), 64)
        one = plain_decoder.sizes(original.config, 10)
        with mock.patch.object(plain_decoder, "CACHE_BYTES", 2 * one):
            self.assertEqual(list(plain_decoder.groups(original.config, [10, 10, 10])), [(0, 2), (2, 3)])
            self.assertEqual(list(plain_decoder.groups(original.config, [10, 11, 10])), [(0, 1), (1, 2), (2, 3)])

    def test_repo_name_keeps_the_requested_revision(self):
        folder = write_original(self.folder, "llama")
        name = "owner/model@revision"
        source = mock.Mock(folder=folder, revision="resolved-revision", read=["model.safetensors"])
        with mock.patch.object(plain_replies, "find_model", return_value=source) as find:
            original = plain_replies.Plain(name)
        find.assert_called_once_with(name)
        self.assertEqual(original.about["file"], name)
        self.assertEqual(original.about["revision"], "resolved-revision")
        self.assertIsNone(original.about["sha256"])

    def test_restart_begins_with_the_next_group(self):
        folder = write_original(self.folder, "llama")
        out = self.folder / "result"
        chat = chat_template.Chat(chat_template.read(folder), {})
        engine = SimpleNamespace(tokenize=lambda text: list(text.encode("utf-8")), detokenize=lambda words: "42")
        engine.call = lambda action, args: chat.expected([{"role": "user", "content": args[2]}], enable_thinking=args[1])
        called = []

        @contextmanager
        def reader(*args):
            yield engine, chat, None, {2}

        def replies(decoder, prompts, limits, stops):
            called.append(prompts)
            if len(called) == 2:
                raise KeyboardInterrupt
            return [([3, 2], False) for _ in prompts]

        with (mock.patch.object(plain_replies.importlib.util, "find_spec", return_value=True),
              mock.patch.object(plain_replies, "prompt_reader", reader),
              mock.patch.object(plain_decoder, "GROUP", 2),
              mock.patch.object(plain_decoder.Decoder, "replies", replies)):
            with self.assertRaises(KeyboardInterrupt):
                asking.ask(folder, out, ["sums"], first=4, threads=1)
            asking.ask(folder, out, ["sums"], first=4, cpu=True, threads=1)
        self.assertNotEqual(called[0], called[1])
        self.assertEqual(called[1:], [called[1], called[1]])
        self.assertEqual([row["id"] for row in right.load(out)[1]], ["sums-1", "sums-2", "sums-3", "sums-4"])


class Thoughts(unittest.TestCase):
    def test_a_stop_is_counted_but_kept_out_of_the_reply_text(self):
        worker = plain_replies.Replies.__new__(plain_replies.Replies)
        worker.stops, worker.texts, worker.chat = {2}, ["prompt"], SimpleNamespace(thought=None)
        worker.engine = SimpleNamespace(detokenize=lambda words: "".join({3: "42", 2: "<end>"}[word] for word in words))
        self.assertEqual(worker.reply(0, [3, 2], False), {"text": "42", "thought": "", "tokens": 2, "cut": False})
        self.assertEqual(worker.reply(0, [3], True), {"text": "42", "thought": "", "tokens": 1, "cut": True})
        self.assertEqual(worker.reply(0, [2], False), {"text": "", "thought": "", "tokens": 1, "cut": False})

    def test_first_group_gives_the_time_for_the_rest(self):
        worker = plain_replies.Replies.__new__(plain_replies.Replies)
        worker.original = SimpleNamespace(config=None)
        worker.prompts, worker.limits, worker.threads, worker.stops = [[1]] * 7, [1] * 7, 1, {2}
        worker.reply = mock.Mock(return_value="reply")
        with (mock.patch.object(plain_replies, "Decoder") as decoder,
              mock.patch.object(plain_replies, "groups", return_value=[(0, 2), (2, 4), (4, 6), (6, 7)]),
              mock.patch.object(plain_replies, "monotonic", side_effect=[10, 70]),
              mock.patch.object(plain_replies.progress, "say") as say):
            decoder.return_value.replies.side_effect = lambda prompts, *args: [([2], False)] * len(prompts)
            self.assertEqual([len(group) for group in worker.groups(0)], [2, 2, 2, 1])
        say.assert_called_once_with("working   about 3 minutes for the remaining 5 questions at this speed")

    def test_thoughts_even_when_the_prompt_did_not_open_them(self):
        marks = "<think>\n", "</think>"
        for text, prompt, wanted in (
            ("<think>\n42</think>5", "Answer:", ("5", "42")),
            ("42</think>5", "Answer:<think>\n", ("5", "42")),
            ("<think>\n42", "Answer:", ("", "42")),
            ("42", "Answer:<think>\n\n</think>\n", ("42", "")),
        ):
            with self.subTest(text=text, prompt=prompt):
                self.assertEqual(plain_replies.channels(text, prompt, marks), wanted)

    def test_thoughts_using_the_exact_metadata_marks(self):
        marks = ("<think>\n", "</think>")
        self.assertEqual(plain_replies.channels("<think>42</think>3", "", marks), ("<think>42</think>3", ""))

    def test_unclosed_thought_in_the_prompt(self):
        self.assertEqual(plain_replies.channels("42", "A<think> work", ("<think>", "</think>")), ("", "42"))

    def test_batched_decoder_doc(self):
        self.assertIn("batch.read", plain_decoder.reference.decoder.__doc__)


def worker(template, rows, day="2026-12-28", check=None):
    original = SimpleNamespace(config=SimpleNamespace(cache=4096))
    def runtime(action, args):
        source, think, text = args
        user = chat_template.USER | {"content": text}
        return check or chat_template.render(source, chat_template.parts([user]), enable_thinking=think, add_generation_prompt=True)

    engine = SimpleNamespace(tokenize=lambda text: list(text.encode()), call=runtime)
    settings = dict(threads=1, fixed={"sums": rows}, sets=["sums"], chat_template=template if check else None,
                    think=False, day=day, tokens=None)
    return plain_replies.Replies(original, engine, chat_template.Chat(template, {}), None, set(), settings)


class Prompts(unittest.TestCase):
    def test_constant_override_does_not_ask_a_question(self):
        with self.assertRaises(Unusable):
            worker("Always answer 42.", questions.questions("sums", 2), check="Always answer 42.")

    def test_original_and_runtime_override_disagree(self):
        template = "{% for m in messages %}Q {{ m.content }}{% endfor %}A"
        q = questions.questions("sums", 1)
        check = chat_template.render(template, chat_template.parts([chat_template.USER | dict(content=q[0]["question"])]))
        with self.assertRaisesRegex(Unusable, "different prompts"):
            worker(template, q, check=check)

    def test_date_only_in_a_later_prompt(self):
        body = "{% if '27 + 88' in messages[0].content %}2026-12-28{% endif %}{{ messages[0].content }}A"
        got = worker(body, questions.questions("sums", 2))
        self.assertIn("2026-12-28", got.texts[1])
        self.assertTrue(got.ready["dated"])

    def test_suppressed_tokens(self):
        from fast.read_hf import read_settings
        with tempfile.TemporaryDirectory() as place:
            folder = write_original(Path(place), "llama")
            config = read_settings(folder)[2]
            (folder / "generation_config.json").write_text('{"suppress_tokens":[1]}')
            sections = metadata.describe(folder, config)[0]
            meta = metadata.LlmMetadata.FromString(sections[0][2])
            self.assertEqual(list(meta.suppress_tokens.ids), [1])
            with mock.patch.object(plain_replies, "prompt_reader") as reader, mock.patch.object(plain_decoder, "Batch") as batch:
                chat = chat_template.Chat(chat_template.read(folder), {})
                engine = mock.Mock()
                engine.tokenize.return_value = [0]
                engine.call.return_value = chat.expected([chat_template.USER | dict(content=questions.questions("sums", 1)[0]["question"])], enable_thinking=False)
                engine.detokenize.side_effect = lambda tokens: str(tokens)
                reader.return_value = nullcontext((engine, chat, None, set()))
                batch.return_value.step.return_value = np.array([[0, 2, 1]])
                settings = dict(threads=1, fixed={"sums": questions.questions("sums", 1)}, sets=["sums"],
                                chat_template=None, think=False, day="2026-12-28", tokens=1)
                with plain_replies.Plain(folder).worker(settings) as worker:
                    reply, = next(worker.groups(0))
                    self.assertEqual(reply["text"], "[2]")
