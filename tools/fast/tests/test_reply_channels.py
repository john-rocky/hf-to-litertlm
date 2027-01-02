"""Reply headers through the released CPU runtime and the original decoder."""
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from fast import asking, chat_template, check_original, check_template, forms, metadata, pack, read_hf, right
from fast.errors import Unusable
from fast.decoder import write_graph
from fast.record import Config
from test_original import TEMPLATE, tensors, write_original

NAMED = """
{%- if tools %}{{ tools[0].function.name }}{% endif -%}
{{- reasoning_effort | default('medium') -}}
{%- for message in messages -%}
    {%- if message.role == "assistant" -%}
        {%- if loop.last and not add_generation_prompt -%}
            {%- if message.thinking -%}
                {{- "<|start|>assistant<|channel|>analysis<|message|>" + message.thinking + "<|end|>" -}}
            {%- endif -%}
            {{- "<|start|>assistant<|channel|>final<|message|>" + message.content + "<|return|>" -}}
        {%- else -%}
            {{- "<|start|>assistant<|channel|>final<|message|>" + message.content + "<|end|>" -}}
        {%- endif -%}
    {%- else -%}
        {{- "<|start|>" + message.role + "<|message|>" + message.content + "<|end|>" -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt %}<|start|>assistant{% endif -%}"""
ORDINARY = """{# <think> #}
{%- for message in messages -%}
{{- "<|start|>" + message.role + "<|message|>" + message.content + "<|end|>" -}}
{%- endfor -%}
{%- if add_generation_prompt %}<|start|>assistant{% endif -%}"""
START = "<|start|>assistant"
ANALYSIS = "<|channel|>analysis<|message|>"
FINAL = "<|channel|>final<|message|>"
END, RETURN, CALL = "<|end|>", "<|return|>", "<|call|>"
TOOL = ' to=functions.get_weather<|channel|>commentary <|constrain|> json<|message|>{"city":"Lyon"}'
THOUGHT = "try 123 <|end|>x"
ANSWER = " 42 <|channel|>fin"
WITH = [ANALYSIS, THOUGHT, END, START[:9], START[9:], FINAL, ANSWER, RETURN]
CONFIG = Config(**check_template.SMALL, vocab=128, cache=1024, theta=10000., norm_eps=1e-6)


class Matrix(check_template.Ones):
    def __init__(self, shape):
        super().__init__(shape)
        self.rows = np.zeros(self.shape, 'i1') if self.bits == 8 else np.ones(self.shape, '<f4')

    def codes(self, start, count):
        return self.rows[start:start + (count or len(self.rows))].tobytes()


def tokenizer(folder, reply, stop_call=True):
    tokens = list(dict.fromkeys(["<unk>", START, RETURN, CALL, END, FINAL, ANALYSIS, *reply, *"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"]))
    words = {word: i for i, word in enumerate(tokens)}
    added = [dict(id=i, content=w, special=w.startswith("<"), single_word=False, lstrip=False, rstrip=False, normalized=False) for w, i in words.items()]
    model = {"type": "WordLevel", "vocab": words, "unk_token": "<unk>"}
    (folder / "tokenizer.json").write_text(json.dumps({"added_tokens": added, "model": model, "decoder": {"type": "Fuse"}}))
    config = folder / "config.json"
    settings = json.loads(config.read_text()) if config.exists() else {}
    stops = [words[RETURN], words[CALL]] if stop_call else [words[RETURN]]
    config.write_text(json.dumps(settings | {"eos_token_id": stops}))
    return words


def unigram(folder, spaces):
    special = ["<unk>", RETURN, CALL, END, "<|start|>", "<|channel|>", "<|message|>", "<think>", "</think>"]
    added = [dict(id=i, content=w, special=True, single_word=False, lstrip=False, rstrip=False, normalized=False)
             for i, w in enumerate(special)]
    prefix = "▁" if spaces else ""
    tokens = special + [prefix + w for w in ("assistant", "analysis", "final", "try", "42", "Rome")]
    if spaces:
        tokens.append("\u65e5\u672c")
    tokens += ["▁"] + [f"<0x{i:02X}>" for i in range(256)]
    model = dict(type="Unigram", vocab=[[w, -1.] for w in tokens], unk_id=0, byte_fallback=True)

    def sub(pattern, content):
        return dict(type="Replace", pattern={"Regex": pattern}, content=content)

    normalizer = dict(type="Sequence", normalizers=[sub(r"(?<!\n)^", "▁"), sub(" ", "▁")])
    steps = [dict(type="ByteFallback"), sub("▁", " "), dict(type="Fuse"), sub(r"(?<!\n)^ ", "")]
    data = dict(model=model, added_tokens=added, normalizer=normalizer if spaces else None,
                decoder=dict(type="Sequence", decoders=steps if spaces else [steps[0], steps[2]]))
    (folder / "tokenizer.json").write_text(json.dumps(data))
    (folder / "config.json").write_text(json.dumps({"eos_token_id": 1}))
    return {word: i for i, word in enumerate(tokens)}


def scripted(config, first, reply, flag=None):
    """The last token chooses the next. Uniform attention records whether 'try' has appeared.
    After it, the same channel and message tokens lead to the final answer."""
    weights = {name: Matrix(shape) for name, shape in read_hf.shapes(config).items()}
    embed, head = weights["embed"].rows, weights["head"].rows
    slots = {}
    for current, following in zip([first, *reply], reply):
        i = slots.setdefault(current, len(slots))
        embed[current, i] = 1
        if head[:, i].any() and not head[following, i]:
            head[following, i] = 96
            head[following, -1] = 100
        else:
            head[following, i] = 100
    if flag is not None:
        weights["0.v"].rows[0, slots[flag]] = 2
        weights["0.o"].rows[-1, 0] = 1
    return weights


def tiny(folder, spaces, ordinary=False, direct=False, broken=False, original=False, answer="42",
         source=NAMED, bare=False, notes=None, completion=None, empty=False):
    words = unigram(folder, spaces)
    config = replace(CONFIG, vocab=320)
    template = ORDINARY if ordinary else source
    sections, found, chat = metadata.describe(folder, config, template)
    if notes is not None:
        notes.extend(found)
    prefix = "▁" if spaces else ""
    thought, answer = ("\u65e5\u672c" if bare else prefix + "try"), prefix + answer
    channel, message, assistant = "<|channel|>", "<|message|>", prefix + "assistant"
    reply = [channel, prefix + "final", message, answer, RETURN]
    if ordinary:
        reply = ["<think>", thought, "</think>", answer, RETURN]
    elif not direct:
        reply = [channel, prefix + "analysis", message, thought, END, "<|start|>", assistant, *reply]
    if empty:
        reply = [channel, prefix + "analysis", message, thought, thought if empty == "never ends" else RETURN]
    ids = [words[w] for w in reply]
    weights = scripted(config, words[assistant], ids, words[thought] if thought in reply else None)
    # Give plain completion tasks their own reply.
    embed = weights["embed"].rows
    embed[~embed.any(axis=1), -2] = 1
    weights["head"].rows[words[completion or answer], -2] = 100
    if original:
        sizes = read_hf.shapes(config)
        source = {}
        for name, matrix in weights.items():
            tensor = read_hf.place(name, sizes, read_hf.DECODERS["llama"])[0]
            source[tensor] = matrix.rows.astype("<f4").reshape(sizes[name])
        data = (folder / "tokenizer.json").read_bytes()
        write_original(folder, "llama", source, hidden_size=16, num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
                       vocab_size=config.vocab, intermediate_size=16, head_dim=16, eos_token_id=words[RETURN])
        (folder / "tokenizer.json").write_bytes(data)
        (folder / "chat_template.jinja").write_text(template)
    if broken:
        meta = metadata.LlmMetadata.FromString(sections[0][2])
        meta.text_content_config.start = FINAL
        sections[0] = (*sections[0][:2], meta.SerializeToString())
    form, _ = forms.choose(config, "llama", 8, None, None, [])
    path = folder / ("broken.litertlm" if broken else "tiny.litertlm")
    pack.write_file(path, write_graph(config, form, check_template.LENGTHS), weights, sections)
    return path, chat


def chain(words, reply, embedding, head):
    for i, (current, following) in enumerate(zip([START, *reply], reply)):
        embedding[words[current], i] = head[words[following], i] = 1


def fixed(folder, reply, source=NAMED, stop_call=True):
    words = tokenizer(folder, reply, stop_call)
    sections, _, chat = metadata.describe(folder, CONFIG, source)
    weights = {name: Matrix(shape) for name, shape in read_hf.shapes(CONFIG).items()}
    chain(words, reply, weights["embed"].rows, weights["head"].rows)
    form, _ = forms.choose(CONFIG, "llama", 8, None, None, [])
    path = folder / "reply.litertlm"
    pack.write_file(path, write_graph(CONFIG, form, check_template.LENGTHS), weights, sections)
    return path, chat


class Templates(unittest.TestCase):
    def test_example_does_not_name_a_channel(self):
        body = NAMED.replace("analysis", '" + messages[0].content + "')
        self.assertIsNone(chat_template.Chat(body, {}, example="private724").thought)

    def test_seed_marks_in_a_completed_turn(self):
        from tests.makers import of_kind

        body = chat_template.read(of_kind("seed_oss"))
        chat = chat_template.Chat(body, {})
        self.assertEqual(chat.thought, ("<seed:think>", "</seed:think>"))
        chat.check()

    def check_source(self, folder, config, template):
        sections, notes, chat = metadata.describe(folder, config, template)
        meta = metadata.LlmMetadata.FromString(sections[0][2])
        self.assertTrue(meta.supports_thinking)
        channel, = meta.channels
        self.assertEqual((channel.channel_name, channel.is_reasoning_channel, channel.start, channel.end),
                         ("thought", True, ANALYSIS, END + START))
        self.assertEqual((meta.text_content_config.start, meta.text_content_config.end), (FINAL, END))
        self.assertEqual(chat.answer_end, RETURN)
        self.assertFalse(meta.HasField("tool_call_config"))
        self.assertIn(metadata.CALLS_ARE_TEXT, notes)
        self.assertNotIn(metadata.FORGOTTEN, notes)
        self.assertTrue(any("0.21.0" in note for note in notes))
        self.assertTrue(any("reasoning_effort" in note for note in notes))
        self.assertFalse(chat.can_think)  # No switch.
        self.assertTrue(chat.read_again())
        self.assertFalse(chat.excluded(chat.read_again()))
        self.assertEqual({context.get("reasoning_effort") for _, _, context, _ in chat.cases()}, {None, "low", "medium", "high"})
        check, tools, other = check_template.check_template(folder, config, template, chat)
        self.assertIn("Compatible prefixes", check)
        self.assertTrue(tools)
        self.assertIsNone(other)

    def test_named_template(self):
        with tempfile.TemporaryDirectory() as place:
            folder = Path(place)
            tokenizer(folder, WITH)
            self.check_source(folder, CONFIG, NAMED)

    def test_headers_need_a_later_runtime(self):
        from test_original import run_model

        with tempfile.TemporaryDirectory() as place:
            folder = Path(place)
            tiny(folder, False, original=True)
            new, report = folder / "new.litertlm", folder / "report.json"
            options = "--bits", 8, "--context", 256, "--threads", 1
            with self.assertRaisesRegex(Unusable, "hides them, and 0.20.0 does not"):
                run_model(folder, new, *options, "--runtime", "0.20.0")
            self.assertFalse(new.exists())
            code, said = run_model(folder, new, *options, "--json", report)
            self.assertEqual(code, 0, said)
            self.assertEqual(json.loads(report.read_text())["meant_for"]["oldest_runtime"], "0.21.0")

    def test_no_runtime_omits_unchecked_marks(self):
        for body in NAMED, ORDINARY:
            with tempfile.TemporaryDirectory() as place, patch("importlib.util.find_spec", return_value=None):
                folder = Path(place)
                unigram(folder, True)
                sections, notes, chat = metadata.describe(folder, replace(CONFIG, vocab=320), body)
                meta = metadata.LlmMetadata.FromString(sections[0][2])
                self.assertFalse(meta.HasField("text_content_config"))
                self.assertTrue(chat.thought)
                self.assertEqual([(x.start, x.end) for x in meta.channels], [("<think>", "</think>")] if body is ORDINARY else [])
                self.assertEqual(meta.supports_thinking, body is ORDINARY)
                self.assertEqual(any("litert-lm is not installed" in note for note in notes), body is NAMED)

    def test_ordinary_marks_and_open_prompt(self):
        for spaces in False, True:
            with self.subTest(spaces=spaces), tempfile.TemporaryDirectory() as place:
                folder = Path(place)
                unigram(folder, spaces)
                body = ORDINARY.replace(START + "{% endif", START + "<think>{% endif")
                sections, _, chat = metadata.describe(folder, replace(CONFIG, vocab=320), body)
                channel, = metadata.LlmMetadata.FromString(sections[0][2]).channels
                self.assertEqual(chat.prompt_marks, (("<think>", "</think>"), None))
                self.assertEqual((channel.start, channel.end), ("<think>", "</think>"))
                self.assertIsNone(chat.mark_warning)
                self.assertTrue(chat.prompt([chat_template.USER]).endswith("<think>"))

    def test_lossy_ordinary_tokenizer_names_the_marks(self):
        with tempfile.TemporaryDirectory() as place:
            folder = write_original(Path(place), "llama")
            _, _, chat = metadata.describe(folder, CONFIG, TEMPLATE)
            sentence = check_template.check_template(folder, CONFIG, TEMPLATE, chat)[0]
            self.assertRegex(sentence, r"\nlook at   .*<think>.*</think>")

    def test_legacy_bytes(self):
        from test_thought_rewind import ALWAYS_MARKED, SINCE_MARKED

        with tempfile.TemporaryDirectory() as place:
            folder = write_original(Path(place), "llama")
            config = read_hf.read_settings(folder, 512)[2]
            # The serialized proto includes the complete stored template.
            for body, digest in (
                (TEMPLATE, "0011ffc4d57749521cbe345ac4a92342f254f61f92d7d4c7603d7b799efa67a6"),
                (ALWAYS_MARKED, "ce5e8f9b49997302c3e494434b3f5708cf10dbdb21b16e98401b2c8235ec0eff"),
                (SINCE_MARKED, "5e362f6b9cc04b85d7a0263bb50cce812ab19cd1e306621e5ed3af9e2a617dec"),
            ):
                sections, _, _ = metadata.describe(folder, config, body)
                self.assertEqual(hashlib.sha256(sections[0][2]).hexdigest(), digest)

    def test_different_headers_and_reasoning_fields(self):
        body = NAMED.replace("<|channel|>", "<kind>").replace("<|message|>", "<body>")
        body = body.replace("analysis", "notes").replace("final", "result").replace(END, "<done>").replace(START, "<writer>")
        for field in ("thinking", "reasoning", "reasoning_content"):
            with self.subTest(field=field):
                chat = chat_template.Chat(body.replace("thinking", field), {})
                self.assertEqual(chat.thought, ("<kind>notes<body>", "<done><writer>"))
                self.assertEqual(chat.text_content, ("<kind>result<body>", "<done>"))
                self.assertFalse(chat.forgets)
                self.assertIsNone(chat.stops)

    def test_ambiguous_or_changed_payloads(self):
        body = NAMED
        for faulty in (body.replace(ANALYSIS, FINAL),
                       body.replace(" + message.content + ", " + (message.content | trim) + "),
                       body.replace(" + message.thinking + ", " + message.thinking + message.thinking + "),
                       body.replace('message.thinking + "<|end|>"', 'message.thinking + "<other>"'),
                       body.replace(START + FINAL, START + "<changed>" + FINAL, 1)):
            self.assertNotEqual(faulty, body)
            self.assertIsNone(chat_template.Chat(faulty, {}).thought)


def prefilled(talk):
    """Read the input token tensors in step order, including the refill after rewind."""
    paths = [p for p in talk.get_debug_artifacts().tensor_paths if p.name.startswith("prefill_") and "_pre_tokens_" in p.name]
    for path in sorted(paths, key=lambda p: int(p.stem.split("_")[-1])):
        data = path.read_bytes()
        offset = 8 + int.from_bytes(data[:8], "little")
        yield from np.frombuffer(data, "<i4", offset=offset)


def prompt_tokens(talk):
    """Padding has position zero. The first token alone really has that position."""
    def read(path):
        data = path.read_bytes()
        offset = 8 + int.from_bytes(data[:8], "little")
        return np.frombuffer(data, "<i4", offset=offset)

    paths = [p for p in talk.get_debug_artifacts().tensor_paths if p.name.startswith("prefill_") and "_pre_tokens_" in p.name]
    tokens = []
    for path in sorted(paths, key=lambda p: int(p.stem.split("_")[-1])):
        positions = read(path.with_name(path.name.replace("_pre_tokens_", "_pre_input_pos_")))
        for position, token in zip(positions, read(path), strict=True):
            if position or not tokens:
                assert position == len(tokens), (position, len(tokens))
                tokens.append(int(token))
    return tokens


def three_turns(engine, chat, stream, thought="try", answer="42"):
    """Read the actual prompt and refill tokens. The last refill token waits for the next turn."""
    import litert_lm as lm
    greedy = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=1)
    with engine.create_conversation(sampler_config=greedy, filter_channel_content_from_kv_cache=True) as talk:
        history, prefix = [], ""
        for question in ("First?", "Next?", "Last?"):
            history.append(dict(role="user", content=question))
            prompt = chat.prompt(history)
            assert prefix + talk.render_message_to_string(question) == prompt
            messages = (list(talk.send_message_stream(question, max_output_tokens=20)) if stream
                        else [talk.send_message(question, max_output_tokens=20)])
            text = "".join(str(m.contents) for m in messages)
            hidden = "".join(m.channels.get("thought", "") for m in messages)
            assert text == answer and hidden == thought, (text, hidden)
            history.append(dict(role="assistant", thinking=thought, content=answer))
            prefix = prompt + FINAL + answer if chat.text_content else chat.prompt(history, add_generation_prompt=False)
            refill = engine.tokenize(prefix[len(prompt):])
            deadline = time.monotonic() + 5
            while talk.get_benchmark_info().last_prefill_token_count != len(refill) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert talk.get_benchmark_info().last_prefill_token_count == len(refill)
            actual = prompt_tokens(talk)
            assert actual[-len(refill)+1:] == refill[:-1], (actual, refill)
            yield actual[:len(actual)-len(refill)+1], engine.tokenize(prompt)


class Runtime(unittest.TestCase):
    def test_prompt_end_refills_only_the_completed_turn(self):
        import litert_lm as lm

        source = ORDINARY.replace(END, RETURN).replace(START, START + "<|message|><think></think>")
        with tempfile.TemporaryDirectory() as place:
            folder, config = Path(place), replace(CONFIG, vocab=320)
            words = unigram(folder, False)
            sections, _, chat = metadata.describe(folder, config, source, past="author")
            self.assertTrue(chat.prompt_end)
            weights = scripted(config, words["</think>"], [words["42"], words[RETURN]])
            form, _ = forms.choose(config, "llama", 8, None, None, [])
            path = folder / "past.litertlm"
            pack.write_file(path, write_graph(config, form, check_template.LENGTHS), weights, sections)
            greedy = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=1)
            with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), cache_dir=place, enable_benchmark=True) as engine:
                with engine.create_conversation(sampler_config=greedy, filter_channel_content_from_kv_cache=True) as talk:
                    history, before = [], ""
                    for word in ("First?", "Next?"):
                        history.append(dict(role="user", content=word))
                        self.assertEqual(before + talk.render_message_to_string(word), chat.prompt(history))
                        reply = talk.send_message(word, max_output_tokens=8)
                        self.assertEqual(str(reply.contents), "42")
                        self.assertEqual(dict(reply.channels), {"prompt_end": ""})
                        history.append(dict(role="assistant", content="42"))
                        after = chat.prompt(history, add_generation_prompt=False)
                        self.assertEqual(talk.get_benchmark_info().last_prefill_token_count, len(engine.tokenize(after[len(before):])))
                        before = after

    def run_reply(self, reply, expected, reasoning, limit=16, source=NAMED, turns=1, stop_call=True):
        import litert_lm as lm

        class Weather(lm.Tool):
            def get_tool_description(self):
                return chat_template.TOOL

            def execute(self, param):
                raise AssertionError("The runtime must leave a call as text")

        with tempfile.TemporaryDirectory() as place, patch.object(lm.ExperimentalFlags, "enable_debugger", turns > 1):
            path, chat = fixed(Path(place), reply, source, stop_call)
            greedy = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=1)
            tools = [Weather()] if TOOL in reply else None
            with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), cache_dir=place, enable_benchmark=True) as engine:
                for stream in (False, True):
                    with self.subTest(stream=stream), engine.create_conversation(
                        sampler_config=greedy, filter_channel_content_from_kv_cache=True, automatic_tool_calling=False, tools=tools
                    ) as talk:
                        history, prefix = [], ""
                        for question in ("First?", "Next?", "Last?")[:turns]:
                            history.append(dict(role="user", content=question))
                            prompt = prefix + talk.render_message_to_string(question)
                            self.assertEqual(prompt, chat.prompt(history, tools=[chat_template.TOOL] if tools else None))
                            messages = (list(talk.send_message_stream(question, max_output_tokens=limit)) if stream
                                        else [talk.send_message(question, max_output_tokens=limit)])
                            self.assertEqual("".join(str(m.contents) for m in messages), expected)
                            self.assertEqual("".join(m.get("reasoning_content", "") for m in messages), reasoning)
                            self.assertEqual("".join(m.channels.get("thought", "") for m in messages), reasoning)
                            self.assertEqual({name for m in messages for name in m.channels}, {"thought"} if reasoning else set())
                            self.assertFalse(any(m.tool_calls for m in messages))
                            prefix = prompt + FINAL + expected
                            history.append(dict(role="assistant", thinking=reasoning, content=expected))
                            if turns > 1:
                                size = len(engine.tokenize(FINAL + expected))
                                deadline = time.monotonic() + 5
                                while talk.get_benchmark_info().last_prefill_token_count != size and time.monotonic() < deadline:
                                    time.sleep(0.01)  # Stream completion can precede the asynchronous refill.
                                self.assertEqual(talk.get_benchmark_info().last_prefill_token_count, size)
                        if turns > 1:
                            # The last token is pending until the next prefill.
                            tokens = list(prefilled(talk))
                            ids = engine.tokenize(START + FINAL + expected + END)
                            self.assertEqual(sum(tokens[i:i+len(ids)] == ids for i in range(len(tokens))), turns - 1)

    def test_spaces_after_special_tokens(self):
        import litert_lm as lm
        for ordinary in False, True:
            for spaces in True, False:
                thought = " try" if spaces else "try"
                with self.subTest(ordinary=ordinary, spaces=spaces), tempfile.TemporaryDirectory() as place:
                    path, chat = tiny(Path(place), spaces, ordinary)
                    with patch.object(lm.ExperimentalFlags, "enable_debugger", True), lm.Engine(
                        str(path), backend=lm.Backend.CPU(thread_count=1), cache_dir=place, enable_benchmark=True
                    ) as engine:
                        for stream in False, True:
                            with self.subTest(stream=stream):
                                for actual, expected in three_turns(engine, chat, stream, thought, " 42" if ordinary and spaces else "42"):
                                    self.assertEqual(actual, expected)
                                with engine.create_conversation() as talk:
                                    limit = 2 if ordinary else 4
                                    messages = (list(talk.send_message_stream("First?", max_output_tokens=limit)) if stream
                                                else [talk.send_message("First?", max_output_tokens=limit)])
                                    self.assertEqual("".join(str(m.contents) for m in messages), "")
                                    self.assertEqual("".join(m.channels.get("thought", "") for m in messages), thought)

    def test_stored_template_uses_prompt_marks(self):
        with tempfile.TemporaryDirectory() as place:
            folder = Path(place)
            unigram(folder, True)
            sections, _, chat = metadata.describe(folder, replace(CONFIG, vocab=320), NAMED)
            meta = metadata.LlmMetadata.FromString(sections[0][2])
            stored = check_original.stored_chat(meta, {})
            self.assertEqual(chat.prompt_marks, ((ANALYSIS, END + START), (FINAL, END)))
            self.assertEqual(stored.prompt_marks, chat.prompt_marks)
            self.assertNotEqual(chat.prompt_marks, chat.reply_marks)
            self.assertEqual(stored.read_again(), chat.read_again())
            self.assertTrue(stored.read_again())
            self.assertFalse(stored.excluded(stored.read_again()))

    def test_direct_unigram_answer(self):
        import litert_lm as lm
        for spaces in False, True:
            with self.subTest(spaces=spaces), tempfile.TemporaryDirectory() as place:
                path, _ = tiny(Path(place), spaces, direct=True)
                with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), cache_dir=place) as engine:
                    for stream in False, True:
                        with engine.create_conversation() as talk:
                            messages = (list(talk.send_message_stream("Hi", max_output_tokens=12)) if stream
                                        else [talk.send_message("Hi", max_output_tokens=12)])
                            self.assertEqual("".join(str(m.contents) for m in messages), "42")
                            self.assertFalse(any(m.channels for m in messages))

    def test_ordinary_model_warns_without_failing(self):
        from fast.check_answers import CHAT, visible_tokens
        from fast.check_file import Line

        with tempfile.TemporaryDirectory() as place:
            path, _ = tiny(Path(place), True, ordinary=True)
            tasks = [{"task": CHAT[0], "new": "Rome <think>", "right": True}]
            line = visible_tokens(path, Line(True, "right", {"tasks": tasks}))
            self.assertTrue(line.passed)
            self.assertRegex(line.sentence, r"\nlook at   .*<think>")
            self.assertEqual(line.details["visible_special_tokens"], [{"task": CHAT[0], "tokens": ["<think>"]}])

    def test_empty_reply_counts_only_where_the_model_answers(self):
        """An untrained model can end its reply at once, and an old file can have the same fault."""
        from fast.check_answers import CHAT, EMPTY, visible_tokens
        from fast.check_file import Line

        silent, elsewhere = {"task": CHAT[0], "new": " \n", "right": False}, {"task": "The capital of France is", "new": "Paris", "right": True}
        with tempfile.TemporaryDirectory() as place:
            path, _ = tiny(Path(place), True, ordinary=True)
            for tasks, passed in (([silent], True), ([silent, elsewhere], False), ([silent | {"old": ""}, elsewhere], True),
                                  ([silent | {"old": "Rome"}, elsewhere], False)):
                with self.subTest(tasks=tasks):
                    line = visible_tokens(path, Line(True, "right", {"tasks": tasks}))
                    self.assertEqual(line.passed, passed)
                    self.assertIn(EMPTY, line.sentence)

    def test_visible_header_fails_both_checks_even_when_rome_is_right(self):
        from fast.check_answers import CHAT, compare_answers

        with tempfile.TemporaryDirectory() as place:
            good, _ = tiny(Path(place), True, answer="Rome")
            clean = check_original.judge_answers(good, 1)
            self.assertTrue(clean.passed, clean.sentence)
            self.assertNotIn("visible_special_tokens", clean.details)
            path, _ = tiny(Path(place), True, broken=True, answer="Rome")
            for line in (check_original.judge_answers(path, 1), compare_answers(good, path, 1024, "cpu", 1)):
                self.assertFalse(line.passed, line.sentence)
                task = next(t for t in line.details["tasks"] if t["task"] == CHAT[0])
                self.assertTrue(task["right"])
                self.assertIn("<|channel|>", task["new"])
                self.assertRegex(line.sentence, r"\nlook at   .*<\|channel\|>")
                self.assertEqual(line.details["visible_special_tokens"], [{"task": CHAT[0], "tokens": ["<|channel|>", "<|message|>"]}])

    def test_thought_and_refill_across_three_questions(self):
        self.run_reply(WITH, ANSWER, THOUGHT, turns=3)

    def test_final_only_and_text_outside_a_closed_answer(self):
        self.run_reply([FINAL[:8], FINAL[8:], ANSWER, RETURN], ANSWER, "")
        self.run_reply(["before ", FINAL, ANSWER, END, " after", RETURN], "before " + ANSWER + " after", "")

    def test_token_limit_inside_analysis(self):
        self.run_reply(WITH, "", THOUGHT, limit=2)

    def test_tool_call_after_thought_and_by_itself(self):
        self.run_reply(WITH[:5] + [TOOL, CALL], TOOL, THOUGHT)
        self.run_reply([TOOL, CALL], TOOL, "")
        self.run_reply(WITH[:5] + [TOOL, CALL, RETURN], TOOL + CALL, THOUGHT, stop_call=False)

    def test_finished_file_prompts_and_answers(self):
        from fast.check_answers import CHAT

        with tempfile.TemporaryDirectory() as place:
            path, chat = fixed(Path(place), [ANALYSIS, "Rome", *WITH[2:]])
            again = chat.read_again()
            result = check_original.compare_prompts(path, chat.cases(), again, chat.thought, chat.excluded(again))
            self.assertTrue(result.passed, result.sentence)
            self.assertTrue(result.details["second_question_fits"])
            self.assertIn("Compatible prefixes", result.sentence)
            tasks = check_original.judge_answers(path, 1).details["tasks"]
            task = next(t for t in tasks if t["task"] == CHAT[0])
            self.assertEqual((task["new"], task["right"]), (ANSWER, False))


class Ask(unittest.TestCase):
    def test_spaced_file_and_original(self):
        for ordinary in False, True:
            with tempfile.TemporaryDirectory() as place:
                folder = Path(place)
                path, _ = tiny(folder, True, ordinary, original=True)
                for model in path, folder:
                    with self.subTest(ordinary=ordinary, packaged=model == path):
                        row, = asking.ask(model, folder / f"out-{model == path}", ["sums"], first=1, cpu=True, threads=1, tokens=16)
                        self.assertEqual((row["text"], row["thought"], row["cut"]), (" 42" if ordinary else "42", " try", False))


    def test_switch_on_off_and_bare(self):
        with tempfile.TemporaryDirectory() as place:
            folder = Path(place)
            path, _ = fixed(folder, WITH)
            for flags in (["--think"], ["--think", "on"], ["--think", "off"]):
                command = [sys.executable, "fast.py", "ask", *flags, str(path), str(folder / "out"), "--cpu", "--first", "1", "--sets", "sums"]
                done = subprocess.run(command, cwd=HERE.parent, capture_output=True, text=True)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertIn("reasoning_effort", done.stderr)
                self.assertFalse((folder / "out").exists())

    def test_file_and_original(self):
        with tempfile.TemporaryDirectory() as place:
            folder = Path(place)
            path, _ = fixed(folder, WITH)
            weights = {k: np.full_like(t, t.ndim == 1) for k, t in tensors("llama").items() if "layers." not in k or "layers.0." in k}
            chain(tokenizer(folder, WITH), WITH, weights["model.embed_tokens.weight"], weights["lm_head.weight"])
            write_original(folder, "llama", weights, num_hidden_layers=1)
            tokenizer(folder, WITH)
            (folder / "chat_template.jinja").write_text(NAMED)
            for model in path, folder:
                with self.subTest(packaged=model == path):
                    def ask(out, **options):
                        return asking.ask(model, folder / out, ["sums"], first=1, cpu=True, threads=1, **options)

                    for think in True, False:
                        with self.assertRaisesRegex(Unusable, "reasoning_effort"):
                            ask("refused", think=think)
                    for limit, text, cut in ((16, ANSWER, False), (2, "", True)):
                        name = f"{model == path}-{limit}"
                        ask(name, tokens=limit)
                        header, (record,) = right.load(folder / name)
                        self.assertIsNone(header["think"])
                        self.assertEqual((record["text"], record["thought"], record["cut"]), (text, THOUGHT, cut))
                        self.assertEqual((record["right"], record["said"]), (not cut, None if cut else "42"))

    def test_stop_token_before_the_end_of_analysis(self):
        with tempfile.TemporaryDirectory() as place:
            folder = Path(place)
            path, _ = fixed(folder, [ANALYSIS, "42", RETURN])
            row, = asking.ask(path, folder / "out", ["sums"], first=1, cpu=True, threads=1, tokens=16)
            self.assertEqual((row["thought"], row["text"], row["cut"], row["right"]), ("42", "", True, False))
        with tempfile.TemporaryDirectory() as place:
            folder = Path(place)
            path, _ = fixed(folder, [*WITH[:6], RETURN])
            row, = asking.ask(path, folder / "empty", ["sums"], first=1, cpu=True, threads=1, tokens=16)
            self.assertEqual((row["thought"], row["text"], row["cut"], row["right"]), (THOUGHT, "", False, False))
