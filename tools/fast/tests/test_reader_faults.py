"""Rotary tables, required gains and the last assistant turn."""
import importlib.util
import json
import unittest

from fast import chat_template, check_template, hf_config, metadata
from fast.errors import Refused
from fast.read_hf import read_model
from tests.original_settings import VOCAB
from tests.test_original import Folder, tensors, write_original
from tests.test_thought_rewind import AGAIN, CALL, CALLED, EMPTY, LAST_ONLY, OFF, RESULT, SAID, TOOLS, USER, metadata_notes, render

SIZES = dict(hidden_size=256, intermediate_size=512, num_attention_heads=2, num_key_value_heads=1, head_dim=128, vocab_size=128)
QWEN = SIZES | dict(
    model_type="qwen3", architectures=["Qwen3ForCausalLM"], num_hidden_layers=1, rms_norm_eps=1e-6,
    max_position_embeddings=131072, rope_theta=1e6,
    rope_scaling=dict(rope_type="yarn", factor=4., original_max_position_embeddings=32768, attn_factor=.8782488562869419),
)
LFM = SIZES | dict(
    model_type="lfm3", architectures=["Lfm3ForCausalLM"], num_hidden_layers=3, norm_eps=1e-5,
    max_position_embeddings=256, conv_L_cache=7, layer_types=["conv", "full_attention", "sliding_attention"],
)

# The extra prefill_think switch makes Chat try replaying the prefill on earlier answers.
BOS = dict(bos_token="<|start|>")
MINICO = r"""{{ bos_token }}
{%- set thinking_on = enable_thinking is undefined or enable_thinking is none or enable_thinking %}
{% set tag = 'CONTINUE_FINAL_MESSAGE_TAG ' %}
{% if tools %}{{ tools | tojson }}{% endif %}
{% set last = namespace(user=-1) %}
{% for m in messages %}{% if m.role == 'user' %}{% set last.user = loop.index0 %}{% endif %}{% endfor %}
{% for m in messages %}{% if m.role != 'system' or m.content %}
    {{- '<|im_start|>' + m.role + '\n' -}}
    {% set text %}
        {% if m.content is string %}{{ m.content }}
        {%- elif m.content is mapping %}{{ m.content | tojson }}
        {%- elif m.content %}
            {% for p in m.content %}
                {% if p is string %}{{ p }}{% elif p.type == 'text' %}{{ p.text or '' }}
                {%- elif p.type == 'image' %}<image>{% else %}{{ p | tojson }}{% endif %}
            {% endfor %}
        {% endif %}
    {% endset %}
    {% set _has_cfm = false %}
    {% if m.role == 'assistant' %}
        {% if text.endswith(tag | trim) %}{% set _has_cfm = true %}{% endif %}
        {% set keep_thinking = preserve_thinking or loop.index0 > last.user %}
        {% if loop.last and not thinking_on and not _has_cfm %}{{ '<think>\n\n</think>\n\n' }}{% endif %}
        {% if keep_thinking and thinking_on and (m.reasoning_content or (loop.last and not _has_cfm)) %}
            {{- '<think>\n' + (m.reasoning_content or '') + '\n</think>\n\n' -}}
        {% endif %}
    {% endif %}
    {{- text -}}
    {% for c in m.tool_calls %}{{ c.function.name }}({{ c.function.arguments | tojson }}){% endfor %}
    {{- ' ' if _has_cfm else '<|end|>\n' -}}
{% endif %}{% endfor %}
{% if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' -}}
    {% if not thinking_on %}{{ '<think>\n\n</think>\n\n' }}{% elif prefill_think %}<think>{% endif %}
{% endif %}"""


def full_rotation(base):
    full = dict(rope_type="default", partial_rotary_factor=1, rope_theta=base)
    near = dict(rope_type="default", rope_theta=10000.)
    return LFM | dict(rope_parameters=dict(rope_theta=base, rope_type="default", full_attention=full, sliding_attention=near))


class Settings(Folder):
    def test_growing_frequencies(self):
        for settings in (QWEN | dict(rope_theta=.5), full_rotation(.5)):
            self.assertRaisesRegex(Refused, "rope_theta.*grow", hf_config.to_config, settings, 64)

    def test_old_yarn_room(self):
        rope = dict(rope_type="yarn", factor=4., original_max_position_embeddings=1536, llama_4_scaling_beta=.1)
        settings = QWEN | dict(rope_scaling=rope)
        self.assertEqual(hf_config.to_config(settings).cache, 1536)
        self.assertEqual(hf_config.to_config(settings, 4096).cache, 4096)
        self.assertIn("llama_4_scaling_beta", " ".join(hf_config.notes(settings, None)))

    def test_unused_beta(self):
        rope = QWEN["rope_scaling"] | dict(original_max_position_embeddings=256)
        plain = QWEN | dict(rope_scaling=rope)
        expected = hf_config.to_config(plain)
        for key in ("rope_scaling", "rope_parameters"):
            extra = dict(rope, llama_4_scaling_beta=.1)
            settings = {k: v for k, v in QWEN.items() if k != "rope_scaling"} | {key: extra}
            self.assertEqual(hf_config.to_config(settings), expected)
            self.assertIn("llama_4_scaling_beta", " ".join(hf_config.notes(settings, None)))
            self.assertEqual(hf_config.to_config(settings, 512), hf_config.to_config(plain, 512))
            self.assertEqual(hf_config.to_config(settings | dict(rope_scaling=rope)), expected)

    def test_missing_gains(self):
        weights = {k: v for k, v in tensors("qwen3").items() if not k.endswith(("q_norm.weight", "k_norm.weight"))}
        for flag in (True, False, None):
            with self.subTest(flag=flag):
                write_original(self.folder, "qwen3", weights, use_qk_norm=flag, rope_scaling=QWEN["rope_scaling"])
                self.assertRaisesRegex(Refused, "q_norm.weight.*k_norm.weight", read_model, self.folder)

        wrapped = {"llm." + k: v for k, v in weights.items()}
        write_original(self.folder, "qwen3", wrapped, model_type="minicpmo", architectures=["MiniCPMO"], text_model_type="qwen3", use_qk_norm=False)
        self.assertEqual(read_model(self.folder).config.qk_norm, "none")


class Minico(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chat = chat_template.Chat(MINICO, BOS)

    def same(self, messages, ask, **given):
        wanted = self.chat.prompt(messages, add_generation_prompt=ask, **given)
        got = self.chat.start + render(self.chat, messages, ask, **given)
        self.assertEqual(got, wanted)

    def test_empty(self):
        for mode in chat_template.SWITCHES:
            self.same([], True, **mode)

    def test_finished_notes(self):
        for answer in (SAID, dict(role="assistant", content="")):
            for mode in chat_template.SWITCHES[:2]:
                wanted = self.chat.prompt([USER, answer], add_generation_prompt=False, **mode)
                done = render(self.chat, [USER, answer], False, **mode)
                thought = "<think>\n" + answer.get("reasoning_content", "") + "\n</think>\n\n"
                self.assertEqual(wanted, self.chat.start + done.replace("<|im_start|>assistant\n", "<|im_start|>assistant\n" + thought) + "\n")
                self.assertTrue(render(self.chat, [USER, answer, AGAIN], True, **mode).startswith(done + "\n"))
        notes = " ".join(metadata_notes(self.chat))
        self.assertIn("just finished", notes)
        self.assertIn("line break", notes)

    def test_recorded_mode(self):
        for first, later in ((OFF, {}), (OFF, dict(enable_thinking=True)), (dict(enable_thinking=True), OFF)):
            with self.subTest(first=first, later=later):
                channel = "prompt_end" if first == OFF else "thought"
                for record in (dict(channels={channel: ""}), first):
                    answer = SAID | record
                    done = render(self.chat, [USER, answer], False, **first)
                    replay = render(self.chat, [USER, answer, AGAIN], True, **later)
                    talk = [USER, answer, AGAIN]
                    self.assertEqual(self.chat.expected(talk, **later), replay)
                    keep = later | dict(preserve_thinking=True)
                    history = [USER, SAID, *talk]
                    self.assertEqual(self.chat.expected(history, **keep), render(self.chat, history, True, **keep))
                    self.assertTrue(replay.startswith(done))
                    self.assertEqual(EMPTY in done, first == OFF)
                    self.assertEqual(replay.endswith(EMPTY), later == OFF)

    def test_falsey_switch(self):
        for value in (0, "", [], None):
            talk = [USER, SAID]
            done = render(self.chat, talk, False, enable_thinking=value)
            self.assertEqual(EMPTY in done, value is not None)
            self.assertTrue(render(self.chat, talk + [AGAIN], True, enable_thinking=value).startswith(done))

    def test_supplied_call(self):
        self.assertIsNone(self.chat.calls)
        answer = CALLED | dict(reasoning_content="tool thought")
        for mode in chat_template.SWITCHES:
            talk = [USER, answer]
            for follow in (RESULT, SAID, AGAIN):
                done = render(self.chat, talk, False, **mode, **TOOLS)
                talk.append(follow)
                self.assertTrue(render(self.chat, talk, True, **mode, **TOOLS).startswith(done))
                self.assertIn("get_weather(", done)
                self.assertNotIn("tool thought", done)
        self.same([USER, answer, RESULT], True, preserve_thinking=True, **TOOLS)

    def test_continuation(self):
        answer = SAID | dict(content="more CONTINUE_FINAL_MESSAGE_TAG")
        for mode in chat_template.SWITCHES:
            self.same([USER, answer], False, **mode)

    def test_literal_prefill(self):
        answer = SAID | dict(content=EMPTY + "literal")
        begun = render(self.chat, [USER], True, **OFF)
        done = render(self.chat, [USER, answer], False, **OFF)
        self.assertEqual(done, begun + answer["content"] + "<|end|>")
        self.assertTrue(render(self.chat, [USER, answer, AGAIN], True, **OFF).startswith(done))

    def test_null_text(self):
        for talk in ([dict(role="system", content=None), USER], [USER, dict(role="assistant", content=None), AGAIN]):
            self.same(talk, True)

    def test_content_parts(self):
        for content in (["a", {"type": "text", "text": None}, "b"], [{"type": "image"}, "caption"], {"key": "value"}):
            self.same([USER | dict(content=content)], True)
        self.same([USER | dict(content=[dict(type="text", text=123)])], True)

    def test_tool_results(self):
        results = [dict(role="tool", name="first", content="ok"), RESULT]
        parts = [m["content"][0] for m in chat_template.parts(results)]
        got = render(self.chat, [USER, CALL, dict(role="tool", content=parts)], True, **TOOLS)
        self.assertEqual(self.chat.start + got, self.chat.prompt([USER, CALL, *results], **TOOLS))


class Runtime(Folder):
    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_minico(self):
        write_original(self.folder, "llama")
        (self.folder / "tokenizer_config.json").write_text(json.dumps(BOS))
        config = check_template.small_config(VOCAB, 2048)
        sections, _, chat = metadata.describe(self.folder, config, MINICO)
        self.assertTrue(chat.offers_tools)
        text, tools, _ = check_template.check_template(self.folder, config, MINICO, chat, sections=sections)
        self.assertTrue(tools)
        self.assertIn("Compatible prefixes", text)


class LastOnly(unittest.TestCase):
    def test_other_branches(self):
        for test in ("not loop.last", "enable_thinking is true"):
            branch = "{% if " + test + " and m.role == 'assistant' and m.content == 'bookmark' %}<think>author-only bookmark</think>{% endif %}"
            chat = chat_template.Chat(LAST_ONLY.replace("{% set text", branch + "{% set text"), {})
            self.assertRaisesRegex(Refused, "cannot keep the previous answer intact", metadata_notes, chat)

    def test_space_after_answer(self):
        chat = chat_template.Chat(LAST_ONLY.replace("[end]\\n", "[end] "), {})
        self.assertIn("space after [end]", " ".join(metadata_notes(chat)))

    def test_recorded_modes(self):
        chat = chat_template.Chat(LAST_ONLY, {})
        answers = [USER, SAID | OFF, AGAIN, SAID | dict(channels={"thought": ""}), USER]
        for mode in chat_template.SWITCHES:
            self.assertEqual(chat.expected(answers, **mode), render(chat, answers, True, **mode))

    def test_literal_empty_thought(self):
        chat = chat_template.Chat(LAST_ONLY, {})
        answer = SAID | dict(content="<think></think>literal")
        done = render(chat, [USER, answer], False, **OFF)
        self.assertEqual(done + "\n", chat.prompt([USER, answer], add_generation_prompt=False, **OFF))
        self.assertTrue(render(chat, [USER, answer, AGAIN], True, **OFF).startswith(done))
