"""A thought can end with the mark of another strength."""
import json
import re
import sys
from itertools import product
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file
from test_file import Folder, fast
from test_inplace import OddDecoder
from test_line_ends import packed, section, tokenizer
from test_stop_list import settings, with_notes, with_stops

from fast import chat_template, check_template, line_ends, metadata, plain_replies, thought_marks
from fast.check_file import File
from fast.check_weights import compare_weights
from fast.container import Container
from fast.inplace import plan_of_pair
from fast.plans import CopySections, plan_for

FORM = "--form", thought_marks.FORM
NAMES = "ifm|think", "ifm|think_faster", "ifm|think_fast"
STARTS = [f"<{name}>\n" for name in NAMES]
ENDS = [f"</{name}>" for name in NAMES]
TALK = """{% for m in messages %}{{ m.role }}: {{ m.content }}</s>{% endfor %}
{% if add_generation_prompt %}assistant: """
K2 = TALK + r"""{% set speed = reasoning_effort | default('high') %}
{% if speed == 'low' %}{{ '<ifm|think_faster>\n' }}
{%- elif speed == 'medium' %}{{ '<ifm|think_fast>\n' }}
{%- elif speed == 'high' %}{{ '<ifm|think>\n' }}
{%- else %}{{ raise_exception('Choose another speed') }}{% endif %}{% endif %}"""
TWO = TALK + """{% macro begin(level) %}{{ '<ifm|think_fast>' if level == 'low' else '<ifm|think>' }}{% endmacro %}
{{ begin(reasoning_effort) }}{% endif %}"""
ONE = TALK + r"""{{ '<ifm|think>\n' }}{% endif %}"""


def words(doc=None):
    doc = doc or tiny_file._tokenizer()
    for i, word in enumerate(STARTS + ENDS, 258):
        doc["added_tokens"].append(doc["added_tokens"][0] | dict(id=i, content=word.rstrip(), special=False))
    return doc


def with_lines():
    doc = tokenizer()
    doc["model"]["vocab"] = {f"<0x{i:02X}>": i for i in range(256)} | {"<s>": 256, "</s>": 257}
    return words(doc)


def split(channels, text, opened=None):
    """Like ExtractChannelContent, take out one channel at a time in file order."""
    found = {}
    for c in channels:
        pieces = []
        if c.channel_name == opened:
            thought, _, text = text.partition(c.end)
            pieces.append(thought)
        pattern = re.escape(c.start) + "(.*?)(" + re.escape(c.end) + "|$)"
        text = re.sub(pattern, lambda m: pieces.append(m[1]) or "", text, flags=re.S)
        if pieces:
            found[c.channel_name] = "".join(pieces)
    return found, text


class Marks(Folder):
    def setUp(self):
        super().setUp()
        self.config = check_template.small_config(264, 512)
        (self.folder / "tokenizer.json").write_text(json.dumps(words()))
        (self.folder / "config.json").write_text('{"eos_token_id": 257}')

    def fresh(self, template):
        sections, notes, chat = metadata.describe(self.folder, self.config, template)
        return metadata.LlmMetadata.FromString(sections[0][2]), sections[2][2], notes, chat

    def legacy(self, template=K2, doc=None, odd=False):
        base = self.folder / "base.litertlm"
        with patch.object(tiny_file, "VOCABULARY", 264), patch.object(tiny_file, "_Decoder", OddDecoder if odd else tiny_file._Decoder):
            tiny_file.write_tiny_file(base)
        meta = settings(base)
        meta.jinja_prompt_template = chat_template.Chat(template, {}).template
        meta.supports_thinking = True
        meta.channels.add(channel_name="thought", start=STARTS[0], end=ENDS[0], is_reasoning_channel=True)
        self.copy(base, self.old, meta.SerializeToString(), packed(doc or words()))

    def copy(self, source, target, notes, tokens):
        box = Container(source)
        data = {"LlmMetadataProto": notes, line_ends.KIND: tokens}
        CopySections(box, {s: data[s.kind] for s in box.sections if s.kind in data}).write(target)

    def unchanged(self, template, reason, doc=None):
        if doc:
            (self.folder / "tokenizer.json").write_text(json.dumps(doc))
        with patch.object(thought_marks, "change", return_value=(None, None)):
            before, tokenizer, *_ = self.fresh(template)
        after, data, notes, _ = self.fresh(template)
        self.assertEqual(after.SerializeToString(), before.SerializeToString())
        self.assertEqual(data, tokenizer)
        self.assertTrue(any(reason in note for note in notes), notes)

    def test_preclosed(self):
        closed = r"{%- elif speed == 'minimal' %}{{ '<ifm|think_fast>\n</ifm|think_fast>' }}"
        self.unchanged(K2.replace("{%- else %}", closed + "{%- else %}"), "closed")

    def test_question_about_thinking(self):
        sections, _, _ = metadata.describe(self.folder, self.config, K2, example="What does <think> mean?")
        meta = metadata.LlmMetadata.FromString(sections[0][2])
        self.assertEqual([c.start for c in meta.channels], STARTS)

    def test_effort_with_thinking_on(self):
        body = K2.replace("if add_generation_prompt", "if add_generation_prompt and enable_thinking")
        self.assertEqual([c.start for c in self.fresh(body)[0].channels], STARTS)

    def test_quoted_close(self):
        _, data, notes, _ = self.fresh(K2)
        quote = "Print " + ENDS[2]
        self.assertEqual(check_template.reply_texts(264, data, (quote,))[0], "Print " + ENDS[0])
        self.assertTrue(any("quoted" in note for note in notes), notes)
        self.legacy()
        self.assertIn("quoted", plan_for(self.old, FORM[1:]).report()["thought_marks"])

    def test_extra_text(self):
        for suffix in ("words", "<ifm|think>"):
            with self.subTest(suffix=suffix):
                self.unchanged(K2.replace(r"think_fast>\n", "think_fast>" + suffix), "after an opening")

    def test_off_switch(self):
        template = K2.replace("default('high')", "default('high') if enable_thinking | default(true) else 'medium'")
        self.unchanged(template, "off")

    def test_off_control(self):
        doc = words()
        for token in doc["added_tokens"]:
            token["content"] = token["content"].replace(NAMES[2], "no_think")
        self.unchanged(TWO.replace("'low'", "'none'").replace(NAMES[2], "no_think"), "off", doc)

    def test_overlapping_openings(self):
        doc = words()
        for token in doc["added_tokens"]:
            token["content"] = token["content"].replace(NAMES[2], "[THINK]think")
        doc["added_tokens"][2]["content"], doc["added_tokens"][5]["content"] = "[THINK]", "[/THINK]"
        self.unchanged(TWO.replace(STARTS[0].strip(), "[THINK]").replace(NAMES[2], "[THINK]think"), "overlap", doc)

    def test_whitespace(self):
        bare = "{%- elif speed == 'minimal' %}{{ '<ifm|think_faster>' }}"
        self.unchanged(K2.replace("{%- else %}", bare + "{%- else %}"), "white space")

    def test_two_newlines(self):
        template = K2.replace(r"think_fast>\n", r"think_fast>\n\n")
        meta, data, *_ = self.fresh(template)
        self.assertEqual([c.start for c in meta.channels], [*STARTS[:2], STARTS[2] + "\n"])
        self.assertEqual(len(line_ends.unpack(data)[0]["decoder"]["decoders"]), 3)

    def test_comment(self):
        switch = TWO.replace("begin(reasoning_effort)", "begin('high' if enable_thinking else 'low')")
        for mention in ("{# reasoning_effort #}", "{% set unused = reasoning_effort %}"):
            with self.subTest(mention=mention):
                self.unchanged(mention + switch, "reasoning_effort")

    def test_named_owner(self):
        from test_reply_channels import NAMED

        template = "{# <think> #}" + NAMED + "{% if add_generation_prompt and reasoning_effort == 'low' %}<ifm|think_fast>{% endif %}"
        self.assertTrue(chat_template.Chat(template, {}).named)
        doc = words()
        for token in doc["added_tokens"]:
            token["content"] = token["content"].replace(NAMES[0] + ">", "think>")
        self.legacy(template, doc)
        meta = settings(self.old)
        meta.channels[0].start, meta.channels[0].end = "<think>", "</think>"
        with_notes(self.old, self.new, meta.SerializeToString())
        report = plan_for(self.new, FORM[1:]).report()
        self.assertFalse(report["changed"])
        self.assertIn("header", report["thought_marks"])

    def test_embedded_close(self):
        added, model = words(), words()
        word = "code" + ENDS[2] + "more"
        added["added_tokens"][3]["content"] = word
        vocab = model["model"]["vocab"]
        vocab[word] = vocab.pop("Z")
        for doc in (added, model):
            self.unchanged(TWO, "another token", doc)

    def test_one_stream(self):
        from fast import order_check
        from fast.errors import Refused

        self.legacy()
        plan_for(self.old, FORM[1:]).write(self.new)
        data = section(self.new)
        for i, bad in enumerate((data + data[8:], data + b"x", data[:-1])):
            path = self.folder / f"trailing{i}.litertlm"
            self.copy(self.new, path, settings(self.new).SerializeToString(), bad)
            Container(path).check_hashes()
            with self.subTest(i=i):
                self.assertFalse(compare_weights(File(self.old), File(path), 1).passed)
                with self.assertRaises(Refused):
                    order_check.files(Container(self.old), Container(path))

    def test_other_opening_in_reference(self):
        with plain_replies.prompt_reader(self.folder, self.config, {"chat_template": K2}) as (engine, chat, *_):
            worker = plain_replies.Replies.__new__(plain_replies.Replies)
            worker.chat, worker.engine, worker.stops = chat, engine, set()
            worker.texts = [chat.prompt([chat_template.USER], reasoning_effort="medium"), ""]
            self.assertTrue(worker.texts[0].endswith(STARTS[2]))
            for i, prefix in enumerate(("", STARTS[2])):
                reply = worker.reply(i, engine.tokenize(prefix + "secret" + ENDS[2] + "Paris"), False)
                self.assertEqual((reply["thought"], reply["text"]), ("secret", "Paris"))

    def test_half_mended(self):
        self.legacy()
        plan_for(self.old, FORM[1:]).write(self.new)
        half = self.folder / "half.litertlm"
        self.copy(self.new, half, settings(self.new).SerializeToString(), section(self.old))
        report = plan_for(half, FORM[1:]).report()
        self.assertFalse(report["changed"])
        self.assertIn("decoder", report.get("thought_marks", ""))
        code, text = fast("look", half, *FORM)
        self.assertEqual((code, text.count(report["why_not"])), (0, 1), text)

    def test_owner_coverage(self):
        self.legacy()
        meta = settings(self.old)
        for i in (1, 2):
            meta.channels.add(channel_name=f"private{i}", start=STARTS[i], end=ENDS[i], is_reasoning_channel=True)
        with_notes(self.old, self.new, meta.SerializeToString())
        report = plan_for(self.new, FORM[1:]).report()
        self.assertFalse(report["changed"])
        self.assertNotIn("show", report.get("thought_marks", ""))
        self.assertIn("hide the answer", report["thought_marks"])

    def test_owner_count(self):
        self.legacy(K2.replace("speed == 'low'", "speed in ['low', 'minimal', 'xhigh']"))
        meta = settings(self.old)
        meta.channels.add(channel_name="private", start=STARTS[2], end=ENDS[2], is_reasoning_channel=True)
        with_notes(self.old, self.new, meta.SerializeToString())
        report = plan_for(self.new, FORM[1:]).report()
        self.assertIn("3 strengths of thinking show their thought", report["thought_marks"])

    def test_failed_runtime(self):
        self.legacy()
        with patch.object(check_template, "reply_texts", side_effect=RuntimeError("broken")):
            report = plan_for(self.old, FORM[1:]).report()
        self.assertFalse(report["changed"])
        self.assertIn("tokenizer", report["why_not"])

    def test_unusual_efforts(self):
        for effort in ("minimal", "xhigh", "max"):
            with self.subTest(effort=effort):
                self.unchanged(TWO.replace("'low'", repr(effort)), effort, tiny_file._tokenizer())

    def test_mandatory_probe(self):
        self.legacy()
        code, text, report = self.write(*FORM, "--no-test")
        self.assertEqual(code, 0, text)
        self.assertIn("thought marks", report["coverage"]["ran"])
        self.assertNotIn("runtime tokenizer", [item["check"] for item in report["coverage"]["skipped"]])

    def test_incompatible_options(self):
        self.legacy()
        for option in (("--runtime", "0.1.0"), ("--in-place",), ("--path", "cpu")):
            code, text = fast("look", self.old, *FORM, *option)
            self.assertEqual(code, 2, text)

    def test_space_before_report(self):
        self.legacy()
        plan = plan_for(self.old)
        size = plan.output_bytes()
        self.assertEqual(size, plan.report()["needs"]["output_bytes"])
        self.assertEqual(size, plan.output_bytes())

    def test_every_open_and_close(self):
        meta, data, notes, _ = self.fresh(K2)
        self.assertFalse(any("reasoning_effort" in note for note in notes))
        self.assertEqual([(c.channel_name, c.start, c.end, c.is_reasoning_channel) for c in meta.channels],
                         list(zip(("thought", "thought_2", "thought_3"), STARTS, [ENDS[0]] * 3, [True] * 3)))
        steps = line_ends.unpack(data)[0]["decoder"]["decoders"]
        self.assertEqual(steps, [dict(type="Replace", pattern={"String": word}, content=ENDS[0]) for word in ENDS[1:]] + [words()["decoder"]])
        # A quoted opening can still take the shared close before the open channel sees it.
        quoted = STARTS[0] + "quoted" + ENDS[0] + "Paris"
        self.assertEqual(split(meta.channels, quoted, "thought_3")[1], "")
        pairs = list(product(meta.channels, ENDS))
        rows = tuple(c.start + "thought" + close + "answer" for c, close in pairs)
        for (c, close), text in zip(pairs, check_template.reply_texts(264, data, rows), strict=True):
            with self.subTest(start=c.start, close=close):
                self.assertEqual(text, c.start + "thought" + ENDS[0] + "answer")
                self.assertEqual(split(meta.channels, text), ({c.channel_name: "thought"}, "answer"))
                self.assertEqual(split(meta.channels, text[len(c.start):], c.channel_name), ({c.channel_name: "thought"}, "answer"))
        with plain_replies.prompt_reader(self.folder, self.config, {"chat_template": K2}) as (engine, *_):
            self.assertEqual(engine.detokenize(engine.tokenize(ENDS[1])), ENDS[0])

    def test_two_strengths_through_a_macro(self):
        meta, data, _, _ = self.fresh(TWO)
        self.assertEqual([c.start for c in meta.channels], [STARTS[i].strip() for i in (0, 2)])
        self.assertEqual(len(line_ends.unpack(data)[0]["decoder"]["decoders"]), 2)

    def test_failed_probe_discards_an_earlier_pair(self):
        failed = TWO.replace("{{ begin(reasoning_effort) }}", "{{ 1 / 0 if reasoning_effort == 'max' else begin(reasoning_effort) }}")
        meta, data, _, _ = self.fresh(failed)
        self.assertEqual(len(meta.channels), 1)
        self.assertEqual(data, metadata.Tokenizer(self.folder, 264).section())

    def test_no_strengths_same_bytes(self):
        with patch.object(thought_marks, "change", return_value=(None, None)):
            before = self.fresh(ONE)
        after = self.fresh(ONE)
        self.assertEqual(after[0].SerializeToString(), before[0].SerializeToString())
        self.assertEqual(after[1:3], before[1:3])
        self.legacy(ONE)
        self.assertFalse(plan_for(self.old, FORM[1:]).report()["changed"])

    def test_unsafe_tokenizer(self):
        missing, broken, unknown, conflict = (words() for _ in range(4))
        missing["added_tokens"].pop()
        broken["decoder"] = {"type": "Sequence", "decoders": {}}
        unknown["decoder"] = {"type": "Future"}
        conflict["decoder"] = {"type": "Replace", "pattern": {"String": "_fast>"}, "content": ">"}
        for i, doc in enumerate((missing, broken, unknown, conflict)):
            self.old = self.folder / f"old{i}.litertlm"
            with self.subTest(decoder=doc["decoder"]):
                self.legacy(doc=doc)
                self.assertFalse(plan_for(self.old, FORM[1:]).report()["changed"])

    def test_refused_effort_and_control_without_a_close(self):
        template = TWO.replace("level == 'low'", "level == 'xhigh'").replace("{% macro", "{% if reasoning_effort == 'minimal' %}{{ raise_exception('no') }}{% endif %}{% macro")
        self.assertEqual(len(self.fresh(template)[0].channels), 2)
        doc = words()
        doc["added_tokens"][-1]["content"] = "<no_think>"
        (self.folder / "tokenizer.json").write_text(json.dumps(doc))
        meta, data, _, _ = self.fresh(TWO.replace("<ifm|think_fast>", "<no_think>"))
        self.assertEqual(len(meta.channels), 1)
        self.assertEqual(data, metadata.Tokenizer(self.folder, 264).section())

    def test_failed_template_leaves_the_graph_plan(self):
        self.legacy()
        meta = settings(self.old)
        meta.jinja_prompt_template = "{{ " + "(" * 100 + "reasoning_effort" + ")" * 100 + " }}"
        broken = self.folder / "broken.litertlm"
        with_notes(self.old, broken, meta.SerializeToString())
        plan = plan_for(broken)
        self.assertEqual(plan.report()["rewrite"], "whole")
        self.assertNotIn("thought_marks", plan.report())

    def test_keep_owner_channels(self):
        self.legacy()
        for i in range(5):
            meta = settings(self.old)
            c = meta.channels[0]
            if i == 0:
                c.channel_name = "analysis"
            elif i == 1:
                c.is_reasoning_channel = False
            elif i == 2:
                c.start = c.start.strip()
            elif i == 3:
                meta.supports_thinking = False
            else:
                meta.channels.add(channel_name="notes", start="(", end=")")
            path = self.folder / f"owner{i}.litertlm"
            with_notes(self.old, path, meta.SerializeToString())
            report = plan_for(path, FORM[1:]).report()
            self.assertFalse(report["changed"])
            self.assertIn("2 strengths of thinking show their thought", report["thought_marks"])

    def test_only_the_marks_and_no_other_difference(self):
        self.legacy()
        code, text = fast("look", self.old)
        self.assertEqual(code, 0, text)
        self.assertEqual(text.count(thought_marks.FORM), 1, text)
        code, text, report = self.write(*FORM)
        self.assertEqual(code, 0, text)
        self.assertFalse(report["test"]["tokenizer_only"])
        self.assertIn("thought marks", report["coverage"]["ran"])
        self.assertEqual(section(self.old, "TFLiteModel"), section(self.new, "TFLiteModel"))
        self.assertEqual(settings(self.new).channels, self.fresh(K2)[0].channels)
        self.assertFalse(plan_for(self.new, FORM[1:]).report()["changed"])
        self.assertTrue(compare_weights(File(self.old), File(self.new), 1).passed)
        code, text = fast("test", self.old, self.new, "--threads", 2)
        self.assertEqual(code, 0, text)
        meta = settings(self.new)
        original = meta.SerializeToString()
        meta.channels[1].end = ENDS[1]
        bad = line_ends.unpack(section(self.new))[0]
        bad["decoder"]["decoders"].reverse()
        for i, (notes, tokens) in enumerate(((settings(self.old).SerializeToString(), section(self.new)), (original, section(self.old)),
                                            (meta.SerializeToString(), section(self.new)), (original, packed(bad)))):
            path = self.folder / f"wrong{i}.litertlm"
            self.copy(self.new, path, notes, tokens)
            self.assertFalse(compare_weights(File(self.old), File(path), 1).passed, i)

    def test_with_graph_lines_and_stops(self):
        self.legacy(doc=with_lines())
        path = self.folder / "stops.litertlm"
        with_stops(self.old, path, ["</s>", "?</s>"])
        self.old = path
        code, text, report = self.write("--runtime", "0.21.0", "--no-test")
        self.assertEqual((code, report["rewrite"]), (0, "whole"), text)
        self.assertTrue({"thought_marks", "tokenizer", "stop_list"} <= report.keys(), text)
        self.assertTrue(compare_weights(File(self.old), File(self.new), 1).passed)
        self.assertIsNone(line_ends.changed(section(self.new)))
        self.assertEqual(len(settings(self.new).channels), 3)

    def test_renew_from_model(self):
        self.legacy()
        (self.folder / "chat_template.jinja").write_text(K2)
        (self.folder / "config.json").write_text('{"eos_token_id": 257, "vocab_size": 264}')
        plan_for(self.old, ["text.original"], original=str(self.folder)).write(self.new)
        meta, data, *_ = self.fresh(K2)
        self.assertEqual(settings(self.new).channels, meta.channels)
        self.assertEqual(section(self.new), data)

    def test_order(self):
        self.legacy()
        code, text, report = self.write("--form", "order", "--no-test")
        self.assertEqual((code, report["rewrite"]), (0, "order"), text)
        self.assertEqual(len(settings(self.new).channels), 3)

    def test_marks_without_the_other_repairs(self):
        self.legacy(doc=with_lines())
        path = self.folder / "stops.litertlm"
        with_stops(self.old, path, ["</s>", "?</s>"])
        plan_for(path, FORM[1:]).write(self.new)
        self.assertEqual(settings(path).stop_tokens, settings(self.new).stop_tokens)
        self.assertEqual(len(settings(self.new).channels), 3)
        self.assertIsNotNone(line_ends.changed(section(self.new)))
        self.assertTrue(compare_weights(File(path), File(self.new), 1).passed)

    def test_already_fast(self):
        self.legacy()
        ready = self.folder / "ready.litertlm"
        plan_for(self.old).write(ready)
        same_graph = self.folder / "older.litertlm"
        self.copy(ready, same_graph, settings(self.old).SerializeToString(), section(self.old))
        plan = plan_for(same_graph)
        self.assertEqual(plan.report()["rewrite"], "tokenizer")
        plan.write(self.new)
        self.assertEqual(section(ready, "TFLiteModel"), section(self.new, "TFLiteModel"))
        self.assertEqual(section(self.new), section(ready))
        self.assertFalse(plan_for(self.new).report()["changed"])

    def test_in_place(self):
        self.legacy(odd=True)
        code, text, report = self.write("--in-place", "--no-test")
        self.assertEqual((code, report["rewrite"]), (0, "in_place"), text)
        self.assertEqual(len(settings(self.new).channels), 3)
        self.assertTrue(plan_of_pair(self.old, self.new).check(self.new)["passed"])
