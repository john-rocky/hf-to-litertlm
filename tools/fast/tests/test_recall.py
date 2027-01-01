"""The fixed conversations, paired decisions and a stop inside a chat."""
import json
import re
import sys
import tempfile
import unittest
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from fast import ask_engine, ask_prompt, asking, metadata, questions, recall, right  # noqa: F401  metadata: what it loads must stand before sys.modules is patched
from fast.errors import Unusable
from fast.facts_rule import is_right
from test_compare_replies import command
from test_right import sample


def pair(name="names", count=None, losses=0, gains=0):
    runs = [sample(name, count or questions.SIZES[name]) for _ in range(2)]
    for i, (head, rows) in enumerate(runs):
        head.update(sha256=str(i)*64, **questions.digests(questions.questions(name, count)))
    for row in runs[1][1][:losses] + runs[0][1][len(runs[0][1]) - gains:]:
        row.update(text="wrong")
    for _, rows in runs:
        right.regrade(rows)
    return runs


class Conversations(unittest.TestCase):
    def test_questions(self):
        self.assertEqual([questions.SIZES[name] for name in ("facts", "names", "names2")], [240, 480, 480])
        self.assertFalse(set(questions.DEFAULTS).intersection(("facts", "names", "names2")))
        frames = defaultdict(list)
        for name, digest in (
            ("facts", "d98f9042c7883bf03f2e51eeb758c1b5c045db19bfc75dbe5e8d5d449fd21be6"),
            ("names", "c13d5a6df3f04455c8369274f86a0ee4949a726c05f067d2745f857713c7b9b4"),
            ("names2", "9b0e2381ccfbc82c5b7dd51aef066c9da9f2630870f180bde6c989ddb292462b"),
        ):
            rows = questions.questions(name)
            self.assertEqual(questions.digest(rows), digest)
            self.assertEqual(questions.questions(name, 43), rows[:43])
            self.assertEqual(len(rows), questions.SIZES[name])
            for row in rows:
                self.assertTrue(is_right(row, row["answer"]), row)
                self.assertNotIn(row["answer"].casefold(), row["messages"][-1].casefold())
                if name != "facts":
                    start, end = row["messages"]
                    self.assertIn(row["answer"], start)
                    frames[row["frame"]].append((start.replace(row["answer"], "*"), end))
        self.assertEqual(len(frames), 24)
        for group in frames.values():
            self.assertEqual(len(group), 40)
            self.assertEqual(len(set(group)), 40)

    def test_tune_teaches_none_of_them(self):
        """What `tune` teaches about the earlier words of a talk shares no sentence with the talks that are counted here."""
        from fast.short_questions import TOLD

        counted = [text for name in recall.CHATS for row in questions.questions([name]) for text in row["messages"]]
        sentences = {part for text in counted for part in re.split(r"(?<=[.?!])\s+", text)}
        for first, later in TOLD:
            frame = "".join(".+" if part.startswith("{") else re.escape(part) for part in re.split(r"(\{\w+\})", first))
            self.assertFalse([s for s in sentences if re.fullmatch(frame, s)], first)
            self.assertNotIn(later, counted)

    def test_decisions(self):
        for losses, gains, word, broken in (
            (27, 27, "BELOW", True), (8, 8, "CLEAR", False), (3, 3, "CLEAR", False),
            (5, 0, "OPEN", False), (8, 0, "BELOW", False), (3, 0, "CLEAR", False), (0, 27, "CLEAR", False),
            (9, 9, "BELOW", True), (0, 0, "CLEAR", False),
        ):
            with self.subTest(losses=losses, gains=gains):
                found = right.verdict(*pair(losses=losses, gains=gains))
                self.assertEqual(found["word"], word)
                frame = found["sets"]["names"]["frames"]["my name"]
                self.assertEqual(frame["below"], broken)
                if word == "OPEN":
                    self.assertIn("--sets names2", found["next"])

    def test_holm_steps_and_second_batch(self):
        old, new = pair(losses=9, gains=27)
        for row in new[1][40:49]:
            row["right"] = False
        found = right.verdict(old, new)
        scores = found["sets"]["names"]["frames"]
        self.assertAlmostEqual(scores["my name"]["holm_p"], 11/256)
        self.assertTrue(scores["driver"]["below"])
        extra = pair("names2")
        found = right.verdict(old, new, more=[extra])
        scores = found["sets"]["names"]["frames"]
        self.assertEqual(len(scores), 24)
        self.assertFalse(scores["driver"]["below"])
        self.assertAlmostEqual(scores["my name"]["holm_p"], 23/256)
        self.assertEqual(right.verdict(*extra)["word"], "OPEN")
        self.assertEqual(right.verdict(*pair(losses=5), more=[extra])["word"], "CLEAR")
        batches = [pair(name) for name in recall.NAMES]
        for old, new in batches:
            for row in old[1][::16] + new[1][1::16]:
                row["right"] = False
        found = right.verdict(*batches[0], more=batches[1:])
        self.assertEqual(found["word"], "OPEN")
        self.assertIn("Keep", found["next"])

    def test_short_and_facts(self):
        self.assertEqual(right.verdict(*pair(count=40))["word"], "OPEN")
        self.assertEqual(right.verdict(*pair(count=40, losses=8))["word"], "BELOW")
        for losses, word in ((5, "CLEAR"), (6, "BELOW")):
            found = right.verdict(*pair("facts", losses=losses))
            self.assertEqual(found["word"], word)
            self.assertIn("interval95", found["sets"]["facts"])
            self.assertNotIn("next", found)
        self.assertEqual(right.verdict(*pair("facts", 5))["word"], "CLEAR")

    def test_both_second_batches_in_one_command(self):
        calculations = [pair("sums", losses=80, gains=80), pair("only")]
        first = pair(losses=5)
        found = right.verdict(*first, more=[*calculations, pair("facts")])
        self.assertEqual(found["word"], "OPEN")
        self.assertIn("--sets sums2,only2,names2.", found["next"])
        self.assertEqual(right.verdict(*first, most_lost=10)["word"], "OPEN")
        more = [*calculations, *(pair(name) for name in (*questions.EXTRA, "names2"))]
        self.assertEqual(right.verdict(*first, more=more)["word"], "CLEAR")

    def test_examples(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder, "compare.json")
            code, text = command(*pair(losses=27, gains=27), report=out)
            self.assertEqual(code, 1)
            self.assertIn("only reference, names-1", text)
            self.assertIn("reference: ", text)
            self.assertIn("new: wrong", text)
            self.assertNotIn("driver ", text)
            for message in questions.questions("names", 1)[0]["messages"]:
                self.assertIn(message, text)
            frames = json.loads(out.read_text())["sets"]["names"]["frames"]
            self.assertEqual(len(frames), 12)
            self.assertIn("driver", frames)

    def test_old_file(self):
        old, new = sample("copies", 57), sample("copies", 57)
        old[0]["format"] = "replies 2"
        code, text = command(old, new)
        self.assertEqual(code, 0)
        self.assertEqual(command(old, pair()[1])[0], 2)

    def test_short_history_and_changed_limits(self):
        old, new = pair("facts", 3)
        row = new[1][-1]
        self.assertTrue(right.reply_line(row))
        row["history"][1].update(limit=2, cut=True)
        self.assertEqual(right.verdict(old, new)["word"], "VOID")
        row["history"].pop()
        self.assertFalse(right.reply_line(row))

    def test_only_final_visible_answer_counts(self):
        row = pair("facts", 1)[0][1][0]
        row["history"][0]["text"] = row["answer"]
        row.update(text=f"<think>{row['answer']}</think>No idea.")
        self.assertFalse(right.grade(row)["right"])
        row.update(text=row["answer"], cut=True)
        self.assertFalse(right.grade(row)["right"])
        row.update(cut=False)
        self.assertTrue(right.grade(row)["right"])


class Talk:
    def __init__(self, answer):
        self.answer = answer
        self.sent = []

    def render_message_to_string(self, user):
        return user["content"][0]["text"]

    def send_message(self, user, max_output_tokens):
        text = self.render_message_to_string(user)
        reply = self.answer(len(self.sent), text)
        self.sent.append((text, reply))
        return SimpleNamespace(contents=reply, channels={}, tool_calls=[], finish_reason="stop")

    def get_benchmark_info(self):
        return SimpleNamespace(last_decode_token_count=3, last_prefill_token_count=20)


class Asking(unittest.TestCase):
    def setUp(self):
        self.engine = SimpleNamespace(tokenize=lambda text: list(range(20)), bos_token_id=None)
        lm = SimpleNamespace(LiteRtLmError=RuntimeError)
        patch = mock.patch.dict(sys.modules, {"litert_lm": lm})
        patch.start()
        self.addCleanup(patch.stop)

    def test_limit_and_template(self):
        row = questions.questions("facts", 1)[0]
        talk = Talk(lambda *args: "fine")
        with self.assertRaisesRegex(Unusable, "context.*facts-1 message 2"):
            ask_engine.answer(self.engine, lambda: nullcontext(talk), row, 90, None)
        self.assertEqual(len(talk.sent), 1)
        talk = Talk(lambda *args: "fine")
        with mock.patch.object(talk, "render_message_to_string", side_effect=[row["question"], row["question"], ValueError()]):
            with self.assertRaisesRegex(Unusable, "alternating"):
                ask_engine.answer(self.engine, lambda: nullcontext(talk), row, 512, None)

    def test_replay_does_not_count_the_answer_twice(self):
        row = dict(id="facts-1", set="facts", question="Q", messages=["Q", "Next"], answer="A")
        for current, expected in ((None, 77), (25, 75)):
            talk = Talk(lambda *args: "fine")
            talk.get_benchmark_info = lambda: SimpleNamespace(last_prefill_token_count=50, last_decode_token_count=3)
            if current is not None:
                talk.get_token_count = lambda: current
            result = ask_engine.answer(self.engine, lambda: nullcontext(talk), row, 120, 80, replay=True)
            self.assertEqual(result["last_limit"], expected)

    def test_stop_and_repeat_only_the_unfinished_chat(self):
        calls = []
        @contextmanager
        def worker(path, settings):
            rows = settings["fixed"]["facts"]
            plan = [ask_prompt.planned(row, row["question"], ask_prompt.record(row["question"], 20), 512, None) for row in rows]

            def groups(start):
                for i in range(start, len(rows)):
                    def respond(j, text):
                        calls.append((i, j))
                        if len(calls) == 6:
                            raise KeyboardInterrupt
                        return rows[i]["answer"] if j + 1 == len(rows[i]["messages"]) else "intermediate"
                    yield [ask_engine.answer(self.engine, lambda: nullcontext(Talk(respond)), rows[i], 512, None, plan[i])]

            yield SimpleNamespace(ready={"ready": plan, **questions.digests(rows), "dated": False}, gpu=None, groups=groups)

        with (tempfile.TemporaryDirectory() as place, mock.patch.object(asking, "engine", worker),
              mock.patch.object(asking, "version", return_value="0.21.0"), mock.patch.object(asking, "draft_setting", return_value=None),
              mock.patch("fast.reading.bits_of", return_value=4), mock.patch("fast.reading.floats_of", return_value="32 bits")):
            path, out = Path(place, "fake.litertlm"), Path(place, "out")
            path.write_bytes(b"model")
            with self.assertRaises(KeyboardInterrupt):
                asking.ask(path, out, ["facts"], 3, threads=1)
            self.assertEqual(len(Path(place, "out.part").read_text().splitlines()), 3)
            asking.ask(path, out, ["facts"], 3, threads=1)
            header, rows = right.load(out)
            self.assertEqual(header["backend"], "gpu")
            self.assertEqual([x["text"] for x in rows[2]["history"]], ["intermediate"] * 2)
            self.assertTrue(all(r["right"] for r in rows))
            self.assertEqual(calls, [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (2, 0), (2, 1), (2, 2)])

    def test_original_groups_keep_their_own_replies(self):
        from fast import plain_replies

        def render(talk, enable_thinking):
            self.assertTrue(enable_thinking)
            self.assertEqual([m["role"] for m in talk], ["user", "assistant"] * (len(talk) // 2) + ["user"])
            return "|".join(m["content"] for m in talk)

        settings = dict(threads=1, fixed={"facts": questions.questions("facts", 3)}, sets=["facts"], chat_template=None,
                        think=True, day="2026-12-28", tokens=20)
        engine = SimpleNamespace(tokenize=lambda text: list(text.encode()), call=lambda action, args: args[2], detokenize=lambda words: bytes(words).decode())
        chat = SimpleNamespace(expected=render, text_content=None, can_think=True, template="template", thought=None)
        original = SimpleNamespace(config=SimpleNamespace(cache=4096))
        worker = plain_replies.Replies(original, engine, chat, None, set(), settings)
        prompts = []

        def replies(group, limits, stops):
            prompts.append([bytes(p).decode() for p in group])
            return [(list(f"reply {len(prompts)}.{i}".encode()), False) for i in range(len(group))]

        with (mock.patch.object(plain_replies, "Decoder") as decoder,
              mock.patch.object(plain_replies, "groups", side_effect=lambda config, lengths: [(0, len(lengths))])):
            decoder.return_value.replies.side_effect = replies
            rows, = worker.groups(0)
        self.assertEqual(list(map(len, prompts)), [3, 3, 1])
        for i, text in enumerate(prompts[1]):
            self.assertIn(f"|reply 1.{i}|", text)
        self.assertIn("|reply 2.2|", prompts[2][0])
        self.assertEqual([row["text"] for row in rows], ["reply 2.0", "reply 2.1", "reply 3.0"])


class Live(unittest.TestCase):
    def test_follow_up_templates_and_context(self):
        from test_reply_channels import CONFIG, ORDINARY, tiny

        alternating = "{% if messages|length > 1 and messages[1].role != 'assistant' %}{{ raise_exception('roles') }}{% endif %}"
        once = "{% if messages|length > 2 %}{{ raise_exception('refused') }}{% endif %}"
        long = ORDINARY.replace("message.content", repr("A" * 600) + " + message.content")
        with tempfile.TemporaryDirectory() as place:
            folder = Path(place)
            path, _ = tiny(folder, True, ordinary=True, original=True)
            config = folder / "config.json"
            config.write_text(json.dumps(json.loads(config.read_text()) | {"max_position_embeddings": CONFIG.cache}))
            for i, (body, error) in enumerate(((alternating + ORDINARY, None), (once + ORDINARY, "alternating"), (long, "context.*facts-1 message 2"))):
                template = folder / f"{i}.jinja"
                template.write_text(body)
                for model in path, folder:
                    out = folder / f"out-{i}-{model == path}"
                    with self.subTest(case=i, model=model), self.assertRaisesRegex(Unusable, error) if error else nullcontext():
                        row, = asking.ask(model, out, ["facts"], first=1, cpu=True, threads=1, think=True, template=template)
                        self.assertEqual(row["text"], " 42")

    def test_tiny_file_and_original_keep_thoughts_separate(self):
        from test_reply_channels import tiny

        with tempfile.TemporaryDirectory() as place:
            folder = Path(place)
            path, _ = tiny(folder, True, ordinary=True, original=True)
            for model in path, folder:
                with self.subTest(model=model):
                    out = folder / f"replies-{model == path}"
                    asking.ask(model, out, ["facts"], first=3, cpu=True, threads=1, tokens=16, think=True)
                    head, rows = right.load(out)
                    self.assertTrue(head["think"])
                    self.assertEqual([len(row["history"]) for row in rows], [1, 1, 2])
                    for row in rows:
                        for turn in right.turns(row):
                            self.assertEqual((turn["text"], turn["thought"], turn["cut"]), (" 42", " try", False))
