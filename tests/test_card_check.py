"""Model-card comparisons with a fake Hub, source model and runtime."""

from contextlib import ExitStack, nullcontext
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import card_check
import chat_turns
import check_bundle
import curated_build
import source_reference
from card_examples import examples
from verify_quality import QUESTIONS

REPO = "org/Tiny"
SHA = "a" * 40
PROMPT = "Parse this person name: Rábade Obradó, Ana Isabel"
ANSWER = "given: Ana Isabel\nfamily: Rábade Obradó"
CARD = f'---\nwidget:\n- text: "{PROMPT}"\n---\n'
SECOND_ROW = CARD.replace("\n---", '\n- text: "Parse another name"\n---')


class Text:
    def __init__(self, text):
        self.text = text


def message(*parts):
    return SimpleNamespace(contents=parts, channels={"thought": "hidden reasoning"})


@pytest.fixture
def cv(monkeypatch):
    # These unrelated routes import contracts from optional recipe trees.
    for package in ("parler_work", "sam3_work"):
        if importlib.util.find_spec(package) is None:
            route = SimpleNamespace(PINS={}, selected=lambda *a: False, supports=lambda *a: False,
                                    TASK="image-segmentation", SHORT_LENGTH=128, MAX_LENGTH=256)
            monkeypatch.setitem(sys.modules, package.removesuffix("_work") + "_route", route)
    spec = importlib.util.spec_from_file_location("convert", SCRIPTS / "convert.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "convert", module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def worker(tmp_path, monkeypatch, cv):
    bundle = tmp_path / "Tiny_int8.litertlm"
    bundle.write_bytes(b"bundle")
    template = {"basis": {"c1": "string"}}
    request = dict(repo=REPO, revision=SHA, decisions={"params": 1, "template": template}, bundle=str(bundle),
                   bundle_file=bundle.name, merged=None, context=4096, deadline=float("inf"))
    artifact = tmp_path / card_check.FILE
    card = Mock(return_value=CARD)
    monkeypatch.setattr(card_check, "read_card", card)
    result = dict(source_reply={"raw": ANSWER, "final": ANSWER},
                  source_new_tokens=22, source_ended=True, kind="short")

    template_thought = dict(opened="", thinking=True)

    def reply(model, revision, chats, proof, save, *, max_new_tokens):
        assert (model, revision, proof, max_new_tokens) == (REPO, SHA, template, 1024)
        for i, _ in enumerate(chats):
            save(i, 17 + i, result, **template_thought)
        return SimpleNamespace(encode=lambda text, **kwargs: text.split())

    source = Mock(side_effect=reply)
    runner = Mock(return_value=message(Text(ANSWER)))
    create = Mock(side_effect=lambda **kwargs: nullcontext(SimpleNamespace(send_message=runner)))
    engine = Mock(return_value=nullcontext(SimpleNamespace(create_conversation=create)))
    runtime = SimpleNamespace(Engine=engine, Backend=SimpleNamespace(CPU=lambda: "cpu"),
                              SamplerConfig=dict, Content=SimpleNamespace(Text=Text))
    monkeypatch.setitem(sys.modules, "litert_lm", runtime)
    monkeypatch.setattr(source_reference, "card_replies", source)
    meta = Mock(return_value=None)
    monkeypatch.setattr(chat_turns, "packed_llm_metadata", meta)
    return SimpleNamespace(request=request, artifact=artifact, card=card, source=source, runner=runner,
                           engine=engine, create=create, meta=meta, template_thought=template_thought,
                           source_row=result, check=lambda: card_check.check(request, artifact),
                           data=lambda: json.loads(artifact.read_text()))


def test_no_examples(worker):
    worker.card.return_value = "---\nwidget:\n- text: your prompt\n---\nNo usage example."
    assert worker.check() == {"status": "no_examples", "refused": {"placeholder input": 1}}
    worker.card.assert_called_once_with(REPO, SHA)
    worker.source.assert_not_called()
    assert not worker.artifact.exists()


@pytest.mark.parametrize("reply, status", [
    (ANSWER + "\n", "same"),
    ("\n " + ANSWER + "\t\n", "same"),
    ("given: Ana Isabel  \nfamily: Rábade Obradó", "differs"),
    ("given: Ana\nfamily: Rábade Obradó", "differs"),
    ("given: Ana  Isabel\nfamily: Rábade Obradó", "differs"),
    ("[thought] x [/thought]" + ANSWER, "differs"),
    ("\x1b[31m" + ANSWER, "differs"),
])
def test_short(worker, reply, status):
    worker.runner.return_value = message(Text(reply))
    report = worker.check()
    assert report == {"status": status, "counts": {"examples": 1, "short": 1, "short_same": int(status == "same"),
                                                    "short_differs": int(status == "differs"), "long": 0,
                                                    "not_compared": 0}}
    data = worker.data()
    assert (data["schema"], data["repo"], data["revision"], data["source_dtype"]) == (1, REPO, SHA, "float32")
    assert data["transformers_version"]
    assert data["bundle"] == {"file": "Tiny_int8.litertlm", "sha256": sha256(b"bundle").hexdigest()}
    row, = data["examples"]
    assert row["source_reply"] == worker.source_row["source_reply"]
    assert row["source_new_tokens"] == 22 and row["source_ended"]
    assert row["messages"] == [{"role": "user", "content": PROMPT}]
    assert row["from"] == "widget, line 3" and row["input"] is None
    assert row["same"] is (status == "same") and row["kind"] == "short"
    assert row["bundle_reply"] == reply.strip()
    worker.runner.assert_called_once_with(PROMPT)
    worker.engine.assert_called_once_with(worker.request["bundle"], backend="cpu", cache_dir=":nocache", max_num_tokens=1041)
    worker.create.assert_called_once_with(max_output_tokens=1024, sampler_config={"top_k": 1, "temperature": 0.0})


def test_short_line_continuation_keeps_internal_spaces(worker):
    source = "first \\\nsecond"
    reply = "first \\  \nsecond"
    worker.source_row["source_reply"] = {"raw": source, "final": source}
    worker.runner.return_value = message(Text(reply))

    assert worker.check()["status"] == "differs"
    row, = worker.data()["examples"]
    assert row["same"] is False and row["bundle_reply"] == reply


def test_long(worker):
    worker.source_row.update(kind="long", source_new_tokens=1024, source_ended=False)
    worker.runner.return_value = message(Text("given: Ana\nfamily: Rábade Obradó"))
    assert worker.check()["status"] == "long_only"
    row, = worker.data()["examples"]
    assert row["same"] is None and row["common_prefix_tokens"] == 2


@pytest.fixture
def publish_card(worker, monkeypatch, cv):
    def publish(*, timed_out=False):
        def child(cmd, *, timeout, **kwargs):
            work = Path(cmd[-1])
            request = json.loads((work / "request.json").read_text())
            with monkeypatch.context() as patch:
                if timed_out:
                    # Stop after one comparison and leave the last worker snapshot on disk.
                    clock = Mock(side_effect=[0, 0, float("inf")])
                    patch.setattr(card_check, "time", SimpleNamespace(monotonic=clock))
                report = card_check.check(request, work / card_check.FILE)
            if timed_out:
                raise subprocess.TimeoutExpired(cmd, timeout)
            cv.write_json(work / "result.json", report)
            return subprocess.CompletedProcess(cmd, 0)

        monkeypatch.delenv(card_check.CAPPED_DEADLINE_ENV, raising=False)
        monkeypatch.setattr(card_check, "subprocess", SimpleNamespace(
            run=child, TimeoutExpired=subprocess.TimeoutExpired))
        return card_check.run(REPO, SHA, worker.request["decisions"], Path(worker.request["bundle"]),
                              worker.artifact.parent, context=worker.request["context"])

    return publish


def test_published_long_replies_are_capped_with_full_counts(worker, publish_card):
    prompt = "𐐀" * 1998
    widgets = "".join(f'- text: "{i:02d}{prompt}"\n' for i in range(20))
    worker.card.return_value = f"---\nwidget:\n{widgets}---\n"
    shared = ("𐐀" * 8 + " ") * 1023
    final, bundle = shared + "源", shared + "応"
    raw = "<think>reasoning</think>" + final
    worker.source_row.update(kind="long", source_new_tokens=1024, source_ended=False,
                             source_reply={"raw": raw, "final": final})
    worker.runner.return_value = message(Text(bundle))

    assert publish_card() == {"status": "long_only", "counts": dict(
        examples=20, short=0, short_same=0, short_differs=0, long=20, not_compared=0)}
    assert worker.artifact.stat().st_size < 3 * 1024 ** 2
    rows = worker.data()["examples"]
    assert len(rows) == 20
    for row in rows:
        assert row["kind"] == "long" and row["same"] is None and row["replies_cut"] is True
        assert row["source_new_tokens"] == 1024 and row["source_ended"] is False
        assert row["common_prefix_tokens"] == 1023
        assert row["source_reply"] == {"raw": raw[:8000], "final": final[:8000]}
        assert row["bundle_reply"] == bundle[:8000]


def test_published_short_reply_keeps_all_text(worker, publish_card):
    final = " ".join(["𐐀" * 101] * 80)
    raw = "<think>reasoning</think>" + final
    bundle = final[:-1] + "応"
    worker.source_row.update(source_new_tokens=82, source_reply={"raw": raw, "final": final})
    worker.runner.return_value = message(Text(bundle))

    assert publish_card()["status"] == "differs"
    row, = worker.data()["examples"]
    assert row["same"] is False and "replies_cut" not in row
    assert row["source_reply"] == {"raw": raw, "final": final}
    assert row["bundle_reply"] == bundle


def test_timed_out_card_check_publishes_capped_snapshot(worker, publish_card):
    worker.card.return_value = SECOND_ROW
    reply = " ".join(["𐐀" * 8] * 1024)
    worker.source_row.update(kind="long", source_new_tokens=1024, source_ended=False,
                             source_reply={"raw": reply, "final": reply})
    worker.runner.return_value = message(Text(reply))

    assert publish_card(timed_out=True) == {
        "status": "long_only", "reason": card_check.TIME_LIMIT, "not_reached": 1,
        "counts": dict(examples=2, short=0, short_same=0, short_differs=0, long=1, not_compared=1),
    }
    first, second = worker.data()["examples"]
    assert first["replies_cut"] is True and first["common_prefix_tokens"] == 1024
    assert first["source_reply"] == {"raw": reply[:8000], "final": reply[:8000]}
    assert first["bundle_reply"] == reply[:8000]
    assert second["replies_cut"] is True and second["status"] == "not_reached"
    assert second["source_reply"] == first["source_reply"]
    assert second["bundle_reply"] is None and "common_prefix_tokens" not in second


def test_memory_refusal(worker, monkeypatch, cv):
    worker.request["decisions"]["params"] = 6_000_000_000
    monkeypatch.setattr(cv, "available_source_memory", lambda _: 8 * (1 << 30))
    report = worker.check()
    assert report["status"] == "not_run" and "8.00 GiB available" in report["reason"]
    worker.source.assert_not_called()
    worker.runner.assert_not_called()


@pytest.mark.parametrize("history", [
    "[{role: system, content: Use YAML}, {role: user, content: Hello}]",
    "[{role: user, content: Hello}, {role: assistant, content: Hi}, {role: user, content: Again}]",
])
def test_runner_preserves_unsupported_messages(worker, history):
    worker.card.return_value = f"---\nwidget:\n- messages: {history}\n---\n"
    assert worker.check()["reason"] == "runner takes one user message"
    row, = worker.data()["examples"]
    assert len(row["messages"]) > 1 and row["bundle_reply"] is None and row["same"] is None
    assert row["reason"] == "runner takes one user message"
    worker.runner.assert_not_called()


def test_budget_keeps_unreached_rows(worker, monkeypatch):
    worker.card.return_value = SECOND_ROW
    worker.request["deadline"] = 1
    clock = Mock(side_effect=[0, 0, 1])
    monkeypatch.setattr(card_check, "time", SimpleNamespace(monotonic=clock))
    summary = worker.check()
    assert summary["status"] == "same" and summary["not_reached"] == 1
    first, second = worker.data()["examples"]
    assert first["same"] and second["status"] == "not_reached" and second["bundle_reply"] is None


@pytest.mark.parametrize("compared", [False, True])
def test_engine_error_and_compared_counts(worker, compared):
    if compared:
        worker.card.return_value = SECOND_ROW
    worker.runner.side_effect = [RuntimeError(ANSWER), message(Text(ANSWER))]
    report = worker.check()
    assert report["status"] == ("same" if compared else "failed")
    assert report["counts"] == dict(examples=1 + compared, short=int(compared), short_same=int(compared),
                                    short_differs=0, long=0, not_compared=1)
    row = worker.data()["examples"][0]
    assert row["same"] is None and row["bundle_reply"] is None and row["reason"] == ANSWER.splitlines()[0]
    worker.engine.assert_called_once()
    assert worker.engine.call_args.kwargs["max_num_tokens"] == 1041 + compared
    assert worker.create.call_count == 1 + compared
    if not compared:
        assert report["reason"] == row["reason"]


def test_s2b_uncompared_long_is_not_counted(worker):
    worker.source_row.update(kind="long", source_new_tokens=1024, source_ended=False)
    worker.card.return_value = CARD.replace("\n---", '\n- messages: [{role: system, content: Use YAML}, '
                                                    '{role: user, content: Hello}]\n---')
    report = worker.check()
    assert report["status"] == "long_only"
    assert report["counts"] == dict(examples=2, short=0, short_same=0, short_differs=0, long=1, not_compared=1)


def test_s2b_missing_proof_shape(worker):
    worker.request["decisions"]["template"] = {"form": "unchanged"}
    assert worker.check() == {"status": "not_run", "reason": "no usable message shape in the template proof"}
    worker.source.assert_not_called()
    assert not worker.artifact.exists()


@pytest.mark.parametrize("parts", [(), (Text(" "),), (object(),)])
def test_bundle_without_answer_is_not_compared(worker, parts):
    worker.runner.return_value = message(*parts)
    assert worker.check()["counts"]["not_compared"] == 1
    row, = worker.data()["examples"]
    assert row["bundle_reply"] is None and row["reason"] == "the bundle gave no final answer"


@pytest.mark.parametrize("opened, packed, channel, status", [
    ("", False, "other", "same"), ("[thought]", False, "other", "same"),
    ("", True, "other", "differs"), ("", False, "thought", "differs"),
])
def test_only_text_parts_and_shared_thought_rule(worker, opened, packed, channel, status):
    worker.template_thought["opened"] = opened
    worker.source_row["source_reply"]["raw"] = ("[thought]" if not opened else "") + "source [/thought]" + ANSWER
    worker.meta.return_value = SimpleNamespace(channels=[SimpleNamespace(is_reasoning_channel=packed, channel_name=channel)])
    prefix = ("[thought]" if not opened else "") + "bundle [/thought]"
    worker.runner.return_value = message(Text(prefix), object(), Text(ANSWER))
    assert worker.check()["status"] == status


def test_card_prompt_thought_tag_is_literal_with_plain_template(tmp_path, monkeypatch, cv):
    from jinja2 import Environment
    from transformers import AutoTokenizer

    prompt = "Quote the [thought] section, followed by End."
    source = "[thought] blue [/thought] End"
    bundle_reply = "[thought] red [/thought] End"
    monkeypatch.setattr(card_check, "read_card", lambda *_: f'---\nwidget:\n- text: "{prompt}"\n---\n')
    monkeypatch.setattr(chat_turns, "packed_llm_metadata", lambda _: None)
    conversation = SimpleNamespace(send_message=lambda _: SimpleNamespace(contents=[Text(bundle_reply)], channels={}))
    engine = SimpleNamespace(create_conversation=lambda **_: nullcontext(conversation))
    monkeypatch.setitem(sys.modules, "litert_lm", SimpleNamespace(
        Engine=lambda *a, **kw: nullcontext(engine), Backend=SimpleNamespace(CPU=lambda: "cpu"),
        SamplerConfig=dict, Content=SimpleNamespace(Text=Text)))

    plain = "{% for msg in messages %}{{ msg.role }}: {{ msg.content }}\n{% endfor %}"
    template = Environment().from_string(plain)

    def render(messages, *, tokenize, **kwargs):
        return [8, 9] if tokenize else template.render(messages=messages, **kwargs)

    tok = SimpleNamespace(get_chat_template=lambda: plain, apply_chat_template=render, eos_token_id=7,
                          pad_token_id=7, all_special_ids=[], special_tokens_map={}, added_tokens_decoder={},
                          encode=lambda *a, **kw: [], decode=lambda ids, **kw: source if ids else "")
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    monkeypatch.setattr(source_reference, "source_snapshot", lambda *a, **kw: nullcontext((tmp_path, {})))
    monkeypatch.setattr(source_reference, "load_model", lambda *a: SimpleNamespace(generation_config=SimpleNamespace()))
    monkeypatch.setattr(source_reference, "reply", lambda *a: ([1, 7], source, ""))

    bundle = tmp_path / "model.litertlm"
    bundle.write_bytes(b"bundle")
    artifact = tmp_path / card_check.FILE
    request = dict(repo=REPO, revision=SHA, decisions={"params": 1, "template": {"basis": {"c1": "string"}}},
                   bundle=str(bundle), bundle_file=bundle.name, merged=None, context=4096, deadline=float("inf"))
    assert card_check.check(request, artifact)["status"] == "differs"
    row, = json.loads(artifact.read_text())["examples"]
    assert (row["source_reply"]["final"], row["bundle_reply"]) == (source, bundle_reply)

    thinking = plain.replace("{% endfor %}", "{% if msg.role == 'assistant' %}{{ '[' ~ 'thought]' }}{% endif %}{% endfor %}")
    template = Environment().from_string(thinking)
    tok.get_chat_template = lambda: thinking
    assert card_check.check(request, artifact)["status"] == "same"
    row, = json.loads(artifact.read_text())["examples"]
    assert (row["source_reply"]["final"], row["bundle_reply"]) == ("End", "End")


@pytest.mark.parametrize("remaining", [180, 185])
def test_conversion_budget_reserves_three_minutes(tmp_path, monkeypatch, remaining):
    child = Mock(side_effect=subprocess.TimeoutExpired([], 5))
    monkeypatch.setattr(card_check.subprocess, "run", child)
    monkeypatch.setattr(card_check, "time", SimpleNamespace(monotonic=lambda: 0))
    monkeypatch.setenv(card_check.CAPPED_DEADLINE_ENV, str(remaining))
    bundle = tmp_path / "model.litertlm"
    bundle.touch()
    assert card_check.run(REPO, SHA, {}, bundle, tmp_path) == {
        "status": "not_run", "reason": "conversion time limit is near"}
    if remaining == 180:
        child.assert_not_called()
    else:
        assert child.call_args.kwargs["timeout"] == 5


def test_parser_corpus():
    cards = Path(__file__).resolve().parents[1] / "card-ex-cards"
    if not cards.is_dir():
        pytest.skip("optional card survey fixtures")
    result = [examples(path.read_text(encoding="utf-8")) for path in cards.glob("*.md")]
    assert (len(result), sum(bool(row["examples"]) for row in result)) == (65, 22)
    assert sum(len(row["examples"]) for row in result) == 48
    rows = max((row["examples"] for row in result), key=len)
    assert any(row["input"] == "Rábade Obradó, Ana Isabel" for row in rows)


def test_parser_caps_at_twenty():
    card = "---\nwidget:\n" + "".join(f"- text: Example number {i}\n" for i in range(25)) + "---"
    assert len(examples(card)["examples"]) == 20


@pytest.mark.parametrize("change", [
    "alias = messages\nalias[0]['content'] = 'Different question'",
    "row = messages[0]\nrow.update(content='Different question')",
    "messages[0]['content'] = 'Different question'",
    "mutate(messages[0])",
    "messages += [{'role': 'user', 'content': 'Different question'}]",
    "messages[0].popitem()",
    "copy = messages[:]",
    "messages.__setitem__(0, {'role': 'user', 'content': 'Different question'})",
])
def test_s2b_reader_refuses_list_aliases_and_mutation(change):
    card = ("```python\nmessages = [{'role': 'user', 'content': 'First question'}]\n"
            f"{change}\ntok.apply_chat_template(messages)\n```\n")
    result = examples(card)
    assert not result["examples"]
    assert [row["reason"] for row in result["refused"]] == ["changed after assignment"]
    assert len(examples(card.replace(change + "\n", "").replace("\n```", f"\n{change}\n```"))["examples"]) == 1


def test_s2b_reader_tracks_other_model_across_fences_and_setext_headings():
    card = ("## Usage\n```python\ntok = AutoTokenizer.from_pretrained('elsewhere/Other')\n```\n\n"
            "```python\ntok.apply_chat_template([{'role': 'user', 'content': 'This is for Other'}])\n```\n\n"
            "Training examples\n-----------------\n"
            "```python\nmessages = [{'role': 'user', 'content': 'A training record'}]\n```\n")
    result = examples(card, repo=REPO)
    assert not result["examples"]
    assert [row["reason"] for row in result["refused"]] == ["different model", "training or dataset example"]


def test_s2b_reader_refuses_ambiguous_yaml_and_shadowed_chat():
    card = ("---\nwidget:\n- text: First example\n  text: Second example\n---\n"
            "```python\nmessages = [{'role': 'user', 'content': 'Outside the loop'}]\n"
            "for messages in corpus:\n    tok.apply_chat_template(messages)\n```\n")
    result = examples(card)
    assert not result["examples"]
    assert [row["reason"] for row in result["refused"]] == ["invalid YAML widget", "unresolved or reassigned name"]


def test_s2b_reader_refuses_captured_mutation_before_template():
    card = ("```python\n"
            "def change():\n    messages[0]['content'] = 'Different question'\n"
            "messages = [{'role': 'user', 'content': 'First question'}]\n"
            "change()\ntok.apply_chat_template(messages)\n```\n")
    result = examples(card)
    assert not result["examples"]
    assert [row["reason"] for row in result["refused"]] == ["changed after assignment"]


def test_reader_allows_inspecting_message_count():
    card = ("```python\nmessages = [{'role': 'user', 'content': 'First question'}]\n"
            "print(len(messages))\ntok.apply_chat_template(messages)\n```\n")
    assert len(examples(card)["examples"]) == 1


def test_source_default_thinking_and_token_budgets(tmp_path, monkeypatch, cv):
    import torch
    from transformers import AutoTokenizer

    class Tokenizer:
        eos_token_id = 7
        pad_token_id = None
        chat_template = "enable_thinking"
        added_tokens_decoder = special_tokens_map = {}
        all_special_ids = [7]

        def get_chat_template(self):
            return self.chat_template

        def apply_chat_template(self, shown, *, add_generation_prompt=False, tokenize=False, return_dict=False):
            if tokenize:
                return [8, 9]
            return "\n".join(msg["content"] for msg in shown) + ("<think>" if add_generation_prompt else "")

        def decode(self, ids, *, skip_special_tokens):
            return "".join({1: "t", 2: "</think>", 3: "Ana Isabel"}[i] for i in ids)

        def convert_ids_to_tokens(self, token):
            return "</s>"

    generated = iter([[1] * 300 + [2, 3, 7], [1] * 1024])

    def generate(prompt, *, max_new_tokens, attention_mask):
        assert max_new_tokens == 1024
        return torch.cat([prompt, torch.tensor([next(generated)])], dim=1)

    model = SimpleNamespace(generate=generate, generation_config=SimpleNamespace())
    snapshot = Mock(return_value=nullcontext((tmp_path, {})))
    monkeypatch.setattr(source_reference, "source_snapshot", snapshot)
    monkeypatch.setattr(source_reference, "load_model", Mock(return_value=model))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", Mock(return_value=Tokenizer()))
    save = Mock()
    chat = [{"role": "system", "content": "Use full names."}, {"role": "user", "content": PROMPT}]
    source_reference.card_replies(REPO, SHA, [chat, chat], {"basis": {"c1": "string"}}, save)
    snapshot.assert_called_once_with(REPO, SHA, pinned=True)
    (_, _, short), (_, _, long) = [call.args for call in save.call_args_list]
    assert short["source_reply"] == {"raw": "t" * 300 + "</think>Ana Isabel", "final": "Ana Isabel"}
    assert short["kind"] == "short" and short["source_ended"] and short["source_new_tokens"] == 303
    assert long["kind"] == "long" and not long["source_ended"] and long["source_new_tokens"] == 1024


def test_short_answer_line_is_80_tokens_after_the_thought(tmp_path, monkeypatch, cv):
    import torch
    from transformers import AutoTokenizer

    class Tokenizer:
        eos_token_id = 7
        pad_token_id = None
        chat_template = "enable_thinking"
        added_tokens_decoder = special_tokens_map = {}
        all_special_ids = [7]

        def get_chat_template(self):
            return self.chat_template

        def apply_chat_template(self, shown, *, add_generation_prompt=False, tokenize=False, return_dict=False):
            if tokenize:
                return [8, 9]
            return "\n".join(msg["content"] for msg in shown) + ("<think>" if add_generation_prompt else "")

        def decode(self, ids, *, skip_special_tokens):
            return "".join({1: "t", 2: "</think>", 3: "a", 7: ""}[i] for i in ids)

        def convert_ids_to_tokens(self, token):
            return "</s>"

    # The answer after the thought, its end token included: 80 tokens, then 81.
    generated = iter([[1] * 300 + [2] + [3] * 79 + [7], [1] * 300 + [2] + [3] * 80 + [7]])

    def generate(prompt, *, max_new_tokens, attention_mask):
        return torch.cat([prompt, torch.tensor([next(generated)])], dim=1)

    model = SimpleNamespace(generate=generate, generation_config=SimpleNamespace())
    monkeypatch.setattr(source_reference, "source_snapshot", Mock(return_value=nullcontext((tmp_path, {}))))
    monkeypatch.setattr(source_reference, "load_model", Mock(return_value=model))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", Mock(return_value=Tokenizer()))
    save = Mock()
    chat = [{"role": "user", "content": PROMPT}]
    source_reference.card_replies(REPO, SHA, [chat, chat], {"basis": {"c1": "string"}}, save)
    (_, _, at_line), (_, _, past_line) = [call.args for call in save.call_args_list]
    assert source_reference.SHORT_TOKENS == 80
    assert at_line["source_ended"] and at_line["kind"] == "short"
    assert past_line["source_ended"] and past_line["kind"] == "long"


def test_card_check_refuses_shard_paths_outside_snapshot(tmp_path, monkeypatch, cv):
    from transformers import AutoTokenizer

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    index = snapshot / "model.safetensors.index.json"
    bundle = tmp_path / "model.litertlm"
    bundle.write_bytes(b"bundle")
    artifact = tmp_path / card_check.FILE
    template = {"basis": {"c1": "string"}}
    request = dict(repo=REPO, revision=SHA, decisions={"params": 1, "template": template},
                   bundle=str(bundle), bundle_file=bundle.name, merged=None, context=4096, deadline=float("inf"))
    monkeypatch.setattr(card_check, "read_card", Mock(return_value=CARD))
    monkeypatch.setattr(source_reference, "source_snapshot", Mock(return_value=nullcontext((snapshot, {}))))
    tok = SimpleNamespace(get_chat_template=lambda: "template", pad_token_id=7, eos_token_id=7,
                          added_tokens_decoder={}, special_tokens_map={}, all_special_ids=[])
    tokenizer = Mock(return_value=tok)
    load_model = Mock()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(source_reference, "load_model", load_model)

    for shard in ("../other/x.safetensors", str(tmp_path / "other" / "x.safetensors")):
        index.write_text(json.dumps({"weight_map": {"weight": shard}}))
        assert card_check.check(request, artifact) == {
            "status": "not_run",
            "reason": f"{index.name} names a weight file outside the model's folder",
        }
        tokenizer.assert_not_called()
        load_model.assert_not_called()
        assert not artifact.exists()

    index.write_text(json.dumps({"weight_map": {"weight": "x.safetensors"}}))
    assert source_reference.card_replies(REPO, SHA, [], template, Mock()) is tok
    load_model.assert_called_once_with(snapshot, [7], 7)


def test_s2b_source_renders_proof_fields_and_keys(tmp_path, monkeypatch):
    from jinja2 import Environment, StrictUndefined
    from transformers import AutoTokenizer

    source = ("{% for msg in messages %}{{ msg.title.strip() }}{{ msg.from }}: {{ msg.value[0].text }}\n"
              "{% endfor %}{% if add_generation_prompt %}<think>{% endif %}")
    jinja = Environment(undefined=StrictUndefined).from_string(source)
    renders = []

    def render(messages, *, tokenize, add_generation_prompt=False, **kwargs):
        assert "enable_thinking" not in kwargs
        rendered = jinja.render(messages=messages, add_generation_prompt=add_generation_prompt)
        renders.append(rendered)
        return [8, 9] if tokenize else rendered

    tok = SimpleNamespace(get_chat_template=lambda: source, apply_chat_template=render, eos_token_id=7,
                          pad_token_id=7, all_special_ids=[], special_tokens_map={}, added_tokens_decoder={},
                          encode=lambda *a, **kw: [])
    raw = "<think>working</think>Answer [thought] literal [/thought]"
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    monkeypatch.setattr(source_reference, "source_snapshot", lambda *a, **kw: nullcontext((tmp_path, {})))
    monkeypatch.setattr(source_reference, "load_model", lambda *a: SimpleNamespace(generation_config=SimpleNamespace()))
    monkeypatch.setattr(source_reference, "reply", lambda *a: ([7], raw, "ignored"))
    monkeypatch.setattr(source_reference, "final_token_count", lambda *a: 1)
    save = Mock()
    proof = {"fields": {"title": ""}, "basis": {"c1": "parts"}, "edits": {"from_value": 2}}
    source_reference.card_replies(REPO, SHA, [[{"role": "user", "content": PROMPT}]], proof, save)
    assert renders[0] == f"user: {PROMPT}\n<think>"
    assert any("assistant: ANSWER_MARK_7731" in render for render in renders)
    assert save.call_args.args[2]["source_reply"]["final"] == "Answer [thought] literal [/thought]"


def test_reader_refuses_camel_case_variations():
    card = ("## Example names\n```python\nperson = 'Jane Doe'\n"
            "messages = [{'role': 'user', 'content': 'Parse this name: ' + person}]\n"
            "tok.apply_chat_template(messages)\n```\n- `givenName`\n- `familyName`\n- `Ana Isabel`\n")
    inputs = [row["input"] for row in examples(card)["examples"]]
    assert inputs == ["Jane Doe", "Ana Isabel"]


@pytest.fixture
def conversion(tmp_path, monkeypatch, cv):
    import huggingface_hub
    import int8_picked

    exports, gates = [], []
    cfg = {"model_type": "llama"}
    info = SimpleNamespace(sha=SHA, last_modified=datetime(2026, 1, 1, tzinfo=timezone.utc),
                           safetensors=SimpleNamespace(total=1), siblings=[SimpleNamespace(rfilename="model.safetensors")])
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda *a, **kw: info)
    monkeypatch.setattr(cv.hub_retry, "install", lambda: None)
    monkeypatch.setattr(cv, "in_gemma4_env", lambda: False)
    for hook in ("builder_compat", "install_uniform_sliding", "install_tokenizer_null_guard",
                 "install_tokenizer_json_for_added", "install_sentencepiece_metadata_token_ids",
                 "ensure_turn_end_stop", "ensure_no_spurious_start_token", "ensure_thought_channel",
                 "check_runtime_template", "pin_system_metadata", "gemma4_config_compat"):
        monkeypatch.setattr(cv, hook, Mock(return_value=None))
    monkeypatch.setattr(cv.StageTracker, "install", Mock())
    monkeypatch.setattr(cv, "hub_text", lambda *a: json.dumps(cfg))
    monkeypatch.setattr(cv, "get_chat_template", lambda *a: "chat")
    monkeypatch.setattr(cv, "prepare_template", lambda *a: ({"form": "original"}, None))
    monkeypatch.setattr(cv, "download_source", lambda report, *a: (
        report.update(download=dict(verified=1, bytes_fetched=0, files_already_cached=1, seconds=0)) or tmp_path, set()))
    monkeypatch.setattr(cv, "verify_source", lambda *a: [])
    monkeypatch.setattr(cv, "check_chat_turns", lambda *a, **kw: {"passed": True})
    monkeypatch.setattr(check_bundle, "check", lambda *a, **kw: dict(
        **{"pass": True}, engine="mock", backend="cpu", seconds=0, prompt="", answer_head="", arithmetic={}))
    monkeypatch.setattr(cv, "bundle_identity", lambda p, sha256=None: dict(
        file=p.name, size=p.stat().st_size, sha256=sha256 or cv.sha256_file(p), system_metadata={}))
    monkeypatch.setattr(cv, "recipe_sha256", lambda *a: "recipe-digest")
    monkeypatch.setattr(cv, "write_private_finer_recipe", lambda p, picked: (
        p.write_text(json.dumps(picked)) and cv.sha256_file(p)))
    monkeypatch.setattr(cv, "toolchain_info", lambda: dict(id="mock", python="3.12", pinned_env=True, uv_lock_sha256="x"))
    monkeypatch.setattr(cv, "converter_info", lambda: {"repo_commit": "fixed"})
    monkeypatch.setattr(cv, "time", SimpleNamespace(time=lambda: 1000, strftime=lambda *a: "fixed"))
    monkeypatch.setattr(int8_picked, "validate_bundle", Mock())
    monkeypatch.setattr(cv, "finer_measurement_skip_reason", lambda *a: None)

    def source(args, report, *a, **kw):
        report["source_reference"] = dict(score=8, degenerate=False, right=[q[0] for q in QUESTIONS])
        return report["source_reference"]

    def export(*, output_dir, quantization_recipe, **kwargs):
        exports.append(quantization_recipe)
        data = b"stock" if quantization_recipe == cv.RECIPES["int8"] else b"rebuilt"
        (Path(output_dir) / "model.litertlm").write_bytes(data)
        return SimpleNamespace(task="text_generation")

    def child(cmd, **kwargs):
        assert cmd[1] == str(cv.VERIFY)
        score = gates.pop(0) if gates else 8
        cv.write_json(Path(cmd[cmd.index("--json") + 1]), dict(
            model=cmd[2], of=8, score=score, min_correct=6, degenerate=False, passed=score >= 6,
            questions=[dict(label=q[0], answer="reply", ok=i < score) for i, q in enumerate(QUESTIONS)]))
        return subprocess.CompletedProcess(cmd, int(score < 6))

    monkeypatch.setattr(cv, "source_reference", source)
    monkeypatch.setattr(cv, "export_bundle", export)
    monkeypatch.setattr(cv, "subprocess", SimpleNamespace(run=child, CalledProcessError=subprocess.CalledProcessError))

    def run(*flags, code=0):
        monkeypatch.setattr(sys, "argv", ["convert.py", REPO, "--task", "text", "--out", str(tmp_path), *flags])
        with pytest.raises(SystemExit) as end:
            with ExitStack() as sources:
                cv.convert_model(sources)
        assert end.value.code == code
        return (tmp_path / "convert_report.json").read_bytes()

    return SimpleNamespace(run=run, out=tmp_path, gates=gates, info=info, cfg=cfg, exports=exports)


def test_flag_off_is_byte_identical_and_failure_is_diagnostic(conversion, monkeypatch):
    runner = Mock(side_effect=RuntimeError("broken runtime"))
    monkeypatch.setattr(card_check, "run", runner)
    baseline = conversion.run()
    assert baseline == conversion.run()
    runner.assert_not_called()
    report = json.loads(conversion.run("--card-check"))
    assert report.pop("card_check") == {"status": "failed", "reason": "RuntimeError: broken runtime"}
    assert json.dumps(report, indent=2).encode() == baseline


def test_record_card_check_leaves_report_untouched_near_deadline(tmp_path, monkeypatch, cv):
    monkeypatch.setenv(card_check.CAPPED_DEADLINE_ENV, "159.9")
    monkeypatch.setattr(cv, "time", SimpleNamespace(monotonic=lambda: 100))
    runner = Mock(return_value={"status": "not_run", "reason": card_check.CONVERSION_LIMIT})
    writer = Mock()
    monkeypatch.setattr(card_check, "run", runner)
    monkeypatch.setattr(cv, "write_report", writer)
    report = dict(model=REPO, revision=SHA, decisions={}, status="converted_pass")

    cv.record_card_check(report, tmp_path, tmp_path / "model.litertlm")

    runner.assert_not_called()
    writer.assert_not_called()
    assert report == dict(model=REPO, revision=SHA, decisions={}, status="converted_pass")


@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize("write_fails", [False, True])
def test_curated_diagnostic_is_guarded(conversion, monkeypatch, cv, multiple, write_fails):
    public = conversion.out / card_check.FILE
    public.write_text("old card from an unrelated bundle")
    monkeypatch.setattr(cv, "curated_key", lambda _: "tiny")
    monkeypatch.setattr(curated_build, "peers", lambda *a: [])

    def stage_source(*args):
        assert not public.exists()
        return {}

    def build(cmd, *, cwd, env, check):
        names = ["one.litertlm", "two.litertlm"] if multiple else ["one.litertlm"]
        for name in names:
            metadata = curated_build.header(env["HF2L_CURATED_UUID"], env["HF2L_CURATED_DATE"], Path("out") / name)
            (cwd / "out" / name).write_text(json.dumps(metadata))

    def check_card(*args, **kwargs):
        written = json.loads((conversion.out / "convert_report.json").read_text())
        assert written["status"] == "built" and len(written["locks"]) == 1
        return {"status": "not_run", "reason": "no usable message shape in the template proof"}

    runner = Mock(side_effect=check_card)
    monkeypatch.setattr(curated_build, "stage_source", stage_source)
    monkeypatch.setattr(curated_build, "subprocess", SimpleNamespace(run=build))
    monkeypatch.setattr(cv, "bundle_identity", lambda p: {"system_metadata": json.loads(p.read_text())})
    monkeypatch.setattr(card_check, "run", runner)
    original_write = cv.write_report

    def write(report):
        if write_fails and "card_check" in report:
            raise OSError("cannot write diagnostic")
        original_write(report)

    monkeypatch.setattr(cv, "write_report", write)
    report = json.loads(conversion.run("--card-check", "--curated"))
    assert report["status"] == "built"
    assert report.get("card_check", {}).get("status") == (None if write_fails else "not_run")
    assert not public.exists() and runner.call_count == (0 if multiple else 1)


def test_s2b_entry_check_clears_stale_card(conversion, monkeypatch):
    public = conversion.out / card_check.FILE
    public.write_text("old card")
    runner = Mock()
    monkeypatch.setattr(card_check, "run", runner)
    assert json.loads(conversion.run("--check", "--card-check"))["status"] == "accepted"
    assert not public.exists()
    runner.assert_not_called()


def test_s2b_gemma_gate_finishes_before_the_card_check(tmp_path, monkeypatch, cv):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.safetensors").touch()
    args = SimpleNamespace(model=str(source), recipe="int4", task="text", curated=False, check=False,
                           revision=None, card_check=True)
    report = dict(model=str(source), revision=None, output_dir=str(tmp_path), decisions={}, status="started")
    clock = SimpleNamespace(now=0.0)
    fake_time = SimpleNamespace(monotonic=lambda: clock.now)
    monkeypatch.setattr(cv, "time", fake_time)
    monkeypatch.setattr(card_check, "time", fake_time)
    monkeypatch.setenv(card_check.CAPPED_DEADLINE_ENV, "65.5")
    for name, value in {"supported_platform": True, "ram_refusal": None, "available_ram_bytes": 1 << 40,
                        "source_json": {}, "is_e2b": True, "prepare_template": {"pass": True}}.items():
        monkeypatch.setattr(cv.gemma4_v2, name, Mock(return_value=value))
    monkeypatch.setattr(cv, "toolchain_info", lambda: dict(id="test", python="3.12", pinned_env=True, uv_lock_sha256="x"))
    monkeypatch.setattr(cv, "local_checkpoint_files", lambda *a, **kw: [])
    monkeypatch.setattr(cv, "local_source", lambda *a: {"revision": "sha256:local"})
    monkeypatch.setattr(cv, "ensure_thought_channel", Mock())
    monkeypatch.setattr(cv.gemma4_v2, "fix_command", lambda py, raw, rewritten: ["fix", rewritten])

    def export(cmd, **kwargs):
        if cmd[0] == "fix":
            cmd[1].touch()
            cmd[1].with_suffix(".bf16to32.json").write_text("{}")
        else:
            (Path(cmd[4]) / "model.litertlm").touch()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def gate(*args, **kwargs):
        clock.now += 5.5  # Leave exactly 60 seconds so the inner worker budget applies.
        report.update(status="converted_pass", stage=None, gate={"passed": True})
        cv.write_report(report)
        sys.exit(0)

    original = card_check.run

    def diagnostic(*args, **kwargs):
        assert json.loads((tmp_path / "convert_report.json").read_text())["gate"] == {"passed": True}
        return original(*args, **kwargs)

    worker = Mock(side_effect=AssertionError("card check has no remaining budget"))
    monkeypatch.setattr(card_check, "subprocess", SimpleNamespace(run=worker))
    monkeypatch.setattr(card_check, "run", diagnostic)
    monkeypatch.setattr(cv, "subprocess", SimpleNamespace(run=export))
    monkeypatch.setattr(cv, "finish_conversion", gate)
    monkeypatch.setenv("LITERT_LM_CLI", "will-be-restored")
    with pytest.raises(SystemExit) as end:
        cv.run_gemma4(args, report, tmp_path, "source")
    assert end.value.code == 0
    assert report["status"] == "converted_pass"
    assert report["card_check"] == {"status": "not_run", "reason": "conversion time limit is near"}
    worker.assert_not_called()


def test_adapter_uses_merged_source_before_cleanup(conversion, monkeypatch, cv):
    conversion.info.siblings = [SimpleNamespace(rfilename="adapter_config.json")]
    merged = conversion.out / "merged"

    def merge(*args):
        merged.mkdir()
        (merged / "config.json").write_text("{}")
        return merged

    def check(repo, revision, decisions, bundle, out_dir, merged_dir, **kwargs):
        assert (repo, revision, merged_dir) == (REPO, SHA, merged)
        assert (merged_dir / "config.json").is_file() and bundle.read_bytes() == b"stock"
        return {"status": "same"}

    monkeypatch.setattr(cv, "vet_adapter_base", lambda *a: ("org/Base", conversion.info, conversion.cfg, None))
    monkeypatch.setattr(cv, "download_and_merge_adapter", merge)
    monkeypatch.setattr(card_check, "run", check)
    assert json.loads(conversion.run("--card-check"))["card_check"] == {"status": "same"}
    assert not merged.exists()


@pytest.mark.parametrize("card_flag", [True, False])
def test_finer_retry_checks_only_the_published_bundle(conversion, monkeypatch, cv, card_flag):
    public = conversion.out / card_check.FILE
    old = '{"schema": 1, "bundle": {"file": "Tiny_int8.litertlm", "sha256": "stale"}}'
    public.write_text(old)
    conversion.gates.extend([4, 8])

    def measure(args, report, out, bundle):
        assert public.exists() is not card_flag
        picked = {"test.weight": [0]}
        report["finer_int8"]["picked"] = list(picked)
        return picked

    def check(repo, revision, decisions, bundle, out_dir, merged_dir, *, sha256, **kwargs):
        assert bundle.parent == conversion.out and bundle.read_bytes() == b"rebuilt"
        assert not public.exists()
        public.write_text(json.dumps({"bundle": {"file": bundle.name, "sha256": sha256}}))
        return {"status": "same"}

    monkeypatch.setattr(cv, "measure_finer_int8", measure)
    runner = Mock(side_effect=check)
    monkeypatch.setattr(card_check, "run", runner)
    report = json.loads(conversion.run(*(["--card-check"] if card_flag else [])))
    assert report["finer_int8"]["stock_result"]["status"] == "converted_gate_failed"
    if card_flag:
        runner.assert_called_once()
        assert report["card_check"] == {"status": "same"}
        assert json.loads(public.read_text())["bundle"]["sha256"] == report["bundle_sha256"] == sha256(b"rebuilt").hexdigest()
    else:
        runner.assert_not_called()
        assert "card_check" not in report and public.read_text() == old
