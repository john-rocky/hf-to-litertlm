"""One engine for a run of ask. Each question starts a fresh conversation."""
import hashlib
import json
import re
from datetime import date
import sys

from .ask_prompt import BAD_CHAT, BAD_TEMPLATE, dated, finish, follow_up, messages, override_for, plan_of, planned, record
from .errors import Refused, Unusable
from .passes import needs_ynnpack
from .questions import digests


REPLY_COUNTS = "passes", "kept"
RUN_FLAGS = ("drafts",)


def mode_notes(heads, same_prompts):
    old, new = heads
    same_file = old.get("sha256") and old["sha256"] == new.get("sha256")
    states = [h.get("drafts", False if same_file and other.get("drafts") is not None else None) for h, other in (heads, heads[::-1])]
    if states[0] != states[1]:
        labels = {True: "on", False: "off", None: "unrecorded"}
        yield f"Drafts differ (REFERENCE {labels[states[0]]}, NEW {labels[states[1]]})."
        ignore = {"drafts", "regraded", "template_prompts"}
        if (set(states) == {True, False} and same_prompts and old["sha256"]
                and {k: v for k, v in old.items() if k not in ignore} == {k: v for k, v in new.items() if k not in ignore}):
            yield "The same model file was asked both ways with otherwise matching settings. This pair shows what drafts change."


def on_day(template, day):
    """Freeze literal calls in the runtime template for every turn, including after a restart."""
    fixed = date.fromisoformat(day)
    pattern = r"""\bstrftime_now\s*\(\s*(['"])([^'"]*)\1\s*\)"""
    text = re.sub(pattern, lambda m: json.dumps(fixed.strftime(m[2]), ensure_ascii=False), template)
    if "strftime_now" in re.sub(r"\bstrftime_now\s+is\s+(not\s+)?defined\b", "", text):
        raise Unusable("The date in this template could not be fixed for the comparison.")
    return text


def template_prompts(engine, lm, template):
    from .chat_template import AGAIN, ASSISTANT, SYSTEM, USER
    from .check_template import prompt_writer
    from .tool_calls import FIRST, RESULT, TOOL, call

    write = prompt_writer(engine, lm)
    override = None
    if "strftime_now" in template:
        try:
            override = on_day(template, "2000-01-02")
        except (Unusable, ValueError):
            return {}

    def prompt(messages, **context):
        try:
            return write(messages, context, override)
        except (RuntimeError, ValueError):
            return None

    second = [USER, ASSISTANT, AGAIN]
    found = {"second turn": prompt(second)}
    for mode in (False, True):
        name = "second turn, thinking " + ("on" if mode else "off")
        found[name] = prompt(second, enable_thinking=mode) if "enable_thinking" in template else found["second turn"]
    found["system message"] = prompt([SYSTEM, *second])
    found["tool definition"] = prompt([USER], tools=[TOOL])
    found["tool call and result"] = prompt([USER, call(FIRST), RESULT], tools=[TOOL])
    return found


def room_of(path, details=None, template=None, day=None):
    from google.protobuf.message import DecodeError
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

    from .check_file import File
    from .given import by_itself
    from .reply_channels import stored_marks, stored_prompt_end

    try:
        file = File(path)
        data = next((data for (kind, _), data in file.others().items() if kind == "LlmMetadataProto"), None)
        meta = LlmMetadata.FromString(data.tobytes()) if data is not None else LlmMetadata()
        room = meta.max_num_tokens
        room = room if room > 0 else by_itself(file.decoder.slots(), None)
    except (Refused, Unusable, OSError, AttributeError, KeyError, ValueError, DecodeError):
        room = 0
    if room <= 0:
        raise Unusable("Use a model file that says how many tokens its context holds.")
    if details is None:
        return room
    if stored_marks(meta):
        from .chat_template import TemplateError, complete_turns

        details["named_channels"] = True
        try:
            details["thinking_switch"] = complete_turns(template or meta.jinja_prompt_template, {}).can_think
        except TemplateError:
            raise Unusable(BAD_TEMPLATE) from None
    details["file_template"] = meta.jinja_prompt_template
    if meta.jinja_prompt_template:
        details["embedded_template"] = hashlib.sha256(meta.jinja_prompt_template.encode()).hexdigest()
        if day and "strftime_now" in meta.jinja_prompt_template:
            details["fixed_template"] = on_day(meta.jinja_prompt_template, day)
        if not template and stored_prompt_end(meta):
            details["past"] = "author"
    return room


def message(text):
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def fit(engine, chat, user):
    text = chat.render_message_to_string(user)
    prompt = engine.tokenize(text)
    start = engine.bos_token_id is not None and prompt[:1] != [engine.bos_token_id]
    return text, record(text, len(prompt) + start)


def draft_metrics(reply):
    stats = getattr(getattr(reply, "executor_stats", None), "metrics", None) or {}
    return {"passes": int(stats.get("mtp_rounds", 0)), "kept": int(stats.get("mtp_emitted_tokens", 0))}


def chat_error(error, row, turn):
    from .check_original import lacks_room

    where = f"{row['id']} message {turn + 1}"
    if lacks_room(error):
        raise Unusable(f"Use a larger context for {where}.") from None
    raise Unusable(f"Cannot write {where}. {BAD_CHAT}") from None


def answer(engine, conversation, row, room, tokens, expected=None, named=False, replay=False):
    from litert_lm import LiteRtLmError

    replies, used = [], 0
    with conversation() as chat:
        for turn, question in enumerate(messages(row)):
            user = message(question)
            try:
                if turn:
                    # On a live conversation the runtime renders just the new input.
                    text = chat.render_message_to_string(user)
                    sent = len(engine.tokenize(text))
                    limit = follow_up(row, turn, text, used + sent, room, tokens)
                else:
                    text, prompt = fit(engine, chat, user)
                    sent = prompt["prompt_tokens"]
                    plan = planned(row, text, prompt, room, tokens)
                    if expected is not None and plan != expected:
                        raise Unusable(f"The prompt or budget changed for {row['id']} after planning.")
                    limit = plan["limit"]
            except (RuntimeError, ValueError, LiteRtLmError) as error:
                chat_error(error, row, turn)
            try:
                reply = chat.send_message(user, max_output_tokens=limit)
            except (RuntimeError, ValueError, LiteRtLmError) as error:
                if "messages" in row:
                    from .check_original import lacks_room

                    hints = ("template", "role", "alternat", "jinja", "prefix", "previous", "must start", "second message")
                    if lacks_room(error) or any(word in str(error).lower() for word in hints):
                        chat_error(error, row, turn)
                replies.append({"limit": limit, "error": str(error)[:200], "text": "", "thought": "", "tokens": None, "cut": False})
                break
            info = chat.get_benchmark_info()
            if "messages" in row:
                # A refill can replace the last benchmark prefill and already
                # include the answer. Prefer the completed session's position.
                if replay and hasattr(chat, "get_token_count"):
                    used = chat.get_token_count()
                else:
                    # On bindings without a position, estimate from the input
                    # actually sent and the decode, never the refill plus decode.
                    used += (sent if replay else info.last_prefill_token_count) + info.last_decode_token_count
            replies.append(decoded(reply, info.last_decode_token_count, limit, named))
    return plan | finish(replies)


def decoded(reply, count, limit, named):
    thought = "\n".join(value for name, value in reply.channels.items() if name != "prompt_end" or value)
    text = str(reply.contents)
    calls = [call.name for call in reply.tool_calls]
    # LiteRT-LM 0.21 counts the stop token and says "stop" for both ways to reach the output limit.
    # Analysis alone leaves one empty text part. An empty final wrapper leaves no parts.
    unfinished = named and reply.channels and reply.contents and not text and not calls
    cut = reply.finish_reason == "max_tokens" or count >= limit or bool(unfinished)
    found = {"limit": limit, "text": text, "thought": thought, "tokens": count, "cut": cut} | draft_metrics(reply)
    if calls:
        found["calls"] = calls
    return found


def say(row):
    print(json.dumps(row), flush=True)


def main(path, cache):
    import litert_lm as lm
    from .reply_channels import ask_mode, thinking_options

    settings = json.loads(sys.stdin.readline())
    where, more = lm.Backend.GPU(), {"cache_dir": ":nocache"}
    if settings["backend"] == "cpu":
        where = lm.Backend.CPU(thread_count=settings["threads"])
        more = {"cache_dir": cache, "enable_ynnpack": needs_ynnpack(path)}
    if settings.get("drafts") is not None:
        mode = lm.SpeculativeDecodingMode.ON if settings["drafts"] else lm.SpeculativeDecodingMode.OFF
        more["speculative_decoding_config"] = lm.SpeculativeDecodingConfig(mode=mode)
    try:
        details = {}
        room = room_of(path, details, settings["chat_template"], settings.get("fixed_day"))
        named = details.get("named_channels", False)
        think = ask_mode(settings["think"], named, details.get("thinking_switch"))
        replay = details.get("past") == "author"
        with lm.Engine(path, backend=where, max_num_tokens=room, enable_benchmark=True, **more) as engine:
            fixed = details.pop("fixed_template", None)
            source = details.pop("file_template", None)
            if source is not None and settings.get("template_prompts", True):
                details["template_prompts"] = template_prompts(engine, lm, source)
            override = settings["chat_template"]
            override = override_for(override, think) if override is not None else fixed

            def conversation():
                return engine.create_conversation(
                    sampler_config=lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1),
                    **thinking_options(lm, think),
                    chat_template=override,
                    # The older files can stop after a thought. A prompt_end channel needs the filter.
                    filter_channel_content_from_kv_cache=replay,
                    automatic_tool_calling=False,  # keep the model's calls without starting a second round
                )

            rows = plan_of(settings, lambda text: len(engine.tokenize(text)), room)
            plan, has_date = [], False
            try:
                with conversation() as chat:
                    for row in rows:
                        text, prompt = fit(engine, chat, message(row["question"]))
                        plan.append(planned(row, text, prompt, room, settings["tokens"]))
                        has_date |= dated(settings["day"], text, row["question"])
            except (RuntimeError, ValueError):
                advice = BAD_TEMPLATE if override is not None else "Use a model file with a chat template that can write the questions."
                raise Unusable(advice) from None
            say({**details, "ready": plan, "dated": has_date, **digests(rows)})
            for index in sys.stdin:
                say(answer(engine, conversation, rows[int(index)], room, settings["tokens"], plan[int(index)], named, replay))
    except (Refused, Unusable) as why:
        say({"unusable": str(why)})


if __name__ == "__main__":
    main(*sys.argv[1:])
