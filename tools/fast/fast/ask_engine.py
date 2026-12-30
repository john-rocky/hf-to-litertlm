"""One engine for a run of ask. Channel filtering is off for these single turns."""
import hashlib
import json
import sys

from .ask_prompt import BAD_TEMPLATE, dated, override_for, plan_of, planned, record
from .errors import Refused, Unusable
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
        ignore = {"drafts", "regraded"}
        if (set(states) == {True, False} and same_prompts and old["sha256"]
                and {k: v for k, v in old.items() if k not in ignore} == {k: v for k, v in new.items() if k not in ignore}):
            yield "The same model file was asked both ways with otherwise matching settings. This pair shows what drafts change."


def room_of(path, details=None):
    from google.protobuf.message import DecodeError
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

    from .check_file import File

    try:
        file = File(path)
        data = next((data for (kind, _), data in file.others().items() if kind == "LlmMetadataProto"), None)
        meta = LlmMetadata.FromString(data.tobytes()) if data is not None else LlmMetadata()
        if details is not None and meta.jinja_prompt_template:
            details["embedded_template"] = hashlib.sha256(meta.jinja_prompt_template.encode()).hexdigest()
        room = meta.max_num_tokens
        room = room if room > 0 else file.decoder.slots()
        if room > 0:
            return room
    except (Refused, Unusable, OSError, AttributeError, KeyError, ValueError, DecodeError):
        pass
    raise Unusable("Use a model file that says how many tokens its context holds.")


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


def answer(engine, conversation, row, room, tokens, expected=None):
    from litert_lm import LiteRtLmError

    user = message(row["question"])
    with conversation() as chat:
        text, prompt = fit(engine, chat, user)
        actual = planned(row, text, prompt, room, tokens)
        if expected is not None and actual != expected:
            raise Unusable(f"The prompt or budget changed for {row['id']} after planning.")
        limit = prompt["limit"] = actual["limit"]
        try:
            reply = chat.send_message(user, max_output_tokens=limit)
        except LiteRtLmError as error:
            return prompt | {"id": row["id"], "error": str(error)[:200], "text": "", "thought": "", "tokens": None, "cut": False}
        count = chat.get_benchmark_info().last_decode_token_count
    thought = "\n".join(reply.channels.values())
    text = str(reply.contents)
    calls = [call.name for call in reply.tool_calls]
    # LiteRT-LM 0.21 counts the stop token and says "stop" for both ways to reach the output limit.
    cut = reply.finish_reason == "max_tokens" or count >= limit
    found = prompt | {"id": row["id"], "text": text, "thought": thought, "tokens": count, "cut": cut} | draft_metrics(reply)
    if calls:
        found["calls"] = calls
    return found


def say(row):
    print(json.dumps(row), flush=True)


def main(path, cache):
    import litert_lm as lm

    settings = json.loads(sys.stdin.readline())
    where, more = lm.Backend.GPU(), {"cache_dir": ":nocache"}
    if settings["backend"] == "cpu":
        where, more = lm.Backend.CPU(thread_count=settings["threads"]), {"cache_dir": cache, "enable_ynnpack": False}
    if settings.get("drafts") is not None:
        mode = lm.SpeculativeDecodingMode.ON if settings["drafts"] else lm.SpeculativeDecodingMode.OFF
        more["speculative_decoding_config"] = lm.SpeculativeDecodingConfig(mode=mode)
    try:
        details = {}
        room = room_of(path, details)
        with lm.Engine(path, backend=where, max_num_tokens=room, enable_benchmark=True, **more) as engine:
            override = settings["chat_template"]
            if override is not None:
                override = override_for(override, settings["think"])

            def conversation():
                return engine.create_conversation(
                    sampler_config=lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1),
                    extra_context={"enable_thinking": settings["think"]},
                    thinking_config=lm.ThinkingConfig(enable_thinking=settings["think"]),
                    chat_template=override,
                    # A thought that comes although thinking is off ends the message with an error when the runtime takes it out of its cache.
                    filter_channel_content_from_kv_cache=False,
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
                say(answer(engine, conversation, rows[int(index)], room, settings["tokens"], plan[int(index)]))
    except (Refused, Unusable) as why:
        say({"unusable": str(why)})


if __name__ == "__main__":
    main(*sys.argv[1:])
