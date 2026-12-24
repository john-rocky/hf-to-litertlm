"""Build the metadata, including the chat template, sampler and stop tokens."""
import json
from pathlib import Path

from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

HERE = Path(__file__).resolve().parent
# Each entry gives top-k, top-p and temperature.
SAMPLING = {"k2xs": (64, 0.95, 0.6), "granite": (50, 0.95, 1.0)}


def llm_metadata(model, src):
    # Granite needs prefill embeddings and token IDs for decode.
    meta = LlmMetadata(max_num_tokens=4096, supports_thinking=True, supports_function_calling=True, min_runtime_version="0.20.0" if model == "granite" else "0.19.0")
    meta.llm_model_type.generic_model.SetInParent()
    call = meta.tool_call_config
    if model == "granite":
        meta.jinja_prompt_template = (HERE / "granite30.jinja").read_text()
        stops, marks = [100257], [("thought", "<think>", "</think>")]
        # <tool_call><function=NAME><parameter=KEY>value</parameter></function></tool_call>, the form of LiteRT-LM's own
        # models/qwen4, whose two expressions these are: one newline on each side of a value belongs to the form
        call.fence_start, call.fence_end = "<tool_call>", "</tool_call>"
        call.regex_syntax.tool_call_regex = r"(?s)<function=([^>\n]+)>(.*?)</function>"
        call.regex_syntax.argument_regex = r"(?s)<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>"
    else:
        meta.jinja_prompt_template = (HERE / "k2h09.jinja").read_text()
        # one channel for each effort: the runtime looks for the channel's own start text in the prompt, and the prompt of medium
        # and low opens another tag; "thought" is the first, the one that a limit on the thought is held to
        marks = [(c, f"<ifm|{t}>\n", f"</ifm|{t}>") for c, t in (("thought", "think"), ("thought_fast", "think_fast"), ("thought_faster", "think_faster"))]
        added = {t["content"]: t["id"] for t in json.loads((src / "tokenizer.json").read_text())["added_tokens"]}
        stops = [json.loads((src / "config.json").read_text())["eos_token_id"], added["<|ifm|im_end|>"]]
        # Stop at end of text or at the end of a turn.
        assert stops == [1, 64019], stops
        # <ifm|tool_calls>\n<ifm|tool_call>NAME\n<ifm|arg_key>KEY</ifm|arg_key>\n<ifm|arg_value>value</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>
        call.fence_start, call.fence_end = "<ifm|tool_calls>", "</ifm|tool_calls>"
        call.regex_syntax.tool_call_regex = r"(?s)<ifm\|tool_call>\s*([^<\n]+?)\s*((?:<ifm\|arg_key>.*?)?)</ifm\|tool_call>"
        call.regex_syntax.argument_regex = r"(?s)<ifm\|arg_key>(.*?)</ifm\|arg_key>.*?<ifm\|arg_value>(.*?)</ifm\|arg_value>"
    sampler = meta.sampler_params
    sampler.type, sampler.k, sampler.p, sampler.temperature = sampler.TOP_P, *SAMPLING[model]
    for s in stops:
        meta.stop_tokens.add().token_ids.ids.append(s)
    for name, start, end in marks:
        meta.channels.add(channel_name=name, start=start, end=end, is_reasoning_channel=True)
    return meta
