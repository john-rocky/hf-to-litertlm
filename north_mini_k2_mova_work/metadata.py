"""metadata.py: the container around a finished weight region (litert_lm_builder 0.21.0), and the LlmMetadata of the two models."""
import io
import os
import sys

import litert_lm_builder as lb
from litert_lm_builder import litertlm_core
from litert_lm_builder import litertlm_header_schema_py_generated as H
from litert_lm_builder.runtime.proto import llm_metadata_pb2, sampler_params_pb2

H.VDataCreator = H.VdataCreator  # the generated reader calls it by a name it does not define (litert-lm-builder 0.21.0)
HERE = os.path.dirname(os.path.abspath(__file__))


# Older releases refused small test files of both models on a Linux CPU. K2: 0.19.0 has no silu in the moe op, 0.20.1 takes no float16 expert scales. North Mini: 0.19.0, 0.19.2 and 0.20.1 stop at
# {% break %} in the author's template.
MIN_RUNTIME = {"k2": "0.21.0", "nm": "0.21.0"}
# Both authors recommend temperature 1.0 and top-p 0.95 in their README.md. Neither names a top-k; these two are our choice.
TOP_K = {"k2": 50, "nm": 64}


def llm_metadata(model, cache):
    """K2: markers and stop ids of the author's template and generation_config.json (the same fields as in litert-community/K2-Horizon-7B's metadata, plus tools)."""
    m = llm_metadata_pb2.LlmMetadata()
    m.max_num_tokens = cache
    m.llm_model_type.generic_model.SetInParent()
    m.jinja_prompt_template = open(os.path.join(HERE, "template", model + ".jinja")).read()
    m.supports_thinking = True
    m.supports_function_calling = True
    m.min_runtime_version = MIN_RUNTIME[model]
    s = m.sampler_params
    s.type, s.k, s.p, s.temperature = sampler_params_pb2.SamplerParameters.TOP_P, TOP_K[model], 0.95, 1.0
    ch = m.channels.add()
    ch.channel_name = "thought"
    if model == "k2":
        stops, ch.start, ch.end = (1, 250019), "<ifm|think>\n", "</ifm|think>"
        # Effort medium; the runtime tells an open channel by its name, so it needs its own. Effort low ("faster") has none: a channel ends at one fixed mark, and at low the model
        # sometimes closes its thought with the mark of another effort. There the thought comes in the text; in a past answer the template puts it back between its marks.
        for name in ("fast",):
            c = m.channels.add()
            c.channel_name, c.start, c.end, c.is_reasoning_channel = "thought_" + name, "<ifm|think_" + name + ">\n", "</ifm|think_" + name + ">", True
        # <ifm|tool_calls>\n<ifm|tool_call>f\n<ifm|arg_key>k</ifm|arg_key>\n<ifm|arg_value>v</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>, the author's default format; xml_typed is read too
        t = m.tool_call_config
        t.fence_start, t.fence_end = "<ifm|tool_calls>", "</ifm|tool_calls>"
        t.regex_syntax.tool_call_regex = r"(?s)<ifm\|tool_call>\s*([^<\n]+?)\s*((?:<ifm\|arg_key>.*?)?)</ifm\|tool_call>"
        t.regex_syntax.argument_regex = r"(?s)<ifm\|arg_key>(.*?)</ifm\|arg_key>.*?<ifm\|arg_value>(.*?)</ifm\|arg_value>"
    else:
        stops, ch.start, ch.end = (255001,), "<|START_THINKING|>", "<|END_THINKING|>"
        m.text_content_config.start, m.text_content_config.end = "<|START_TEXT|>", "<|END_TEXT|>"
        # A call is <|START_ACTION|>[ {"tool_call_id": "0", "tool_name": "f", "parameters": {...}}, ... ]<|END_ACTION|>; without argument_regex the runtime reads the second group as JSON.
        t = m.tool_call_config
        t.fence_start, t.fence_end = "<|START_ACTION|>", "<|END_ACTION|>"
        t.regex_syntax.tool_call_regex = r'(?s)"tool_name":\s*"([^"]+)",\s*"parameters":\s*(\{.*?\})\s*\}\s*(?:,\s*\{\s*"tool_call_id"|\]\s*$)'
    ch.is_reasoning_channel = True
    for i in stops:
        m.stop_tokens.add().token_ids.ids.append(i)
    return m


def sections(model, repo, cache, work):
    p = os.path.join(work, "llm_metadata.pb")
    open(p, "wb").write(llm_metadata(model, cache).SerializeToString())
    d = os.path.join(work, "dummy.tflite")
    open(d, "wb").write(b"\0" * 64)
    return {"pb": p, "tok": repo.path("tokenizer.json"), "dummy": d}


def _builder(front, act, writer=None):
    b = lb.LitertLmFileBuilder()
    b.add_llm_metadata(front["pb"])
    b.add_hf_tokenizer(front["tok"])
    b.add_tflite_model(front["dummy"], "prefill_decode", prefer_activation_type=None if act == "none" else act)
    if writer:
        b._sections[-1].data_writer = writer
    return b


def _table(stream):
    """[(type name, begin, end, {key: value})] of a container's header."""
    stream.seek(0)
    head = stream.read(32)
    assert head[:8] == b"LITERTLM", head[:8]
    end = int.from_bytes(head[24:32], "little")
    stream.seek(litertlm_core.HEADER_BEGIN_BYTE_OFFSET)
    raw = stream.read(end - litertlm_core.HEADER_BEGIN_BYTE_OFFSET)
    m = H.LiteRTLMMetaDataT.InitFromObj(H.LiteRTLMMetaData.GetRootAs(raw, 0))
    names = {v: k for k, v in vars(H.AnySectionDataType).items() if isinstance(v, int)}
    s = lambda v: v.decode() if isinstance(v, bytes) else v
    return [(names[o.dataType], o.beginOffset, o.endOffset, {s(i.key): s(getattr(i.value, "value", None)) for i in o.items or []})
            for o in m.sectionMetadata.objects]


def model_section_offset(front, act):
    f = io.BytesIO()
    _builder(front, act).build(f, weights_in_model_graph=True)
    return [t for t in _table(f) if t[0] == "TFLiteModel"][0][1]


def write_container(front, path, sec, flatbuffer, size, act):
    """path already holds the weight region; the header, the small sections and the flatbuffer are written around it."""
    def writer(stream):
        assert stream.tell() == sec, (stream.tell(), sec)
        stream.write(flatbuffer)
        stream.seek(sec + size)
    before = os.path.getsize(path)
    with open(path, "r+b") as f:
        _builder(front, act, writer).build(f, weights_in_model_graph=True)
    assert os.path.getsize(path) == before == sec + size


def read_sections(path):
    with open(path, "rb") as f:
        return [{"type": t, "begin": b, "end": e, "bytes": e - b, **items} for t, b, e, items in _table(f)]


if __name__ == "__main__":
    for r in read_sections(sys.argv[1]):
        print(r)
