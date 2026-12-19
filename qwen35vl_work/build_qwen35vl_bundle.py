"""Hand-assemble the Qwen3.5 fast_vlm `.litertlm` bundle (build_northmv_bundle.py
with the checked source template and NO start token on the convert.py route):

  EMBEDDER       : token_ids[1,1] -> [1,1,width]
  PREFILL_DECODE : embeddings + hybrid states -> logits + states
  VISION_ENCODER : image NHWC[1,512,512,3] in [0,1] -> [1,1024,1024]
  VISION_ADAPTER : [1,1024,1024] -> [1,256,width]
  + LlmMetadata  : FastVlm(image 512x512), NO start token (Qwen3.5 no-BOS rule),
                   image rendered <|vision_start|><image_soft_token><|vision_end|>
                   (HF: <|vision_start|><|image_pad|><|vision_end|>; the runtime
                   splits on the literal <image_soft_token> and drops the 256
                   soft tokens there), stop tokens <|endoftext|> AND <|im_end|>.

Width is hidden_size by default and hidden_size + 4 when both exports use QWEN35_MROPE=1.

The decoder section declares prefer_activation_type (DEC_ACT, default fp32):
the gated-delta graphs need fp32 activations on GPU (the text 2B GPU update
shipped as _int8_fp32act for the same reason).

After building, append ExecutorMetadata (scripts/add_executor_metadata.py — it
auto-selects the tflite with kv_cache_* inputs).

A picture that is not square: IMAGE_H / IMAGE_W (each defaults to IMAGE_SIZE)
write FastVlm.image_tensor_height / image_tensor_width apart, for a vision
encoder exported with the same IMG_H / IMG_W (convert_qwen35_vision.py).
VENC_ACT (unset by default = no declaration = the runtime's GPU default, fp32)
declares prefer_activation_type on the VISION_ENCODER section, e.g. fp16.

    DEC=out/qwen35vl-decoder VIS=out/qwen35vl-vision TOK=<tokenizer.json> \
      .venv-092/bin/python qwen35vl_work/build_qwen35vl_bundle.py
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

IMG_RENDER = "<|vision_start|><image_soft_token><|vision_end|>"

THINK = "<think>\n\n</think>\n\n"
U_PRE, U_SUF = "<|im_start|>user\n", "<|im_end|>\n"
M_PRE, M_SUF = "<|im_start|>assistant\n" + THINK, "<|im_end|>\n"
S_PRE, S_SUF = "<|im_start|>system\n", "<|im_end|>\n"

# Same form as the northmv/FastVLM jinja (string and list content both handled;
# roles user/model/system as the runtime names them). No BOS anywhere.
def _turn(pre, suf, body):
  return pre + body + suf


JINJA = (
    "{%- for message in messages -%}"
    "{%- if message.content is string -%}"
    "{%- if message.role == 'user' %}" + U_PRE + "{{ message.content }}" + U_SUF + "{% endif -%}"
    "{%- if message.role == 'model' or message.role == 'assistant' %}" + M_PRE + "{{ message.content }}" + M_SUF + "{% endif -%}"
    "{%- if message.role == 'system' %}" + S_PRE + "{{ message.content }}" + S_SUF + "{% endif -%}"
    "{%- else -%}"
    "{%- if message.role == 'user' %}" + U_PRE +
    "{% elif message.role == 'model' or message.role == 'assistant' %}" + M_PRE +
    "{% elif message.role == 'system' %}" + S_PRE + "{% endif -%}"
    "{%- for item in message.content %}"
    "{%- if item.type == 'text' %}{{ item.text }}"
    "{%- elif item.type == 'image' -%}{{ '" + IMG_RENDER + "' }}"
    "{%- endif -%}{%- endfor -%}"
    "{%- if message.role == 'user' %}" + U_SUF +
    "{% elif message.role == 'model' or message.role == 'assistant' %}" + M_SUF +
    "{% elif message.role == 'system' %}" + S_SUF + "{% endif -%}"
    "{%- endif -%}{%- endfor -%}"
    "{%- if add_generation_prompt %}" + M_PRE + "{% endif -%}"
)


def session_templates(template):
  """Check the basic Session wrappers against complete single-turn prompts."""
  sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
  from chat_template_dual import messages, render_native

  system, user, answer = "SYSTEM_AUDIT", "USER_AUDIT", "ANSWER_AUDIT"
  chat = messages([("user", user)], "parts")
  plain = render_native(template, chat, False)
  prefix, marker, suffix = plain.partition(user)
  single = render_native(template, chat, True)
  model = single.removeprefix(plain)
  # Some ChatML sources (MiMo) end a turn without a newline and write an empty think block on one line.
  turn_end = suffix if suffix in (U_SUF, U_SUF.rstrip("\n")) else U_SUF
  explicit = messages([("system", system)], "parts") + chat
  history = chat + messages([("assistant", answer)], "parts")
  header = M_PRE.removesuffix(THINK)
  inline = header + "<think></think>"
  assistant = re.escape(header) + r"(?:<think>\n\n</think>\n*)?"
  # These forms are accepted only when history carries exactly the generation block.
  strict = model == inline or turn_end != U_SUF
  history_pattern = re.escape(plain) + (re.escape(model) if strict else assistant) + re.escape(answer + turn_end)
  closed = render_native(template, history, False)
  # ... and only when the next turn follows the answer directly.
  followup = "FOLLOWUP_AUDIT"
  joined = not strict or (render_native(template, history + messages([("user", followup)], "parts"), True)
                          == closed + U_PRE + followup + turn_end + model)
  if (not marker or single != plain + model or not prefix.endswith(U_PRE) or suffix != turn_end
      or not (model == inline or re.fullmatch(assistant, model))
      or render_native(template, explicit, True) != S_PRE + system + turn_end + U_PRE + user + turn_end + model
      or not re.fullmatch(history_pattern, closed) or not joined):
    raise ValueError("single-turn template does not match the Session ChatML prefixes and suffixes")
  # A Session has no conditional default system message. Include the source's
  # implicit preamble in its user prefix so a single user query gets it too.
  return {"user": (prefix, suffix), "model": (model, turn_end), "system": (S_PRE, turn_end)}


def find_tflite(d, *keywords):
  cands = [f for f in os.listdir(d) if f.endswith(".tflite")]
  for kw in keywords:
    for f in cands:
      if kw in f.lower():
        return os.path.join(d, f)
  raise FileNotFoundError(f"no tflite matching {keywords} in {d}: {cands}")


def main():
  sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
  from bundle_types import build_bundle, model_type
  import litert_lm_builder as litertlm_builder
  from litert_lm_builder.runtime.proto import llm_metadata_pb2
  from litert_lm_builder.runtime.proto import llm_model_type_pb2

  parser = argparse.ArgumentParser()
  parser.add_argument("--chat-template", type=Path, help="embed this checked source template")
  parser.add_argument("--locked-header", nargs=2, metavar=("UUID", "COMMIT_DATE"),
                      help="pack the hybrid executor metadata and pin the bundle UUID and timestamp")
  args = parser.parse_args()

  DEC = os.environ.get("DEC", "out/qwen35vl-decoder")
  VIS = os.environ.get("VIS", "out/qwen35vl-vision")
  OUT = os.environ.get("OUT_DIR", "out/qwen35vl-bundle")

  IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", "512"))
  IMAGE_H = int(os.environ.get("IMAGE_H", IMAGE_SIZE))
  IMAGE_W = int(os.environ.get("IMAGE_W", IMAGE_SIZE))
  MAX_TOKENS = int(os.environ.get("CACHE", "4096"))

  os.makedirs(OUT, exist_ok=True)
  embedder = find_tflite(DEC, os.environ.get("EMB", "embedder_wi8"))
  prefill_decode = find_tflite(DEC, os.environ.get("DECODE", "prefill_decode_wi8"))
  vision_encoder = os.path.join(VIS, os.environ.get("VENC", "vision_encoder_int8.tflite"))
  vision_adapter = os.path.join(VIS, os.environ.get("VADP", "vision_adapter_int8.tflite"))
  for p in (vision_encoder, vision_adapter):
    assert os.path.exists(p), p
  hf_tok = os.environ.get("TOK")
  assert hf_tok and os.path.exists(hf_tok), f"TOK={hf_tok} (HF tokenizer.json required)"

  # Verify the stop-token ids against the actual tokenizer before baking them.
  from tokenizers import Tokenizer
  tk = Tokenizer.from_file(hf_tok)
  eot_id = tk.token_to_id("<|endoftext|>")
  imend_id = tk.token_to_id("<|im_end|>")
  assert eot_id is not None and imend_id is not None, (eot_id, imend_id)
  for tok in ("<|vision_start|>", "<|vision_end|>"):
    assert tk.token_to_id(tok) is not None, f"missing {tok} in tokenizer"
  print("stop ids:", {"<|endoftext|>": eot_id, "<|im_end|>": imend_id})

  print("embedder:", embedder)
  print("prefill_decode:", prefill_decode)
  print("vision_encoder:", vision_encoder, "vision_adapter:", vision_adapter)

  md = llm_metadata_pb2.LlmMetadata()
  md.max_num_tokens = MAX_TOKENS
  # NO start_token: Qwen3.5 templates begin directly with <|im_start|>.
  if args.chat_template:
    md.jinja_prompt_template = args.chat_template.read_text()
    wrappers = session_templates(md.jinja_prompt_template)
  else:
    md.jinja_prompt_template = JINJA.replace(IMG_RENDER, os.environ.get("IMG_RENDER", IMG_RENDER))
    wrappers = {"user": (U_PRE, U_SUF), "model": (M_PRE, M_SUF), "system": (S_PRE, S_SUF)}
  for role, (prefix, suffix) in wrappers.items():
    wrapper = getattr(md.prompt_templates, role)
    wrapper.prefix, wrapper.suffix = prefix, suffix
  md.llm_model_type.CopyFrom(
      llm_model_type_pb2.LlmModelType(fast_vlm=llm_model_type_pb2.FastVlm()))
  md.llm_model_type.fast_vlm.image_tensor_height = IMAGE_H
  md.llm_model_type.fast_vlm.image_tensor_width = IMAGE_W
  md.stop_tokens.add().token_ids.ids.append(eot_id)
  md.stop_tokens.add().token_ids.ids.append(imend_id)
  md_path = os.path.join(OUT, "llm_metadata.pb")
  with open(md_path, "wb") as f:
    f.write(md.SerializeToString())

  if args.locked_header:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from add_executor_metadata import build_pbtext, read_state_buffers
    from convert import pin_system_metadata
    buffers = read_state_buffers(sys.executable, prefill_decode)
    if not buffers:
      raise ValueError("decoder has no hybrid state inputs")
    executor_path = Path(OUT) / "ExecutorMetadataProto.pbtext"
    executor_path.write_text(build_pbtext(buffers))
    pin_system_metadata(*args.locked_header)

  b = litertlm_builder.LitertLmFileBuilder()
  b.add_system_metadata(litertlm_builder.Metadata(
      key="Authors", value="", dtype=litertlm_builder.DType.STRING))
  b.add_llm_metadata(md_path)
  if args.locked_header:
    b.add_executor_metadata(str(executor_path))
  b.add_hf_tokenizer(hf_tok)
  b.add_tflite_model(embedder, model_type("embedder"))
  # DEC_ACT: the gated-delta decoder needs fp32 activations on GPU (the 8/12
  # text GPU update shipped _int8_fp32act; fp16 paths mis-wire / overflow).
  dec_act = os.environ.get("DEC_ACT", "fp32")
  b.add_tflite_model(prefill_decode, model_type("prefill_decode"),
                     prefer_activation_type=dec_act or None)
  # VENC_ACT: only when set is the declaration passed (the default call is unchanged).
  venc_act = os.environ.get("VENC_ACT", "")
  venc_kw = {"prefer_activation_type": venc_act} if venc_act else {}
  b.add_tflite_model(vision_encoder, model_type("vision_encoder"), **venc_kw)
  b.add_tflite_model(vision_adapter, model_type("vision_adapter"))

  out_path = os.path.join(OUT, os.environ.get("OUT_NAME", "Qwen3.5-2B-VL.litertlm"))
  with open(out_path, "wb") as f:
    build_bundle(b, f)
  print("BUNDLE_DONE", out_path, round(os.path.getsize(out_path) / 1e6, 1), "MB")
  print(json.dumps({"stop": [eot_id, imend_id], "dec_act": dec_act}))


if __name__ == "__main__":
  main()
