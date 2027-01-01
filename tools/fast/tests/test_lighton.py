"""LightOnOCR: the encoder of Mistral's models in front of a Qwen 3 decoder, with other names and the picture's word as plain text in the template."""
import json
from unittest.mock import patch

from fast import picture_chat
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.container import Container
from fast.errors import Refused
from fast import metadata
from fast.template_render import parts, render
from tests.picture_model import PROCESSOR, checkpoint, save
from tests.test_original import Folder, run_model
from tests.test_pictures import png, split_words

WORDS = dict(image_token="<|image_pad|>", image_break_token="<|vision_pad|>", image_end_token="<|vision_end|>")
TEMPLATE = """{% set image_count = namespace(value=0) %}
{% for message in messages %}
{% if loop.first and message['role'] != 'system' %}
[INST]system[/INST]
{% endif %}
[INST]{{ message['role'] }}
{% if message['content'] is string %}
{{ message['content'] }}[/INST]
{% else %}
{% for content in message['content'] %}
{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}
{% set image_count.value = image_count.value + 1 %}
{% if add_vision_id %}
Picture {{ image_count.value }}:
{% endif -%}
<|image_pad|>
{%- elif 'text' in content %}
{{ content['text'] }}
{% endif %}
{% endfor %}
[/INST]
{% endif %}
{% endfor %}
{% if add_generation_prompt %}
[INST]assistant
{% endif %}"""


def lighton(folder, language="language_model.model.", **changes):
    """The small model of Mistral's kind under the names of this one. Its authors have used two names for the decoder."""
    config, data = checkpoint(folder, "qwen3", processor=PROCESSOR | WORDS, template=TEMPLATE, static=False)
    config["text_config"]["use_qk_norm"] = True
    config = config | dict(architectures=["LightOnOCRForConditionalGeneration"], image_token_id=config["image_token_index"]) | changes
    del config["image_token_index"]
    (folder / "config.json").write_text(json.dumps(config))
    renamed = {}
    for name, value in data.items():
        for old, new in {"language_model.model.": language, "vision_tower.": "model.vision_encoder.", "multi_modal_projector.": "model.vision_projection."}.items():
            if name.startswith(old):
                name = new + name.removeprefix(old)
                break
        renamed[name] = value
    save(folder, renamed)
    return config, renamed


class Written(Folder):
    def convert(self, *options):
        dest = self.folder / "result.litertlm"
        status, said = run_model(self.folder, dest, "--pictures", "--bits", 8, "--threads", 1, "--context", 256, "--picture-cells", 12, *options)
        self.assertEqual(status, 0, said)
        check = compare_with_original(File(dest), self.folder, 1)
        self.assertTrue(check.passed, check.sentence)
        return dest

    def test_both_names_and_the_runtime(self):
        import litert_lm as lm

        sums = []
        for language in ("language_model.model.", "model.language_model."):
            lighton(self.folder, language)
            dest = self.convert()
            sums.append([s.items["sha256"] for s in Container(dest).sections if s.kind in ("TFLiteModel", "TFLiteWeights")])
            if len(sums) == 1:
                row = png(self.folder / "row.png", 100, 30)
                cpu = lm.Backend.CPU(thread_count=1)
                with lm.Engine(str(dest), backend=cpu, vision_backend=cpu, max_num_images=2, cache_dir=str(self.folder)) as engine:
                    split_words(self, engine, row)
                    for content, text in (([row], ""), ([row, dict(type="text", text="Read <|image_pad|>")], "Read < |image_pad|>\n")):
                        with engine.create_conversation() as talk:
                            message = dict(role="user", content=content)
                            prompt = talk.render_message_to_string(message)
                            self.assertEqual(prompt, f"[INST]system[/INST]\n[INST]user\n<|image_pad|>{text}[/INST]\n[INST]assistant\n")
                            talk.send_message(message, max_output_tokens=1)
            dest.unlink()
        self.assertEqual(*sums)

    def test_norm_weights_decide(self):
        from fast import read_hf

        for enabled in (True, False):
            for flag in (True, False):
                config, weights = lighton(self.folder)
                config["text_config"]["use_qk_norm"] = flag
                (self.folder / "config.json").write_text(json.dumps(config))
                if not enabled:
                    save(self.folder, {k: v for k, v in weights.items() if not k.endswith(("q_norm.weight", "k_norm.weight"))})
                model = read_hf.read_model(self.folder)
                self.assertEqual(model.config.qk_norm, "before" if enabled else "none")
                self.assertEqual(sum("use_qk_norm" in line for line in model.notes), int(enabled != flag))
                if enabled != flag:
                    path = self.folder / f"norm-{flag}.litertlm"
                    code, said = run_model(self.folder, path, "--pictures", "--bits", 8, "--threads", 1, "--context", 256, "--picture-cells", 12)
                    self.assertEqual(code, 0, said)
                    self.assertEqual(said.count("use_qk_norm"), 1)
                    self.assertTrue(compare_with_original(File(path), self.folder, 1).passed)

    def test_plain_qwen_norms(self):
        from fast.read_hf import read_model
        from tests.test_original import tensors, write_original

        weights = tensors("qwen3")
        write_original(self.folder, "qwen3", weights, use_qk_norm=False)
        model = read_model(self.folder)
        self.assertEqual(model.config.qk_norm, "before")
        self.assertIn("use_qk_norm=false", model.notes[0])
        del weights["model.layers.0.self_attn.k_norm.weight"]
        write_original(self.folder, "qwen3", weights, use_qk_norm=False)
        with self.assertRaisesRegex(Refused, "k_norm.weight"):
            read_model(self.folder)

    def test_text_alone(self):
        lighton(self.folder)
        dest = self.folder / "text.litertlm"
        self.assertEqual(run_model(self.folder, dest, "--bits", 8, "--threads", 1, "--context", 256)[0], 0)
        self.assertFalse(any("vision" in s.model_type for s in Container(dest).sections))
        self.assertTrue(compare_with_original(File(dest), self.folder, 1).passed)

    def test_refusals(self):
        dest = self.folder / "refused.litertlm"

        def refused(reason, change=lambda data: data, **settings):
            _, data = lighton(self.folder, **settings)
            save(self.folder, change(data))
            before = set(self.folder.iterdir())
            with self.assertRaisesRegex(Refused, reason):
                run_model(self.folder, dest, "--pictures", "--bits", 8, "--threads", 1, "--context", 256, "--picture-cells", 12)
            self.assertEqual(set(self.folder.iterdir()), before)

        refused("lacks multi_modal_projector.norm", lambda data: {k: x for k, x in data.items() if not k.endswith("vision_projection.norm.weight")})
        refused("twice", lambda data: data | {"vision_tower.ln_pre.weight": data["model.vision_encoder.ln_pre.weight"]})
        refused("image_token_index", image_token_id="5")
        refused("use_qk_norm", text_config=lighton(self.folder)[0]["text_config"] | dict(use_qk_norm="false"))
        refused("cannot use llama", text_config=dict(model_type="llama"))
        refused("cannot use qwen3 as", architectures=["Mistral3ForConditionalGeneration"])


class Chats(Folder):
    def chat(self, word, template):
        """A template that writes the word inside a longer string."""
        config, _ = checkpoint(self.folder, processor=PROCESSOR | dict(image_token=word), template=template)
        from fast import pictures, pixtral, read_hf

        media, c = pictures.Pictures(self.folder), read_hf.read_settings(self.folder)[2]
        media.config = pixtral.settings(self.folder, c, 12, 8)
        return metadata.describe(self.folder, c, media=media)[2]

    def test_word_inside_a_string(self):
        from tests.picture_model import TEMPLATE as OTHER

        template = OTHER.replace("'[CELL]'", "'[LINE]<|image_pad|>[LAST]'")
        chat = self.chat("<|image_pad|>", template)
        message = dict(role="user", content=[dict(type="image"), dict(type="text", text="<|image_pad|>")])
        self.assertEqual(render(chat.template, parts([message]), add_generation_prompt=True), "[INST][LINE]<|image_pad|>[LAST]< |image_pad|>[/INST]")
        with patch.object(picture_chat, "LONGER", "(x)(y)(?!)(z)%s"), self.assertRaisesRegex(Refused, "wrong prompt"):
            self.chat("<|image_pad|>", template)
