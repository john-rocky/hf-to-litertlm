"""Local checks that do not require the published Inkling checkpoint or template."""
import unittest
from unittest.mock import patch

import numpy as np

from fast import draft_hub, draft_scores, draft_search, inkling_chat, inkling_drafted, metadata, reply_channels
from fast.chat_template import Chat
from fast.errors import Refused
from fast.hf_config import to_config
from fast.template_render import render
from inkling_drafts import draft_settings
from inkling_fixture import settings
from tests.test_draft_search import entry


TEMPLATE = """\
{%- for m in messages -%}
    {%- if m.role == 'assistant' -%}
        {%- if m.reasoning_content -%}
            <|message_model|><|content_thinking|>{{ m.reasoning_content }}<|end_message|>
        {%- endif -%}
        <|message_model|><|content_text|>{{ m.content }}<|end_message|><|content_model_end_sampling|>
    {%- else -%}
        <|message_user|><|content_text|>{{ m.content }}<|end_message|>
    {%- endif -%}
{%- endfor -%}
"""


class Checks(unittest.TestCase):
    def test_search_uses_visits_and_final_norm(self):
        language = to_config(settings())
        raw = draft_settings(language)
        name = "Maker/Inkling-2-Mini"
        card = draft_hub.card(entry(name + "-DFlash2"))
        with (patch.object(draft_hub, "catalogue", return_value={card.name.lower(): card}),
              patch.object(draft_hub.Card, "settings", return_value=raw)):
            _, (choice,) = draft_search.search(name, None, language, None, 4)
            self.assertEqual(choice.reason, "")
            self.assertEqual(choice.kind, "DFlash 2")
            d = inkling_drafted.settings(choice.settings, language)
            self.assertEqual(inkling_drafted.count(language, d, None), 7)
            raw["num_target_layers"] = language.layers
            _, (choice,) = draft_search.search(name, None, language, None, 4)
            self.assertIn("num_target_layers", choice.reason)

    def test_supplied_mask(self):
        language = to_config(settings())
        raw = draft_settings(language)
        expected = raw["dflash_config"].pop("mask_token_id")
        raw["pad_token_id"] = 0
        self.assertRaisesRegex(Refused, "mask_token_id", inkling_drafted.settings, raw, language)
        d = inkling_drafted.settings(raw, language, mask_token=expected)
        self.assertEqual(d.mask, expected)

    def test_multiple_parts(self):
        chat = Chat(TEMPLATE, {})
        self.assertTrue(chat.multipart)
        self.assertEqual(chat.answer_end, inkling_chat.END)
        self.assertEqual(reply_channels.decoded_marks(chat, list), inkling_chat.Parts.default)
        self.assertIsNone(reply_channels.decoded_marks(chat, lambda probes: ["?"]))
        self.assertIn("thoughts and answers appear together", chat.mark_warning)

    def test_one_question_keeps_both_parts(self):
        chat = Chat(TEMPLATE, {}, one_question=True)
        chat.check()
        self.assertEqual(chat.prompt_marks, inkling_chat.Parts.default)
        self.assertEqual(chat.answer_end, inkling_chat.END)
        self.assertFalse(chat.read_again())

    def test_json(self):
        value = {"b": [True, None], "a": "x"}
        body = '{{ value | tojson(sort_keys=true, separators=(",", ":")) }}'
        self.assertEqual(render(body, [], value=value), '{"b": [true, null], "a": "x"}')
        expected = '{"a":"x","b":[true,null]}'
        self.assertEqual(render(TEMPLATE + body, [], value=value), expected)
        self.assertEqual(render(inkling_chat.COMPACT + "{{ compact(value, true) }}", [], value=value), expected)

    def test_output_count(self):
        for output, k in ((124, 124), (None, 128)):
            meta = metadata.LlmMetadata()
            metadata.set_sampling(meta, dict(do_sample=True, top_k=0), [], 128, output=output)
            self.assertEqual(meta.sampler_params.k, k)

    def test_ranked(self):
        x, ids = np.array([3., 1.]), np.array([8, 21])
        distance = draft_scores.ranked_distance
        self.assertEqual(distance(x, x[::-1], (ids, ids[::-1])), 0.)
        self.assertAlmostEqual(distance(x, x, (ids, ids + 1)), 1.)
        self.assertAlmostEqual(distance(x, x, (ids, [8, 7])), 1 / (1 + np.exp(2)))
        self.assertRaisesRegex(Refused, "more than once", distance, x, x, (ids, [8, 8]))
