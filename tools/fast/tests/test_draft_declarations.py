"""Settings must describe the same computation in each spelling."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fast import draft_settings, drafter
from fast.errors import Refused
from tests.test_dflash2 import SMALL
from tests.test_drafter import DFLASH, DSPARK, LANGUAGE, LIBRARY


class Declarations(unittest.TestCase):
    def read(self, raw):
        return drafter.configured(draft_settings.read(raw, LANGUAGE), LANGUAGE)

    def test_scale_and_fields(self):
        for base in (DSPARK, DFLASH, LIBRARY, SMALL):
            self.assertEqual(self.read(base), self.read(base | dict(input_embedding_scale=1.)))
            for name, value in (("input_embedding_scale", 3), ("other_attention_bias", True)):
                with self.subTest(name=name), self.assertRaisesRegex(Refused, name):
                    self.read(base | {name: value})
                inner = LIBRARY["transformer_layer_config"] | {name: value}
                with self.assertRaisesRegex(Refused, name):
                    self.read(LIBRARY | dict(transformer_layer_config=inner))

    def test_names_of_published_checkpoints(self):
        """Settings of the training change nothing. An unknown name gets a sentence, and stops only where it names a part of a layer."""
        harmless = dict(confidence_head_alpha=1., confidence_head_with_markov=True, projector_type="dspark", pretraining_tp=1, num_anchors=512,
                        training_block_size=16, _torchspec_version="0.1.0", bias=False)
        for base in (DSPARK, DFLASH, LIBRARY):
            d = self.read(base)
            self.assertEqual(self.read(base | harmless), d)
            self.assertEqual(list(draft_settings.horizon(base | harmless, d, 1)), [])
            self.assertEqual(self.read(base | dict(release_notes="x")), d)
            message, = draft_settings.horizon(base | dict(release_notes="x"), d, 1)
            self.assertIn("release_notes", message)
            for name in ("full_attention_causal", "extra_norm", "residual_multiplier"):
                with self.subTest(name=name), self.assertRaisesRegex(Refused, name):
                    self.read(base | {name: 2 if name == "residual_multiplier" else True})
        self.assertEqual(self.read(DFLASH | dict(final_logit_softcapping=30.)), self.read(DFLASH))
        with self.assertRaisesRegex(Refused, "softcapping"):
            self.read(DSPARK | dict(final_logit_softcapping=30.))

    def test_duplicate_lists(self):
        for ids in ([0, True], [0, 1.]):
            with self.assertRaisesRegex(Refused, "target_layer_ids"):
                self.read(DSPARK | dict(target_layer_ids=ids, dflash_config=dict(target_layer_ids=[0, 1])))

    def test_rotation(self):
        for key in ("partial_rotary_factor", "rope_theta"):
            with self.assertRaisesRegex(Refused, key):
                self.read(DSPARK | {key: True, "rope_parameters": {key: 1}})

    def test_kind(self):
        for base, field, value in (
            (LIBRARY, "markov_rank", 16), (DSPARK, "model_type", "dflash"),
            (DSPARK, "speculators_model_type", "dflash"), (DFLASH, "markov_head_type", "gated"),
            (DFLASH | {"layer_types": None}, "use_sliding_window", True),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(Refused, field):
                self.read(base | {field: value})
        with self.assertRaisesRegex(Refused, "target_layer_ids"):
            drafter.configured(draft_settings.read(DSPARK | dict(target_layer_ids=[0, 0])), None)

    def test_proposals(self):
        for base, kind in ((LIBRARY, "dflash"), (DSPARK, "dspark"), (SMALL, "dflash2")):
            proposal = dict(speculative_tokens=base["block_size"] - int(kind != "dspark"),
                            proposal_type="greedy", accept_tolerance=0., verifier_accept_k=1)
            spec = dict(algorithm=kind, default_proposal_method="greedy", proposal_methods=[proposal])
            self.assertEqual(self.read(base | dict(speculators_config=spec)), self.read(base))
            for key, value in (("accept_tolerance", 1), ("verifier_accept_k", True),
                               ("proposal_type", "other"), ("speculative_tokens", False), ("unknown", 1)):
                wrong = spec | dict(proposal_methods=[proposal | {key: value}])
                with self.subTest(kind=kind, key=key), self.assertRaisesRegex(Refused, key):
                    self.read(base | dict(speculators_config=wrong))
            with self.assertRaisesRegex(Refused, "algorithm"):
                self.read(base | dict(speculators_config=spec | dict(algorithm="other")))

    def test_revisions(self):
        for parent in (dict(target_model="base@one"), dict(speculators_config=dict(verifier=dict(revision="one")))):
            with self.assertRaisesRegex(Refused, "revision"):
                self.read(DSPARK | parent | dict(target_revision="two"))

    def test_long_span(self):
        for raw in (DSPARK, DFLASH):
            d = self.read(raw)
            self.assertEqual(list(draft_settings.horizon(dict(prediction_tokens=d.most), d, 4)), [])
            message, = draft_settings.horizon(dict(prediction_tokens=99), d, 4)
            self.assertIn("prediction_tokens=99", message)
            self.assertIn("block_size", message)

    def test_look_ahead_settings(self):
        from fast import read_hf
        from tests.test_look_ahead import C

        args, old = SimpleNamespace(drafts=1), SimpleNamespace(sections=[])
        text = dict(model_type="qwen3_5", mtp_num_hidden_layers=1)
        with (patch.object(draft_settings, "load", return_value=text),
              patch.object(read_hf, "read_settings", return_value=(text, None, C))):
            self.assertEqual(draft_settings.preflight(args, None, 6, 4, old)[1].kind, "look_ahead")
            for key, value in (("mtp_num_hidden_layers", 2), ("mtp_num_hidden_layers", True),
                               ("mtp_use_dedicated_embeddings", True), ("mtp_other_norm", True)):
                with patch.dict(text, {key: value}), self.assertRaisesRegex(Refused, key):
                    draft_settings.preflight(args, None, 6, 4, old)
