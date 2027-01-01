from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fast.check_agreement import next_scores
from fast.inkling_reference import original_decoder
from fast.plain_decoder import Decoder
from fast.read_hf import read_model
from inkling_fixture import checkpoint, quantized_checkpoint
from test_original import Folder

TOKENS = [10, 0, 7, 33, 6, 9, 2, 24, 55, 37, 8, 41]


class Reference(Folder):
    def setUp(self):
        super().setUp()
        checkpoint(self.folder)
        self.model = read_model(self.folder)

    def test_pieces(self):
        full = next_scores(self.model, TOKENS, 2)
        with ThreadPoolExecutor(2) as pool:
            d = original_decoder(self.model, pool)
            by_token = np.concatenate([d.run([token]) for token in TOKENS])
            self.assertEqual(len(d.cache), 16 * 6)
            self.assertEqual(Decoder(self.model, pool).replies([TOKENS], [1], []), [([int(full[-1].argmax())], True)])
        np.testing.assert_allclose(full, by_token, atol=1e-5, rtol=0)
        np.testing.assert_allclose(full[-1, :4], [-.40472022, .77663165, -.84628713, -.22904196], atol=1e-5, rtol=0)

    def test_published_expert_formats(self):
        quantized_checkpoint(self.folder)
        scores = next_scores(read_model(self.folder), TOKENS, 2)
        np.testing.assert_allclose(scores[0, :4], [.19665349, 1.34520805, -.46973872, -.31206921], atol=1e-5, rtol=0)
        np.testing.assert_allclose(scores[-1, :4], [-.09155015, -.08159006, -.58677226, -.28698266], atol=1e-5, rtol=0)
