"""Reply switches also work with separate filters and expert projections."""
import numpy as np

from test_bailing import public
from test_kimi import Calls
from test_kimi_reply import NEW
from test_original import write_original


class Joined(Calls):
    def test_four(self):
        self.compare(self.packed(*NEW))


class Separate(Joined):
    def setUp(self):
        super().setUp()
        with np.load(self.folder / "original.npz") as arrays:
            weights = dict(public(arrays))
        write_original(self.folder, "bailing_hybrid", weights, pad_token_id=1,
                       architectures=["BailingMoeV3ForCausalLM"], no_kda_lora=True, rope_interleave=True)

    def test_split(self):
        self.compare(self.packed(NEW[0]))

    def test_direct(self):
        self.compare(self.packed(NEW[1]))

    def test_rms(self):
        self.compare(self.packed(NEW[2]))

    def test_reuse(self):
        self.compare(self.packed(NEW[3]))
