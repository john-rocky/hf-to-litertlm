"""Layer-specific rotary tables and reply forms."""
from unittest.mock import patch

from test_kimi_reply import NEW
from test_nemotron import proof
from test_original import Folder, run_model, write_original

from fast import decoder, forms, read_hf
from fast.check_file import File
from fast.check_model import AgainstTheOriginal
from fast.errors import Refused
from fast.prove import LIMIT


class Limits(Folder):
    def test_close_bases(self):
        write_original(self.folder, "olmo3", rope_theta=500000.1, rope_scaling=None)
        c = read_hf.read_settings(self.folder, 256)[2]
        self.assertEqual(c.frequency_layers, (1, 3))
        with patch.object(decoder, "close_rotations", return_value=False), self.assertRaisesRegex(Refused, "one row of frequencies"):
            proof(c)
        self.assertEqual(decoder.stretched_layers(c), {1, 3})
        self.assertLess(proof(c), LIMIT)
        path = self.folder / "two.litertlm"
        code, told = run_model(self.folder, path, "--threads", 1, "--bits", 8, "--context", 256, "--prompt-lengths", 16)
        self.assertEqual(code, 0, told)
        logits, control = AgainstTheOriginal(File(path), read_hf.read_model(self.folder, 256), 1).run()
        self.assertTrue(logits.passed, logits.sentence)
        self.assertTrue(control.passed, control.sentence)

    def test_reply_forms_without_linear_attention(self):
        write_original(self.folder, "llama")
        c = read_hf.read_settings(self.folder, 256)[2]
        for switches in [NEW, *((name,) for name in NEW)]:
            with self.subTest(switches=switches), self.assertRaises(forms.LedgerError):
                forms.choose(c, "llama", 4, switches=switches)
