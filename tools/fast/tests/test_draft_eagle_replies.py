"""A short head whose first row predicts target token 16."""
import numpy as np

from tests.draft_fixture import DraftCase, command, original_at
from tests.test_draft_eagle_files import AUTHOR, BASE
from tests.test_drafter import stored, write_drafter, write_tensors
from tests.test_original import tensors


class Replies(DraftCase):
    def test_matched_pair(self):
        target = tensors("llama")
        target["model.embed_tokens.weight"][:, 0] = 2
        target["lm_head.weight"][:] = 0
        target["lm_head.weight"][16, 0] = 2
        for key, x in target.items():
            if key.startswith("model.layers.") and x.ndim == 2:
                x[:] = 0
        original = original_at(self.work, "language", weights=target)
        old = self.build(original, "old.litertlm", "--bits", 8)
        folder = write_drafter(self.work / "draft", AUTHOR, BASE)
        layer = {k: v.copy() for k, v in stored(folder).items()}
        layer["d2t"][:] = 16
        layer["t2d"] = np.isin(np.arange(BASE.vocab), np.arange(AUTHOR["draft_vocab_size"]) + 16)
        for key in ("fc.weight", "lm_head.weight", "layers.0.self_attn.o_proj.weight", "layers.0.mlp.down_proj.weight"):
            layer[key][:] = 0
        layer["fc.weight"][0, 0] = 1
        layer["lm_head.weight"][0, 0] = 2
        write_tensors(folder / "model.safetensors", layer)

        new, report, done = self.write(old, folder, "--drafts", 5, "--no-gpu")
        replies = self.check_results(report, done, True)
        self.check_runtime_report(replies, True)
        for row in replies["replies"]["on"]:
            self.assertEqual(set(row["text"].split()), {"word13"})
        checked = command(self.work, "test", old, new, "--threads", 1, "--no-gpu")
        self.ended(checked, 0)
        self.assertIn("EAGLE 3", checked.stdout + checked.stderr)
