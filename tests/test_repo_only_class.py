"""A class that only the repo's modeling file holds is not converted as the model_type's own class."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert


class RepoOnlyClass(unittest.TestCase):
    def test_which_configs_need_the_repo_code(self):
        bitnet = dict(model_type="llama", architectures=["BitnetForCausalLM"])
        llama = dict(model_type="llama", architectures=["LlamaForCausalLM"])
        code = ["config.json", "modeling_bitnet.py"]
        for cfg, files, want in (
                (bitnet, code, "BitnetForCausalLM"),
                (bitnet, ["config.json", "example.py"], None),  # a renamed class with no code beside it
                (dict(bitnet, auto_map={"AutoModelForCausalLM": "modeling_bitnet.X"}), code, None),
                (bitnet, ["src/modeling_bit-net.py"], "BitnetForCausalLM"),
                (dict(llama, architectures=["logging"]), code, "logging"),  # a transformers module, not a class
                (dict(llama, architectures=[None]), code, None), (dict(llama, architectures=1), code, None),
                (dict(llama, architectures=["", "BitnetForCausalLM"]), code, "BitnetForCausalLM"),
                (dict(llama, architectures=["LlamaForCausalLM", "LegacyLlamaForCausalLM"]), code, None),
                (llama, code, None), (dict(model_type="llama"), code, None)):
            with self.subTest(cfg=cfg, files=files):
                self.assertEqual(convert.repo_only_class(cfg, files), want)


if __name__ == "__main__":
    unittest.main()
