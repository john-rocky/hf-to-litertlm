"""Exercise convert.py's entry gate with local metadata and no weights or exporter.

    python3 scripts/test_curated_route.py
"""
import datetime
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

import convert

MODEL = "Nanbeige/Nanbeige4.2-3B"
SHA = "b82e54bd609793562a75cbf9337970a93369eab5"
CONFIG = {"model_type": "nanbeige", "auto_map": {
    "AutoConfig": "configuration_nanbeige.NanbeigeConfig",
    "AutoModel": "modeling_nanbeige.NanbeigeModel",
    "AutoModelForCausalLM": "modeling_nanbeige.NanbeigeForCausalLM",
}}


class CuratedRoute(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.out = self.work / "caller output"

    def run_cli(self, model, cfg, *flags):
        info = SimpleNamespace(sha=SHA, last_modified=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
                               siblings=[SimpleNamespace(rfilename=name) for name in
                                         ("model.safetensors", "config.json", "modeling_nanbeige.py")])
        api = Mock()
        api.model_info.return_value = info
        hub = SimpleNamespace(HfApi=lambda: api)
        errors = SimpleNamespace(GatedRepoError=OSError, HfHubHTTPError=OSError,
                                 RepositoryNotFoundError=OSError, RevisionNotFoundError=OSError)
        args = ["convert.py", model, "--revision", SHA, "--recipe", "int4", "--out", str(self.out), *flags]
        with (patch.dict(sys.modules, {"huggingface_hub": hub, "huggingface_hub.utils": errors}),
              patch.object(convert, "hub_text", return_value=json.dumps(cfg)),
              patch.object(convert, "native_model_type", side_effect=lambda t: t == "qwen3"),
              patch.object(sys, "argv", args)):
            try:
                convert.main()
            except SystemExit as e:
                code = e.code
            else:
                code = 0
        api.model_info.assert_called_once_with(model, revision=SHA, files_metadata=False)
        return code, json.loads((self.out / "convert_report.json").read_text())

    def test_entry_gate(self):
        with patch.object(convert, "download_source", side_effect=AssertionError("unexpected weight download")):
            code, r = self.run_cli(MODEL, CONFIG, "--check")
            self.assertEqual((code, r["status"], r["decisions"]["recipe"]), (0, "accepted", "nanbeige4.2-3b"))
            self.assertIn("remote_code", r["decisions"]["recipe_reason"])
            print(f"ROUTE {MODEL} -> {r['decisions']['recipe']} in --out (exit {code})")

            code, r = self.run_cli("example/unlisted", CONFIG, "--check")
            self.assertEqual((code, r["status"], r["refusal"]["reason"]), (2, "refused", "remote_code"))
            self.assertEqual(r["refusal"]["action"],
                             "not converted: remote-code architectures are out of scope for the stock exporter")
            self.assertEqual(r["failure"]["line"],
                             "FAIL gate: remote_code: config.json declares auto_map "
                             "(['AutoConfig', 'AutoModel', 'AutoModelForCausalLM']) and model_type 'nanbeige' "
                             "is not in transformers — the architecture lives in repo code -> next: "
                             + r["refusal"]["action"])
            print(f"ROUTE example/unlisted -> {r['refusal']['reason']} refusal (exit {code})")

            code, r = self.run_cli("Qwen/Qwen3-1.7B", {"model_type": "qwen3"}, "--check")
            self.assertEqual((code, r["status"], r["decisions"]["lock"]), (0, "accepted", True))
            self.assertNotIn("recipe_reason", r["decisions"])
            print(f"ROUTE Qwen/Qwen3-1.7B -> generic (exit {code})")

    def test_recipe_output(self):
        # The real shell recipe calls this stand-in where it would load the exporter.
        snapshot = self.work / "fixture"
        snapshot.mkdir()
        (snapshot / "config.json").write_text(json.dumps(CONFIG))
        stub = self.work / "fake exporter"
        stub.write_text("""#!/bin/bash
set -eu
[[ "$1" == scripts/convert_nanbeige42.py && "$2" -ef "$FIXTURE" ]]
[[ "$3" == out/nanbeige4.2-3b && "$4" == templates/chatml_think.jinja && -f "$4" ]]
[[ "$5" == BOCTAV4 && "$CACHE/$EXTERNALIZE_EMBEDDER/$FORCE_SPM/$PYTHONHASHSEED" == 4096/1/1/0 ]]
mkdir -p "$3"
printf fixture > "$3/model.litertlm"
""")
        stub.chmod(0o755)
        with (patch.object(convert, "download_source", return_value=(snapshot, set())) as fetch,
              patch.object(sys, "executable", str(stub)),
              patch.dict(convert.os.environ, {"FIXTURE": str(snapshot)})):
            code, r = self.run_cli(MODEL, CONFIG, "--no-gate")
        fetch.assert_called_once_with(ANY, MODEL, SHA,
                                      ["config.json", "model.safetensors", "modeling_nanbeige.py"])
        self.assertEqual((code, r["status"]), (0, "built"))
        bundle = Path(r["bundle"])
        self.assertEqual((bundle.parent, bundle.read_bytes()), (self.out, b"fixture"))
        print(f"STUB {bundle.name} and convert_report.json in --out, {r['bundle_bytes']} fixture bytes")


if __name__ == "__main__":
    unittest.main()
