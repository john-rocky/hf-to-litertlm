"""Execute the Granite pack hook using the launcher's actual payload."""
import io
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import textwrap
import unittest
import zipfile


class ConverterPayload(unittest.TestCase):
    def test_offline_startup_outside_checkout(self):
        root = Path(__file__).resolve().parents[1]
        payload, _ = runpy.run_path(str(root / "pypi/build.py"))["payload_zip"]()
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                archive.extractall(tmp)
            env = dict(os.environ, HF_TO_LITERTLM_PACKAGE="test", HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", UV_OFFLINE="1", HF_HOME=str(Path(tmp) / "hf"))
            help_text = subprocess.check_output(
                [sys.executable, "-I", "scripts/convert.py", "--help"], cwd=tmp, env=env, text=True)
            self.assertIn("--recipe", help_text)
            for pattern in ("scripts/*_route.py", "pleias_ocr_work/*.py", "pleias_ocr_work/source.json",
                            "tts/*.py", "tts/uv.lock", "tts/pyproject.toml", "qwen3tts_work/qtok12/*.py",
                            "scripts/quantizer_compat.py"):
                for source in root.glob(pattern):
                    self.assertTrue((Path(tmp) / source.relative_to(root)).is_file(), source)


class GranitePayload(unittest.TestCase):
    def test_pack_decoder_outside_checkout(self):
        builder = Path(__file__).resolve().parents[1] / "pypi/build.py"
        payload, _ = runpy.run_path(str(builder))["payload_zip"]()
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                archive.extractall(tmp)
            program = textwrap.dedent("""
                import json
                from pathlib import Path
                import sys
                sys.path.insert(0, str(Path('scripts').resolve()))
                from granite_docling_route import FIXTURES
                from granite_gpu import granite_gpu_export
                from litert_lm_builder import LitertLmFileBuilder

                import torch
                import litert_torch
                from tfl_ops import tfl_topk_v2

                assert FIXTURES == Path("docling_v2_work/fixtures").resolve()
                assert (FIXTURES.parent / "LICENSE").is_file()
                assert "1188de9c73d1944d15bbd03ea8691fffe9d1ac09" in (FIXTURES.parent / "ATTRIBUTION.md").read_text()
                prompts = json.loads((FIXTURES / "prompts.json").read_text())
                assert set(prompts) == {"paragraph.png", "table.png", "list.png", "formula.png"}
                assert all((FIXTURES / name).is_file() for name in prompts)

                class Router(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.projection = torch.nn.Linear(16, 16, bias=False)

                    def forward(self, x):
                        return tfl_topk_v2(self.projection(x), 4)

                sample = {"x": torch.ones(1, 16)}
                litert_torch.signature("decode", Router().eval(), sample_kwargs=sample).convert().export("decoder.tflite")
                with granite_gpu_export():
                    LitertLmFileBuilder().add_tflite_model('decoder.tflite', "prefill_decode")
                assert not Path('decoder.routed.tflite').exists()
                with granite_gpu_export(exact_topk=True):
                    LitertLmFileBuilder().add_tflite_model('decoder.tflite', "prefill_decode")
                assert Path('decoder.routed.tflite').stat().st_size > 0
            """)
            subprocess.run([sys.executable, "-I", "-c", program], cwd=tmp, check=True)
