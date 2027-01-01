"""Offline loader checks, all but one through the converter's command-line entry point."""
from contextlib import contextmanager
import datetime
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import convert

FILES = ("config.json", "model.safetensors")
ADAPTER = ("adapter_config.json", "adapter_model.safetensors")
SOURCE = "example/tiny"
BASE = "example/base"
SHA = "a" * 40
UNKNOWN = {"model_type": "fiction"}
VIT = {"model_type": "vit"}
INKLING = dict(model_type="inkling2_loop", architectures=["Inkling2LoopForConditionalGeneration"],
               eos_token_id=1, text_config=dict(vocab_size=16, model_max_length=64))
COATL = convert.remote_code.RECIPES["coatl"]
OWN = ("falcon_h1", "granitemoehybrid", "lfm2", "lfm2_moe", "nemotron_h", "qwen3_5",
       "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_5_text", "qwen3_vl", "zamba2")

INFO = [(SOURCE, "info", None)]
CONFIG = [(SOURCE, "config.json", SHA)]
ROOT_READS = INFO + CONFIG
BASE_READS = [(SOURCE, "adapter_config.json", SHA), (BASE, "info", None), (BASE, "config.json", SHA)]
TREE = [(SOURCE, "tree", SHA)]
ACCEPT = ("accepted", 0, None)
FAILED = ("failed", 2, None)
ARG_ERROR = (None, 2, None)
DOWNLOAD = ("started", "download", None)
DEFAULT = "in a checkout see 'From the original model' in tools/fast/README.md for the model types that tools/fast can convert; if it does not take yours, choose a checkpoint with a model_type supported by AutoModelForCausalLM"
CLOSING = ". --task text skips this check"


def refusal(reason):
    return ("refused", 2, reason)


# Expected outcome and ordered reads for an ordinary repo and an adapter.
TASKS = {
    "text": (ACCEPT, ROOT_READS, INFO + BASE_READS),
    "asr": (refusal("asr_unsupported"), ROOT_READS, ROOT_READS),
    "vlm": (refusal("vlm_architecture"), ROOT_READS, ROOT_READS),
    "image-tagger": (refusal("tagger_config"), ROOT_READS, ROOT_READS),
    "forecast": (refusal("forecast_config"), ROOT_READS, ROOT_READS),
    "parler-tts": (refusal("parler_source"), ROOT_READS, ROOT_READS),
    "voice-isolation": (refusal("isolator_source"), [], []),
    "kokoro-tts": (refusal("kokoro_source"), [], []),
    "kokoro-enroll": (refusal("kokoro_source"), [], []),
    "segmentation": (refusal("ben3_source"), [], []),
    "document": (refusal("nemoparse_source"), [], []),
    "multimodal-embed": (refusal("mmembed_source"), [], []),
    "overtone": (refusal("overtone_source"), [], []),
    "image-segmentation": (ACCEPT, ROOT_READS, ROOT_READS + BASE_READS),
    "mrt3-codec": (ACCEPT, ROOT_READS, ROOT_READS + BASE_READS),
    "mrt2-codec": (ACCEPT, ROOT_READS, ROOT_READS + BASE_READS),
}


class Download(Exception):
    pass


class EntryCase(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def run_entry(self, cfg, flags=(), *, cv=convert, files=FILES, tag=None, check=True, source=SOURCE):
        reads = []

        def info(repo, **kw):
            reads.append((repo, "info", kw.get("revision")))
            names = files if repo == source else FILES
            result = SimpleNamespace(sha=SHA, card_data=None, last_modified=datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC),
                                     siblings=[SimpleNamespace(rfilename=f) for f in names])
            if tag is not ...:
                result.pipeline_tag = tag
            return result

        def read(repo, name, revision):
            reads.append((repo, name, revision))
            if name == "adapter_config.json":
                return json.dumps(dict(base_model_name_or_path=BASE))
            return json.dumps(cfg) if cfg is not None else None

        def tree(repo, *, revision, recursive):
            reads.append((repo, "tree", revision))
            return [SimpleNamespace(path=k, blob_id=v) for k, v in COATL.code_blobs.items()]

        def header(repo, name, *, revision):
            reads.append((repo, name, revision))
            return SimpleNamespace(tensors={})

        @contextmanager
        def stream(method, url, *, headers, **kw):
            # An empty safetensors header, read in two ranges by the OCR route.
            span = headers["Range"].removeprefix("bytes=")
            reads.append((source, url.rsplit("/", 1)[-1], span))
            data = {"0-7": (2).to_bytes(8, "little"), "8-9": b"{}"}[span]
            yield httpx.Response(206, headers={"content-range": f"bytes {span}/10"},
                                 content=data, request=httpx.Request(method, url))

        path = self.out / "convert_report.json"
        path.unlink(missing_ok=True)
        args = ["convert.py", source, "--out", str(self.out), *flags]
        if check:
            args.append("--check")
        with (patch("huggingface_hub.HfApi.model_info", side_effect=info),
              patch("huggingface_hub.HfApi.list_repo_tree", side_effect=tree),
              patch("huggingface_hub.HfApi.parse_safetensors_file_metadata", side_effect=header),
              patch.object(httpx.Client, "stream", side_effect=stream),
              patch.object(cv, "hub_text", side_effect=read),
              patch.object(cv, "download_source", side_effect=Download) as download,
              patch.object(cv, "failure_fields", return_value={}),
              patch.object(cv.time, "strftime", return_value="fixed"),
              patch.object(cv, "_REPORT", None), patch.object(sys, "argv", args),
              patch.object(sys, "stdout", io.StringIO()) as stdout,
              patch.object(sys, "stderr", io.StringIO()) as stderr,
              self.assertRaises((SystemExit, Download)) as stop):
            stdout.reconfigure = lambda **kwargs: None
            cv.main()
        report = json.loads(path.read_text()) if path.exists() else {}
        code = getattr(stop.exception, "code", "download")
        outcome = report.get("status"), code, report.get("refusal", {}).get("reason")
        return outcome, reads, download.call_count, report, stdout.getvalue(), stderr.getvalue()


class Entry(EntryCase):
    def expect(self, cfg, outcome=ACCEPT, *, reads=ROOT_READS, skipped=None, unavailable=None,
               error=None, **kw):
        actual, seen, downloads, report, _, stderr = self.run_entry(cfg, **kw)
        self.assertEqual(actual, outcome, stderr)
        self.assertEqual(seen, reads)
        self.assertEqual(downloads, 1 if outcome == DOWNLOAD else 0)
        decisions = report.get("decisions", {})
        expected = {}
        if skipped:
            expected["loader_check_skipped"] = skipped
        if unavailable:
            expected["exporter_lookup_unavailable"] = unavailable
        self.assertEqual({k: decisions[k] for k in ("loader_check_skipped", "exporter_lookup_unavailable")
                          if k in decisions}, expected)
        if error:
            self.assertEqual(stderr.splitlines()[-1], "convert.py: error: " + error)
        return report

    def refused(self, cfg, reason, hint=DEFAULT, **kw):
        result = self.expect(cfg, refusal(reason), **kw)["refusal"]
        self.assertEqual(result["action"], hint + CLOSING)
        return result["detail"]

    def test_explicit_task(self):
        with patch.object(convert, "check_text_loader") as loader:
            for task, (outcome, ordinary, adapter) in TASKS.items():
                for files, reads in ((FILES, ordinary), (ADAPTER, adapter)):
                    with self.subTest(task=task, files=files):
                        self.expect(UNKNOWN, outcome, flags=("--task", task), files=files, reads=reads)
            self.expect(UNKNOWN, refusal("tts_unsupported"), flags=("--task", "tts"), reads=ROOT_READS + CONFIG)
            self.expect(UNKNOWN, refusal("missing_config"), flags=("--task", "tts"), files=ADAPTER, reads=INFO)
            for files, reads in ((FILES, ROOT_READS), (ADAPTER, INFO)):
                ranges = [(SOURCE, files[1], span) for span in ("0-7", "8-9")]
                self.expect(UNKNOWN, refusal("waraqa_reader"), flags=("--task", "ocr-line-reader"),
                            files=files, reads=reads + ranges)
            tagger = dict(model_type="cls_vitdet", architectures=["ViTDetCls"],
                          custom_pipelines={"tagger": {"impl": "tagger_pipeline.TaggerPipeline"}})
            self.expect(tagger, flags=("--task", "image-tagger"))
            loader.assert_not_called()

    def test_special_routes(self):
        with (patch.object(convert, "check_text_loader", wraps=convert.check_text_loader) as loader,
              patch.object(convert, "causal_model_types", return_value={}) as table,
              patch.object(convert, "has_exporter_extension") as extension):
            for mt in OWN:
                with self.subTest(mt=mt):
                    loader.reset_mock()
                    self.expect(dict(model_type=mt))
                    loader.assert_called_once()
                    table.assert_not_called()
                    extension.assert_not_called()
        with patch.object(convert, "check_text_loader") as loader:
            self.expect(VIT, files=ADAPTER, reads=ROOT_READS + BASE_READS)
            self.expect(INKLING, files=(*FILES, "tokenizer.json"))
            self.expect(dict(model_type="whisper"), refusal("asr_no_tokenizer"), reads=ROOT_READS + CONFIG)
            self.expect(dict(model_type="paddleocr_vl"), refusal("paddleocr_vl"))
            index = self.out / "index.json"
            index.write_text(json.dumps({"models": {SOURCE: "ministral3-3b"}}))
            with patch.object(convert, "CURATED_INDEX", index):
                self.expect(UNKNOWN, flags=("--curated",), reads=INFO)
            self.expect(dict(COATL.requires, model_type="coatl"), tag="text-generation", reads=ROOT_READS + TREE)
            loader.assert_not_called()

    def test_prior_stops(self):
        with patch.object(convert, "check_text_loader") as loader:
            self.expect(UNKNOWN, refusal("no_weights"), files=FILES[:1])
            self.expect({}, refusal("no_model_type"), files=("config.json", "sub/a.bin"))
            self.expect(None, FAILED)
            self.expect(dict(UNKNOWN, auto_map={"AutoModel": "x.Y"}), refusal("remote_code"))
            self.expect(dict(UNKNOWN, quantization_config={"bits": 4}), refusal("pre_quantized"))
            self.expect(dict(model_type="zamba2", layers_block_type=["m"]), refusal("preport_serialization"))
            self.expect(dict(model_type="raon1_nano"), refusal("remote_recipe_modality"), reads=ROOT_READS + TREE)
            with patch.object(convert, "PACKAGE", "1"):
                self.expect(dict(model_type="falcon_h1"), refusal("recipe_needs_repo"))
                self.expect(dict(COATL.requires, model_type="coatl"), refusal("recipe_needs_repo"),
                            tag="text-generation", reads=ROOT_READS + TREE)
            self.expect(dict(COATL.requires, model_type="coatl"), refusal("recipe_no_int4"),
                        flags=("--recipe", "int4"), tag="text-generation", reads=ROOT_READS + TREE)
            self.expect(UNKNOWN, refusal("gpu_composites_unsupported"), flags=("--recipe", "gpu"))
            self.expect(UNKNOWN, refusal("image_size"), flags=("--image-size", "512x512"))
            for recipe in ("fp16", "float32"):
                self.expect(UNKNOWN, refusal("unsupported_recipe"), flags=("--recipe", recipe))
            self.expect(UNKNOWN, FAILED, flags=("--curated",), reads=INFO)
            self.expect(UNKNOWN, ("started", 2, None), flags=("--granite-topk", "exact"),
                        error="--granite-topk requires a Granite MoE GPU export")
            for flags, message in [
                (("--finer-int8-lock", "lock"), "--finer-int8-lock requires --task text --recipe int8"),
                (("--recipe", "float16"), "--recipe float16 is available for Magenta RealTime 3"),
                (("--source-check",), "--source-check screens the source model before the 8-question check "
                                      "of a stock text bundle; it does not go with --check"),
                (("--int4", "--recipe", "gpu"), "--int4 and --recipe gpu select different recipes"),
            ]:
                self.expect(UNKNOWN, ARG_ERROR, flags=flags, reads=[], error=message)
            loader.assert_not_called()
        for flags in ((), ("--recipe", "int4")):
            self.refused(UNKNOWN, "unknown_model_type", flags=flags)
            self.refused(UNKNOWN, "unknown_model_type", flags=flags, check=False)
        self.refused({}, "no_model_type", check=False)
        self.refused(VIT, "no_causal_lm", check=False)
        self.expect(dict(model_type="llama"), DOWNLOAD, check=False)

    def test_loader_choices(self):
        from litert_torch.generative.export_hf.model_ext import extension

        self.expect(dict(model_type="gpt2"))
        self.expect(dict(model_type="hunyuan_v1_dense"))
        self.expect(dict(model_type="inkling2_loop_text", text_config=UNKNOWN))
        self.refused(dict(model_type="granite_docling", vision_config={"depth": 1}), "unknown_model_type",
                     reads=ROOT_READS + [(SOURCE, FILES[1], SHA)])
        with patch.object(extension, "get_model_extension", return_value=object()) as lookup:
            self.expect(dict(model_type="llama", architectures=["ForCTC"]), tag="feature-extraction")
            self.refused({}, "no_model_type")
            for cfg in ({"configuration_files": ["config.4.json"]}, dict(UNKNOWN, configuration_files=[]),
                        dict(UNKNOWN, configuration_files=None)):
                self.expect(cfg, skipped="configuration_files")
            for value in (0, 17, True, None):
                self.expect(dict(model_type=value), skipped="model_type is not a string")
            lookup.assert_not_called()
            self.expect(UNKNOWN, tag="image-classification")
            lookup.assert_called_once_with("fiction")
            self.expect(VIT)
            lookup.assert_called_with("vit")
        for lookup in ("get_model_extension", "infer_model_type_from_extensions"):
            for error in (ImportError, OSError, RuntimeError, ValueError):
                with self.subTest(lookup=lookup, error=error), patch.object(extension, lookup, side_effect=error):
                    self.expect(UNKNOWN, unavailable=dict(model_type="fiction", exception=error.__name__))
        with patch.dict(sys.modules, {extension.__name__: None}):
            self.expect(UNKNOWN, unavailable=dict(model_type="fiction", exception="ModuleNotFoundError"))
        for name in ("causal_model_types", "native_model_type"):
            with patch.object(convert, name, side_effect=RuntimeError):
                self.expect(UNKNOWN, skipped="RuntimeError")

    def test_file_listing(self):
        for cfg in ({}, UNKNOWN, VIT):
            self.expect(cfg, files=(*FILES, "model_index.json"), skipped="model_index.json")
        self.refused(UNKNOWN, "unknown_model_type", files=(*FILES, "sub/model_index.json"))

        class Unreadable:
            @property
            def siblings(self):
                raise OSError

        # Earlier dispatch requires a valid listing. Simulate loss of that listing at this check only.
        check = convert.check_text_loader
        for info in (SimpleNamespace(), SimpleNamespace(siblings=None), SimpleNamespace(siblings=[{}]),
                     SimpleNamespace(siblings=[SimpleNamespace(rfilename=None)]), Unreadable()):
            with self.subTest(info=info), patch.object(convert, "check_text_loader",
                                                       side_effect=lambda r, c, _: check(r, c, info)):
                self.expect(UNKNOWN, skipped="file listing unavailable")

    def test_text_extension(self):
        inner = {"model_type": "inkling2_loop_text"}
        for root in (UNKNOWN, VIT, {}, {"model_type": ""}):
            with self.subTest(root=root):
                self.expect(dict(root, text_config=inner))

    def test_metadata_extension(self):
        # Flux2KleinExtension matches this single field for text_to_image.
        metadata = {"_class_name": "Flux2KleinPipeline"}
        self.expect(metadata)
        self.expect(dict(metadata, model_type="", text_config=UNKNOWN))
        self.expect(dict(metadata, **UNKNOWN, text_config=VIT))
        self.expect({}, source="org/Kokoro", reads=[("org/Kokoro", "info", None), ("org/Kokoro", "config.json", SHA)])

    def test_metadata_lookup_error(self):
        from litert_torch.generative.export_hf.model_ext import extension

        cfg = dict(UNKNOWN, text_config=VIT)
        with patch.object(extension, "infer_model_type_from_extensions",
                          side_effect=[None, None, None, RuntimeError]) as infer:
            self.expect(cfg, unavailable=dict(model_type="fiction", exception="RuntimeError"))
        calls = infer.call_args_list
        self.assertEqual([c.kwargs["task"] for c in calls], [None, "text_to_image", "text_to_speech", "any_to_any"])
        for c in calls:
            self.assertEqual(c.args, (SOURCE,))
            self.assertEqual(c.kwargs["config_dict"], cfg)
        self.assertEqual(len({id(c.kwargs["config_dict"]) for c in calls}), 4)

    def test_no_model_type(self):
        missing = "config.json has no model_type"
        empty = "config.json has an empty model_type"
        timm = ". Its pretrained_cfg identifies a timm image model (timm_wrapper)"
        for cfg, detail in [({}, missing), ({"pretrained_cfg": {}}, missing + timm),
                            ({"model_type": ""}, empty), ({"model_type": "", "pretrained_cfg": {}}, empty)]:
            self.assertEqual(self.refused(cfg, "no_model_type"), detail)

    def test_unknown_model_type(self):
        tts = "see README.md for the speech synthesis models that this converter takes"
        encoder = "for supported text encoders run python scripts/convert_encoder.py <repo> --out <dir> in a checkout"
        hints = {
            "automatic-speech-recognition": "see README.md for the speech recognition models that this converter takes",
            "text-to-speech": tts, "text-to-audio": tts,
            "feature-extraction": encoder, "sentence-similarity": encoder,
            "time-series-forecasting": "choose amazon/chronos-3-base or amazon/chronos-3-large, the two checkpoints that --task forecast converts",
            "image-classification": "choose pixai-labs/pixai-tagger-v1.0, the checkpoint that --task image-tagger converts",
        }
        detail = "installed Transformers does not recognize model_type 'fiction'"
        for tag, hint in hints.items():
            with self.subTest(tag=tag):
                self.assertEqual(self.refused(UNKNOWN, "unknown_model_type", hint, tag=tag),
                                 detail + f" (Hub task is {tag})")
        for tag in (None, "text-generation", [], ...):
            self.assertEqual(self.refused(UNKNOWN, "unknown_model_type", tag=tag), detail)

    def test_no_causal_lm(self):
        for cfg in (VIT, dict(VIT, auto_map={"AutoConfig": "x.Y"})):
            self.assertEqual(self.refused(cfg, "no_causal_lm"),
                             "Transformers has no AutoModelForCausalLM for model_type 'vit'")
        cfg = dict(model_type="mistral3", text_config=dict(model_type="ministral3"))
        self.refused(cfg, "no_causal_lm", "in a checkout run python scripts/extract_ministral3_text.py <snapshot> <out>, "
                     "then export <out> as REPRODUCE.md shows for ministral3-3b")
        with patch.object(convert, "curated_key", return_value="ministral3-3b"):
            self.refused(cfg, "no_causal_lm",
                         "use --curated in a checkout for the indexed recipe (converts the language decoder only)")

    def test_quiet_first_lookup(self):
        # A new process, because Transformers prints its [ERROR] lines only on the first import.
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import convert; "
                "print(convert.has_exporter_extension('example/tiny', {'model_type': 'fiction'}))")
        run = subprocess.run([sys.executable, "-c", code, str(ROOT / "scripts")], capture_output=True, text=True)
        self.assertEqual((run.returncode, run.stdout), (0, "False\n"), run.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
