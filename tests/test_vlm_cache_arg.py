"""--cache: the Qwen3.5 image-text route's KV-cache length."""
import argparse
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert
import verify_lock
import vlm_route


class CacheLength(unittest.TestCase):
    def test_powers_of_two_in_range_pass(self):
        for value in (1024, 4096, 32768, 131072, 262144):
            self.assertEqual(convert.cache_length(str(value)), value)

    def test_other_values_are_refused(self):
        for text in ("5000", "512", "524288", "0", "-4096", "32k"):
            with self.assertRaises(argparse.ArgumentTypeError):
                convert.cache_length(text)

    def test_default_is_the_route_constant(self):
        self.assertEqual(convert.CACHE_DEFAULT, vlm_route.CACHE_DEFAULT)
        self.assertEqual(vlm_route.CACHE_DEFAULT, 4096)


class LockCommand(unittest.TestCase):
    def test_default_and_missing_cache_leave_the_command_as_before(self):
        before = convert.lock_command("org/m", "a" * 40, "vlm", "int8")
        self.assertNotIn("--cache", before)
        self.assertEqual(convert.lock_command("org/m", "a" * 40, "vlm", "int8", cache=4096), before)
        self.assertEqual(convert.lock_command("org/m", "a" * 40, "vlm", "int8", cache=None), before)

    def test_other_cache_is_recorded_and_replays(self):
        command = convert.lock_command("org/m", "a" * 40, "vlm", "int8", cache=32768)
        self.assertTrue(command.endswith("--cache 32768"))
        args = verify_lock._shell_args(command)
        self.assertEqual(args[args.index("--cache") + 1], "32768")


class RouteValues(unittest.TestCase):
    """vlm_route.run up to its choice of source files: the cache it decided, or the refusal."""

    def reach(self, family, cache):
        def refuse(report, reason, detail, action):
            raise RuntimeError(f"{reason}: {detail}; {action}")

        class Reached(Exception):
            pass

        report = {"revision": "a" * 40, "decisions": {}}
        cv = SimpleNamespace(refuse=refuse, pick_source_files=Mock(side_effect=Reached))
        args = SimpleNamespace(recipe="int8") if cache is None else SimpleNamespace(recipe="int8", cache=cache)
        with tempfile.TemporaryDirectory() as out:
            try:
                vlm_route.run(cv, args, report, SimpleNamespace(siblings=[]), None, Path(out),
                              {"model_type": family, "vision_config": {"depth": 12}})
            except Reached:
                return "reached"
            except RuntimeError as e:
                return str(e)
        return "returned"

    def test_qwen_takes_a_cache(self):
        self.assertEqual(self.reach("qwen3_5", None), "reached")
        self.assertEqual(self.reach("qwen3_5", 32768), "reached")

    def test_granite_refuses_a_cache(self):
        self.assertEqual(self.reach("granite_docling", None), "reached")
        self.assertIn("cache_arg", self.reach("granite_docling", 32768))


class RouteSource(unittest.TestCase):
    """The four places the route writes the length all read the one decided value."""

    def test_no_fixed_length_is_left(self):
        source = (Path(__file__).resolve().parents[1] / "scripts" / "vlm_route.py").read_text()
        self.assertNotIn("4096", source.replace("CACHE_DEFAULT = 4096", ""))
        for place in ("cache=cache,", "CACHE=str(cache), QWEN35_FLOAT_FC_REGEX", "CACHE=str(cache), OUT_DIR",
                      '"cache_length": cache,', 'args.recipe, cache=cache)'):
            self.assertIn(place, source)


class OtherRoutes(unittest.TestCase):
    """Every run that would not reach the Qwen3.5 image route refuses --cache before any work."""

    def refused(self, *options, model="test/m"):
        with tempfile.TemporaryDirectory() as out:
            argv = ["convert.py", model, "--revision", "a" * 40, *options, "--out", out, "--check"]
            err = io.StringIO()
            with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), \
                    patch("huggingface_hub.HfApi.model_info") as hub, redirect_stderr(err), \
                    self.assertRaises(SystemExit) as stop:
                convert.main()
            hub.assert_not_called()
            self.assertFalse((Path(out) / "convert_report.json").exists())
        self.assertEqual(stop.exception.code, 2)
        return err.getvalue()

    def test_cache_needs_the_image_task(self):
        self.assertIn("image-text route only", self.refused("--task", "text", "--cache", "32768"))
        self.assertIn("image-text route only", self.refused("--cache", "32768"))

    def test_pinned_and_curated_routes_refuse_cache(self):
        import trelis_stream_route
        self.assertIn("image-text route only",
                      self.refused("--task", "vlm", "--cache", "32768", model=trelis_stream_route.MODEL))
        self.assertIn("image-text route only", self.refused("--cache", "32768", "--curated"))

    def test_a_bad_value_is_an_error(self):
        self.assertIn("is not a power of two", self.refused("--task", "vlm", "--cache", "5000"))


if __name__ == "__main__":
    unittest.main()
