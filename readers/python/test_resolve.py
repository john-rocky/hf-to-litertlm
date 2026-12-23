"""Port of readers/ts/test/resolve.test.mjs (30 tests) to unittest.

Run from this directory with nothing installed:

    python3 -m unittest

Each docstring is the test's name in the TypeScript suite, so the three suites
(TypeScript, Dart, Python) can be compared by eye. The fixtures are the shipped
manifests in manifest/examples/, so these tests break if the readers and the
shipped manifests ever disagree.
"""

import dataclasses
import io
import json
import re
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from litertlm_manifest import (
    Manifest,
    declared_channels,
    fetch_manifest,
    parse_manifest,
    resolve,
    thinking_control,
    thinking_markers,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "manifest" / "examples"
UNSET = object()  # "delete the field", as `undefined` does in the TS suite


def load_example(name):
    return parse_manifest((EXAMPLES / name).read_text(encoding="utf-8"))


LFM = load_example("litert-community__LFM2.5-1.2B-Instruct.json")
QWEN = load_example("litert-community__Qwen3-4B-Thinking-2507.json")


def fixture():
    return {
        "manifest_schema": "0.1.0",
        "repo": "fixture/origin",
        "generated": "2026-09-08",
        "model": {"display_name": "Fixture"},
        "variants": [{"file": "model.litertlm", "quantization": "int4", "backends": ["cpu"]}],
    }


# A repo with one file for every platform and a smaller one made for a Mac's GPU.
GENERAL = {
    "file": "model.litertlm",
    "quantization": "int4",
    "backends": ["cpu", "gpu"],
    "default_backend": "cpu",
    "size_bytes": 1000,
}
MAC_FILE = {
    "file": "model_mac_gpu.litertlm",
    "quantization": "int4",
    "backends": ["gpu"],
    "default_backend": "gpu",
    "size_bytes": 900,
    "platforms": ["macos"],
}


def repo_with(*variants):
    return parse_manifest({**fixture(), "manifest_schema": "0.1.6", "variants": list(variants)})


class FakeResponse:
    """Just enough of urlopen's return value for fetch_manifest."""

    def __init__(self, body):
        self._body = body.encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class ResolveTests(unittest.TestCase):
    def test_lfm_android_midrange_gpu_reexport(self):
        """LFM android midrange -> GPU re-export on gpu"""
        r = resolve(LFM, platform="android", device_class="midrange-2023+")
        self.assertEqual(r.file, "LFM2.5-1.2B-Instruct_int4_gpu.litertlm")
        self.assertEqual(r.backend, "gpu")

    def test_lfm_ios_cpu_never_metal(self):
        """LFM ios -> cpu, never Metal"""
        r = resolve(LFM, platform="ios")
        self.assertEqual(r.backend, "cpu")

    def test_lfm_explicit_gpu_survives_variant_pick(self):
        """LFM explicit gpu request survives the variant pick (android has a cpu-variant recommendation too)"""
        r = resolve(LFM, platform="android", backend="gpu")
        self.assertEqual(r.file, "LFM2.5-1.2B-Instruct_int4_gpu.litertlm")
        self.assertEqual(r.backend, "gpu")

    def test_lfm_explicit_backend_wins_over_platform_recommendation(self):
        """LFM explicit backend wins over the platform recommendation; caveats surface in notes"""
        r = resolve(LFM, platform="ios", backend="gpu")
        self.assertEqual(r.file, "LFM2.5-1.2B-Instruct_int4_gpu.litertlm")
        self.assertEqual(r.backend, "gpu")
        self.assertIn(r.backend, r.variant["backends"])
        self.assertTrue(any(re.search("Metal", n) for n in r.notes))

    def test_lfm_explicit_backend_counts_only_recommendations_naming_it(self):
        """LFM explicit backend counts only recommendations naming it"""
        # _int4_gpu carries a macos/gpu recommendation; for a cpu request the
        # macos/cpu-recommended int8 must win, not the gpu file on cpu.
        r = resolve(LFM, platform="macos", backend="cpu")
        self.assertEqual(r.file, "LFM2.5-1.2B-Instruct_int8.litertlm")
        self.assertEqual(r.backend, "cpu")

    def test_lfm_backend_no_variant_lists_resolves_to_none(self):
        """LFM backend no variant lists resolves to null, never a substitute"""
        self.assertIsNone(resolve(LFM, backend="npu"))
        self.assertIsNone(resolve(LFM, platform="android", backend="npu"))

    def test_lfm_gpu_only_request_without_platform(self):
        """LFM gpu-only request without platform picks a gpu-capable variant"""
        r = resolve(LFM, backend="gpu")
        self.assertEqual(r.file, "LFM2.5-1.2B-Instruct_int4_gpu.litertlm")
        self.assertEqual(r.backend, "gpu")

    def test_device_class_without_matching_entry_notes_fallback(self):
        """deviceClass with no matching entry falls back with a note in reason"""
        r = resolve(LFM, platform="android", device_class="budget-2019")
        self.assertRegex(r.reason, r"no budget-2019 entry; using the midrange recommendation")

    def test_resolution_urls_follow_fetched_revision(self):
        """resolution URLs follow the fetched revision"""
        self.assertIn("/resolve/abc123/", resolve(dataclasses.replace(LFM, revision="abc123")).url)
        self.assertIn("/resolve/deadbeef/", resolve(LFM, revision="deadbeef").url)
        self.assertIn("/resolve/main/", resolve(LFM).url)

    def test_parse_rejects_bad_repo(self):
        """parse rejects missing, empty or non-string repo before resolution"""
        for repo in [UNSET, None, "", "  ", 42, False, [], {}]:
            data = fixture()
            if repo is UNSET:
                del data["repo"]
            else:
                data["repo"] = repo
            for value in (data, json.dumps(data)):
                with self.assertRaisesRegex(ValueError, r"manifest\.repo must be a non-empty string"):
                    parse_manifest(value)

    def test_parse_rejects_bad_file(self):
        """parse rejects missing, empty or non-string file before resolution"""
        for file in [UNSET, None, "", "  ", 42, False, [], {}]:
            data = fixture()
            if file is UNSET:
                del data["variants"][0]["file"]
            else:
                data["variants"][0]["file"] = file
            for value in (data, json.dumps(data)):
                with self.assertRaisesRegex(ValueError, r"variants\[0\]\.file must be a non-empty string"):
                    parse_manifest(value)

    def test_fetch_uses_source_repo_and_revision(self):
        """fetch uses the source repo and revision for a copied manifest"""
        data = fixture()
        data["variants"][0]["file"] = "int4/model v2.litertlm"
        data["revision"] = "stale-revision"
        requests = []

        def fake_urlopen(url, timeout=None):
            requests.append(url)
            return FakeResponse(json.dumps(data))

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            manifest = fetch_manifest("fixture/fork", "refs/pr/12")
            self.assertEqual(
                requests[0],
                "https://huggingface.co/fixture/fork/resolve/refs%2Fpr%2F12/litertlm_manifest.json",
            )
            self.assertEqual(manifest.repo, "fixture/fork")
            self.assertEqual(manifest.revision, "refs/pr/12")
            self.assertEqual(
                resolve(manifest).url,
                "https://huggingface.co/fixture/fork/resolve/refs%2Fpr%2F12/int4/model%20v2.litertlm",
            )
            self.assertEqual(
                resolve(manifest, revision="release/v2").url,
                "https://huggingface.co/fixture/fork/resolve/release%2Fv2/int4/model%20v2.litertlm",
            )
            self.assertEqual(resolve(manifest).backend, "cpu")
            self.assertEqual(fetch_manifest("fixture/fork").revision, "main")
            self.assertEqual(
                requests[1],
                "https://huggingface.co/fixture/fork/resolve/main/litertlm_manifest.json",
            )
        self.assertEqual(parse_manifest(data).repo, "fixture/origin")

    def test_fetch_still_rejects_http_and_parse_errors(self):
        """fetch still rejects HTTP and parse errors"""
        not_found = urllib.error.HTTPError(
            "https://huggingface.co/fixture/fork", 404, "Not Found", {}, io.BytesIO(b"missing")
        )
        with mock.patch("urllib.request.urlopen", side_effect=not_found):
            with self.assertRaisesRegex(ValueError, "HTTP 404"):
                fetch_manifest("fixture/fork")
        for field in ("repo", "file"):
            data = fixture()
            if field == "repo":
                del data["repo"]
            else:
                del data["variants"][0]["file"]
            with mock.patch("urllib.request.urlopen", return_value=FakeResponse(json.dumps(data))):
                with self.assertRaisesRegex(ValueError, f"{field} must be a non-empty string"):
                    fetch_manifest("fixture/fork")
        with self.assertRaisesRegex(ValueError, "source repo must be a non-empty string"):
            fetch_manifest("")

    def test_resolve_excludes_hand_built_empty_backends(self):
        """resolve excludes hand-built empty backends, including defaults and recommendations"""
        data = fixture()  # hand-built: deliberately not passed through parse_manifest
        data["variants"][0].update(
            backends=[],
            size_bytes=1,
            default_backend="cpu",
            recommended=[{"platform": "android", "backend": "cpu"}],
        )
        manifest = Manifest(data)
        for opts in ({}, {"platform": "android"}, {"backend": "cpu"}, {"backend": "gpu"}):
            self.assertIsNone(resolve(manifest, **opts))
        data["variants"].append(
            {"file": "gpu.litertlm", "quantization": "int4", "backends": ["gpu"], "size_bytes": 2}
        )
        for opts in ({}, {"platform": "android"}, {"backend": "gpu"}):
            r = resolve(manifest, **opts)
            self.assertEqual(r.file, "gpu.litertlm")
            self.assertEqual(r.backend, "gpu")
            self.assertIn(r.backend, r.variant["backends"])
        self.assertIsNone(resolve(manifest, backend="cpu"))

    def test_parse_rejects_variant_with_no_backends(self):
        """parse rejects a variant with no backends (schema minItems: 1)"""
        base = {
            "manifest_schema": "0.1.0",
            "repo": "t/x",
            "generated": "2026-08-27",
            "model": {"display_name": "X"},
        }
        with self.assertRaisesRegex(ValueError, "no backends"):
            parse_manifest({**base, "variants": [{"file": "a.litertlm", "quantization": "q", "backends": []}]})
        with self.assertRaisesRegex(ValueError, "no backends"):
            parse_manifest({**base, "variants": [{"file": "a.litertlm", "quantization": "q"}]})

    def test_parse_checks_string_list_elements_eagerly(self):
        """parse checks string-list elements eagerly: a non-string in backends, platforms, platform_notes or known_issues fails at parse"""
        cases = [
            {"file": "a.litertlm", "quantization": "q", "backends": ["cpu", 42]},
            {"file": "a.litertlm", "quantization": "q", "backends": ["cpu"], "platforms": ["macos", 42]},
            {"file": "a.litertlm", "quantization": "q", "backends": ["cpu"], "platforms": "macos"},
            {
                "file": "a.litertlm",
                "quantization": "q",
                "backends": ["cpu"],
                "requirements": {"platform_notes": ["ok", 42]},
            },
            {"file": "a.litertlm", "quantization": "q", "backends": ["cpu"], "known_issues": ["ok", 42]},
        ]
        for variant in cases:
            data = {
                "manifest_schema": "0.1.0",
                "repo": "t/x",
                "generated": "2026-08-29",
                "model": {"display_name": "X"},
                "variants": [variant],
            }
            with self.subTest(variant=variant):
                with self.assertRaisesRegex(ValueError, "must be a list of strings"):
                    parse_manifest(data)

    def test_qwen_thinking_markers_keep_exact_whitespace(self):
        """Qwen thinking markers keep exact whitespace"""
        self.assertEqual(thinking_markers(QWEN), {"start": "<think>\n", "end": "\n</think>"})

    def test_thinking_control(self):
        """0.1.3 thinking control: shipped values, each known value, absent and unknown -> undefined"""
        self.assertEqual(thinking_control(QWEN), "always")
        self.assertEqual(thinking_control(LFM), "model")

        def with_control(control):
            data = fixture()
            data["model"]["capabilities"] = {
                "thinking": {"declared": True, "channel": {"start": "<think>", "end": "</think>"}}
            }
            if control is not UNSET:
                data["model"]["capabilities"]["thinking"]["control"] = control
            return parse_manifest(data)

        for c in ("switch", "always", "never", "model"):
            self.assertEqual(thinking_control(with_control(c)), c)
        self.assertIsNone(thinking_control(with_control(UNSET)))
        # A value a later 0.1.x adds, or a wrong type, is no statement -- never a parse error.
        for c in ("budget", "", 1, None):
            with self.subTest(control=c):
                self.assertIsNone(thinking_control(with_control(c)))
        self.assertIsNone(thinking_control(parse_manifest(fixture())))

    def test_qwen_session_defaults_carry_2048_output_budget(self):
        """Qwen session defaults carry the 2048 output budget"""
        r = resolve(QWEN, platform="macos")
        self.assertEqual(r.session_defaults["max_output_tokens_min"], 2048)

    def test_qwen_ios_recommendation_picks_block_128_file(self):
        """Qwen ios recommendation picks the block-128 file"""
        r = resolve(QWEN, platform="ios")
        self.assertEqual(r.file, "model.litertlm")

    def test_declared_channel_set_flows_through(self):
        """0.1.1 declared channel set flows through, tool-call included; absent -> empty"""
        m = parse_manifest(
            {
                "manifest_schema": "0.1.1",
                "repo": "test/channels",
                "generated": "2026-08-27",
                "model": {
                    "display_name": "Channels",
                    "capabilities": {
                        "thinking": {"declared": True, "channel": {"start": "<think>", "end": "</think>"}},
                        "channels": [
                            {"name": "thought", "start": "<think>", "end": "</think>", "is_reasoning": True},
                            {"name": "tool_call", "start": "<tool_call>", "end": "</tool_call>"},
                        ],
                    },
                },
                "variants": [{"file": "a.litertlm", "quantization": "q", "backends": ["cpu"]}],
            }
        )
        channels = declared_channels(m)
        self.assertEqual(len(channels), 2)
        self.assertEqual(channels[1]["name"], "tool_call")
        # "absent" is checked on an inline manifest: the fixtures are real shipped manifests and may
        # declare channels (LFM2.5-1.2B-Instruct does since its 0.1.2 update on 2026-09-05).
        bare = parse_manifest(
            {
                "manifest_schema": "0.1.0",
                "repo": "test/no-channels",
                "generated": "2026-08-27",
                "model": {"display_name": "Bare"},
                "variants": [{"file": "b.litertlm", "quantization": "q", "backends": ["cpu"]}],
            }
        )
        self.assertEqual(declared_channels(bare), [])
        self.assertIsNone(thinking_markers(bare))
        self.assertIsNone(resolve(bare).thinking_channel)

    def test_recommended_row_naming_unverified_backend_is_ignored(self):
        """recommended row naming an unverified backend is ignored"""
        m = parse_manifest(
            {
                "manifest_schema": "0.1.0",
                "repo": "test/malformed",
                "generated": "2026-08-26",
                "model": {"display_name": "Malformed"},
                "variants": [
                    {
                        "file": "m.litertlm",
                        "quantization": "int8",
                        "backends": ["cpu"],
                        "default_backend": "cpu",
                        "recommended": [{"platform": "android", "backend": "gpu"}],
                    }
                ],
            }
        )
        r = resolve(m, platform="android")
        self.assertEqual(r.backend, "cpu")

    def test_download_url_points_at_repo_file(self):
        """download URL points at the repo file"""
        r = resolve(LFM, platform="macos")
        self.assertTrue(
            r.url.startswith("https://huggingface.co/litert-community/LFM2.5-1.2B-Instruct/resolve/main/")
        )

    def test_identity_fields_survive(self):
        """identity fields survive"""
        r = resolve(LFM, platform="android")
        self.assertRegex(r.variant["sha256"], r"^[0-9a-f]{64}$")
        self.assertGreater(r.variant["size_bytes"], 0)

    def test_nested_variant_paths_keep_structure_in_url(self):
        """nested variant paths keep their structure in the url"""
        m = parse_manifest(
            {
                "manifest_schema": "0.1.0",
                "repo": "test/nested",
                "generated": "2026-08-27",
                "model": {"display_name": "Nested"},
                "variants": [
                    {
                        "file": "int4/model v2.litertlm",
                        "quantization": "int4",
                        "backends": ["cpu"],
                        "default_backend": "cpu",
                    }
                ],
            }
        )
        self.assertEqual(
            resolve(m).url,
            "https://huggingface.co/test/nested/resolve/main/int4/model%20v2.litertlm",
        )

    def test_platforms_named_and_in_the_list(self):
        """0.1.6 platforms: named and in the list, the file competes like any other"""
        r = resolve(repo_with(GENERAL, MAC_FILE), platform="macos")
        self.assertEqual(r.file, MAC_FILE["file"])
        self.assertEqual(r.backend, "gpu")
        self.assertEqual(r.variant["platforms"], ["macos"])
        two = {**MAC_FILE, "platforms": ["macos", "ios"]}
        self.assertEqual(resolve(repo_with(GENERAL, two), platform="ios").file, MAC_FILE["file"])
        # The list admits the file, it does not prefer it: another file's recommendation still wins.
        recommended = {**GENERAL, "recommended": [{"platform": "macos", "backend": "cpu"}]}
        self.assertEqual(
            resolve(repo_with(recommended, MAC_FILE), platform="macos").file, GENERAL["file"]
        )

    def test_platforms_named_and_not_in_the_list(self):
        """0.1.6 platforms: named and not in the list, the file is left out with its recommendations"""
        others = ("android", "ios", "windows", "linux")
        misplaced = {**MAC_FILE, "recommended": [{"platform": p, "backend": "gpu"} for p in others]}
        for platform in others:
            for v in (MAC_FILE, misplaced):
                with self.subTest(platform=platform, recommended=v is misplaced):
                    r = resolve(repo_with(GENERAL, v), platform=platform)
                    self.assertEqual(r.file, GENERAL["file"])
                    self.assertEqual(r.backend, "cpu")

    def test_platforms_no_platform_named(self):
        """0.1.6 platforms: no platform named, the file is left out"""
        m = repo_with(GENERAL, MAC_FILE)
        self.assertEqual(resolve(m).file, GENERAL["file"])
        self.assertEqual(resolve(m, device_class="laptop").file, GENERAL["file"])

    def test_platforms_only_files_made_for_other_platforms(self):
        """0.1.6 platforms: only files made for other platforms in the repo -> all of them compete"""
        windows_file = {
            **MAC_FILE,
            "file": "model_windows_gpu.litertlm",
            "size_bytes": 950,
            "platforms": ["windows"],
        }
        m = repo_with(windows_file, MAC_FILE)
        self.assertEqual(resolve(m, platform="windows").file, windows_file["file"])
        self.assertEqual(resolve(m, platform="linux").file, MAC_FILE["file"])
        self.assertEqual(resolve(m).file, MAC_FILE["file"])
        self.assertIsNone(resolve(m, platform="linux", backend="cpu"))

    def test_platforms_with_an_explicit_backend(self):
        """0.1.6 platforms: an explicit backend stays a filter, null when only a left-out file lists it"""
        both = repo_with(GENERAL, MAC_FILE)
        self.assertEqual(resolve(both, platform="macos", backend="gpu").file, MAC_FILE["file"])
        self.assertEqual(resolve(both, platform="macos", backend="cpu").file, GENERAL["file"])
        self.assertEqual(resolve(both, platform="windows", backend="gpu").file, GENERAL["file"])
        self.assertEqual(resolve(both, backend="gpu").file, GENERAL["file"])
        cpu_only = repo_with({**GENERAL, "backends": ["cpu"]}, MAC_FILE)
        self.assertEqual(resolve(cpu_only, platform="macos", backend="gpu").file, MAC_FILE["file"])
        self.assertIsNone(resolve(cpu_only, platform="windows", backend="gpu"))
        self.assertIsNone(resolve(cpu_only, backend="gpu"))


if __name__ == "__main__":
    unittest.main()
