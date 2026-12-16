"""Exercise Hub rate limits without contacting the Hub or sleeping."""

import contextlib
import io
import json
import os
import select
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import HTTPSHandler, Request, build_opener
from urllib.response import addinfourl

import httpx
from huggingface_hub import HfApi, get_session, set_client_factory
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils import _http

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import convert
import hub_retry


class HubRetry(unittest.TestCase):
    def setUp(self):
        self.sleeps = []
        self.stderr = io.StringIO()
        self.now = datetime(2026, 12, 17, tzinfo=timezone.utc).timestamp()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.callback(set_client_factory, _http._GLOBAL_CLIENT_FACTORY)
        stack.enter_context(patch.object(hub_retry, "_installed", False))
        stack.enter_context(patch.object(hub_retry, "time", SimpleNamespace(
            time=lambda: self.now, sleep=self.sleeps.append)))
        stack.enter_context(patch.object(_http, "time", SimpleNamespace(
            sleep=lambda delay: self.fail(f"unexpected Hub backoff of {delay}s"))))
        stack.enter_context(contextlib.redirect_stderr(self.stderr))
        self.factory = stack.enter_context(patch.object(_http, "default_client_factory"))

    def transport(self, handler):
        self.factory.side_effect = lambda: httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
        hub_retry.install()

    def replies(self, *responses):
        replies = iter(responses)
        self.requests = []

        def handle(request):
            self.requests.append(request)
            return next(replies)

        self.transport(handle)

    def test_model_info_waits_once_with_retry_after_precedence(self):
        self.replies(httpx.Response(429, headers={"Retry-After": "7", "RateLimit": '"api";r=0;t=202'}),
                     httpx.Response(200, json={"id": "org/model"}))
        self.assertEqual(HfApi(token=False).model_info("org/model").id, "org/model")
        self.assertEqual(self.sleeps, [7])
        self.assertEqual(self.stderr.getvalue(), "Hub rate limit: huggingface.co: waiting 7s (try 1/2)\n")

    def test_wait_values(self):
        date = format_datetime(datetime.fromtimestamp(self.now + 44, timezone.utc), usegmt=True)
        past = format_datetime(datetime.fromtimestamp(self.now - 44, timezone.utc), usegmt=True)
        for headers in ({}, {"RateLimit": '"api";r=0;t=202'}, {"Retry-After": date}, {"Retry-After": "999"},
                        {"Retry-After": "0"}, {"Retry-After": past},
                        {"Retry-After": "invalid", "RateLimit": '"resolvers";r=0;t=108'}):
            with self.subTest(headers=headers):
                set_client_factory(hub_retry._client_factory)
                self.replies(httpx.Response(429, headers=headers), httpx.Response(200))
                self.assertEqual(get_session().head("https://huggingface.co/file").status_code, 200)
        self.assertEqual(self.sleeps, [300, 202, 44, 330, 1, 1, 108])

    def test_three_streaming_429s_are_not_retried_by_hub_backoff(self):
        responses = [httpx.Response(429, headers={"Retry-After": "999"}) for _ in range(3)]
        self.replies(*responses)
        url = "https://huggingface.co/org/model/resolve/main/file?signature=secret"
        with self.assertRaises(hub_retry.HubRateLimit) as raised:
            with _http.http_stream_backoff("GET", url, headers={"Authorization": "Bearer private"}):
                self.fail("a 429 response was yielded")
        self.assertNotIsInstance(raised.exception, (HfHubHTTPError, OSError))
        self.assertEqual(self.sleeps, [330, 330])
        self.assertEqual(len(self.requests), 3)
        self.assertTrue(all(response.is_closed for response in responses))
        logs = self.stderr.getvalue() + str(raised.exception)
        self.assertNotIn("secret", logs)
        self.assertNotIn("private", logs)

    def test_cdn_429_replays_the_original_url_to_refresh_the_signature(self):
        for original, final in (("huggingface.co", "outside.example"),
                                ("outside.example", "cdn-lfs.hf.co"),
                                ("outside.example", "cdn.huggingface.co"),
                                ("outside.example", "hf.co")):
            with self.subTest(original=original, final=final):
                set_client_factory(hub_retry._client_factory)
                self.sleeps.clear()
                self.replies(httpx.Response(302, headers={"Location": f"https://{final}/file?sig=old"}),
                             httpx.Response(429, headers={"Retry-After": "4"}),
                             httpx.Response(302, headers={"Location": f"https://{final}/file?sig=new"}),
                             httpx.Response(206, content=b"rest"))
                url = f"https://{original}/resolve/main/file"
                with get_session().stream("GET", url, headers={"Range": "bytes=3-"}) as response:
                    self.assertEqual(response.read(), b"rest")
                self.assertEqual([str(request.url) for request in self.requests],
                                 [url, f"https://{final}/file?sig=old", url, f"https://{final}/file?sig=new"])
                self.assertTrue(all(request.headers["Range"] == "bytes=3-" for request in self.requests))
                self.assertEqual(self.sleeps, [4])

    def test_backoff_503_does_not_restore_either_wait(self):
        statuses = (429, 503, 429, 503, 429, 503, 429, 200)
        self.replies(*(httpx.Response(status, headers={"Retry-After": "330"} if status == 429 else {})
                       for status in statuses), httpx.Response(429), httpx.Response(200))
        url = "https://huggingface.co/file"
        library_sleeps = []
        with patch.object(_http, "time", SimpleNamespace(sleep=library_sleeps.append)):
            with self.assertRaises(hub_retry.HubRateLimit):
                _http.http_backoff("GET", url)
            self.assertEqual(len(self.requests), 5)
            self.assertEqual(self.sleeps, [330, 330])
            responses = iter((429, 200, 429, 200))
            set_client_factory(hub_retry._client_factory)
            self.transport(lambda request: httpx.Response(next(responses), headers={"Retry-After": "1"}))
            for _ in range(2):
                self.assertEqual(_http.http_backoff("GET", url).status_code, 200)
        self.assertEqual(library_sleeps, [1, 2])
        self.assertEqual(self.sleeps, [330, 330, 1, 1])

    def test_mirage_check_reports_urllib_429_and_cleans_its_temporary_directory(self):
        from mirage_route import MODEL

        original = []
        bodies = []

        def limited(request, *args, **kwargs):
            original.append(request.full_url)
            body = io.BytesIO(b"wait")
            bodies.append(body)
            raise HTTPError("https://cdn-lfs.hf.co/card?secret=1", 429, "Too Many Requests",
                            {"Retry-After": "5"}, body)

        with TemporaryDirectory() as out, patch("urllib.request.OpenerDirector.open", side_effect=limited), \
                patch.object(sys, "argv", ["convert.py", MODEL, "--check", "--out", out]), \
                patch.object(convert, "_REPORT", None), self.assertRaises(SystemExit) as stopped:
            try:
                convert.main()
            finally:
                report = json.loads((Path(out) / "convert_report.json").read_text())
                self.assertEqual(list(Path(out).iterdir()), [Path(out) / "convert_report.json"])
        self.assertEqual(stopped.exception.code, 75)
        self.assertEqual(report["status"], "rate_limited")
        self.assertEqual(len(original), 3)
        self.assertEqual(len(set(original)), 1)
        self.assertEqual(self.sleeps, [5, 5])
        self.assertTrue(all(body.closed for body in bodies))
        self.assertNotIn("secret", report["failure"]["line"])

    def test_urllib_replays_a_request_with_fresh_redirect_history(self):
        from email.message import Message

        origin = "https://huggingface.co/resolve/main/file"
        passes = []
        test = self

        class Redirects(HTTPSHandler):
            def https_open(self, request):
                test.assertEqual(request.get_header("Range"), "bytes=3-")
                if request.full_url == origin:
                    passes.append(request.full_url)
                    hop = 0
                else:
                    hop = int(request.full_url.rsplit("/", 1)[1])
                headers = Message()
                if hop < 5:
                    code = 302
                    headers["Location"] = f"https://cdn-lfs.hf.co/{len(passes)}/{hop + 1}"
                else:
                    code = 429 if len(passes) <= 2 else 206
                    headers["Retry-After"] = "1"
                response = addinfourl(io.BytesIO(b"rest"), headers, request.full_url, code)
                response.msg = "fixture"
                return response

        opener = build_opener(Redirects())
        with patch("urllib.request.urlopen", side_effect=opener.open):
            with hub_retry.urlopen(Request(origin, headers={"Range": "bytes=3-"})) as response:
                self.assertEqual(response.read(), b"rest")
        self.assertEqual(passes, [origin] * 3)
        self.assertEqual(self.sleeps, [1, 1])

    def test_rate_limited_listing_uses_complete_cache_without_waiting(self):
        from huggingface_hub._tree_cache import TreeCacheEntry, write_tree_cache
        from source_reference import fetch

        self.transport(lambda request: httpx.Response(429, headers={"Retry-After": "330"}))
        revision = "a" * 40
        with TemporaryDirectory() as cache, patch("huggingface_hub.constants.HF_HUB_CACHE", cache):
            snap = Path(cache) / "models--org--model" / "snapshots" / revision
            snap.mkdir(parents=True)
            for name in ("config.json", "tokenizer.json", "shard.safetensors"):
                (snap / name).write_text("{}")
            (snap / "model.safetensors.index.json").write_text('{"weight_map": {"weight": "shard.safetensors"}}')
            self.assertEqual(fetch("org/model", revision), snap)
            # The cache can hold all the scorer needs without every file in the Hub tree.
            write_tree_cache(snap.parent.parent, revision, {
                name: TreeCacheEntry(size=2, blob_id="fixture")
                for name in [*(p.name for p in snap.iterdir()), "docs/image.png"]
            })
            self.assertEqual(fetch("org/model", revision), snap)
            self.assertEqual(self.sleeps, [])
            (snap / "shard.safetensors").unlink()
            with self.assertRaises(hub_retry.HubRateLimit):
                fetch("org/model", revision)
            self.assertEqual(self.sleeps, [330, 330])

    def test_tts_scorer_runs_pinned_file_path_when_snapshot_is_unavailable(self):
        from huggingface_hub.errors import OfflineModeIsEnabled
        from tts_route import ASR_SCORE, score_asr

        with patch.dict(os.environ, HF_HUB_OFFLINE="1"), \
                patch("huggingface_hub.try_to_load_from_cache", return_value=None), \
                patch("huggingface_hub.snapshot_download", side_effect=OfflineModeIsEnabled), \
                patch("tts_route.side_env", side_effect=lambda cmd: cmd), \
                patch("tts_route.run_child", return_value=subprocess.CompletedProcess([], 0)) as run:
            self.assertEqual(score_asr("wavs", "texts", "scores"), 0)
        self.assertEqual(run.call_args.args[0], [ASR_SCORE, "wavs", "texts", "--json", "scores"])
        self.assertEqual(run.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
        with patch("huggingface_hub.snapshot_download") as download, \
                patch("huggingface_hub.try_to_load_from_cache", side_effect=lambda repo, name, revision: f"/cache/{name}"), \
                patch("tts_route.side_env", side_effect=lambda cmd: cmd), \
                patch("tts_route.run_child", return_value=subprocess.CompletedProcess([], 0)) as run:
            self.assertEqual(score_asr("wavs", "texts", "scores"), 0)
            download.assert_not_called()  # every file is in the cache: no Hub call that a rate limit can stop
        self.assertEqual(run.call_args.args[0][-2:], ["--snapshot", "/cache"])
        self.assertEqual(run.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
        with patch("huggingface_hub.try_to_load_from_cache", return_value=None), \
                patch("huggingface_hub.snapshot_download", side_effect=hub_retry.HubRateLimit("GET hf.co/model")), \
                patch("tts_route.run_child") as run, self.assertRaises(hub_retry.HubRateLimit):
            try:
                score_asr("wavs", "texts", "scores")
            finally:
                run.assert_not_called()

    def test_only_child_stderr_can_establish_the_hub_verdict(self):
        line = "FAIL fetch: hub rate limit: GET hf.co/file, still refused after 2 waits -> next: run the same command again later"
        for verdict in (subprocess.CompletedProcess([], 75, line, "disk full\n"),
                        subprocess.CompletedProcess([], 1, "", line)):
            hub_retry.check_child(verdict)
        with self.assertRaisesRegex(hub_retry.HubRateLimit, "GET hf.co/file"):
            hub_retry.check_child(subprocess.CompletedProcess([], 75, "", line))

    def test_user_gate_exit_75_is_a_gate_failure(self):
        with TemporaryDirectory() as out:
            out = Path(out)
            gate = out / "gate.py"
            gate.write_text("import sys\nprint('disk full', file=sys.stderr)\nsys.exit(75)\n")
            bundle = out / "model.litertlm"
            bundle.touch()
            args = SimpleNamespace(no_gate=False, smoke=False, gate_script=str(gate), min_correct=6)
            report = dict(output_dir=str(out), model="org/model", revision="pinned", bundle_bytes=0, decisions={})
            with self.assertRaises(SystemExit) as stopped:
                convert.finish_conversion(args, report, out, bundle, None, None)
            self.assertEqual(stopped.exception.code, 1)
            self.assertEqual(report["status"], "converted_gate_failed")
            self.assertIn("failed (exit 75)", report["failure"]["line"])

    def test_late_hub_limit_removes_temporary_merged_source(self):
        info = SimpleNamespace(sha="a" * 40, last_modified=datetime.now(timezone.utc),
                               siblings=[SimpleNamespace(rfilename="adapter_config.json")])
        with TemporaryDirectory() as out:
            out = Path(out)
            merged = out / "merged"
            merged.mkdir()
            (merged / "weights").touch()
            late = hub_retry.HubRateLimit("GET hf.co/file")
            argv = ["convert.py", "org/model", "--task", "text", "--out", str(out)]
            with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), \
                    patch.object(HfApi, "model_info", return_value=info), \
                    patch.object(convert, "vet_adapter_base", return_value=("org/base", info, {}, "cpu")), \
                    patch.object(convert, "download_and_merge_adapter", return_value=merged), \
                    patch.object(convert, "get_chat_template", side_effect=late), \
                    self.assertRaises(SystemExit) as stopped:
                convert.main()
            self.assertEqual(stopped.exception.code, 75)
            self.assertEqual(json.loads((out / "convert_report.json").read_text())["status"], "rate_limited")
            self.assertFalse(merged.exists())

    def test_wait_stderr_survives_the_converter_time_cap(self):
        code = """
import subprocess, sys
import convert, hub_retry
from pathlib import Path
from types import SimpleNamespace

if convert.CAPPED_CHILD_ENV in __import__('os').environ:
    hub_retry.run_child([sys.executable, '-c',
        'import sys, time; print("Hub rate limit: hf.co: waiting 330s (try 1/2)", file=sys.stderr, flush=True); time.sleep(60)'])
else:
    sys.exit(convert.run_capped(SimpleNamespace(max_minutes=0.05, model='org/model'), Path(sys.argv[1])))
"""
        with TemporaryDirectory() as out:
            driver = Path(out) / "driver.py"
            driver.write_text(code)
            env = dict(os.environ, PYTHONPATH=str(SCRIPTS))
            with subprocess.Popen([sys.executable, str(driver), out], env=env, stderr=subprocess.PIPE) as proc:
                try:
                    self.assertTrue(select.select([proc.stderr], [], [], 2)[0], "wait line was buffered")
                    self.assertTrue(proc.stderr.readline().startswith(b"Hub rate limit:"))
                    self.assertIsNone(proc.poll())
                    _, rest = proc.communicate(timeout=10)
                finally:
                    if proc.poll() is None:
                        proc.kill()
            self.assertEqual(proc.returncode, 3)
            self.assertIn(b"timeout after 0.05 min", rest)

    def test_other_hosts_other_statuses_and_streamed_request_bodies_are_untouched(self):
        for method, url, status, kwargs in (
                ("GET", "https://huggingface.co.example.com/file", 429, {}),
                ("GET", "https://huggingface.co/file", 503, {}),
                ("POST", "https://huggingface.co/file", 429, {}),
                ("GET", "https://huggingface.co/file", 429, {"content": iter([b"body"])})):
            with self.subTest(method=method, url=url, status=status):
                set_client_factory(hub_retry._client_factory)
                self.replies(httpx.Response(status))
                self.assertEqual(get_session().request(method, url, **kwargs).status_code, status)
                self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.sleeps, [])
        self.assertEqual(self.stderr.getvalue(), "")

    def test_hub_text_and_transformers_cached_file_propagate_the_limit(self):
        from transformers.utils import cached_file

        self.transport(lambda request: httpx.Response(429, headers={"Retry-After": "1"}))
        with TemporaryDirectory() as cache, patch("huggingface_hub.constants.HF_HUB_CACHE", cache):
            with self.assertRaises(hub_retry.HubRateLimit):
                convert.hub_text("org/model", "config.json", "main")
            with self.assertRaises(hub_retry.HubRateLimit):
                cached_file("org/model", "config.json", cache_dir=cache,
                            _raise_exceptions_for_connection_errors=False)
        self.assertEqual(self.sleeps, [1, 1, 1, 1])

    def test_two_threads_each_get_their_own_waits(self):
        barrier = Barrier(2)
        lock = Lock()
        counts = {}

        def handle(request):
            with lock:
                path = request.url.path
                counts[path] = counts.get(path, 0) + 1
                count = counts[path]
            if count == 1:
                barrier.wait(timeout=5)
                return httpx.Response(429, headers={"Retry-After": "3"})
            return httpx.Response(200)

        self.transport(handle)
        with ThreadPoolExecutor(2) as pool:
            reads = pool.map(get_session().get, ["https://huggingface.co/1", "https://huggingface.co/2"])
            self.assertEqual([response.status_code for response in reads], [200, 200])
        self.assertEqual(counts, {"/1": 2, "/2": 2})
        self.assertEqual(self.sleeps, [3, 3])
        self.assertEqual(self.stderr.getvalue().splitlines(),
                         ["Hub rate limit: huggingface.co: waiting 3s (try 1/2)"] * 2)
        self.factory.assert_called_once()

    def test_converter_writes_rate_limited_report_and_exits_75(self):
        self.transport(lambda request: httpx.Response(429, headers={"Retry-After": "1"}))
        with TemporaryDirectory() as out, patch.object(sys, "argv", ["convert.py", "org/model", "--out", out]), \
                patch.object(convert, "_REPORT", None), self.assertRaises(SystemExit) as stopped:
            try:
                convert.main()
            finally:
                report = json.loads((Path(out) / "convert_report.json").read_text())
        self.assertEqual(stopped.exception.code, 75)
        self.assertEqual(report["status"], "rate_limited")
        self.assertEqual(self.sleeps, [1, 1])
        line = ("FAIL fetch: hub rate limit: GET huggingface.co/api/models/org/model, "
                "still refused after 2 waits -> next: run the same command again later")
        self.assertEqual(report["failure"]["line"], line)
        self.assertEqual(self.stderr.getvalue().splitlines()[-1], line)
        self.assertNotIn("open a model request", self.stderr.getvalue())

    def test_source_child_exit_75_reaches_parent_before_screen_result(self):
        code = """
import httpx, runpy, sys
from huggingface_hub.utils import _http
import hub_retry
from types import SimpleNamespace
_http.default_client_factory = lambda: httpx.Client(transport=httpx.MockTransport(
    lambda request: httpx.Response(429, headers={'Retry-After': '1'})))
hub_retry.time = SimpleNamespace(sleep=lambda seconds: None)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
        with TemporaryDirectory() as out:
            child = subprocess.run([sys.executable, "-c", code, str(SCRIPTS / "source_reference.py"),
                                    "org/model", str(Path(out) / "ref.json")], cwd=SCRIPTS,
                                   capture_output=True, text=True, timeout=30)
            self.assertEqual(child.returncode, 75, child.stderr)
            self.assertEqual(child.stderr.count("FAIL fetch:"), 1)
            self.assertFalse((Path(out) / "ref.json").exists())
            args = SimpleNamespace(model="org/model")
            report = {"output_dir": out, "revision": "sha", "decisions": {"template": {}}}

            def screen(sources):
                convert.source_screen(args, report, Path(out), 128, True)

            with patch.object(convert, "_REPORT", report), patch.object(convert, "convert_model", screen), \
                    patch.object(convert, "source_run_skip_reason", return_value=None), \
                    patch.object(convert.subprocess, "run", return_value=child), self.assertRaises(SystemExit) as stopped:
                convert.main()
            self.assertEqual(stopped.exception.code, 75)
            saved = json.loads((Path(out) / "convert_report.json").read_text())
            self.assertEqual(saved["status"], "rate_limited")
            self.assertNotIn("source_check", saved)
            self.assertNotIn("gate", saved)
            self.assertIn("huggingface.co/api/models/org/model/tree/main", saved["failure"]["line"])
            self.assertEqual(self.stderr.getvalue().count("FAIL fetch:"), 1)


if __name__ == "__main__":
    unittest.main()
