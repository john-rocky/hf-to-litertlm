"""Retry rate-limited Hub reads."""

import codecs
import math
import os
import re
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from contextvars import ContextVar
from copy import copy
from datetime import timezone
from email.utils import parsedate_to_datetime
from functools import wraps
from threading import Lock, Thread
from urllib import request as urllib_request
from urllib.error import HTTPError
from urllib.parse import urlsplit

from failure_line import format_line


EXIT_CODE = 75
WAITS = 2
HINT = "run the same command again later"
PREFIX = "hub rate limit: "
SUFFIX = f", still refused after {WAITS} waits"
_lock = Lock()
_installed = False
_read_waits = ContextVar("hub_read_waits", default=None)
_first_limit = ContextVar("hub_first_limit", default=None)
_default_hosts = {"hf.co", "huggingface.co", "hub-ci.huggingface.co"}
_rate_limit = re.compile(r'"\w+"\s*;\s*r\s*=\s*[0-9]+\s*;\s*t\s*=\s*([0-9]+)')


class HubRateLimit(BaseException):
    """Pass through download fallbacks, including Transformers' cache fallback."""

    def __init__(self, request, *, reported=False):
        super().__init__(f"{PREFIX}{request}{SUFFIX}")
        self.reported = reported


def _wait(headers):
    delay = None
    after = headers.get("Retry-After", "").strip()
    if after.isascii() and after.isdecimal():
        digits = after.lstrip("0") or "0"
        delay = 330 if len(digits) > 3 else int(digits)
    elif after:
        try:
            when = parsedate_to_datetime(after)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            delay = math.ceil(when.timestamp() - time.time())
        except (TypeError, ValueError, OverflowError, OSError):
            pass
    if delay is None:
        rate = _rate_limit.search(headers.get("RateLimit", ""))
        digits = (rate[1].lstrip("0") or "0") if rate else "300"
        delay = 330 if len(digits) > 3 else int(digits)
    return max(1, min(delay, 330))


def _hub_limit(original, final, hosts):
    return (original.hostname in hosts or final.hostname in hosts
            or (final.hostname or "").endswith((".hf.co", ".huggingface.co")))


@contextmanager
def on_first_limit(callback):
    """Let a caller try its local fallback before the first sleep."""
    token = _first_limit.set(callback)
    try:
        yield
    finally:
        _first_limit.reset(token)


def _retry(method, url, headers, waits):
    if waits == WAITS:
        raise HubRateLimit(f"{method} {url.hostname}{url.path}")
    if waits == 0 and (callback := _first_limit.get()) is not None:
        callback()
    seconds = _wait(headers)
    print(f"Hub rate limit: {url.hostname}: waiting {seconds}s (try {waits + 1}/{WAITS})",
          file=sys.stderr, flush=True)
    time.sleep(seconds)


def urlopen(request, *args, **kwargs):
    """Open an urllib read, replaying the original URL after a Hub 429."""
    is_request = isinstance(request, urllib_request.Request)
    method = request.get_method() if is_request else "GET"
    data = args[0] if args else kwargs.get("data")
    if method not in ("GET", "HEAD") or data is not None or (is_request and request.data is not None):
        return urllib_request.urlopen(request, *args, **kwargs)
    original = urlsplit(request.full_url if is_request else request)
    endpoint = urlsplit(os.environ.get("HF_ENDPOINT", "")).hostname
    hosts = _default_hosts | {endpoint} if endpoint else _default_hosts
    for waits in range(WAITS + 1):
        current = request
        if is_request:
            # urllib attaches redirect history and headers to the Request passed to open().
            current = copy(request)
            current.headers = request.headers.copy()
            current.unredirected_hdrs = request.unredirected_hdrs.copy()
            current.__dict__.pop("redirect_dict", None)
        try:
            return urllib_request.urlopen(current, *args, **kwargs)
        except HTTPError as exc:
            final = urlsplit(exc.geturl())
            if exc.code != 429 or not _hub_limit(original, final, hosts):
                raise
            exc.close()
            _retry(method, final, exc.headers or {}, waits)


def _client_factory():
    import httpx
    from huggingface_hub.constants import HF_URL_HOSTS
    from huggingface_hub.utils._http import default_client_factory

    client = default_client_factory()
    send = client.send

    @wraps(send)
    def send_with_retry(request, *, stream=False, **kwargs):
        try:
            replayable = request.method in ("GET", "HEAD") and not request.content
        except httpx.RequestNotRead:
            replayable = False
        if not replayable:
            return send(request, stream=stream, **kwargs)
        original = urlsplit(str(request.url))
        waits = _read_waits.get() or 0
        while True:
            # Inspect the status before a caller reads any part of a download.
            response = send(request, stream=True, **kwargs)
            url = urlsplit(str(response.url))
            if response.status_code != 429 or not _hub_limit(original, url, HF_URL_HOSTS):
                if not stream:
                    try:
                        response.read()
                    finally:
                        response.close()
                return response
            response.close()
            _retry(request.method, url, response.headers, waits)
            waits += 1
            if _read_waits.get() is not None:
                _read_waits.set(waits)

    client.send = send_with_retry
    return client


def install():
    global _installed
    with _lock:
        if not _installed:
            from huggingface_hub import set_client_factory
            from huggingface_hub.utils import _http

            backoff = _http._http_backoff_base

            @wraps(backoff)
            def bounded_backoff(*args, **kwargs):
                # The pinned client yields once. Keep the waits through its retries,
                # and restore the caller's context before yielding a streaming response.
                with closing(backoff(*args, **kwargs)) as responses:
                    token = _read_waits.set(0)
                    try:
                        response = next(responses)
                    finally:
                        _read_waits.reset(token)
                    yield response

            if not getattr(backoff, "_hub_retry_bounded", False):
                bounded_backoff._hub_retry_bounded = True
                _http._http_backoff_base = bounded_backoff
            set_client_factory(_client_factory)
            _installed = True


def run_cli(main, *args, install_http=True):
    if install_http:
        install()
    try:
        return main(*args)
    except HubRateLimit as exc:
        if not exc.reported:
            print(format_line("fetch", exc, HINT), file=sys.stderr)
        return EXIT_CODE


def run_child(cmd, *, capture_stdout=False, **kwargs):
    """Keep stderr for the verdict while forwarding each chunk as it arrives."""
    read_fd, write_fd = os.pipe()
    chunks = []
    stderr = sys.stderr

    def forward():
        decoder = codecs.getincrementaldecoder(stderr.encoding or "utf-8")(errors="replace")
        with os.fdopen(read_fd, "rb") as pipe:
            while data := pipe.read1(8192):
                message = decoder.decode(data)
                chunks.append(message)
                stderr.write(message)
                stderr.flush()
        message = decoder.decode(b"", final=True)
        if message:
            chunks.append(message)
            stderr.write(message)
            stderr.flush()

    reader = Thread(target=forward)
    reader.start()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE if capture_stdout else None,
                              stderr=write_fd, text=True, errors="replace", **kwargs)
    finally:
        os.close(write_fd)
        reader.join()
    if chunks:
        proc.stderr = "".join(chunks)
        proc.stderr_forwarded = True
    elif proc.stderr is None:
        proc.stderr = ""
    return proc


def check_child(proc):
    """Carry a child's rate-limit verdict through before interpreting its output."""
    if proc.returncode != EXIT_CODE:
        return
    prefix = f"FAIL fetch: {PREFIX}"
    suffix = f"{SUFFIX} -> next: {HINT}"
    for line in reversed((proc.stderr or "").splitlines()):
        message = line.rstrip()
        if message.startswith(prefix) and message.endswith(suffix):
            request = message[len(prefix):-len(suffix)]
            if request:
                raise HubRateLimit(request, reported=getattr(proc, "stderr_forwarded", False))
