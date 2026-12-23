"""litertlm_manifest -- reference reader for ``litertlm_manifest.json``.

The deployment manifest is shipped at the root of .litertlm model repos. This
module answers one question: given this device, which file do I download, on
which backend, with which settings? It does not run models.

Core is IO-free: pass a parsed manifest (a dict) or a JSON string to
``parse_manifest``. ``fetch_manifest`` is a convenience built on ``urllib``.
Standard library only, Python 3.10+. A line-for-line reading of
``readers/ts/src/index.ts``; the resolution rules live in ``readers/README.md``.

Spec: https://github.com/john-rocky/hf-to-litertlm/blob/main/manifest/SCHEMA.md
"""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Optional, Union

__all__ = [
    "Manifest",
    "Resolution",
    "declared_channels",
    "fetch_manifest",
    "parse_manifest",
    "resolve",
    "thinking_control",
    "thinking_markers",
]

_MISSING = object()

# What JavaScript's encodeURIComponent leaves alone, besides letters, digits and "-_.~".
_URL_SAFE = "!~*'()"

_THINKING_CONTROLS = ("switch", "always", "never", "model")


def _encode(text: str) -> str:
    return urllib.parse.quote(text, safe=_URL_SAFE)


def _dig(obj: Any, *keys: str) -> Any:
    """Walk nested dicts; None as soon as a step is missing or not a dict."""
    for key in keys:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


@dataclass
class Manifest:
    """A parsed manifest: the file's JSON object plus where it was fetched from.

    ``data`` is the raw dict. ``revision`` is not part of the file: it is the
    revision the manifest was fetched at, stamped by ``fetch_manifest`` so
    ``resolve`` URLs follow a pinned fetch. ``None`` means "main".
    """

    data: dict[str, Any]
    revision: Optional[str] = None

    @property
    def repo(self) -> str:
        """Download repo; ``fetch_manifest`` replaces the file's value with the fetch source."""
        return self.data["repo"]

    @repo.setter
    def repo(self, value: str) -> None:
        self.data["repo"] = value

    @property
    def variants(self) -> list[dict[str, Any]]:
        return self.data["variants"]

    @property
    def model(self) -> dict[str, Any]:
        return self.data.get("model") or {}


@dataclass
class Resolution:
    file: str
    """File name inside the repo; ``url`` uses the fetched revision or the resolve override."""
    url: str
    backend: str
    variant: dict[str, Any]
    session_defaults: Optional[dict[str, Any]] = None
    capabilities: Optional[dict[str, Any]] = None
    thinking_channel: Optional[dict[str, Any]] = None
    context_length: Optional[int] = None
    notes: list[str] = field(default_factory=list)
    """platform_notes + known_issues of the chosen variant: surface these to the app developer."""
    reason: str = ""
    """Why this variant/backend was chosen (for logs)."""


def _require_non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or value.strip() == "":
        raise ValueError(f"{name} must be a non-empty string (required for download URLs)")
    return value


def parse_manifest(text_or_dict: Union[str, bytes, dict[str, Any]]) -> Manifest:
    """Parse and strictly validate a manifest. Fails here, never inside ``resolve``."""
    if isinstance(text_or_dict, (str, bytes, bytearray)):
        m = json.loads(text_or_dict)
    else:
        m = text_or_dict
    if (
        not isinstance(m, dict)
        or not m.get("manifest_schema")
        or not isinstance(m.get("variants"), list)
        or len(m["variants"]) == 0
    ):
        raise ValueError("not a litertlm_manifest.json (missing manifest_schema or variants)")
    schema = m["manifest_schema"]
    if not isinstance(schema, str) or not re.match(r"0\.1\.", schema):
        raise ValueError(f"unsupported manifest_schema {schema} (reader supports 0.1.x)")
    _require_non_empty_string(m.get("repo"), "manifest.repo")
    for index, v in enumerate(m["variants"]):
        name = v.get("file") if isinstance(v, dict) else None
        _require_non_empty_string(name, f"variants[{index}].file")
        backends = v.get("backends")
        if not isinstance(backends, list) or len(backends) == 0:
            raise ValueError(f"variant {name} lists no backends (schema requires minItems: 1)")
        # String lists are checked here, at parse, so a wrong-typed element fails
        # before it can reach a resolve() result (same rule as the TS and Dart readers).
        requirements = v.get("requirements")
        lists = [
            ("backends", backends),
            ("platforms", v.get("platforms", _MISSING)),
            (
                "requirements.platform_notes",
                requirements.get("platform_notes", _MISSING) if isinstance(requirements, dict) else _MISSING,
            ),
            ("known_issues", v.get("known_issues", _MISSING)),
        ]
        for label, items in lists:
            if items is not _MISSING and (
                not isinstance(items, list) or any(not isinstance(s, str) for s in items)
            ):
                raise ValueError(f"variant {name}: {label} must be a list of strings")
    return Manifest(m)


def fetch_manifest(repo: str, revision: str = "main", timeout: float = 30.0) -> Manifest:
    """Fetch from the Hugging Face Hub. ``resolve`` URLs follow this source repo and revision."""
    _require_non_empty_string(repo, "source repo")
    url = f"https://huggingface.co/{repo}/resolve/{_encode(revision)}/litertlm_manifest.json"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as res:
            text = res.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        err.close()
        raise ValueError(f"no litertlm_manifest.json at {url} (HTTP {err.code})") from err
    m = parse_manifest(text)
    # A copied manifest can still name its origin; downloads belong to the fetch source.
    m.repo = repo
    m.revision = revision
    return m


def resolve(
    manifest: Manifest,
    platform: Optional[str] = None,
    device_class: Optional[str] = None,
    backend: Optional[str] = None,
    revision: Optional[str] = None,
) -> Optional[Resolution]:
    """Pick the variant + backend for a device. v0.1 algorithm, deterministic:

    1. A variant with ``platforms`` (manifest 0.1.6+) competes only when the
       requested platform is in that list; with no platform requested it does not
       compete. When this leaves no variant at all, all of them compete.
    2. An explicit ``backend`` request is a filter, not a score: only variants
       listing it compete, the result keeps that backend, and ``resolve`` returns
       None when no competing variant lists it. It never substitutes another backend.
    3. A variant with a ``recommended`` entry matching the requested platform wins;
       matching ``device_class`` too ranks higher. When a backend was requested,
       only recommendations naming that backend count.
    4. Otherwise the smallest variant (by ``size_bytes``), on the requested backend
       (else its ``default_backend``, else the first listed backend).

    Ties break toward the smaller file. The resolver never returns a backend
    absent from the variant's verified ``backends`` list; recommendations naming
    an unlisted backend are ignored.
    """
    requested = backend
    # Absent platforms = every platform. If every variant is made for other platforms, all compete.
    on_platform = [
        v for v in manifest.variants if v.get("platforms") is None or platform in v["platforms"]
    ]
    # Also exclude empty lists in manually constructed or subsequently mutated manifests.
    candidates = [
        v
        for v in on_platform or manifest.variants
        if len(v["backends"]) > 0 and (not requested or requested in v["backends"])
    ]
    if not candidates:
        return None

    scored: list[tuple[dict[str, Any], str, int, str]] = []
    for v in candidates:
        score = 0
        chosen = requested
        reason = f"supports requested backend {requested}" if requested else "fallback: smallest variant"
        recommended = v.get("recommended")
        if platform and recommended:
            recs = [
                r
                for r in recommended
                if r.get("platform") == platform
                and r.get("backend") in v["backends"]
                and (not requested or r.get("backend") == requested)
            ]
            class_rec = None
            if device_class:
                class_rec = next((r for r in recs if r.get("device_class") == device_class), None)
            rec = class_rec
            if rec is None:
                rec = next((r for r in recs if not r.get("device_class") or not device_class), None)
            if rec is None and recs:
                rec = recs[0]
            if rec is not None:
                score = 300 if class_rec is not None else 200
                chosen = requested or rec["backend"]
                class_note = ""
                if class_rec is None and device_class and rec.get("device_class"):
                    class_note = (
                        f" (no {device_class} entry; using the {rec['device_class']} recommendation)"
                    )
                scope = f"/{device_class}" if class_rec is not None else ""
                reason = f"recommended for {platform}{scope}{class_note}: {rec.get('reason') or ''}".strip()
        if not chosen:
            default = v.get("default_backend")
            chosen = default if default and default in v["backends"] else v["backends"][0]
        scored.append((v, chosen, score, reason))

    def rank(item: tuple[dict[str, Any], str, int, str]) -> tuple[int, float]:
        size = item[0].get("size_bytes")
        return (-item[2], size if isinstance(size, (int, float)) else math.inf)

    scored.sort(key=rank)  # stable: ties keep manifest order
    v, chosen, _score, reason = scored[0]
    caps = _dig(manifest.data, "model", "capabilities")
    thinking = _dig(caps, "thinking")
    rev = _encode(revision if revision is not None else (manifest.revision or "main"))
    # Encode per path segment so a repo that nests variants in subfolders
    # (file containing '/') keeps its structure; '%2F' would 404.
    path = "/".join(_encode(part) for part in v["file"].split("/"))
    requirements = v.get("requirements")
    notes = list(_dig(requirements, "platform_notes") or []) + list(v.get("known_issues") or [])
    return Resolution(
        file=v["file"],
        url=f"https://huggingface.co/{manifest.repo}/resolve/{rev}/{path}",
        backend=chosen,
        variant=v,
        session_defaults=_dig(manifest.data, "model", "session_defaults"),
        capabilities=caps,
        thinking_channel=thinking.get("channel") if isinstance(thinking, dict) and thinking.get("declared") else None,
        context_length=_dig(manifest.data, "model", "context_length"),
        notes=notes,
        reason=reason,
    )


def thinking_markers(manifest: Manifest) -> Optional[dict[str, Any]]:
    """The model's declared thinking-channel markers (exact strings, whitespace
    included), e.g. for wiring a streaming parser. None when the model declares
    no thinking channel."""
    thinking = _dig(manifest.data, "model", "capabilities", "thinking")
    if isinstance(thinking, dict) and thinking.get("declared"):
        return thinking.get("channel")
    return None


def thinking_control(manifest: Manifest) -> Optional[str]:
    """What the bundle's template does about thinking (manifest 0.1.3+).

    "switch": it reads ``enable_thinking``, so set that per turn; "always": every
    reply starts inside the thought channel; "never": no reply does; "model": the
    template leaves it to the model. None when the manifest does not say, or says
    a value this reader does not know.
    """
    control = _dig(manifest.data, "model", "capabilities", "thinking", "control")
    return control if isinstance(control, str) and control in _THINKING_CONTROLS else None


def declared_channels(manifest: Manifest) -> list[dict[str, Any]]:
    """The bundle's full declared channel set (manifest 0.1.1+): thinking,
    tool-call, or anything else a model declares. Empty for 0.1.0 manifests;
    fall back to ``thinking_markers`` plus your runtime's default channels."""
    channels = _dig(manifest.data, "model", "capabilities", "channels")
    return channels if isinstance(channels, list) else []
