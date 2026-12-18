"""Fixed OCR fixtures and a model-independent decision over raw page replies."""
import base64
import csv
import ctypes
from fractions import Fraction
import hashlib
import importlib.metadata
from itertools import groupby
import json
import os
from pathlib import Path
import re
import sys
import sysconfig
import unicodedata

ROOT = Path(__file__).resolve().parents[1] / "ocr_pages"
BASE = ("paragraph", "table", "notice", "label", "meeting", "dense", "photo", "chinese")
EXTRA = dict(vi="vietnamese", ja="japanese", ko="korean", hi="hindi", ne="nepali",
             bn="bengali", th="thai", ar="arabic", ru="russian")
TABLE = "Table Recognition:"
# Keep a full 128-position block free. The conversation API does not tell
# context exhaustion apart from EOS, even on a successful synchronous call.
CONTEXT_MARGIN = 128
DEFAULT_CONTEXT = 4096


def log_reply(*parts):
    """Escape only the console copy. A logging failure must not fail a page."""
    stream = sys.stdout
    encoding = getattr(stream, "encoding", None) or "utf-8"
    line = " ".join(map(str, parts))
    try:
        print(line.encode(encoding, errors="backslashreplace").decode(encoding), file=stream, flush=True)
    except (OSError, ValueError, LookupError):
        pass


def fixtures(languages):
    """Always emit an explicit failed row for a missing or altered input."""
    manifest = {p["file"]: p for p in json.loads((ROOT / "pages.json").read_text(encoding="utf-8"))}
    for name in [*BASE, *(v for k, v in EXTRA.items() if k in languages)]:
        file = name + ".png"
        row = manifest.get(file, dict(file=file, units=[], prompt="OCR:"))
        path = ROOT / file
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row.get("sha256"):
            row["error"] = "missing page or SHA-256 mismatch"
        yield row


def distance(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def compact(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


DELIMITERS = (",", "\t", ";")


def matching_records(records):
    widths = set()
    for row in records:
        if len(row) >= 2:
            if len(row) in widths:
                return True
            widths.add(len(row))
    return False


def csv_table(lines):
    for delimiter in DELIMITERS:
        try:
            if matching_records(csv.reader(lines, delimiter=delimiter, strict=True)):
                return True
        except csv.Error:
            # Keep both the default CSV interpretation and the line-wise
            # fallback for malformed quotes in surrounding prose.
            if matching_records(csv.reader(lines, delimiter=delimiter)):
                return True
            if matching_records(next(csv.reader([line], delimiter=delimiter)) for line in lines):
                return True
    return False


def is_table(text):
    """Recognize structure in the original reply without changing the scored text."""
    lines = [line for line in text.splitlines() if not line.lstrip().startswith(("```", "~~~"))]
    body = "\n".join(lines)
    if re.search(r"</?(?:table|caption|colgroup|col|thead|tbody|tfoot|tr|td|th)(?:\s[^>]*)?/?>", body, re.I):
        return True
    if re.search(r"</?(?:otsl|[felux]cel|ched|rhed|srow)>", body, re.I):
        return True
    if sum("|" in line.strip()[1:-1] or line.count("|") >= 2 for line in lines) >= 2:
        return True

    # Adjacent physical rows still count inside a single quoted CSV field.
    previous = set()
    for line in lines:
        rows = set()
        for delimiter in DELIMITERS:
            fields = next(csv.reader([line], delimiter=delimiter))
            if len(fields) >= 2:
                rows.add((delimiter, len(fields)))
        if previous & rows:
            return True
        previous = rows

    # Conversely, a quoted field may span lines. Restart at each block
    # as well, so quotes in another block cannot hide a pair of records.
    if csv_table(lines):
        return True
    blocks = groupby(lines, key=lambda line: bool(line.strip()))
    return any(csv_table(list(block)) for nonempty, block in blocks if nonempty)


def layout_units(units, source, target):
    """Match repeated cells once per normalized occurrence on each side."""
    keys = [compact(unit) for unit in units]
    available = {k: source.count(k) for k in set(keys) if k}
    remaining = {k: target.count(k) for k in available}
    hits, kept, lost = [], [], []
    for unit, key in zip(units, keys):
        if available.get(key):
            available[key] -= 1
            hits.append(unit)
            if len(key) >= 4:
                if remaining[key]:
                    remaining[key] -= 1
                    kept.append(unit)
                else:
                    lost.append(unit)
    return hits, kept, lost


def decide(pages, page_limit, pool_limit, card_languages):
    """Each row has units, language and original/bundle dicts with text, finish and tokens."""
    languages = set(card_languages or ["en"])
    results = []
    table_probes = []
    edits = characters = 0
    per_page, pooled = Fraction(str(page_limit)), Fraction(str(pool_limit))
    readable_pages = {}
    for index, page in enumerate(pages):
        page = page or {"error": "missing page"}
        original, bundle = page.get("original") or {}, page.get("bundle") or {}
        a, b = original.get("text") or "", bundle.get("text") or ""
        units = page.get("units") or []
        valid = ("error" not in page and bool(units)
                 and all("error" not in side and isinstance(side.get("text"), str)
                         and side.get("finish") in ("stop", "length") for side in (original, bundle)))
        if valid and page.get("prompt") == TABLE and not is_table(a):
            reason = "original reply is not a table" if a else "empty original reply"
            table_probes.append(dict(page, reason=reason))
            continue
        source, target = compact(a), compact(b)
        if "layout" in page:
            # Use the same normalized reading text for lengths, units and emptiness.
            a, b = source, target
        complete = valid and (not a or bool(b))
        # The extra prompt can veto a conversion, never help it pass.
        ordinary = page.get("prompt", "OCR:") == "OCR:"
        if "layout" in page:
            # A layout transcription is the primary reply for this image.
            ordinary = True
            layout = page["layout"]
            complete = complete and layout["original_valid"] and layout["bundle_valid"]
            d = layout["grouped_edits"]
        else:
            d = distance(a, b)
        if ordinary:
            edits += d
            characters += len(a)
        budget = max(1, int(per_page * len(a)))
        hits = [u for u in units if compact(u) and compact(u) in source]
        retained = [u for u in hits if len(compact(u)) >= 4]
        lost = [u for u in retained if compact(u) not in target]
        if "layout" in page:
            hits, kept, lost = layout_units(units, source, target)
        relevant = ordinary and page.get("language", "en") in languages
        readable = ordinary and bool(units) and 2 * len(hits) >= len(units)
        if "layout" in page and not layout["original_valid"]:
            readable = False
        if relevant:
            # Anonymous decision inputs represent distinct pages.
            key = page.get("file") or index
            readable_pages[key] = readable_pages.get(key, False) or readable
        rules = dict(complete=complete, finish=original.get("finish") != "stop" or bundle.get("finish") == "stop",
                     page=d <= budget, kept=not lost)
        results.append(dict(page, rules=rules, edits=d, characters=len(a), allowed=budget,
                            error_rate=d / len(a) if a else (None if d else 0),
                            kept=[u for u in retained if u not in lost], lost=lost,
                            reference_hits=hits, eligible=relevant, readable=readable))
        if "layout" in page:
            rules["layout"] = layout["passed"]
            failed = {k for k, ok in rules.items() if not ok}
            excused = (bool(failed) and failed <= {"page", "layout"}
                       and layout["same_count"] and layout["same_labels"] and page["tie"]["eligible"])
            results[-1].update(kept=kept, near_tie=excused, passed=not failed or excused)
    rules = {k: bool(results) and all(p["rules"][k] for p in results)
             for k in ("complete", "finish", "page", "kept")}
    eligible, sound = len(readable_pages), sum(readable_pages.values())
    rules.update(pool=edits <= pooled * characters, sound=eligible > 0 and sound * 2 >= eligible)
    if any("layout" in p for p in results):
        # Preserve the literal per-page results, including excused edits in the pool.
        for key in ("page", "layout"):
            rules[key] = all(p["rules"].get(key, True) or p.get("near_tie", False) for p in results)
        rules["near_tie_limit"] = sum(bool(p.get("near_tie")) for p in results) <= 2
    verdict = "inconclusive" if not rules["sound"] else "pass" if all(rules.values()) else "fail"
    return dict(passed=verdict == "pass", verdict=verdict, rules=rules, pages=results, table_probes=table_probes,
                failed_rules=[k for k, ok in rules.items() if not ok], page_limit=page_limit, pool_limit=pool_limit,
                card_languages=list(card_languages or []), eligible=eligible, readable=sound,
                characters=characters, edits=edits, error_rate=edits / characters if characters else None)


AUDITED_VERSION = "0.20.1"


def installed_reader_version():
    try:
        versions = {importlib.metadata.version(name) for name in ("litert-lm", "litert-lm-api")}
    except importlib.metadata.PackageNotFoundError:
        return None
    return AUDITED_VERSION if versions == {AUDITED_VERSION} else None


def recorded_file(record, loaded):
    """Match the actual path and the wheel RECORD's URL-safe SHA-256."""
    path = Path(loaded).absolute()
    if path != Path(record.locate()).absolute() or path != path.resolve(strict=True):
        return False
    if not record.hash or record.hash.mode != "sha256":
        return False
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii") == record.hash.value


def mapped_libraries():
    """Enumerate file mappings, including libraries opened outside the binding."""
    if sys.platform.startswith("linux"):
        with open("/proc/self/maps", encoding="utf-8", errors="surrogateescape") as maps:
            for row in maps:
                parts = row.rstrip("\n").split(None, 5)
                if len(parts) == 6 and parts[5].startswith("/"):
                    yield Path(parts[5]), int(parts[4]), parts[3]
    elif sys.platform == "darwin":
        dyld = ctypes.CDLL(None)
        dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        for i in range(dyld._dyld_image_count()):
            yield Path(os.fsdecode(dyld._dyld_get_image_name(i))), None, None
    elif sys.platform == "win32":
        import psutil
        for mapping in psutil.Process().memory_maps():
            yield Path(mapping.path), None, None
    else:
        raise RuntimeError("cannot enumerate loaded libraries")


def python_reader_version():
    """Verify the live package and native mappings after each decode."""
    try:
        from litert_lm import _ffi

        version = installed_reader_version()
        dist = importlib.metadata.distribution("litert-lm-api")
        if version is None or dist.version != version or not isinstance(_ffi._LIB, ctypes.CDLL):
            return None
        roots = {Path(sysconfig.get_path(k)).resolve() for k in ("purelib", "platlib")}
        if Path(dist.locate_file("")).resolve() not in roots:
            return None
        records = {str(p): p for p in dist.files or () if p.parts[0] == "litert_lm"}
        for name, module in sys.modules.copy().items():
            if name != "litert_lm" and not name.startswith("litert_lm."):
                continue
            spec = module.__spec__
            if spec.name != name or spec.origin != module.__file__:
                return None
            key = name.replace(".", "/") + ("/__init__.py" if spec.submodule_search_locations is not None else ".py")
            if not recorded_file(records[key], module.__file__):
                return None

        # Check the actual mappings as well as the CDLL's reported filename.
        package = Path(dist.locate_file("litert_lm")).absolute()
        lib = Path(_ffi._LIB._name).absolute()
        names = {"liblitert-lm.so", "liblitert-lm.dylib", "litert-lm.dll"}
        if lib.parent != package or lib.name not in names:
            return None
        verified = set()
        for path, inode, device in set(mapped_libraries()):
            if "litert_lm" not in path.parts and path.name.removesuffix(" (deleted)") not in names:
                continue
            key = "litert_lm/" + path.relative_to(package).as_posix()
            if not recorded_file(records[key], path):
                return None
            if inode is not None:
                stat = path.stat()
                major, minor = (int(n, 16) for n in device.split(":"))
                if inode != stat.st_ino or os.makedev(major, minor) != stat.st_dev:
                    return None
            verified.add(path)
        return version if lib in verified else None
    except (ImportError, AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return None


def runtime_context(conv):
    """Only an audited conversation can supply a trusted executor limit."""
    try:
        from litert_lm import _ffi

        lib = conv._lib
        if lib is not _ffi._LIB:
            return None
        getter = lib.litert_lm_benchmark_info_get_max_num_tokens
        getter.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        getter.restype = ctypes.c_int
        info = _ffi.create_checked(lib, "litert_lm_conversation_get_benchmark_info", conv._ptr)
        try:
            context = _ffi.get_checked(lib, "litert_lm_benchmark_info_get_max_num_tokens", ctypes.c_int, info)
        finally:
            lib.litert_lm_benchmark_info_delete(info)
        return context if python_reader_version() else None
    except (ImportError, AttributeError, RuntimeError, ctypes.ArgumentError):
        return None


def measured_context(pages):
    limits = {row["bundle"].get("context") for row in pages if row.get("bundle")}
    return limits.pop() if len(limits) == 1 else None


def runtime_reply(generate, limit):
    """LiteRT-LM counts EOS but exposes no token stream on conversation replies."""
    reply = generate(limit + 1)
    count = reply["tokens"]
    if type(count) is not int or not 0 < count <= limit + 1:
        raise ValueError(f"unexpected decode count {count}")
    if reply.get("reader_version") != AUDITED_VERSION:
        return dict(reply, finish="unknown", finish_source="runtime_version")
    # LiteRT-LM v0.20.1 runtime/core/tasks.cc:140-160,944-949. Before
    # max_output_tokens, only a stop match (419-435), full KV cache, or a
    # positive benchmark decode target can end a successful decode. Engine
    # enables counters only (python/litert_lm/engine.py:140-141, c/engine.cc:
    # 853-879), leaving that target zero. Conversation accepts a full cache
    # as completion (runtime/conversation/internal_callback_util.cc:302-342).
    if count <= limit:
        # tasks.cc:719-724 reports the executor limit after the static KV
        # clamp (llm_litert_compiled_model_executor.cc:104-118,2478).
        context = reply.get("context")
        prompt = reply.get("prompt_tokens")
        if (type(context) is not int or type(prompt) is not int or prompt <= 0
                or prompt + count > context - CONTEXT_MARGIN):
            return dict(reply, finish="unknown", finish_source="context")
        return dict(reply, finish="stop", finish_source="decode_count_and_context")
    # Recover the exact scored prefix without re-tokenizing or counting the
    # lookahead character(s). Greedy, fresh conversations have identical input.
    prefix = generate(limit)
    if prefix.get("reader_version") != AUDITED_VERSION:
        return dict(prefix, finish="unknown", finish_source="runtime_version")
    if prefix["tokens"] != limit:
        raise ValueError("inconsistent decode count on prefix replay")
    return dict(prefix, finish="length", finish_source="decode_count", sampled_tokens=count)


def compare(bundle, pages, settings, work, page_limit, pool_limit, max_tokens):
    """Run a new greedy CPU conversation for each source reply, then apply the common gate."""
    import litert_lm as lm

    # The inference from counts is specific to these bindings and decode loop.
    version = installed_reader_version()
    cache = work / "runtime"
    cache.mkdir()
    cpu = lm.Backend.CPU(thread_count=4)
    sampler = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=0)
    with lm.Engine(str(bundle), backend=cpu, vision_backend=cpu, cache_dir=str(cache),
                   enable_benchmark=True) as engine:
        if sorted(engine.eos_token_ids) != sorted([i] for i in settings["stops"]):
            raise ValueError("runtime stop token IDs differ")
        for row in pages:
            prompt = row["prompt"]
            if "error" in row:
                row["error"] = row["error"] or "reference failed without a message"
                continue
            try:
                msg = lm.Contents.of(lm.Content.ImageFile(str(ROOT / row["file"])), prompt)

                def generate(budget):
                    with engine.create_conversation(sampler_config=sampler, max_output_tokens=budget) as conv:
                        text = str(conv.send_message(msg).contents)
                        stats = conv.get_benchmark_info()
                        prompt_tokens, tokens = stats.last_prefill_token_count, stats.last_decode_token_count
                        if prompt_tokens != len(settings["ids"][prompt]):
                            raise ValueError(f"unexpected runtime token counts {stats}")
                        # Require the live audit for lookahead and prefix replay too.
                        context = (runtime_context(conv) or None) if version else None
                        return dict(text=text, tokens=tokens, prompt_tokens=prompt_tokens, context=context,
                                    reader_version=version if context else None)

                row["bundle"] = runtime_reply(generate, max_tokens)
            except Exception as exc:
                row["error"] = f"bundle: {exc!r}"
            else:
                log_reply(row["file"], prompt, row["bundle"])
    result = decide(pages, page_limit, pool_limit, settings["languages"])
    result.update(context=measured_context(pages), context_margin=CONTEXT_MARGIN,
                  max_new_tokens=max_tokens, generation_budget=max_tokens + 1,
                  stop_ids=settings["stops"])
    return result


def phone_inputs(scores):
    """Use the ordinary prompt on three checked images, preferring an added language page."""
    rows = {}
    for page in scores["pages"]:
        if page["prompt"] != TABLE:
            rows.setdefault(page["file"], page)
    third = next((name + ".png" for name in EXTRA.values() if name + ".png" in rows), "chinese.png")
    keys = ("file", "sha256", "language", "units", "prompt", "original")
    pages = [{k: rows[name][k] for k in keys} for name in ("paragraph.png", "table.png", third)]
    return dict(pages=pages, **{k: scores[k] for k in ("page_limit", "pool_limit", "card_languages", "max_new_tokens")})


def write_phone(folder, scores, bundle_name, digest):
    manifest = phone_inputs(scores)
    folder.mkdir(exist_ok=True)
    for page in manifest["pages"]:
        pixels = (ROOT / page["file"]).read_bytes()
        if hashlib.sha256(pixels).hexdigest() != page["sha256"]:
            raise ValueError(f"fixture changed during comparison: {page['file']}")
        (folder / page["file"]).write_bytes(pixels)
    manifest.update(model=bundle_name, model_sha256=digest, context=scores.get("context"))
    (folder / "references.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
