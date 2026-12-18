"""Optional comparison on text examples from the pinned model card."""

from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from failure_line import first_line


SECONDS = 30 * 60
MAX_NEW_TOKENS = 1024
TIME_LIMIT = "30-minute card check budget reached"
CONVERSION_LIMIT = "conversion time limit is near"
CAPPED_DEADLINE_ENV = "HF_TO_LITERTLM_CARD_CHECK_DEADLINE"
ONE_MESSAGE = "runner takes one user message"
NO_ANSWER = "the source gave no final answer"
FILE = "card_examples.json"
LONG_TEXT = 8000  # characters kept of a reply that gets no verdict: the record stays small whatever a model writes


def read_card(repo, revision):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        path = hf_hub_download(repo, "README.md", revision=revision)
    except EntryNotFoundError:
        return ""
    return Path(path).read_text(encoding="utf-8")


def prefix_tokens(tokenizer, source, bundle):
    left, right = (tokenizer.encode(text, add_special_tokens=False) for text in (source, bundle))
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


def cut_long_replies(data):
    """Keep the start of the long replies, whose common prefix is counted already, and of a long heading."""
    for row in data["examples"]:
        row["from"] = row["from"][:300]
        if row["kind"] != "long":
            continue
        source, bundle = row["source_reply"], row["bundle_reply"]
        if max(len(source["raw"]), len(source["final"]), len(bundle or "")) > LONG_TEXT:
            source.update(raw=source["raw"][:LONG_TEXT], final=source["final"][:LONG_TEXT])
            row.update(bundle_reply=bundle and bundle[:LONG_TEXT], replies_cut=True)
    return data


def bundle_stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def summarize(rows, *, timeout_reason=None):
    compared = [row for row in rows if row["bundle_reply"] is not None]
    kinds = Counter(row["kind"] for row in compared)
    same = sum(row["same"] is True for row in compared)
    differs = sum(row["same"] is False for row in compared)
    runner_failure = next((row["reason"] for row in rows if row.get("status") == "failed"), None)
    if differs:
        status = "differs"
    elif same:
        status = "same"
    elif kinds["long"]:
        status = "long_only"
    elif runner_failure:
        status = "failed"
    else:
        status = "not_run"
    result = dict(status=status, counts=dict(examples=len(rows), short=kinds["short"], short_same=same,
                                            short_differs=differs, long=kinds["long"],
                                            not_compared=len(rows) - len(compared)))
    if pending := sum(row.get("status") == "not_reached" for row in rows):
        result["not_reached"] = pending
    if status == "failed":
        result["reason"] = runner_failure
    elif timeout_reason:
        result["reason"] = timeout_reason
    elif status == "not_run":
        result["reason"] = next((row["reason"] for row in rows if row.get("reason")), ONE_MESSAGE)
    return result


def check(request, artifact):
    from chat_turns import packed_llm_metadata
    from card_examples import examples
    from convert import sha256_file, source_load_skip_reason, write_json
    from source_reference import SourceUnavailable, card_answer, card_replies

    repo, revision = request["repo"], request["revision"]
    if not revision or revision.startswith("sha256:"):
        return dict(status="not_run", reason="no pinned Hub revision")
    selected = examples(read_card(repo, revision), repo=repo)
    if not selected["examples"]:
        return dict(status="no_examples", refused=dict(Counter(row["reason"] for row in selected["refused"])))
    decisions = request["decisions"]
    if decisions.get("route") in {"inkling2_loop", "needle3"}:
        return dict(status="not_run", reason="the route does not provide a float32 causal-LM checkpoint")
    if remote := decisions.get("remote_recipe"):
        return dict(status="not_run", reason=f"transformers does not register {remote['model_type']!r}")
    template = decisions.get("template") or {}
    if template.get("form") == "none" or template.get("absent"):
        return dict(status="not_run", reason="no chat template")
    basis = template.get("basis")
    if template.get("pass") is False or not isinstance(basis, dict) or basis.get("c1") not in ("string", "parts"):
        return dict(status="not_run", reason=template.get("reason") or "no usable message shape in the template proof")
    if reason := source_load_skip_reason(decisions.get("params")):
        return dict(status="not_run", reason=reason)

    from transformers import __version__

    bundle = Path(request["bundle"])
    identity = bundle_stamp(bundle)
    digest = sha256_file(bundle)
    if request.get("sha256") and digest != request["sha256"]:
        raise ValueError("bundle changed before card check")
    rows = [dict(messages=row["messages"], **{"from": row["from"], "input": row["input"]},
                 source_reply=None, source_new_tokens=None, source_ended=None, bundle_reply=None,
                 same=None, kind=None, status="not_reached") for row in selected["examples"]]
    data = dict(schema=1, repo=repo, revision=revision, source_dtype="float32", transformers_version=__version__,
                bundle=dict(file=request["bundle_file"], sha256=digest), examples=rows)
    write_json(artifact, data)
    prompts = []

    def save_source(index, prompt_size, result, *, opened="", thinking=False):
        prompts.append((prompt_size, opened, thinking))
        row = rows[index]
        row.update(result)
        if len(row["messages"]) != 1 or row["messages"][0]["role"] != "user":
            row.update(status="not_run", reason=ONE_MESSAGE)
        elif not row["source_reply"]["final"]:
            row.update(status="not_run", reason=NO_ANSWER)
        write_json(artifact, data)

    merged = request["merged"]
    try:
        tok = card_replies(merged or repo, None if merged else revision, [row["messages"] for row in rows],
                           template, save_source, max_new_tokens=MAX_NEW_TOKENS)
    except SourceUnavailable as exc:
        artifact.unlink(missing_ok=True)
        return dict(status="not_run", reason=str(exc))

    ready = [(row, prompt) for row, prompt in zip(rows, prompts, strict=True) if row["status"] != "not_run"]
    if ready and time.monotonic() < request["deadline"]:
        context = max(size for _, (size, _, _) in ready) + MAX_NEW_TOKENS
        if request["context"]:
            context = min(context, request["context"])
        with ExitStack() as resources:
            try:
                import litert_lm

                meta = packed_llm_metadata(bundle)
                # Older bundles can pack a thought channel without the reasoning flag.
                has_reasoning = meta is not None and any(
                    channel.is_reasoning_channel or channel.channel_name == "thought" for channel in meta.channels)
                sampler = litert_lm.SamplerConfig(top_k=1, temperature=0.0)
                engine = resources.enter_context(litert_lm.Engine(
                    str(bundle), backend=litert_lm.Backend.CPU(), cache_dir=":nocache", max_num_tokens=context))
            except Exception as exc:
                for row, _ in ready:
                    row.update(status="failed", reason=first_line(str(exc)) or type(exc).__name__)
                write_json(artifact, data)
            else:
                for row, (_, opened, thinking) in ready:
                    if time.monotonic() >= request["deadline"]:
                        break
                    try:
                        # LiteRT-LM 0.20.1 engine.py creates a native conversation with empty history by default.
                        with engine.create_conversation(max_output_tokens=MAX_NEW_TOKENS, sampler_config=sampler) as conv:
                            message = conv.send_message(row["messages"][0]["content"])
                        reply = "".join(part.text for part in message.contents if isinstance(part, litert_lm.Content.Text))
                        raw = row["source_reply"]["raw"]
                        answer = reply.strip() if has_reasoning else card_answer(reply, opened, thinking, reference=raw)
                        if not answer:
                            raise ValueError("the bundle gave no final answer")
                    except Exception as exc:
                        row.update(status="failed", reason=first_line(str(exc)) or type(exc).__name__)
                    else:
                        row["bundle_reply"] = answer
                        source = row["source_reply"]["final"]
                        if row["kind"] == "short":
                            row["same"] = source.strip() == answer.strip()
                        else:
                            row["common_prefix_tokens"] = prefix_tokens(tok, source, answer)
                        del row["status"]
                    write_json(artifact, data)
    if bundle_stamp(bundle) != identity:
        raise ValueError("bundle changed during card check")
    pending = any(row.get("status") == "not_reached" for row in rows)
    return summarize(rows, timeout_reason=request.get("timeout_reason", TIME_LIMIT) if pending else None)


def run(repo, revision, decisions, bundle, out_dir, merged=None, *, sha256=None, context=None):
    """Run the diagnostic in a bounded child and publish any completed rows.

    Concurrent conversions in the same output folder are unsupported.
    """
    deadline = time.monotonic() + SECONDS
    timeout_reason = TIME_LIMIT
    public = out_dir / FILE
    if capped_deadline := os.environ.get(CAPPED_DEADLINE_ENV):
        # Leave the converter time to publish its report and unwind its source stack.
        conversion_deadline = float(capped_deadline) - 180
        if conversion_deadline < deadline:
            deadline, timeout_reason = conversion_deadline, CONVERSION_LIMIT
        if deadline <= time.monotonic():
            return dict(status="not_run", reason=timeout_reason)
    identity = bundle_stamp(bundle)
    with TemporaryDirectory(dir=out_dir, prefix=".card-check-") as tmp:
        work = Path(tmp)
        request = dict(repo=repo, revision=revision, decisions=decisions, bundle=str(bundle.resolve()),
                       bundle_file=os.path.relpath(bundle, out_dir), sha256=sha256,
                       merged=str(Path(merged).resolve()) if merged else None, context=context,
                       deadline=deadline, timeout_reason=timeout_reason)
        (work / "request.json").write_text(json.dumps(request))
        artifact = work / FILE
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return dict(status="not_run", reason=timeout_reason)
        try:
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(work)],
                                  capture_output=True, text=True, errors="replace", timeout=remaining)
            if proc.returncode:
                lines = proc.stderr.strip().splitlines()
                return dict(status="failed", reason=first_line(lines[-1] if lines else f"child exit {proc.returncode}"))
            result = json.loads((work / "result.json").read_text())
        except subprocess.TimeoutExpired:
            if not artifact.is_file():
                return dict(status="not_run", reason=timeout_reason)
            result = summarize(json.loads(artifact.read_text())["examples"], timeout_reason=timeout_reason)
        if artifact.is_file():
            data = cut_long_replies(json.loads(artifact.read_text(encoding="utf-8")))
            artifact.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            if bundle_stamp(bundle) != identity:
                raise ValueError("bundle changed before publishing card check")
            artifact.replace(public)
    return result


def main():
    import hub_retry
    from convert import write_json

    work = Path(sys.argv[1])
    request = json.loads((work / "request.json").read_text())
    hub_retry.install()
    write_json(work / "result.json", check(request, work / FILE))


if __name__ == "__main__":
    main()
