"""Check three consecutive turns on a packed LiteRT-LM chat template."""
import argparse
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

QUESTIONS = (
    ("What is the capital of France?", "Paris"),
    ("And the capital of Japan?", "Tokyo"),
    ("Which country did I ask about first?", "France"),
)
DEFAULT_MAX_OUTPUT_TOKENS = 512  # room for a short thought to close, so the next turn has one in its history
TIMEOUT = 900
PREFIX_ERROR = "The new rendered template string does not start with the previous rendered template string"
CONTEXT_ERRORS = (
    "Max number of tokens reached, the context window is full",
    "Max number of tokens reached, context window out of bounds",
    "Input token ids are too long. Exceeding the maximum number of tokens allowed",
    "Not enough space left in the context window for the input",
)


def packed_llm_metadata(bundle):
    """Read the metadata section without loading the weights."""
    from litert_lm_builder.litertlm_header_schema_py_generated import AnySectionDataType
    from litert_lm_builder.litertlm_peek import read_litertlm_header
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

    sections = read_litertlm_header(str(bundle), io.StringIO()).SectionMetadata()
    for i in range(sections.ObjectsLength()):
        section = sections.Objects(i)
        if section.DataType() == AnySectionDataType.LlmMetadataProto:
            with bundle.open("rb") as f:
                f.seek(section.BeginOffset())
                return LlmMetadata.FromString(f.read(section.EndOffset() - section.BeginOffset()))
    return None


def skipped(reason):
    return {"passed": None, "skipped": reason, "turns": []}


def check_conversation(engine, context, max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS, *, errors_only=False):
    import litert_lm

    # Reserve 96 tokens for questions and template overhead across all three turns.
    limit = min(max_output_tokens, max(1, (context - 96) // len(QUESTIONS))) if context else max_output_tokens
    result = {"passed": True, "context_tokens": context or None, "max_output_tokens": limit,
              "requested_max_output_tokens": max_output_tokens, "errors_only": errors_only, "turns": []}
    sampler = litert_lm.SamplerConfig(top_k=1, temperature=0.0)
    with engine.create_conversation(max_output_tokens=limit, sampler_config=sampler) as conv:
        for number, (question, expected) in enumerate(QUESTIONS, 1):
            start = time.monotonic()
            turn = {"question": question, "render": None, "text": "", "channels": {},
                    "expected_answer": expected, "mentions_expected_answer": None, "error": None}
            result["turns"].append(turn)
            try:
                run_turn(conv, turn)
            except Exception as exc:
                error = turn["error"] = str(exc).split("\n", 1)[0].strip() or type(exc).__name__
                if any(marker in error for marker in CONTEXT_ERRORS):
                    if result["passed"]:
                        result.update(passed=None, skipped=f"context full at turn {number}: {error}")
                else:
                    result.update(passed=False, failed_turn=number, error=error)
                break
            finally:
                turn["seconds"] = round(time.monotonic() - start, 3)
            turn["mentions_expected_answer"] = bool(re.search(rf"\b{expected}\b", turn["text"], re.IGNORECASE))
            if errors_only:
                continue
            if question.casefold() not in turn["render"].casefold():
                turn["error"] = "the render is missing the question"
            elif not (turn["text"].strip() or any(text.strip() for text in turn["channels"].values())):
                turn["error"] = "the reply has no text or channel content"
            if result["passed"] and turn["error"]:
                result.update(passed=False, failed_turn=number, error=turn["error"])
    return result


def run_turn(conv, turn):
    # Older runtimes give Python a generic exception and log the status on stderr.
    with tempfile.TemporaryFile() as log:
        saved = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            turn["render"] = conv.render_message_to_string(turn["question"])
            reply = conv.send_message(turn["question"])
            turn["text"], turn["channels"] = str(reply), dict(reply.channels)
        except RuntimeError as exc:
            if str(exc) == "litert_lm_conversation_send_message failed":
                log.seek(0)
                for line in reversed(log.read().decode(errors="replace").splitlines()):
                    _, marker, status = line.partition("Failed to send message: ")
                    if marker:
                        raise RuntimeError(status.strip()) from exc
            raise
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            log.seek(0)
            sys.stderr.write(log.read().decode(errors="replace"))


def check_bundle(bundle, max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS, *, errors_only=False):
    metadata = packed_llm_metadata(bundle)
    if metadata is None or not metadata.jinja_prompt_template.strip():
        return skipped("bundle has no Jinja chat template")

    import litert_lm

    with tempfile.TemporaryDirectory(prefix="chat-turns-") as cache:
        with litert_lm.Engine(str(bundle), backend=litert_lm.Backend.CPU(), cache_dir=cache) as engine:
            return check_conversation(engine, metadata.max_num_tokens, max_output_tokens, errors_only=errors_only)


def check_in_child(bundle, *, errors_only=False):
    cmd = [sys.executable, str(Path(__file__).resolve()), str(bundle)]
    if errors_only:
        cmd.append("--errors-only")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"passed": False, "turns": [], "error": f"chat check timed out after {TIMEOUT} seconds"}
    except OSError as exc:
        return {"passed": False, "turns": [], "error": f"could not start chat check: {exc}"}

    if proc.returncode in (0, 1):
        try:
            result = json.loads(proc.stdout.strip().rsplit("\n", 1)[-1])
            if isinstance(result, dict) and isinstance(result.get("turns"), list):
                passed = result.get("passed")
                if proc.returncode == 0 and passed is True and len(result["turns"]) == len(QUESTIONS):
                    return result
                if proc.returncode == 0 and "passed" in result and passed is None and result.get("skipped"):
                    return result
                if proc.returncode == 1 and passed is False and result.get("error"):
                    return result
        except ValueError:
            pass
    cause = signal.strsignal(-proc.returncode) if proc.returncode < 0 else f"exit {proc.returncode}"
    stderr = proc.stderr.strip().splitlines()
    detail = f": {stderr[-1]}" if stderr else ""
    return {"passed": False, "turns": [], "error": f"chat check process ended without a result ({cause}){detail}"}


def failure_message(result):
    turn = result.get("failed_turn")
    error = result["error"]
    what = f"turn {turn} of a three-turn chat" if turn else "three-turn chat"
    hint = ("the chat template renders an earlier reply another way than when it was the latest one; "
            "see tools/chat_template_prefix/README.md" if PREFIX_ERROR in error
            else "see chat_turns in convert_report.json for the check details")
    return f"{what}: {error}", hint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--json", type=Path, metavar="OUT")
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--errors-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be positive")
    try:
        result = check_bundle(args.bundle, args.max_output_tokens, errors_only=args.errors_only)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}".split("\n", 1)[0]
        result = {"passed": False, "turns": [], "error": error}
    data = json.dumps(result, ensure_ascii=False)
    if args.json:
        args.json.write_text(data + "\n", encoding="utf-8")
    print(data)
    return int(result["passed"] is False)


if __name__ == "__main__":
    sys.exit(main())
