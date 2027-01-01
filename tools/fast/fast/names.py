"""The names of a new file that has not passed its test. They end like its own name: the runtime opens only what ends with .litertlm."""
import os

WAITING, FAILED = ".unchecked", ".failed"


def test_command(old, new, original=None, *, gpu=False):
    """Build a shell command to test the two files."""
    from .next_steps import quoted

    words = ["uv", "run", "fast.py", "test"]
    if original is not None:
        words.extend(("--form", "head.int4", "--original", quoted(original)))
    words.extend((quoted(old), quoted(new)))
    if gpu:
        words.append("--gpu")
    return " ".join(words)


def gpu_notice(old, new, original=None, *, mixed=False, tested=True):
    check = "Not checked in 16 bits. " if mixed else ""
    if mixed and tested:
        check += "The CPU checked a copy with 32-bit products. "
    retry = test_command(old, new, original, gpu=True)
    return f"{check}No GPU has run this file. On the target GPU, run {retry}"


def gpu_result(report, old, passed, original=None, tell=print):
    """Give the retry command with the name the writer actually left on disk."""
    from .half_products import requested

    mixed = requested(report.get("form", {}).get("decode", {}))
    checks = report.get("test", {}).get("checks", [])
    tested = any(c["name"] == "answers" and c["passed"] for c in checks)
    why = gpu_notice(old, report["output"]["path"], original, mixed=mixed, tested=tested)
    report["gpu_skipped"] = True
    if passed is None:
        report["why_not"] = why
    tell(f"gpu       {why}")
    return 0 if passed else 1


def waiting_name(new):
    """While nobody knows yet whether the file is right."""
    return _marked(new, WAITING)


def failed_name(new):
    """When a check has failed."""
    return _marked(new, FAILED)


def _marked(new, mark):
    root, end = os.path.splitext(str(new))
    return f"{root}{mark}{end}"
