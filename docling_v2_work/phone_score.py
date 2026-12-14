"""Score v0.19.0 advanced_main's PTY stream against its pulled answer and the CPU reference."""
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import zlib

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docling_v2_work.compare import greedy_scores
from qwen35_work.tok_section import section


# A box coordinate token may land one or two grid units (of 512) away from the source's when a
# phone's kernels round differently. Text tokens must match exactly.
LOCATION = re.compile(r'<location value="(\d+)"/>')
LOCATION_TOLERANCE = 2


def prefix_within_tolerance(ids, teacher, n, piece):
    """Compare the first n generated ids with the source; return (passed, location shifts)."""
    shifts = []
    for i in range(n):
        expected = teacher[i]
        got = ids[i] if i < len(ids) else None
        if got == expected:
            continue
        a = LOCATION.fullmatch(piece(expected))
        b = LOCATION.fullmatch(piece(got)) if got is not None else None
        if not (a and b) or abs(int(a[1]) - int(b[1])) > LOCATION_TOLERANCE:
            return False, shifts
        shifts.append({"token": i, "source": int(a[1]), "phone": int(b[1])})
    return True, shifts


def read_answer(directory, stem):
    # The Android PTY can translate LF to CRLF, including inside a streamed piece.
    raw = (directory / f"{stem}.stream").read_bytes().replace(b"\r\n", b"\n")
    # OpenCL can log to stdout before the first callback. Strip only complete
    # leading INFO lines immediately followed by a yellow piece.
    raw = re.sub(rb"\A(?:INFO: [^\n\x1b]*\n)+(?=\x1b\[33m)", b"", raw, count=1)
    # ColorYellow wraps each streamed content item. The null callback appends
    # one LF. Require that framing so CLI errors cannot be scored as answers.
    pieces = re.findall(rb"\x1b\[33m(.*?)\x1b\[0m", raw, re.DOTALL)
    if raw != b"".join(b"\x1b[33m" + p + b"\x1b[0m" for p in pieces) + b"\n":
        raise ValueError(f"{stem}: unexpected advanced_main stream framing")
    log = (directory / f"{stem}.log").read_bytes().replace(b"\r\n", b"\n")
    text = b"".join(pieces)
    # advanced_main emits the benchmark after the entire capture. A line
    # inside the answer can itself look like an INFO message.
    header = rb"(?:[IWEF]\d{4} [^\n]*?\] |(?:INFO|WARNING|ERROR|FATAL): \[[^\]\n]+\] )?"
    captures = list(re.finditer(rb"^" + header + rb"Captured model output: ", log, re.MULTILINE))
    benchmark = list(re.finditer(rb"^" + header + rb"BenchmarkInfo:$", log, re.MULTILINE))
    if not benchmark:
        benchmark = list(re.finditer(rb"^ *Decode Turn 1: Processed \d+ tokens in ", log, re.MULTILINE))
    if (len(captures) != 1 or not benchmark
            or log[captures[0].end():benchmark[-1].start()] != text + b"\n"):
        raise ValueError(f"{stem}: the pulled answer differs from the stream")
    counts = re.findall(rb"Decode Turn 1: Processed (\d+) tokens in ", log)
    pieces = [p.decode() for p in pieces if p]
    if len(pieces) > 128 or counts != [str(min(len(pieces) + 1, 128)).encode()]:
        raise ValueError(f"{stem}: decode count disagrees with the streamed pieces")
    return text.decode(), pieces


def score(bundle, backend, directory, reference, vision_backend=None):
    if vision_backend is None:
        vision_backend = "cpu"
    check = bundle.parent / "check"
    source = json.loads(reference.read_text())
    if not source["images"]:
        raise ValueError("the source reference contains no images")
    tokenizer = Tokenizer.from_buffer(zlib.decompress(section(bundle)[3][8:]))
    # Individual BPE spellings can have multiple IDs. Refuse ambiguous pieces
    # just as the CPU check does, including byte fallback or merged callbacks.
    by_piece = {}
    for i in range(tokenizer.get_vocab_size()):
        piece = tokenizer.decode([i], skip_special_tokens=False)
        by_piece[piece] = None if piece in by_piece else i
    eos = tokenizer.token_to_id("<|end_of_text|>")
    if eos is None:
        raise ValueError("Missing Granite end-of-text token")

    results = {}
    for name, case in source["images"].items():
        text, pieces = read_answer(directory, Path(name).stem)
        ids = []
        for piece in pieces:
            token = by_piece.get(piece)
            if token is None:
                raise ValueError(f"{name}: cannot identify generated token {piece!r}")
            ids.append(token)
        if len(ids) < 128:
            ids.append(eos)
        matching, n, similarity = greedy_scores(ids, text, case)
        within, shifts = prefix_within_tolerance(
            ids, case["token_ids"], n, lambda i: tokenizer.decode([i], skip_special_tokens=False))
        results[name] = {"text": text, "runtime_token_ids": ids, "matching_prefix_tokens": matching,
                         "prefix_tokens_compared": n, "first_32_match": matching >= n,
                         "first_32_match_within_location_tolerance": within, "location_shifts": shifts,
                         "full_text_exact_match": text == case["text"], "character_edit_similarity": similarity,
                         "passed": within and similarity >= 0.9}

    with bundle.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    passed = all(row["passed"] for row in results.values())
    report = {"backend": backend, "vision_backend": vision_backend, "revision": source["revision"],
              "bundle_sha256": digest, "images": results, "passed": passed}
    check.mkdir(exist_ok=True)
    output = check / f"phone_{backend}_vision-{vision_backend}.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=check, delete=False) as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    Path(f.name).replace(output)
    print(output, "PASS" if passed else "FAIL")
    return passed


if __name__ == "__main__":
    sys.exit(0 if score(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), *sys.argv[5:]) else 1)
