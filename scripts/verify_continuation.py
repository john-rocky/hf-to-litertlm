#!/usr/bin/env python3
"""Check a base model's raw-text continuations against its float32 source on CPU."""
import argparse
import io
import json
from pathlib import Path

from hub_retry import run_cli
import source_text
from source_reference import encode_text, fetch, load_model, rebuilt_sentencepiece, reply, stop_ids

OPENINGS = (
    "Photosynthesis is the process by which",
    "When the train pulled into the station,",
    "The largest planet in our solar system is",
    "A simple recipe for tomato soup begins with",
    "def fibonacci(n):\n    if n <= 1:",
    "The opposite sides of a rectangle are",
    "To convert a temperature from Celsius to Fahrenheit,",
    "At the edge of the forest stood",
)
NEW_TOKENS = 12
# Restart after four and eight source tokens so a near tie early in a reply doesn't decide it.
OFFSETS = (0, 4, 8)
PREFIX_CAP = 2
MIN_CREDIT = 2
# InstructLM-1.3B at d3d1e0b0: two credits on 8/8 openings at int8, 7/8 at int4,
# 0/8 after rotating the int8 output projection by one vocabulary row. Six allows one
# more opening to diverge than the measured int4 run. One opening gets only one vote.
MIN_PROMPTS = 6


def common_prefix(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


def reply_tokens(tok, text, sp=None):
    # The Session API returns text. Compare both decoded replies in the same canonical tokenization.
    # SentencePiece can encode a leading newline as an empty dummy prefix followed by the newline.
    ids = encode_text(tok, text, sp) if text else []
    if ids and not tok.decode(ids[:1]):
        ids = ids[1:]
    return ids


def references(snap, tok, start, sp=None):
    cfg = json.loads((snap / "config.json").read_text())
    path = snap / "generation_config.json"
    gen = json.loads(path.read_text()) if path.is_file() else {}
    stop = stop_ids(gen, cfg, tok.eos_token_id)
    model = load_model(snap, stop, gen.get("pad_token_id", tok.pad_token_id))
    rows = []
    for prompt in OPENINGS:
        ids = start + encode_text(tok, prompt, sp)
        new, text, _ = reply(model, tok, ids, len(ids) + NEW_TOKENS, stop, "")
        rows.append(dict(prompt=prompt, source_prompt_ids=ids, source_generated_ids=new,
                         source_text=text))
    try:
        paragraph = source_text.measure(model, tok, start, sp)
    except Exception as e:  # a context shorter than the paragraph, say: the score is extra, the check goes on
        paragraph = dict(error=ascii(f"{type(e).__name__}: {e}"[:300]))
    return rows, stop, paragraph


def packs_sentencepiece(bundle):
    """True when the bundle holds a SentencePiece model. The exporter packs tokenizer.json instead when the model file
    lacks an added token in use, and the runtime then encodes as Transformers does."""
    from litert_lm_builder.litertlm_header_schema_py_generated import AnySectionDataType
    from litert_lm_builder.litertlm_peek import read_litertlm_header

    sections = read_litertlm_header(str(bundle), io.StringIO()).SectionMetadata()
    return any(sections.Objects(i).DataType() == AnySectionDataType.SP_Tokenizer
               for i in range(sections.ObjectsLength()))


def generate(engine, text, budget):
    from litert_lm import SamplerConfig
    # Session adds the file's start token on the first prefill even with the template off.
    # engine.tokenize encodes only the text. Check the tokenizer and the actual prefill count.
    bos = engine.bos_token_id
    bundle_ids = ([] if bos is None else [bos]) + engine.tokenize(text)
    with engine.create_session(apply_prompt_template=False, sampler_config=SamplerConfig(top_k=1),
                               max_output_tokens=budget) as session:
        session.run_prefill([text])
        actual, = session.run_decode().texts
        count = session.get_benchmark_info().last_prefill_token_count
    return dict(text=text, bundle_prompt_ids=bundle_ids, prefilled=count, bundle_text=actual)


def compare(result, tok, ids, expected, sp=None):
    source_tokens = reply_tokens(tok, expected, sp)
    bundle_tokens = reply_tokens(tok, result["bundle_text"], sp)
    return dict(**result, source_prompt_ids=ids, source_text=expected, source_reply_ids=source_tokens,
                bundle_reply_ids=bundle_tokens, common_prefix=common_prefix(source_tokens, bundle_tokens),
                input_match=ids == result["bundle_prompt_ids"] and len(ids) == result["prefilled"])


def check_prompt(engine, tok, row, stop, start, raw, sp=None):
    prompt, ids = row["prompt"], row["source_prompt_ids"]
    new = row["source_generated_ids"]
    first = compare(raw, tok, ids, row["source_text"], sp)
    print(f"{prompt!r}: source ids {ids}, bundle ids {first['bundle_prompt_ids']}, "
          f"prefilled {first['prefilled']}", flush=True)
    checks = [dict(offset=0, **first)]
    body = ids[len(start):]
    for offset in OFFSETS[1:]:
        if offset >= len(new):
            break
        # Only restart on a prefix that the text-only Session API can reproduce exactly.
        context = ids + new[:offset]
        text = tok.decode(body + new[:offset], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if start + encode_text(tok, text, sp) != context:
            checks.append(dict(offset=offset, skipped="source prefix does not round-trip"))
            continue
        expected = tok.decode([t for t in new[offset:offset + 4] if t not in stop])
        result = compare(generate(engine, text, 4), tok, context, expected, sp)
        checks.append(dict(offset=offset, **result))
    prefixes = [r["common_prefix"] for r in checks if "common_prefix" in r]
    credit = sum(min(n, PREFIX_CAP) for n in prefixes)
    # Restarts can agree even when the unassisted reply contains only indentation.
    has_reply = bool(first["bundle_text"].strip() and first["bundle_reply_ids"])
    row.update(checks=checks, credit=credit, matched=has_reply and credit >= MIN_CREDIT,
               input_match=all(r["input_match"] for r in checks if "input_match" in r))
    print(f"   common prefixes {prefixes}, credit {credit}", flush=True)


def measured(path, tok, start, sp=None):
    """The source rows from a file measured with the author's code (a remote-code family, whose Python is not loaded
    here). Its openings, budget and prompt ids must be the ones this check builds now."""
    ref = json.loads(Path(path).read_text())
    rows = ref["prompts"]
    if ref.get("new_tokens") != NEW_TOKENS or [r["prompt"] for r in rows] != list(OPENINGS):
        raise SystemExit(f"{path}: measured for other openings or another token budget")
    for r in rows:
        if r["source_prompt_ids"] != start + encode_text(tok, r["prompt"], sp):
            raise SystemExit(f"{path}: prompt ids of {r['prompt']!r} differ from this tokenizer's")
    return rows, ref["stop"]


def check(bundle, snap, reference=None):
    from litert_lm import Backend, Engine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=False)
    sp = rebuilt_sentencepiece(snap, tok) if packs_sentencepiece(bundle) else None
    options = dict(backend=Backend.CPU(), enable_benchmark=True, cache_dir=":nocache")
    with Engine(str(bundle), **options) as engine:
        raw = [generate(engine, prompt, NEW_TOKENS) for prompt in OPENINGS]
        # measured() checks the bundle's start ID against the author's recorded
        # prompt IDs. A custom generate() can prepend EOS instead of tokenizer BOS.
        bundle_start = engine.bos_token_id
        token = bundle_start if reference else tok.bos_token_id
        start = [token] if bundle_start is not None and token is not None else []
    if reference:
        rows, stop = measured(reference, tok, start, sp)
        paragraph = None  # the source model is not loaded here
    else:
        rows, stop, paragraph = references(snap, tok, start, sp)  # CPU models are loaded one at a time
    with Engine(str(bundle), **options) as engine:
        for row, actual in zip(rows, raw, strict=True):
            check_prompt(engine, tok, row, stop, start, actual, sp)
    inputs_match = all(row["input_match"] for row in rows)
    score = sum(row["matched"] for row in rows)
    passed = inputs_match and score >= MIN_PROMPTS
    print(f"continuation check {score}/{len(rows)} (bar {MIN_PROMPTS}/{len(rows)}, "
          f"prompt ids {'match' if inputs_match else 'differ'}): {'PASS' if passed else 'FAIL'}", flush=True)
    result = dict(kind="continuation", engine="LiteRT-LM Session", backend="cpu", source=str(snap),
                  new_tokens=NEW_TOKENS, offsets=OFFSETS, prefix_cap=PREFIX_CAP, min_credit=MIN_CREDIT,
                  min_prompts=MIN_PROMPTS, score=score, of=len(rows), inputs_match=inputs_match, passed=passed,
                  prompts=rows)
    if paragraph:
        result["source_paragraph"] = paragraph
        print("source model on a fixed English paragraph: " + (
            f"not scored ({paragraph['error']})" if "error" in paragraph else
            f"perplexity {paragraph['perplexity']}, {paragraph['bits_per_byte']} bits per byte "
            f"(line {paragraph['max_bits_per_byte']})"
            + (": it does not predict readable text" if paragraph["unreadable"] else "")), flush=True)
    if reference:
        result["measured_reference"] = str(reference)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle", type=Path)
    ap.add_argument("source")
    ap.add_argument("--revision")
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--reference", type=Path, help="source rows measured with the author's code (a remote-code "
                                                    "family): used instead of loading the source model")
    args = ap.parse_args()
    snap = Path(args.source)
    if not (snap / "config.json").is_file():
        snap = fetch(args.source, args.revision)
    result = check(args.bundle, snap, args.reference)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
