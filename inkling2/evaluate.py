"""One fresh CPU engine per independent input, including every replay prefix."""

import json
import sys
from functools import lru_cache
from pathlib import Path

import litert_lm as lm
from tokenizers import Tokenizer


@lru_cache(maxsize=1)
def decoded_vocabulary(tokenizer):
    """A single-token decode must have a unique inverse when IDs are unavailable."""
    reverse = {}
    for token in set(tokenizer.get_vocab().values()):
        piece = tokenizer.decode([token], skip_special_tokens=False)
        reverse[piece] = None if piece in reverse else token
    return reverse


def output_ids(response, engine, tokenizer):
    ids = getattr(response, "token_ids", None)
    if ids and isinstance(ids[0], (list, tuple)):
        (ids,) = ids  # one greedy candidate
    if ids:
        return list(ids)
    piece = response.texts[0]
    token = decoded_vocabulary(tokenizer).get(piece)
    if token is None or engine.tokenize(piece) != [token]:
        raise ValueError(f"ambiguous or missing single output ID for {piece!r}")
    return [token]


def predict(bundle, work, tokenizer, cache_length, ids, count):
    def decode(tokens):
        return tokenizer.decode(tokens, skip_special_tokens=False)

    with lm.Engine(
        model_path=str(bundle),
        backend=lm.Backend.CPU(thread_count=4),
        max_num_tokens=cache_length,
        cache_dir=str(work),
        enable_benchmark=True,
    ) as engine:
        if engine.bos_token_id not in (None, -1):
            raise ValueError("session would prepend a start token")
        parts = [decode(ids)]
        if engine.tokenize(parts[0]) != ids:
            # A BPE merge across a generated token boundary can alter the prefix.
            parts = [decode([token]) for token in ids]
        actual = [token for part in parts for token in engine.tokenize(part)]
        if actual != ids:
            raise ValueError(f"runtime prefix mismatch: expected {ids}, got {actual}")
        greedy = lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=0)
        with engine.create_session(
            apply_prompt_template=False, sampler_config=greedy, max_output_tokens=count
        ) as session:
            session.run_prefill(parts)
            chunks, predicted = [], []
            for response in session.run_decode_stream():
                chunks.append(response.texts[0])
                predicted.extend(output_ids(response, engine, tokenizer))
            bench = session.get_benchmark_info()
            if bench.last_prefill_token_count != len(ids):
                raise ValueError("runtime prefill token count changed")
            text = "".join(chunks)
            if decode(predicted) != text or bench.last_decode_token_count != len(predicted):
                raise ValueError("runtime decode token count or text changed")
            return dict(input_ids=actual, tokens=predicted, text=text)


def evaluate(bundle, work):
    tokenizer = Tokenizer.from_file(str(work / "source/tokenizer.json"))
    length = json.loads((work / "plan.json").read_text())["options"]["cache_length"]
    prompts = json.loads((work / "reference.json").read_text())
    for row in prompts:
        prefix = row["input_ids"].copy()
        row["free"] = predict(bundle, work, tokenizer, length, prefix, 32)
        for i, step in enumerate(row["positions"]):
            replay = predict(bundle, work, tokenizer, length, prefix, 1)
            step.update(
                position=i,
                input_ids=replay["input_ids"],
                litert=replay["tokens"][0] if len(replay["tokens"]) == 1 else None,
            )
            prefix.append(step["reference"])
        (work / "check.json").write_text(json.dumps(prompts, indent=2))


if __name__ == "__main__":
    evaluate(Path(sys.argv[2]), Path(sys.argv[1]))
