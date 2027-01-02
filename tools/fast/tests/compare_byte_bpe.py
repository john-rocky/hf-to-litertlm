"""Compare local tokenizer snapshots without committing large fixtures or downloading models.

Pass folders containing the split vocabulary, settings, library_tokenizer.json and numbers.json.
"""
import json
import random
import sys
import tempfile
from pathlib import Path

from fast import line_ends, metadata
from fast.byte_bpe import tokenizer_file
from fast.check_template import small_config, small_model
from fast.errors import Refused


def encode(raw, rows, texts):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        import litert_lm as lm
    else:
        tokenizer = Tokenizer.from_str(raw.decode())
        if hasattr(tokenizer, "compile"):  # from version 1.0 on
            tokenizer = tokenizer.compile()
        return [tokenizer.encode(t).ids for t in texts]

    config = small_config((rows + 127) // 128 * 128, 512)
    meta = metadata.LlmMetadata(max_num_tokens=512)
    meta.llm_model_type.generic_model.SetInParent()
    meta.stop_tokens.add().token_ids.ids.append(0)
    sections = [("LlmMetadataProto", {}, meta.SerializeToString()), ("HF_Tokenizer_Zlib", {}, metadata.as_section(raw))]
    with small_model(None, config, None, sections=sections) as path:
        with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), cache_dir=str(path.parent)) as engine:
            return [engine.tokenize(t) for t in texts]


def compare(src, rng):
    reference = (src / "library_tokenizer.json").read_bytes()
    expected = json.loads(reference)
    config = json.loads((src / "config.json").read_bytes())
    rows = config.get("vocab_size") or config["llm_config"]["vocab_size"]
    size = max(rows, expected["added_tokens"][-1]["id"] + 1)
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        for file in src.iterdir():
            if file.name not in ("tokenizer.json", "library_tokenizer.json", "numbers.json"):
                (folder / file.name).symlink_to(file.resolve())
        with tokenizer_file(folder) as path:
            raw = path.read_bytes()
        assert json.loads(raw) == expected
        if size > rows:
            try:
                metadata.Tokenizer(folder, rows)
            except Refused as error:
                print(error)
            else:
                raise AssertionError("A token number lies beyond the last row.")
        assert line_ends.text_of(metadata.Tokenizer(folder, size).section()) == raw
        assert not (folder / "tokenizer.json").exists()

    tests = json.loads((src / "numbers.json").read_bytes())
    texts = [case["text"] for case in tests]
    parts = list(" abCDEf89\t\n\r!?éЯßع語ß中א한é🌞🌐0123") + ["   ", "e\u0301", "I'm", "á\r\n", "🇮🇹", "can't", "12.13", "👩‍💻"]
    parts += [t["content"] for t in expected["added_tokens"][:6]]
    texts += ["".join(rng.choices(parts, k=rng.randrange(1, 80))) for _ in range(300)]
    actual = encode(raw, size, texts)
    assert actual == encode(reference, size, texts)
    assert all(t["ids"] == t["with_special"] == ids for t, ids in zip(tests, actual))
    print(src.name, len(tests), "given + 300 random OK", flush=True)


if __name__ == "__main__":
    rng = random.Random(243)
    for folder in sorted(map(Path, sys.argv[1:])):
        compare(folder, rng)
