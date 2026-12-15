"""CPU traces from Cactus f16bf49d96925a636cfc296c6512a4cc7f08836f."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np
from cactus.model.run import SimpleAttentionNetwork, build_prompt, load_checkpoint
from cactus.model.tokenizer import BOS_ID, SANTokenizer, encode_pieces

CASES = [
    ("What's the weather in Lagos?", "get_weather", "Get the current weather for a city.", "city"),
    ("Is it raining in Tokyo?", "get_weather", "Get the current weather for a city.", "city"),
    ("Translate hello to Spanish.", "translate", "Translate text to a language.", "text language"),
    ("Set an alarm for 07:30.", "set_alarm", "Set an alarm in HH:MM format.", "time"),
    ("Find flights from Paris to Berlin.", "find_flights", "Search flights.", "origin destination"),
    ("Play Blue Moon.", "play_song", "Play a song by title.", "title"),
    ("Look up order ABC123.", "get_order", "Look up an order by ID.", "order_id"),
    ("Email Sam to say good morning.", "send_email", "Send an email.", "recipient message"),
]


def prompts(tokenizer):
    for query, name, description, fields in CASES:
        schema = dict(type="object", properties={k: dict(type="string") for k in fields.split()},
                      required=fields.split())
        pieces = build_prompt(query, [dict(name=name, description=description, parameters=schema)])
        ids = [BOS_ID] + encode_pieces(tokenizer, pieces)
        assert ids == [BOS_ID] + tokenizer.encode("".join(pieces))
        yield dict(query=query, prompt="".join(pieces), ids=ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--native", action="store_true", help="use the saved bfloat16 compute dtype")
    args = parser.parse_args()
    params, cfg = load_checkpoint(args.model / "checkpoints/needle3.safetensors")
    if not args.native:
        cfg.dtype = "float32"
    net = SimpleAttentionNetwork(cfg)
    tokenizer = SANTokenizer(str(args.model / "tokenizer/tokenizer.model"))
    rows = list(prompts(tokenizer))
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    assert [r["prompt"] for r in rows] == [c["prompt"] for c in cases]
    n = max(len(row["ids"]) for row in rows) + 64

    @jax.jit
    def step(weights, buf, pos):
        return net.apply({"params": weights}, buf)[0, pos]

    if not args.native:
        params = jax.tree.map(lambda x: jax.numpy.asarray(x, jax.numpy.float32), params)
    args.out.mkdir(exist_ok=True, parents=True)
    logits = []
    for row in rows:
        buf = np.zeros((1, n), np.int32)
        start = len(row["ids"])
        buf[0, :start] = row["ids"]
        for i in range(start, start + 64):
            scores = np.asarray(step(params, buf, i-1))
            if i == start:
                logits.append(scores)
            buf[0, i] = scores.argmax()
        tokens = buf[0, start:start+64].tolist()
        row.update(tokens=tokens, text=tokenizer.decode(tokens))
        print(start, row["query"], tokens, flush=True)
    stem = args.out / cfg.dtype
    stem.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    np.save(stem.with_suffix(".npy"), np.stack(logits))


if __name__ == "__main__":
    main()
