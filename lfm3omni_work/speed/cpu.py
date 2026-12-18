"""Run the pinned card's text-output cases with a fresh engine per question."""
import hashlib
import json
from pathlib import Path
import re
import sys

RECORDS = Path("records")
CARD = RECORDS / "fixtures-fixtures.json"


def norm(text):
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("-", " ")).split())


def check(rule, text):
    if rule["kind"] == "none":
        return None, None
    if rule["kind"] == "regex":
        return bool(re.search(rule["pattern"], text, re.I)), None
    import jiwer
    assert rule["kind"] == "wer"
    wer = jiwer.wer(norm(rule["reference"]), norm(text))
    return wer <= rule["max"], wer


def run(label, model, log):
    import litert_lm as lm
    assert hashlib.sha256(CARD.read_bytes()).hexdigest() == (
        "fa58c5aa61ade9871f364d9555ad5c8d8a5d0f89d98a2847efb6b7ed6bb01a5b")
    card = json.loads(CARD.read_text())
    for name, info in card["media"].items():
        data = Path("media", name).read_bytes()
        assert len(data) == info["bytes"] and hashlib.sha256(data).hexdigest() == info["sha256"]
    rows = []
    print(label, model, "4 threads per CPU backend, greedy, template default thinking off, cap 64")
    for fx in card["fixtures"]:
        if fx["mode"] != "text":
            continue
        assert fx["max_new_tokens"] == 64
        messages = [{"role": "system", "content": fx["system"]}] if fx["system"] else None
        parts = []
        for media in fx["media"]:
            part = {"image": lm.Content.ImageFile, "audio": lm.Content.AudioFile}[media["kind"]]
            parts.append(part(str(Path("media", media["name"]).resolve())))
        if fx["user"]:
            parts.append(lm.Content.Text(fx["user"]))
        msg = lm.Message.user(lm.Contents.of(*parts))
        print("Starting", fx["id"])
        with lm.Engine(str(Path(model).resolve()), backend=lm.Backend.CPU(thread_count=4),
                       vision_backend=lm.Backend.CPU(thread_count=4),
                       audio_backend=lm.Backend.CPU(thread_count=4), cache_dir=":nocache") as engine:
            sampler = lm.SamplerConfig(top_k=1, top_p=1., temperature=0.)
            with engine.create_conversation(messages=messages, sampler_config=sampler,
                                            max_output_tokens=fx["max_new_tokens"]) as conv:
                render = conv.render_message_to_string(msg)
                reply = conv.send_message(msg)
                text = str(reply.contents)
                raw = reply.to_json()
        ok, wer = check(fx["check"], text)
        row = dict(id=fx["id"], answer=text, correct=ok, wer=wer, raw=raw, prompt=render)
        print(json.dumps(row, ensure_ascii=False))
        if "\ufffd" in str(raw) or "Invalid decode" in Path(log).read_text(errors="replace"):
            raise RuntimeError("STOP invalid tokens")
        rows.append(row)
    assert len(rows) == 15 and sum(x["correct"] is not None for x in rows) == 14
    print(label, sum(x["correct"] is True for x in rows), "of 14")
    (RECORDS / f"{label}-answers.json").write_text(json.dumps(rows, indent=2))


def compare():
    pub, new = [json.loads((RECORDS / f"{k}-answers.json").read_text()) for k in ("PUB", "C")]
    changes, losses = [], []
    print("| ID | Published | C | Passed PUB / C |")
    print("|---|---|---|---|")
    for a, b in zip(pub, new, strict=True):
        assert a["id"] == b["id"] and a["prompt"] == b["prompt"]
        if a["answer"] != b["answer"]:
            changes.append(a["id"])
        if a["correct"] and not b["correct"]:
            losses.append(a["id"])
        answers = [r["answer"].replace("\n", "<br>").replace("|", "&#124;") for r in (a, b)]
        scores = ["—" if r["correct"] is None else ("yes" if r["correct"] else "no") for r in (a, b)]
        print("|", a["id"], "|", answers[0], "|", answers[1], "|", " / ".join(scores), "|")
    print("\nDiffering answers", changes, "lost checks", losses)
    assert not losses


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare()
    else:
        run(*sys.argv[1:])
