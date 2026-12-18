"""Summarize the records and repeat the section, operator and precision checks."""
from collections import Counter
import json
from pathlib import Path

from audit import COLS, LENGTHS, verify


def read(name):
    return json.loads(Path("records", name + ".json").read_text())


def table(labels, rows):
    print("| " + " | ".join(labels) + " |")
    print("|" + "---|" * len(labels))
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def build():
    pub, new = read("PUB"), read("C")
    for item in [pub, new]:
        print(item["path"], item["bytes"], item["sha256"])
    print()
    sections = []
    for a, b in zip(pub["sections"], new["sections"], strict=True):
        i = a["index"]
        assert i == b["index"] and a["kind"] == b["kind"] and a["model"] == b["model"]
        same = a["sha256"] == b["sha256"]
        assert same == b["same"] and (same or i in (1, 3, 8))
        sections.append([i, b["model"] or b["kind"], a["offset"], b["offset"], a["size"],
                         b["size"], a["sha256"], "same" if same else b["sha256"]])
    table(["Section", "Kind or model", "PUB offset", "C offset", "PUB bytes", "C bytes",
           "PUB SHA-256", "C SHA-256"], sections)

    ops, bits = [], []
    for form in ("PUB", "C"):
        report = read(form + "-graph")
        verify(report, form, "graph")
        signatures = report["signatures"]
        for name in LENGTHS:
            sig = signatures[name]
            outputs = [k for k in sig["outputs"] if not k.startswith("kv_cache_")]
            ops.append([form, name, *[sig["counts"].get(k, 0) for k in COLS],
                        sorted(set(sig["conv_L_cache"])), sig["inputs"]["kv_cache_c_0"], ", ".join(outputs)])
        bits.append(signatures["decode"]["roles"])
        print(form, "physical FC tensors by signature", dict(Counter(w["signature"] for w in report["weights"])))
    table(["File", "Signature", *COLS, "conv_L_cache", "Conv state", "Other outputs"], ops)
    assert bits[0] == bits[1] and len(bits[0]) == 154
    groups = Counter(k.split(".")[-1] if ".conv." not in k else k[3:] for k in bits[0])
    table(["Role", "Logical weights", "PUB", "C"],
          [[k, n, "INT8 channel / FP32", "INT8 channel / FP32"] for k, n in sorted(groups.items())] +
          [["Norm", 97, "FP32", "FP32"], ["Q/K norm", 22, "FP32", "FP32"], ["Conv taps", 13, "FP32", "FP32"]])
    print("Maximum FP32 logit difference", read("logits")["max_abs_diff"])
    for form in ("PUB", "C"):
        answers = read(form + "-answers")
        print(form, sum(a["correct"] is True for a in answers), "of 14")
        print("WER", {a["id"]: a["wer"] for a in answers if a["wer"] is not None})
        print(Path("records", form + "-bench.txt").read_text())


if __name__ == "__main__":
    build()
