"""Score greedy CTC paths and logical text separately."""
import unicodedata


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (x != y)))
    return row[-1]


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFC", text)
                   if not ("\u064b" <= c <= "\u0652" or c == "\u0670"))


def summarize(rows, kind):
    chars = sum(len(normalized(row["text"])) for row in rows)
    errors = sum(edits(normalized(row["text"]), normalized(row[kind]["text"])) for row in rows)
    ids = sum(len(row["original"]["ids"]) for row in rows)
    distances = [edits(row["original"]["ids"], row[kind]["ids"]) for row in rows]
    count, different = sum(distances), sum(d > 0 for d in distances)
    finite = all(row[kind]["finite"] for row in rows)
    metrics = {}
    if kind != "original":
        metrics["max_abs_error"] = max(row[kind]["max_abs_error"] for row in rows) if finite else None
    if kind == "original":
        passed = 10 * errors <= 3 * chars and ids > 0
    elif kind == "f32":
        passed = finite and count == 0 and metrics["max_abs_error"] <= 1.0
    else:
        passed = 100 * count <= ids and different <= 1
    return dict(lines=len(rows), chars=chars, char_edits=errors, cer=errors / chars,
                reference_ids=ids, edits=count, different_lines=different, edit_rate=count / max(ids, 1),
                finite=finite, passed=finite and passed, **metrics)
