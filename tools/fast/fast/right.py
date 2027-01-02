"""Grade visible replies and compare pairs of reply files."""
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb
from os.path import commonprefix
from pathlib import Path

from .ask_engine import RUN_FLAGS, mode_notes
from .ask_prompt import allowance
from .errors import Unusable
from .questions import ARITHMETIC, DEFAULTS, EXTRA, KINDS, SETS, SHORT, SIZES, answers, kind_of
from .recall import CHATS, NAMES, chat_of
from .reply_fields import check_draft_fields, failed, positive, reply_line
from .reply_numbers import begins_with_a_number, copied, copy_numbers, extract, norm, right, serial, visible

FORMAT = "replies 3"
PREVIOUS = "replies 2"
AUTHOR = "the author's weights in 32-bit floats"
ABOUT = ("format", "file", "bytes", "sha256", "bits", "runtime", "backend", "floats", "gpu", "sets", "first", "think", "tokens",
         "questions_sha256", "machine", "system", "threads", "template", "day", "dated")
HOW = ("runtime", "backend", "gpu", "machine", "system", "threads")
WAYS = ("questions_sha256", "think", *HOW)

SUM_LOSS = 2
LOSS = 3  # problems
COPY_LOSS = 5
CUT = 1
BROKEN = 0.5
CHANCE = 0.05
KIND_LOOK = 4
ENOUGH = 300  # problems accuracy and cut or broken rates outside copies
# The copy set has three prompts at each of its 19 target lengths.
COPY_ENOUGH = 57


def broken(text):
    if not text.strip():
        return True
    tail = text[-80:]
    return len(tail) == 80 and any(tail[n:] == tail[:-n] for n in range(1, 17))


BROKEN_WORDS = "A broken reply means a runtime error, an empty reply or an 80-character tail repeating every 1 to 16 characters."


def grade(row):
    text = row["text"]
    if failed(row) or row["set"] == "long" and not _complete(row):
        good, said = False, None
    elif row["set"] == "long":
        from .repetition import reason

        said = reason(visible(text), row["cut"])
        good = said is None
    elif row["set"] in CHATS:
        from .facts_rule import is_right

        good = not row["cut"] and is_right(chat_of(row), visible(text))
        said = row["answer"] if good else None
    elif row["set"] == "copies":
        said = serial(text)
        good = said == row["answer"]
    else:
        # Only these four questions in the pinned problem set ask for a percentage.
        percentage = row["id"] in ("problems-15", "problems-141", "problems-185", "problems-227") if "id" in row else None
        good, said = right(text, row["answer"], row["cut"], percentage)
    return {"said": said, "right": good, "broken": failed(row) or broken(text)}


def regrade(rows):
    changed = 0
    for row in rows:
        current = grade(row)
        changed += any(row[k] != value for k, value in current.items())
        row.update(current)
    return changed


def load(path, *, allow_stop=False):
    """Check the run against the question sets and grade its replies again."""
    try:
        with open(path, encoding="utf-8") as stream:
            about = json.loads(stream.readline())
            rows = [json.loads(line) for line in stream]
    except (ValueError, OSError) as error:
        raise Unusable(f"Read {path} again with ask to get a whole file of replies ({error}).") from None
    check_draft_fields(about, path)
    for row in rows:
        check_draft_fields(row, path)
    if (not isinstance(about, dict) or about.get("format") not in (FORMAT, PREVIOUS) or not all(k in about for k in ABOUT)
            or any(about[key] is not None and not positive(about[key]) for key in ("first", "tokens"))
            or any(about.get(k) is not None and type(about[k]) is not bool for k in RUN_FLAGS)
            or type(about["dated"]) is not bool or not isinstance(about["day"], str)):
        raise Unusable(f"Use ask to write a file of replies in place of {path}.")
    names = about["sets"]
    if not isinstance(names, list) or not names or any(name not in SETS for name in names) or len(set(names)) != len(names):
        raise Unusable(f"Run ask again to record which sets were asked in {path}.")
    if about["format"] == PREVIOUS and set(names).intersection(CHATS):
        raise Unusable(f"Run ask again because {path} claims conversations in an older format.")
    if "set_sha256" in about:
        digests = about["set_sha256"]
        if (not isinstance(digests, dict) or set(digests) != set(names)
                or not all(isinstance(d, str) and re.fullmatch("[0-9a-f]{64}", d) for d in digests.values())):
            raise Unusable(f"Run ask again to record the question digest of each set in {path}.")
    stop = rows[-1] if rows and isinstance(rows[-1], dict) and "stopped" in rows[-1] else None
    if stop and not allow_stop:
        raise Unusable(f"{path} ends after {rows[-1]['stopped']} questions, because ask --against saw that the file had lost. Ask again without --against to compare.")
    if (len(rows) < 2 or not stop and rows[-1] != {"asked": len(rows) - 1}
            or not all(reply_line(row) and row["set"] in names for row in rows[:-1])):
        raise Unusable(f"Use a complete run of ask because {path} has missing or invalid records.")
    rows = rows[:-1]
    expected = {(name, f"{name}-{n}"): answer for name in names
                for n, answer in enumerate(answers(name, about["first"]), 1)}
    if stop:
        from .stop_early import order

        plan = [dict(set=name, id=key) for name, key in expected]
        ids = [r["id"] for r in rows]
        if (set(stop) != {"stopped", "of", "why"} or not positive(stop["stopped"]) or not positive(stop["of"])
                or not isinstance(stop["why"], str) or not stop["why"].strip()
                or not (stop["stopped"] == len(rows) < len(plan) == stop["of"])
                or ids != [plan[i]["id"] for i in order(plan)[:len(rows)]]):
            raise Unusable(f"Check the saved replies and stopping point in {path}.")
    if allow_stop:
        about["stop"] = stop
    for row in rows:
        answer = expected.pop((row["set"], row["id"]), None)
        if row["answer"] != answer or row.get("kind") not in (None, kind_of({"set": row["set"], "id": row["id"]})):
            raise Unusable(f"Check the id, kind and expected answer of {row['id']} in {path}.")
    if expected and not stop:
        raise Unusable(f"Run ask again because {path} lacks {next(iter(expected))[1]}.")
    about["regraded"] = regrade(rows)
    about["starts"] = max(row.get("starts", 1) for row in rows)
    about["end_day"] = rows[-1].get("end_day", about["day"])
    return about, rows


def repeat_p(new, old):
    """Chance of at least this many repeats on NEW among the questions where just one repeats."""
    n = new + old
    return sum(comb(n, i) for i in range(old + 1)) / 2**n


def long_counts(rows):
    replies = [r for r in rows if _complete(r)]
    return dict(repeated=sum(bool(r["said"]) for r in replies), ended=sum(not r["cut"] for r in replies),
                limit=sum(r["cut"] and r["tokens"] >= r.get("limit", 0) for r in replies))


def long_score(matches):
    old, new = zip(*matches)
    pairs = [(a, b) for a, b in matches if _complete(a) and _complete(b)]
    gaps = [bool(b["said"]) - bool(a["said"]) for a, b in pairs]
    before, after = gaps.count(-1), gaps.count(1)
    p = repeat_p(after, before)
    found = dict(questions=len(matches), only_reference_repeated=before, only_new_repeated=after, p=p, rules=[],
                 errors={"REFERENCE": len(old) - sum(map(_complete, old)), "NEW": len(new) - sum(map(_complete, new))})
    for side, rows in (("reference", old), ("new", new)):
        found.update({f"{side}_{k}": v for k, v in long_counts(rows).items()})
    if not pairs:
        found.update(word="VOID", why="No long question got a reply from both files.",
                     silent=[role for role, count in found["errors"].items() if count == len(matches)])
    elif after > before and p < CHANCE:
        found.update(word="BELOW", why=f"NEW repeated itself on more long replies (only NEW {after}, only reference {before}, one-sided p {p:.6g}).")
    else:
        found["word"] = "CLEAR" if len(pairs) == SIZES["long"] else "OPEN"
    return found


def long_line(score):
    return ("long      asked {questions}, repeated {reference_repeated} and {new_repeated}, "
            "only reference {only_reference_repeated}, only new {only_new_repeated}, one-sided p {p:.6g}\n"
            "          ended {reference_ended} and {new_ended}, hit the limit {reference_limit} and {new_limit}, "
            "missing {errors[REFERENCE]} and {errors[NEW]}   {word}").format(**score)


def tally(reference, new):
    from .beside import by_signs

    pairs = list(zip(reference, new, strict=True))
    gaps = [b["right"] - a["right"] for a, b in pairs]
    count, old_only, new_only = len(gaps), gaps.count(-1), gaps.count(1)
    return {
        "questions": count, "reference_right": sum(a["right"] for a in reference), "new_right": sum(b["right"] for b in new),
        "only_reference_right": old_only, "only_new_right": new_only, "p": by_signs(gaps),
        **{f"{name}_{key}": sum(row[key] for row in rows) for name, rows in (("reference", reference), ("new", new)) for key in ("cut", "broken")},
        **{f"{key}_p": by_signs([b[key] - a[key] for a, b in pairs]) for key in ("cut", "broken")},
    }


def tally_both(pairs):
    from .beside import by_signs

    gaps = defaultdict(int)
    for a, b in pairs:
        # Numbering starts again at one in the second thousand.
        gaps[a["set"] in EXTRA, a["id"].partition("-")[2]] += b["right"] - a["right"]
    up, down = (sum(sign * gap > 0 for gap in gaps.values()) for sign in (1, -1))
    return {"questions": len(pairs), "reference_right": sum(a["right"] for a, b in pairs),
            "new_right": sum(b["right"] for a, b in pairs), "calculations": len(gaps),
            "calculations_up": up, "calculations_down": down, "p": by_signs(gaps.values()),
            "information_only": True, "below": False, "rules": []}


def template_notes(old, new):
    a, b = old.get("template_prompts"), new.get("template_prompts")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return
    for name, before in a.items():
        if not name.isprintable() or name not in b or before == b[name]:
            continue
        after = b[name]
        if name.startswith("second turn,") and (before, after) == (a.get("second turn"), b.get("second turn")):
            continue
        if before is None or after is None:
            difference = ("REFERENCE" if before is None else "NEW") + " refused it"
        elif isinstance(before, str) and isinstance(after, str):
            i = len(commonprefix([before, after]))
            difference = f"character {i + 1}, REFERENCE {before[i:i+24]!r}, NEW {after[i:i+24]!r}"
        else:
            continue
        yield (f"Prompt for the {name} differs ({difference}). This does not say which is right. "
               "Check both against the authors' published template.")


def run_notes(heads, prompts):
    old, new = heads
    if old["sha256"] and old["sha256"] == new["sha256"]:
        yield "The two runs have the same model digest."
    templates = [h["template"] or h.get("embedded_template") for h in heads]
    if not prompts and templates[0] != templates[1]:
        yield "Template digests differ or one is missing, though the prompts for the questions agree."
    if old["floats"] != new["floats"]:
        yield f"Precision differs ({old['floats']} and {new['floats']})."
    if any(h["backend"] == "gpu" and (not isinstance(h["gpu"], dict) or not h["gpu"].get("name")) for h in heads):
        yield "The GPU is unknown for at least one run."
    if old["day"] != new["day"]:
        advice = ", so ask both on one day because prompts can carry the date" if any(h["dated"] for h in heads) else ""
        yield f"The runs began on {old['day']} and {new['day']}{advice}."
    for role, head in zip(("REFERENCE", "NEW"), heads):
        if head["runtime"] == AUTHOR:
            yield f"{role} used the original checkpoint decoded in float32 on CPU."
        starts, last = head.get("starts", 1), head.get("end_day", head["day"])
        if starts > 1 or last != head["day"]:
            how = f"resumed {starts - 1} times" if starts > 1 else "one start"
            yield f"{role} ran from {head['day']} to {last} ({how})."


def turns(row):
    for turn in row.get("history", []):
        yield turn | {"id": row["id"], "set": row["set"]}
    yield row | {"limit": row["last_limit"]} if "last_limit" in row else row


def limits(pairs, heads, fields, notes):
    unknown, different = False, []
    for a, b in (turn for x, y in pairs for turn in zip(turns(x), turns(y))):
        known = "limit" in a and "limit" in b
        if not known:
            unknown = True
        caps = [row.get("limit", allowance(row, head["tokens"])) for row, head in zip((a, b), heads)]
        if caps[0] != caps[1]:
            smaller = min(caps)
            if any((row["tokens"] or 0) >= smaller or row["cut"] and row.get("limit") == smaller for row in (a, b)):
                fields.append(f"reply limits at {a['id']} (reached {smaller})")
                break
            if known and (not different or different[-1] != a["id"]):
                different.append(a["id"])
    if unknown:
        notes.append("Some reply limits were not saved. Used the requested caps for those replies.")
    if different:
        notes.append(f"Reply limits differed on {len(different)} questions without reaching the smaller limit, first at {different[0]}.")


def rules(found, bound, enough, most_lost=None, cut=CUT):
    n = found["questions"]
    for key, limit in (("right", bound), ("cut", cut), ("broken", BROKEN)):
        change = found[f"new_{key}"] - found[f"reference_{key}"]
        loss = -change if key == "right" else change
        if loss <= 0:
            continue
        p = found["p" if key == "right" else key + "_p"]
        bounds = []
        if p < CHANCE:
            bounds.append(f"p {p:.6g} < {CHANCE}")
        if limit is not None and n >= enough and 100 * loss > limit * n:
            bounds.append(f"{100 * loss / n:.3g}% > {limit}%")
        if key == "right" and limit is not None and most_lost is not None and Fraction(100 * loss, n) > Fraction(str(most_lost)):
            bounds.append(f"{100 * loss / n:.6g} points exceeds --most-lost")
        if bounds:
            yield f"{key} {change:+d} ({', '.join(bounds)})"


def _check(reference, new, details):
    old_about, old_rows = reference
    new_about, new_rows = new
    heads = old_about, new_about
    ways = list(WAYS)
    if sum(h["runtime"] == AUTHOR for h in heads) == 1:
        ways = [key for key in ways if key not in HOW]
    elif all(h["backend"] == "gpu" for h in heads):
        ways.remove("threads")
    skip_copies = False
    short = {frozenset(h["sets"]) for h in heads} == {frozenset(SHORT), frozenset(DEFAULTS)}
    if short:
        old_rows, new_rows = ([r for r in rows if r["set"] != "long"] for rows in (old_rows, new_rows))
    by_set = all("set_sha256" in h for h in heads)
    if by_set:
        names = SHORT if short else old_about["sets"]
        different = {name for name in names if old_about["set_sha256"][name] != new_about["set_sha256"].get(name)}
        same_sets = short or set(old_about["sets"]) == set(new_about["sets"])
        if same_sets and (different == {"copies"} or not different and old_about["sets"] != new_about["sets"]):
            ways.remove("questions_sha256")
            skip_copies = bool(different)
        elif different and "questions_sha256" in ways:
            ways.append("set_sha256")
    elif short:
        ways.remove("questions_sha256")
    fields = [k for k in ways if old_about.get(k) != new_about.get(k)]
    if {(r["id"], r["set"], r["answer"]) for r in old_rows} != {(r["id"], r["set"], r["answer"]) for r in new_rows}:
        fields.append("question ids, sets or answers")
    new_by_id = {r["id"]: r for r in new_rows}
    paired = [(a, new_by_id[a["id"]]) for a in old_rows if a["id"] in new_by_id]
    if skip_copies:
        paired = [(a, b) for a, b in paired if a["set"] != "copies"]
    prompts = [(a, b) for a, b in paired if a["prompt_sha256"] != b["prompt_sha256"]]
    tokens = [(a, b) for a, b in paired if a["prompt_sha256"] == b["prompt_sha256"] and a["prompt_tokens"] != b["prompt_tokens"]]
    notes = details["look_at"]
    if prompts:
        if short and not by_set:
            fields.append("prompts without per-set question digests")
        a, b = prompts[0]
        count = "1 question" if len(prompts) == 1 else f"{len(prompts)} questions"
        notes.append(f"Check the template (--template FILE), dates and formatting because the models read different text for {count}, "
                     f"first at {a['id']} ({a['prompt_tokens']} and {b['prompt_tokens']} tokens).")
    if tokens:
        a, b = tokens[0]
        count = "1 question" if len(tokens) == 1 else f"{len(tokens)} questions"
        notes.append(f"The same prompt text takes different token counts for {count}, first at {a['id']} "
                     f"({a['prompt_tokens']} and {b['prompt_tokens']} tokens), possibly from different tokenizers or an added start token.")
    notes.extend(run_notes(heads, prompts))
    limits(paired, heads, fields, notes)
    notes.extend(mode_notes(heads, not (fields or prompts or tokens)))
    details["prompt_differences"] += len(prompts)
    details["prompt_token_differences"] += len(tokens)
    for name, count in Counter(a["set"] for a, _ in paired).items():
        if count < SIZES[name]:
            details["asked_first"][name] = count
    return fields, paired


def _mismatch(first, pair):
    for role, (base, _), (head, _) in zip(("REFERENCE", "NEW"), first, pair):
        digest = head["sha256"]
        if head["runtime"] == AUTHOR and base["runtime"] == AUTHOR and digest is None and base["sha256"] is None:
            revision = head.get("revision")
            if not revision or revision != base.get("revision") or head["file"] != base["file"]:
                return f"Check the {role} files. Use the same original repository and revision"
        elif not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest) or digest != base["sha256"]:
            return f"Check the {role} files. Their sha256 values differ or are invalid"
        settings = (*HOW, "floats", "think", "template", "embedded_template", "dated", *RUN_FLAGS)
        if head["dated"]:
            settings += ("day",)
        for key in settings:
            if key == "threads" and head["backend"] == base["backend"] == "gpu":
                continue
            if head.get(key) != base.get(key):
                return f"Ask again with the same {key} setting for {role}"


def _complete(row):
    if failed(row):
        return False
    if row["set"] != "long" and row["cut"]:
        return row["set"] == "copies" and serial(row["text"]) is not None
    return bool(visible(row["text"]).strip())


def no_reply(row):
    """A failed run, or no visible text. A short reply cut by the limit is a wrong answer instead: a model can think too long."""
    thinks = row["set"] != "long" and row["cut"] and (row.get("tokens") or 0) >= row.get("limit", 0)
    return failed(row) or not visible(row["text"]).strip() and not thinks


def holm(scores):
    """Holm adjusts the two-sided tests together, including gains and ties."""
    adjusted = 0
    for i, score in enumerate(sorted(scores, key=lambda s: s["p"])):
        adjusted = max(adjusted, min(1., (len(scores) - i) * score["p"]))
        score.update(holm_p=adjusted, below=adjusted < CHANCE and score["new_right"] < score["reference_right"])


def frames(matches):
    groups = defaultdict(list)
    for a, b in matches:
        groups[chat_of(a)["frame"]].append((a, b))
    scores = {name: tally(*zip(*pairs)) for name, pairs in groups.items()}
    holm(scores.values())
    for name, pairs in groups.items():
        score = scores[name]
        gap = score["new_right"] - score["reference_right"]
        if gap:
            a, b = next((a, b) for a, b in pairs if (b["right"] - a["right"]) * gap > 0)
            score["example"] = example(a, b) | {"messages": chat_of(a)["messages"]}
    return scores


def margin(name, most_lost):
    return SUM_LOSS if most_lost is None or name in NAMES else most_lost


def _score(name, matches, most_lost, notes):
    from .beside import by_signs
    from .paired import interval

    old, now = zip(*matches)
    found = tally(old, now)
    n = found["questions"]
    bound = {"problems": LOSS, "copies": COPY_LOSS}.get(name)
    enough = COPY_ENOUGH if name == "copies" else ENOUGH
    lost, won = found["only_reference_right"], found["only_new_right"]
    found.update(points=100 * (won - lost) / n, interval95=interval(n, won, lost))
    # Of 57 copies one reply is more than 1%, and one or two more that do not end come by chance.
    found["rules"] = list(rules(found, bound, enough, most_lost, COPY_LOSS if name == "copies" else CUT))
    limited = found["reference_cut"]
    if name == "copies" and 100 * limited > COPY_LOSS * n:
        # A model that thinks in words first needs more tokens than a copy gets, so a longer thought says nothing about the file.
        kept = [rule for rule in found["rules"] if not rule.startswith("cut ")]
        if kept != found["rules"]:
            notes.append(f"copies: {limited} of {n} replies of REFERENCE reached the limit too, so the count of cut replies is not judged.")
        found["rules"] = kept
    if name in ARITHMETIC or name in CHATS:
        notes.extend(f"{name}, {rule}" for rule in found["rules"] if not rule.startswith("right "))
        found["rules"] = [rule for rule in found["rules"] if rule.startswith("right ")]
    if name in NAMES:
        found["frames"] = frames(matches)
        for frame, score in found["frames"].items():
            if score["below"]:
                found["rules"].append(f"{frame} (Holm p {score['holm_p']:.6g} < {CHANCE})")
    errors = found["errors"] = {role: sum(map(failed, rows)) for role, rows in (("REFERENCE", old), ("NEW", now))}
    for role, count in errors.items():
        if 100 * count > n:
            notes.append(f"{name} had runtime errors on {count} of {n} questions for {role}.")
    counts = Counter(r["set"] for r in old)
    reference_error = None
    missing, silent = [], []
    for role, rows in (("REFERENCE", old), ("NEW", now)):
        if len(counts) > 1:
            failures = Counter(r["set"] for r in rows if failed(r))
            for source, count in failures.items():
                if 100 * count > counts[source]:
                    reason = f"runtime errors on {count} of {counts[source]} questions in {source}"
                    if role == "REFERENCE":
                        reference_error = f"REFERENCE had {reason}."
                    else:
                        found["rules"].append(f"failed replies ({reason})")
        answered = {r["set"] for r in rows if _complete(r)}
        if left := [source for source in counts if source not in answered]:
            silent.append(role)
            missing.extend(f"{role} in {source}" for source in left)
        if gone := sum(map(no_reply, rows)):
            found.setdefault("missing", {})[role] = gone
    if silent:
        found["silent"] = silent
    if n in errors.values():
        word = "VOID"
        found["why"] = "No successful decodes on " + " and ".join(role for role, count in errors.items() if count == n)
    elif missing:
        word = "VOID"
        found["why"] = "No complete visible answers from " + " and ".join(missing) + ". Check the replies and ask again with enough tokens."
    elif reference_error:
        word = "VOID"
        found["why"] = reference_error
    elif found["rules"]:
        word = "BELOW"
    elif name == "facts":
        word = "CLEAR"
    elif any(count < SIZES[source] for source, count in counts.items()):
        word = "OPEN"
    elif name == "names2":
        word = "OPEN"
    elif name in ARITHMETIC or name in NAMES:
        word = "CLEAR" if found["interval95"][0] > -float(margin(name, most_lost)) else "OPEN"
    else:
        word = "CLEAR" if n >= enough else "OPEN"
    found["word"] = word
    if found["reference_cut"] or found["new_cut"]:
        whole = tally(*zip(*pairs)) if (pairs := [(a, b) for a, b in matches if not any(row["cut"] or failed(row) for row in (a, b))]) else None
        found["finished"] = {"questions": len(pairs)} | ({key: whole[key] for key in ("reference_right", "new_right", "p")} if whole else {})
    if name in ARITHMETIC:
        kinds = found["kinds"] = {}
        for kind in KINDS:
            group = [(a, b) for a, b in matches if kind_of(a) == kind]
            gaps = [b["right"] - a["right"] for a, b in group]
            change = sum(gaps)
            if change < 0 and (p := by_signs(gaps)) < .01:
                notes.append(f"{name}, {kind} lost {-change} answers (p {p:.6g}).")
            reference_right = sum(a["right"] for a, b in group)
            kinds[kind] = {"reference_right": reference_right, "new_right": reference_right + change,
                           "look": -100 * change > KIND_LOOK * len(group)}
        begun = found["number_first"] = {}
        for role, rows in (("reference", old), ("new", now)):
            first = [r["right"] for r in rows if begins_with_a_number(r["text"])]
            begun |= {role: len(first), f"{role}_right": sum(first)}
    return found


NO_COPIES = ("The other sets show no loss. For a verdict, give the new file the --context of the reference and ask it again, "
             "or ask both models without the copies (--sets sums,only,problems).")


def _next(names, calculations, sets, details):
    """Finish any prefixes before asking for a second batch."""
    needed = set(details["asked_first"]) - {"facts"}
    if sets.get("long", {}).get("word") == "OPEN":
        needed.add("long")
    if "names2" in names and "names" not in names:
        needed.add("names")
    if calculations and (not {"sums", "only"} <= calculations or needed.intersection(("sums", "only"))):
        needed.update(("sums", "only"))
    if calculations.intersection(EXTRA) and (not set(EXTRA) <= calculations or needed.intersection(EXTRA)):
        needed.update(EXTRA)
    if needed == {"sums", "only"}:
        return "Ask both models with --sets sums,only without --first. Compare matching full pairs from the first thousand."
    if needed:
        missing = ",".join(name for name in SETS if name in needed)
        return f"Ask both models with --sets {missing} without --first. Compare the new full runs."
    if not any(s["word"] == "OPEN" for s in sets.values()):
        return NO_COPIES

    extra = []
    if any(sets.get(key, {}).get("word") == "OPEN" for key in ("sums", "only")):
        if set(EXTRA) <= calculations:
            return "After 2,000 calculations OPEN is final. Keep the reference."
        extra.extend(EXTRA)
    if sets.get("names", {}).get("word") == "OPEN":
        if "names2" in names:
            return "After both batches of names OPEN is final. Keep the reference."
        extra.append("names2")
    if extra:
        details["next_sets"] = extra
    return f"Ask both models with --sets {','.join(extra)}. Then run compare REFERENCE NEW REFERENCE2 NEW2."


def verdict(reference, new, most_lost=None, *, more=(), examples=None):
    pairs = ((reference, new), *more)
    names = [name for old, now in pairs for name in old[0]["sets"] if name in now[0]["sets"]]
    details = {"prompt_differences": 0, "prompt_token_differences": 0, "look_at": [], "asked_first": {},
               "not_asked": [name for name in DEFAULTS if name not in names], "word": "VOID", "sets": {}}
    notes, sets = details["look_at"], details["sets"]
    notes.extend(dict.fromkeys(note for old, now in pairs for note in template_notes(old[0], now[0])))
    if set(SHORT) <= set(names) and "long" not in names:
        notes.append("long was not compared. CLEAR applies only to the sets compared.")
    paired = []
    for i, pair in enumerate(pairs):
        fields, rows = _check(*pair, details)
        if fields:
            return details | {"why": f"The runs differ in {', '.join(fields)}. Ask again with matching settings and questions"}
        if i and (why := _mismatch(pairs[0], pair)):
            return details | {"why": why}
        paired.extend(rows)

    groups = defaultdict(list)
    for name in names:
        if names.count(name) > 1:
            return details | {"why": f"The set {name} occurs twice. Give each set once"}
        base = name.removesuffix("2")
        groups[base if base in names else name].append(name)

    # One --tokens setting must give the same allowances, including the cap on long replies.
    if len(pairs) > 1:
        for role, runs in zip(("REFERENCE", "NEW"), zip(*pairs)):
            possible = {None} | {head["tokens"] for head, _ in runs}
            for head, _ in runs:
                for name in head["sets"]:
                    row = {"set": name}
                    cap = allowance(row, head["tokens"])
                    possible = {n for n in possible if allowance(row, n) == cap}
            if not possible:
                return details | {"why": f"Ask again with the same tokens setting for {role}"}

    # One --first must explain every prefix, including sets shorter than the limit.
    counts = Counter(row["set"] for (_, rows), (head, _) in pairs for row in rows if row["set"] in head["sets"])
    limit = max(counts.values(), default=0)
    if any(count != min(limit, SIZES[name]) for name, count in counts.items()):
        return details | {"why": "The question counts differ. Ask again with the same --first setting for all sets."}

    for name, sources in groups.items():
        matches = [(a, b) for a, b in paired if a["set"] in sources]
        if not matches:
            sets[name] = {"word": "VOID", "why": "Copy questions differ. Check the tokenizers and context lengths."}
            continue
        if examples is not None:
            examples[name] = matches
        sets[name] = long_score(matches) if name == "long" else _score(name, matches, most_lost, notes)
    judged = [s["word"] for s in sets.values() if "questions" in s]
    details["word"] = min(judged, default="VOID", key=("VOID", "BELOW", "OPEN", "CLEAR").index)
    left_out = len(judged) < len(sets)
    calculations = set(ARITHMETIC).intersection(names)
    complete = calculations in ({"sums", "only"}, set(ARITHMETIC))
    if complete or calculations == set(EXTRA):
        details["both"] = tally_both([(a, b) for a, b in paired if a["set"] in ARITHMETIC])
    if (calculations and not complete or left_out) and details["word"] == "CLEAR":
        details["word"] = "OPEN"
    if details["word"] == "OPEN":
        details["next"] = _next(names, calculations, sets, details)
    from .coverage import saved_replies
    details["coverage"] = saved_replies(details, reference[0], new[0], paired)
    return details


def _pair_words(name, found):
    n = found["questions"]
    count = "1 question" if n == 1 else f"{n} questions"
    return (f"{name:<9} {count}, right {found['reference_right']} and {found['new_right']}, "
            f"only reference {found['only_reference_right']}, only new {found['only_new_right']}, p {found['p']:.6g}")


def example(a, b):
    return {"id": a["id"], "answer": a["answer"], "reference": a["text"], "new": b["text"],
            "only": "reference" if a["right"] else "new"}


def show_example(row):
    def beginning(text):
        return text[:80].replace("\r\n", r"\n").replace("\n", r"\n").replace("\r", r"\n") + ("…" if len(text) > 80 else "")

    for message in row.get("messages", []):
        print(f"          user      {message}")
    print(f"          only {row['only']}, {row['id']}, expected {row['answer']}, "
          f"reference: {beginning(row['reference'])}, new: {beginning(row['new'])}")


def _show(matches, name, limit):
    for good, wrong in ((True, False), (False, True)):
        shown = 0
        for a, b in matches:
            if a["right"] == good and b["right"] == wrong:
                if name == "long":
                    if not _complete(a) or not _complete(b):
                        continue
                    side, row = ("new", b) if good else ("reference", a)
                    print(f"          only {side}, {row['id']}, {row['said']}")
                else:
                    show_example(example(a, b))
                shown += 1
                if shown == limit:
                    break


def compare(paths, out=None, show=None, most_lost=None):
    from .beside import EXIT
    from .new_file import whole_or_none

    runs = list(map(load, paths))
    if any(Path(a).samefile(b) for a, b in zip(paths[::2], paths[1::2])):
        raise Unusable("Give compare two different files of replies.")
    pairs = sorted(zip(runs[::2], runs[1::2]), key=lambda pair: min(map(SETS.index, pair[0][0]["sets"])))
    reference, new = pairs[0]
    examples = {} if show else None
    found = verdict(reference, new, most_lost, more=pairs[1:], examples=examples)
    if len(pairs) > 1:
        found["pairs"] = [{"reference": a[0], "new": b[0]} for a, b in pairs]
    code = EXIT[found["word"]]
    if "coverage" not in found:
        from .coverage import saved_replies
        found["coverage"] = saved_replies(found, reference[0], new[0], [])
    if out:
        bounds = {"loss": LOSS, "copy_loss": COPY_LOSS, "cut": CUT, "copy_cut": COPY_LOSS, "broken": BROKEN,
                  "by_chance": CHANCE, "enough": ENOUGH, "copy_enough": COPY_ENOUGH,
                  "sums_rule": ("BELOW for a loss with two-sided sign p < by_chance. CLEAR requires full sets, "
                                "both initial wordings and each paired 95% lower end above -sums_points."),
                  "names_points": SUM_LOSS, "names_frames": "Holm over all asked frames, two-sided, losses only",
                  "sums_points": float(margin("sums", most_lost)),
                  "most_lost": float(most_lost) if most_lost is not None else None}
        with whole_or_none(out) as stream:
            json.dump({"exit": code, **found, "reference": reference[0], "new": new[0], "bounds": bounds}, stream, indent=1)
    if found["sets"]:
        print(f"reference {reference[0]['file']}")
        print(f"new       {new[0]['file']}")
    old_count, new_count = (sum(head["regraded"] for head, rows in side) for side in zip(*pairs))
    print(f"regraded  {old_count} reference and {new_count} new replies had different grades")
    for note in found["look_at"]:
        print(f"look at   {note}")
    if found["not_asked"]:
        print(f"not asked {', '.join(found['not_asked'])}")
    for name, count in found["asked_first"].items():
        print(f"asked     only the first {count} of {name}")
    if most_lost is not None:
        print(f"bounds    --most-lost {most_lost} percentage points")
    if not found["sets"]:
        print(*found["coverage"]["lines"], sep="\n")
        print(f"VOID      {found['why']}.")
        return code
    if found["sets"].keys() != {"long"}:
        print(BROKEN_WORDS)
    if any(name in ARITHMETIC for name in found["sets"]):
        print("p tests paired signs, two-sided. Both wordings together use one sign per calculation. "
              "Cut and broken have separate tests. The kinds are descriptive.")
    elif "long" not in found["sets"]:
        print("p tests paired signs, two-sided.")
    if "long" in found["sets"]:
        print("Long tests only for more repeated replies in NEW, one-sided. Other tests are two-sided.")
    if any(name in NAMES for name in found["sets"]):
        print("Names tests each frame with Holm's correction. One significant loss gives BELOW.")
    for name, s in found["sets"].items():
        if "questions" not in s:
            print(f"{name:<9} VOID. {s['why']}")
            continue
        if name == "long":
            print(long_line(s))
            if "why" in s:
                print("          " + s["why"])
            if show:
                _show(examples[name], name, show)
            continue
        print(_pair_words(name, s))
        print(f"          cut       {s['reference_cut']} and {s['new_cut']}, "
              f"broken {s['reference_broken']} and {s['new_broken']}   {s['word']}")
        lo, hi = s["interval95"]
        print(f"          new minus reference {s['points']:+.2f} points (paired 95% interval {lo:+.2f} to {hi:+.2f})")
        if s["word"] == "VOID":
            print(f"          {s['why']}")
        elif s["word"] == "OPEN":
            if name == "names2":
                print("          Ask names first.")
            elif name in ARITHMETIC or name in NAMES:
                cap = margin(name, most_lost)
                print(f"          The lower end must be above {-cap} points for CLEAR.")
            else:
                print("          Too few questions for CLEAR. Ask the full set.")
        else:
            for rule in s["rules"]:
                print(f"          BELOW on {rule}")
            if "right" in {rule.split()[0] for rule in s["rules"]} and (both := s.get("finished", {})).get("questions"):
                # A reply that is cut counts as wrong: a file can lose because it writes more, or because it goes wrong where replies are long.
                print("          both replies were finished on {questions} questions: right {reference_right} and {new_right} there, p {p:.6g}.".format(**both)
                      + " That leaves out replies that were cut or failed, and is no verdict. If --tokens cut them, ask both files again with more.")
        if "kinds" in s:
            kinds = ", ".join(f"{kind} {row['reference_right']} and {row['new_right']}" + (" *" if row["look"] else "")
                              for kind, row in s["kinds"].items())
            print(f"          {kinds}")
            print("          began with a number {reference} and {new}, of these right {reference_right} and {new_right}".format(**s["number_first"]))
        for frame, score in s.get("frames", {}).items():
            if "example" in score:
                print(f"          {_pair_words(frame, score)}, Holm p {score['holm_p']:.6g}")
                show_example(score["example"])
        if show and name not in NAMES:
            _show(examples[name], name, show)
    if "both" in found:
        both = found["both"]
        print("both      right {reference_right} and {new_right} out of {questions} answers, "
              "calculations up {calculations_up}, down {calculations_down}, p {p:.6g}".format(**both)
              + "   information only")
    if any(row["look"] for s in found["sets"].values() for row in s.get("kinds", {}).values()):
        print(f"* More than {KIND_LOOK} percentage points lost in this kind. Gains elsewhere can hide this loss. "
              "Ask fresh questions of this kind before the file goes out.")
    if "next" in found:
        print(found["next"])
    print(*found["coverage"]["lines"], sep="\n")
    print(found["word"])
    return code
