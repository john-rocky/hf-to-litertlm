"""One account of the checks, built from their results, never from their verdict."""
from copy import deepcopy


def ordered_answers(old, new, passed):
    before = {name: (text, right) for name, text, right in old[0]}
    tasks = []
    for name, text, right in new[0]:
        task = {"task": name, "new": text, "right": right}
        if name in before:
            task["old"], task["old_right"] = before[name]
        tasks.append(task)
    row = dict(name="answers", passed=passed, backend="cpu", old_backend="cpu", tasks=tasks,
               graphs_not_called=new[1], old_graphs_not_called=old[1], left_out=new[2], old_no_room=old[2],
               too_slow=sum(map(list, new[3]), []), old_too_slow=sum(map(list, old[3]), []))
    return {"passed": passed, "checks": [row]}


def device(backend, adapter):
    if backend == "plain":
        return "plain decoder on CPU"
    if backend == "cpu":
        return "CPU"
    if backend == "gpu":
        if not isinstance(adapter, dict) or adapter.get("software") is None:
            return "GPU path (device unknown)"
        return "software on CPU" if adapter["software"] else "GPU"
    return None


def answers(row):
    """Count only pairs of replies. A score for the target text is not a reply."""
    backend = row.get("backend")
    new = device(backend, row.get("adapter"))
    old = device(row.get("old_backend"), row.get("old_adapter"))
    if row["name"] == "sums" and "lost" in row:
        return dict(check="sums", original="CPU", new="CPU", compared=row["questions"],
                    same=row.get("same_predictions"), both_right=row["original"] - row["lost"])
    replies = row.get("replies")
    if isinstance(replies, dict) and replies.get("on") and replies.get("off"):
        adapters = row.get("adapters", {})
        pairs = list(zip(replies["off"], replies["on"]))
        run = dict(check="drafts", adapters=adapters, off=device(backend, adapters.get("off")), on=device(backend, adapters.get("on")),
                   compared=len(pairs), same=sum(a["text"] == b["text"] for a, b in pairs),
                   both_right=sum(bool(a["right"] and b["right"]) for a, b in pairs))
        if replies.get("old"):
            old_pairs = list(zip(replies["old"], replies["on"]))
            run.update(old=device(backend, adapters.get("old")), old_compared=len(old_pairs),
                       old_same=sum(x["text"] == y["text"] for x, y in old_pairs),
                       old_both_right=sum(bool(x["right"] and y["right"]) for x, y in old_pairs))
        return run
    if row["name"] not in ("answers", "runtime", "gpu"):
        return
    if isinstance(row.get("answers"), list):
        n = len(row["answers"])
        return dict(check=row["name"], old=old, new=new, compared=n, same=n, both_right=None)
    tasks = row.get("tasks", [])
    if not tasks and not row.get("asked_new"):
        return
    pairs = [t for t in tasks if "old" in t]
    result = dict(check=row["name"], new=new, asked=row.get("asked_new", len(tasks)),
                  right=row.get("right_new", sum(bool(t["right"]) for t in tasks)))
    if "old_attempt" in row and not old:
        result["old_failed"] = True
    if not row.get("single_file"):
        if not pairs and old and row.get("score_tokens"):
            result["old_scores_only"] = True
        graded = all("old_right" in t for t in pairs)
        result.update(old=old, compared=len(pairs), same=sum(t["old"] == t["new"] for t in pairs),
                      both_right=sum(bool(t["old_right"] and t["right"]) for t in pairs) if graded else None)
    if "old" in row.get("from_the_old_file_on_a_cpu", {}):
        result["score_judge"] = "OLD on CPU"
    for key in ("adapter", "old_adapter", "adapters", "cpu_reference", "score_tokens"):
        if key in row:
            result[key] = row[key]
    return result


def answer_words(run):
    if run["check"] == "drafts":
        who = f"drafts off {run['off']}, on {run['on']}"
        if "old" in run:
            who = (f"OLD {run['old']} and NEW with drafts on {run['on']}. {run['old_compared']} compared, "
                   f"{run['old_same']} identical, {run['old_both_right']} right in both. NEW with {who}")
    elif run["check"] == "sums":
        who = "sum predictions on CPU"
    elif run["check"] == "long":
        errors = "error" if run["failed"] == 1 else "errors"
        return f"NEW {run['new']} (long replies, {run['ungraded']} ungraded, {run['failed']} runtime {errors})"
    else:
        who = f"NEW {run['new']}"
        if "asked" in run:
            who += f" ({run['right']}/{run['asked']} right)"
        if "old" in run:
            who += ", OLD " + (run["old"] or ("did not answer" if run.get("old_failed") else "not asked"))
            if run.get("old_scores_only"):
                who += " (scores only)"
    if "compared" not in run:
        return who
    right = "correctness not graded" if run["both_right"] is None else f"{run['both_right']} right in both"
    same = "agreement unknown" if run["same"] is None else f"{run['same']} identical"
    return f"{who}. {run['compared']} compared, {same}, {right}"


def brief(text, limit=90):
    words = " ".join(str(text).split()).rstrip(".")
    return words if len(words) <= limit else words[:limit - 3] + "..."


def summarize(test, *, status, no_test=False, no_sums=False, scope=None, writer=None):
    rows = test.get("checks", [])
    ran, skipped, copies, positions, faults, runs, notes = [], [], [], [], [], [], []
    result = dict(status=status, ran=ran, skipped=skipped, substitutions=copies, positions=positions,
                  shared_faults=faults, answers=runs, notes=notes)

    def skip(name, reason, items=None):
        entry = dict(check=name, reason=reason)
        if items:
            entry["items"] = items
        if entry not in skipped:
            skipped.append(entry)

    writer = writer or {}
    if "sixteen" in writer and not any(row["name"] == "sixteen" for row in rows):
        trial = writer["sixteen"]
        row = dict(name="sixteen", passed=trial["passed"], sentence=trial["sentence"])
        if trial["passed"] is None:
            row["status"] = "inconclusive"
        rows = [row, *rows]
    if choice := writer.get("output_choice"):
        ran.append("output choice")
        result["output_choice"] = choice
        if choice.get("sample") == "random":
            copies.append(dict(check="output choice", files=["original"], method="random tokens"))
        positions.append(dict(check="output choice", first=0, last=choice["positions"] - 1))
    if scope == "tune":
        ran.append("held-back quality")
    if scope == "replace" and status == "passed":
        ran.extend(["sections", "resumed downloads"])
    if scope == "order":
        ran.append("graph order")
    if scope == "text":
        ran.append("section bytes")
    elif "same_weights" in writer and not any(r["name"] == "weights" for r in rows):
        ran.append("weights")
    if writer.get("thought_marks_checked"):
        ran.append("thought marks")
    tokenizer = writer.get("tokenizer")
    if isinstance(tokenizer, dict) and (checked := tokenizer.get("checked")):
        ran.append("tokenizer")
        if not checked.get("runtime") and not no_test:
            skip("runtime tokenizer", "runtime or template library unavailable")
    if no_test:
        if scope == "tune":
            skip("checks after weights (graphs, scores, replies and GPU open)", "--no-test")
        elif scope == "tokenizer":
            if tokenizer:
                skip("runtime tokenizer", "--no-test")
        elif scope not in ("draft", "metadata"):
            skip("runtime and answer checks", "--no-test")
        if writer.get("layers_from"):
            skip("copied layer comparison", "--no-test")
    if no_sums:
        skip("sums", "--no-sums")
    if scope == "tokenizer":
        skip("model answers", "thought marks" if writer.get("thought_marks_checked") else "tokenizer and stop list only" if "stop_list" in writer else "tokenizer change only")
    if scope == "metadata":
        skip("model answers", "chat template change only" if (writer.get("message_text") or {}).get("mended") else "stop list change only")
    if scope == "replace":
        skip("model answers", "download layout only")
    if scope == "order" and not no_test:
        skip("GPU", "order checks answers on CPU only")
    for row in rows:
        name = row["name"]
        if name == "look at":
            continue
        reason = row.get("reason") or row.get("sentence") or row.get("what") or "no result"
        if "runtime_bytes" in row:
            reason = "not enough memory"
        if name == "opens" and row.get("full_check"):
            continue
        if no_test and scope == "draft" and name in ("range", "replies", "opens"):
            reason = "--no-test"
        if row.get("passed") is None or row.get("shown") is False or not row.get("finished", True):
            if row.get("status") == "inconclusive":
                ran.append(name)
                result.setdefault("inconclusive", []).append(name)
                notes.append(f"{name} inconclusive ({brief(reason)})")
            else:
                label = "GPU open" if name == "opens" else name
                if name in ("answers", "replies") and row.get("backend"):
                    label = row["backend"].upper() + " " + name
                skip("GPU checks" if name == "opens" and reason == "--no-gpu" else label, reason)
        else:
            ran.append(name)
        if count := row.get("short_texts"):
            skip("texts", f"{count} too short")
        if (sample := row.get("isolated")) and sample["full"] < sample["vocabulary"]:
            count = sample["vocabulary"] - sample["full"]
            skip("full isolated check", f"{count} tokens stopped after {sample['all_through']} of {sample['layers']} layers")
        if name == "opens" and row.get("opened"):
            result["open"] = dict(device=device("gpu", row.get("adapter")), adapter=row.get("adapter"))
        if run := answers(row):
            runs.append(run)
            if "compared" in run and "asked" in run and not run.get("old_failed"):
                unpaired = [t for t in row["tasks"] if "old" not in t]
                if unpaired:
                    why = "already right in NEW" if all(t["right"] for t in unpaired) else "unanswered"
                    skip("OLD questions", why, [t["task"] for t in unpaired])
        if row.get("int2_copies") and row.get("passed") is not None:
            copies.append(dict(check=name, files=["old", "new"], method="INT2 widened to INT4"))
        if row.get("half_copies") and row.get("passed") is not None and row.get("shown", True):
            copies.append(dict(check=name, files=row["half_copies"], method="32-bit copies for half products"))
        if row.get("reader") in ("one-layer", "plain"):
            copies.append(dict(check=name, files=["new"], method=row["reader"] + " decoder"))
        if row.get("prompt_fallback") or row.get("score_fallback"):
            copies.append(dict(check=name, files=["old"], method="decode after a prompt error"))
        if name == "media" and row.get("compared"):
            notes.append(row["compared"])
        if row.get("cpu_reference"):
            notes.append(f"CPU reference ({row['cpu_reference']})")
        if "old" in row.get("from_the_old_file_on_a_cpu", {}):
            notes.append("OLD on CPU judged a GPU score difference")
        if (counts := row.get("score_tokens")) and counts["old"] != counts["new"]:
            skip("token scores", f"different lengths, OLD {counts['old']}, NEW {counts['new']}")
        if name in ("answers", "gpu") and any(t.get("apart") is not None for t in row.get("tasks", [])):
            notes.append("missed digits judged by scores")
        if row.get("chat_template") and name in ("answers", "gpu", "runtime"):
            skip("chat template", "plain question used after a template error")
        for key, label, why in (
            ("left_out", "NEW questions", "no room"), ("old_no_room", "OLD questions", "no room"),
            ("too_slow", "NEW prompts", "too slow"), ("old_too_slow", "OLD prompts", "too slow"),
            ("graphs_not_called", "NEW graphs", "no matching prompt"), ("old_graphs_not_called", "OLD graphs", "no matching prompt"),
        ):
            if items := row.get(key):
                if isinstance(items, list):
                    skip(label, why, items)
                elif name == "sums":
                    skip("sums", f"{items} unusable questions")
        if name == "replies" and row.get("questions"):
            notes.append(f"NEW gave {row['questions']} replies on the GPU path, original scored {row['read_by_the_original']} on CPU")
            for key, why in (("not_ended", "unfinished"), ("ended_but_not_read", "sampled"), ("not_the_same_tokens", "different tokens")):
                if row.get(key):
                    skip("reply scores", f"{row[key]} {why}")
        if name == "prompts":
            if missing := [p["case"] for p in row.get("prompts", []) if p.get("runtime") is None]:
                skip("prompts", "no room", missing)
            if row.get("second_question_fits") is False:
                skip("second question", "no room")
        if row.get("position_range"):
            first, last = row["position_range"]
            positions.append(dict(check=name, first=first, last=last, short_old_table=row.get("short_old_table", False),
                                  new_slots=row.get("slots"), tokens_replaced=row.get("tokens_left_out", 0)))
        if row.get("faults_of_both_files"):
            faults.append(dict(kind="attention limits", old=row.get("matching_old_faults"), new=row["faults_of_both_files"]))
        if row.get("float_positions"):
            faults.append(dict(kind="coarse rotation above 2048", graphs=row["float_positions"], old_graphs=row.get("old_float_positions")))
        if row.get("shared_mask"):
            faults.append(dict(kind="mask below 16-bit range", **row["shared_mask"]))
    attempted = any(row["name"] in ("answers", "runtime", "gpu", "replies") for row in rows)
    if status != "passed" and (rows or "same_weights" in writer) and not attempted and not no_test and scope not in ("tokenizer", "metadata"):
        skip("answers", "checks stopped early")
    if test.get("needs_gpu") or status == "unfinished" and (test.get("passed") or no_test):
        skip("GPU verification", "needs a real GPU")
    if test.get("gpu_skipped") and not any(s["reason"] == "--no-gpu" for s in skipped):
        skip("full GPU answers", "--no-gpu")
    elif result.get("open") and not any((r.get("new") or r.get("on")) not in (None, "CPU", "plain decoder on CPU") for r in runs):
        skip("full GPU answers", "open check only")
    for run in runs:
        if (run.get("new") or run.get("on")) in ("software on CPU", "GPU path (device unknown)"):
            skip("hardware GPU answers", run.get("new") or run.get("on"))
    result["lines"] = render(result, scope)
    return result


def render(result, scope):
    lines = []
    if choice := result.get("output_choice"):
        four, eight = choice["4"], choice["8"]
        lines.append(f"output    {choice['bits']} bits. Mean KL over {choice['positions']} predictions in nats "
                     f"was {four['kl']:.5f} at 4 bits and {eight['kl']:.5f} at 8 bits "
                     f"(gain {choice['kl_saved']:.5f}, threshold {choice['threshold']}).")
    if result.get("open"):
        lines.append("GPU open  NEW answered one short prompt on " + result["open"]["device"])
    if result["answers"]:
        lines.append("answers   " + ". ".join(map(answer_words, result["answers"])))
    ranges = []
    for p in result["positions"]:
        where = f"{p['check']} sampled {p['first']} to {p['last']}"
        if p.get("short_old_table"):
            where += f" (short OLD table, NEW has {p['new_slots']} slots)"
        if p.get("tokens_replaced"):
            where += f", {p['tokens_replaced']} tokens replaced"
        ranges.append(where)
    if ranges:
        lines.append("positions " + ". ".join(ranges))
    groups = {}
    for copy in result["substitutions"]:
        group = copy["method"] + " for " + " and ".join(copy["files"]).upper()
        groups.setdefault(group, []).append(copy["check"])
    notes = [f"{method} ({', '.join(names)})" for method, names in groups.items()]
    notes += list(dict.fromkeys(result["notes"]))
    if notes:
        lines.append("used      " + ". ".join(notes))
    if result["shared_faults"]:
        lines.append("warning   Both files have " + ". ".join(map(fault_words, result["shared_faults"])))
    other = [name for name in dict.fromkeys(result["ran"]) if name not in ("opens", "answers", "gpu", "replies", "runtime")]
    if other and len(lines) < 5:
        lines.insert(0, "checked   " + ", ".join(other))
    word = result["status"].capitalize()
    if word == "Passed" and any(r.get("new") == "CPU" and r["check"] != "sums" for r in result["answers"]) and scope != "tune":
        word += " on a CPU"
    if scope in ("replace", "tokenizer", "metadata", "order", "tune", "draft"):
        word += f" ({scope})"
    missing = [omission(entry) for entry in result["skipped"]]
    if result["status"] in ("failed", "unfinished", "passed"):
        if missing:
            word += (" without " if result["status"] == "passed" else ". Skipped or incomplete ") + ", ".join(missing)
        if result.get("inconclusive"):
            word += ". Inconclusive " + ", ".join(result["inconclusive"])
        if result["substitutions"]:
            word += ". Used substitutes"
        if result["shared_faults"]:
            word += ". Both files have faults"
        lines.append("result    " + word + ".")
    elif missing:
        lines.append("skipped   " + ", ".join(missing))
    return [" ".join(line.splitlines()) for line in lines]


def omission(entry):
    items = entry.get("items")
    label = entry["check"]
    if items:
        label += f" x{len(items)}"
        if "graphs" in label:
            label += " " + brief(", ".join(items), 38)
    return f"{label} ({brief(entry['reason'])})"


def fault_words(fault):
    if fault["kind"] == "attention limits":
        locations = {}
        for role in ("old", "new"):
            for f in fault[role] or []:
                where = locations.setdefault((f["path"], f["part"]), {})
                where.setdefault(role.upper(), set()).add(f["layer"])
        words = []
        for (path, phase), layers in locations.items():
            detail = ", ".join(f"{role} layer " + "/".join(map(str, sorted(ids))) for role, ids in layers.items())
            words.append(f"{path} {phase} score faults ({detail})")
        return ", ".join(words)
    if "graphs" in fault:
        before = ", ".join(fault.get("old_graphs") or fault["graphs"])
        return f"{fault['kind']} (OLD {before}, NEW {', '.join(fault['graphs'])})"
    return f"{fault['kind']} (OLD {fault['old'][0]}, NEW {fault['new'][0]})"


def qualify(test, coverage=None):
    """Keep the original advice and put uncovered checks beside a successful verdict."""
    if not test.get("passed") or not test.get("verdict"):
        return
    summary = coverage or test["coverage"]
    if summary["status"] == "unfinished":
        test["verdict"] = summary["lines"][-1].removeprefix("result    ")
        return
    if summary["skipped"]:
        test["verdict"] += " Skipped or incomplete " + ", ".join(map(omission, summary["skipped"])) + "."
    if summary["substitutions"]:
        test["verdict"] += " Some checks used substitutes."
    if summary["shared_faults"]:
        test["verdict"] += " Both files have faults."


def finish(report, a, passed, *, tell=print):
    """Finish once, after the writer decides which name the file gets."""
    test = report.get("test")
    test = test if isinstance(test, dict) else {}
    command = getattr(a, "command", None)
    scope = command if command == "draft" else report.get("rewrite") or command
    status = "passed" if passed else "unfinished" if passed is None else "failed"
    coverage = summarize(test, status=status, no_test=getattr(a, "no_test", False) is True,
                         no_sums=getattr(a, "no_sums", False) is True, scope=scope, writer=report)
    report["coverage"] = coverage
    if test:
        test.pop("coverage", None)
        qualify(test, coverage)
    if tell:
        tell("\n".join(coverage["lines"]))


def saved_device(header):
    return device(header.get("backend"), header.get("gpu")) or "unknown device"


def saved_replies(found, old, new, pairs):
    """Count reply text only when each run actually returned a reply."""
    from .reply_fields import failed

    result = summarize({}, status=found["word"])
    if "why" in found:
        result["skipped"].append(dict(check="comparison", reason=found["why"]))
        result["lines"] = render(result, None)
        return result
    pairs = [(a, b) for a, b in pairs if a["set"] != "long"]
    answered = [(a, b) for a, b in pairs if not failed(a) and not failed(b)]
    if answered:
        result["ran"].append("replies")
        result["answers"].append(dict(check="replies", old=saved_device(old), new=saved_device(new),
                                      compared=len(answered), same=sum(a["text"] == b["text"] for a, b in answered),
                                      both_right=sum(bool(a["right"] and b["right"]) for a, b in answered)))
    if len(answered) < len(pairs):
        result["skipped"].append(dict(check="reply pairs", reason=f"{len(pairs) - len(answered)} runtime errors"))
    if found["asked_first"]:
        result["skipped"].append(dict(check="remaining questions", reason="--first"))
    if found["not_asked"]:
        result["skipped"].append(dict(check="question sets", reason="not requested", items=found["not_asked"]))
    for name, row in found["sets"].items():
        if "questions" not in row:
            result["skipped"].append(dict(check=name, reason=row["why"]))
    result["lines"] = render(result, None)
    return result


def asked(header, rows):
    from .questions import effective_first
    from .reply_fields import failed

    result = summarize({}, status="asked")
    long = [r for r in rows if r["set"] == "long"]
    rows = [r for r in rows if r["set"] != "long"]
    replies = [row for row in rows if not failed(row)]
    if replies:
        result["answers"].append(dict(check="answers", new=saved_device(header), adapter=header.get("gpu"),
                                      asked=len(replies), right=sum(bool(r["right"]) for r in replies)))
    if len(replies) != len(rows):
        result["skipped"].append(dict(check="replies", reason=f"{len(rows) - len(replies)} runtime errors"))
    if long:
        errors = sum(map(failed, long))
        result["answers"].append(dict(check="long", new=saved_device(header), adapter=header.get("gpu"),
                                      ungraded=len(long) - errors, failed=errors))
    if effective_first(header):
        result["skipped"].append(dict(check="remaining questions", reason="--first"))
    result["lines"] = render(result, None)
    return result


def readings(headers, pieces, status):
    result = summarize({}, status=status)
    devices = [saved_device(header) for header in headers]
    result.update(devices=devices, pieces=pieces)
    who = f"OLD {devices[0]}, NEW {devices[1]}" if len(devices) == 2 else devices[0]
    result["lines"] = [f"reading   {who}. {pieces} pieces."]
    return result


def remember(report, line, a):
    """Freeze the failed attempt before another plan can change its records."""
    first = deepcopy(report | {"limits": line, "exit": 1})
    finish(first, a, False, tell=None)
    report["first_round"] = first
