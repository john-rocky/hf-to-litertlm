"""Count answers on one GPU and time the files on another."""
import re
from contextlib import ExitStack, nullcontext
from datetime import date
from pathlib import Path

from . import choosing, progress, questions
from .beside import EXIT
from .choose_steps import MARKER, marker, read_json, working
from .errors import Unusable
from .new_file import check_names, report_path

FORMAT = 1
FIELDS = {"form", "reason", "rounding", "text", "questions", "text_history", "questions_history", "sets", "reference_sets", "stopped", "gpu", "day"}
FILE = {"file", "bytes", "sha256"}


def check_paths(a):
    folder, work = a.new.resolve(), a.work.resolve()
    if work.is_relative_to(folder) or folder.is_relative_to(work):
        raise Unusable("Give --work and the output folder separate paths, neither inside the other.")
    if a.json and a.json.resolve().is_relative_to(folder):
        raise Unusable("Give --json a name outside the folder, which already gets forms.json.")
    if a.new.is_symlink() or a.new.exists() and not a.new.is_dir():
        raise Unusable(f"Give a new or empty folder in place of {a.new}.")


def prepare(a, work):
    a.new.mkdir(exist_ok=True)
    prefix = work.data.get("stage_prefix")
    for path in a.new.iterdir():
        if prefix and path.name.startswith(prefix) and not path.is_symlink() and path.is_dir():
            stage = work.data.get("stage", [])
            if stage[:1] == [path.name] and MARKER.fullmatch(stage[-1]):  # both names are random and stand in the record
                copy = path / stage[-1]
                if copy.is_file() and not copy.is_symlink():
                    copy.unlink()
            if not any(path.iterdir()):
                path.rmdir()
                continue
        work.check_target(path)
    if not prefix:
        work.data["stage_prefix"] = marker() + "-"
        work.save()


def save(choice, kept):
    a, work = choice.a, choice.work
    progress.step("copying the checked forms")
    work.sums(kept.values())
    rows = []
    for row in choice.rows:
        name = row["form"]
        item = {key: value for key, value in row.items() if key in FIELDS}
        if "pieces" in row.get("text_coverage", {}):
            item["pieces"] = row["text_coverage"]["pieces"]
        if name in kept:
            item.update(file=name + ".litertlm", bytes=row["bytes"], sha256=row["sha256"])
            work.publish(a.new / item["file"], source=kept[name], expected=row["sha256"])
        rows.append(item)
    report = dict(format=FORMAT, **work.versions, model=choice.source.name, revision=choice.source.revision,
                  first=a.first, think=a.think, files=rows)
    if a.json:
        work.publish(a.json, report=report)
    work.publish(a.new / "forms.json", report=report)
    choosing.table(rows)
    if len(kept) == 1:
        print(f"No other form cleared both comparisons. Kept only careful.litertlm in {a.new}.")
    else:
        print(f"Kept {', '.join(kept)} in {a.new}. Take the whole folder to the other GPU.")
    return 0


def require(condition):
    if not condition:
        raise ValueError


def count(n):
    return type(n) is int and n >= 0


def comparison(row, first):
    for key in ("text", "questions"):
        if key in row:
            history = row[key + "_history"]
            require(isinstance(history, list) and history[-1] == row[key] and row[key] in EXIT)
            require(all(word == "OPEN" for word in history[:-1]))
        else:
            require(key + "_history" not in row)
    if "pieces" in row:
        require("text" in row and count(row["pieces"]))
    if "questions" not in row:
        require(row.get("text") != "CLEAR" and not row.keys() & {"sets", "reference_sets", "stopped"})
        if not row.keys() & {"gpu", "day"}:
            return
        require("text" in row)
    else:
        require(row["text"] == "CLEAR")
    gpu = row["gpu"]
    if gpu is not None:
        require(gpu.keys() <= {"name", "software"} and isinstance(gpu["name"], str) and isinstance(gpu.get("software", False), bool))
        require("file" not in row or not gpu.get("software"))
    if row["day"] is not None:
        date.fromisoformat(row["day"])
    if "questions" not in row:
        return
    if "stopped" in row:
        stop = row["stopped"]
        require(stop.keys() == {"stopped", "of", "why"})
        require(row["questions"] == "BELOW" and count(stop["stopped"]) and count(stop["of"]) and stop["stopped"] < stop["of"])
        require(isinstance(stop["why"], str) and "sets" not in row and "reference_sets" not in row)
        return
    sets, reference = row.get("sets", {}), row["reference_sets"]
    require(sets.keys() == reference.keys() and (sets or row["questions"] == "VOID"))
    if row["questions"] == "CLEAR":
        require(sets.keys() <= set(questions.DEFAULTS))
        require(("sums" in sets) == ("only" in sets))
        if "sums" in sets:
            require(sets["sums"]["questions"] == sets["only"]["questions"])
    for name in sets:
        n = sets[name]["questions"]
        require(name in questions.SETS and count(n) and n > 0 and n == reference[name]["questions"])
        if row["questions"] == "CLEAR":
            size = questions.SIZES[name]
            require(first is None or first >= size)
            require(n == size or name in questions.ARITHMETIC and n == 2 * size)
        for scores in (sets[name], reference[name]):
            fields = {"repeated", "ended", "limit"} if name == "long" else {"right", "cut", "broken"}
            require(scores.keys() == fields | {"questions"} and all(count(v) and v <= n for v in scores.values()))


def manifest(folder):
    path = folder / "forms.json"
    if not folder.exists():
        raise Unusable(f"The folder {folder} does not exist.")
    if not folder.is_dir():
        raise Unusable(f"{folder} is not a folder.")
    if path.is_symlink() or not path.is_file():
        raise Unusable(f"{path} is missing or is not a regular file.")
    try:
        report = read_json(path)
        version = report.get("format")
        if type(version) is not int:
            raise Unusable(f"{path} needs a format number.")
        if version != FORMAT:
            raise Unusable(f"{path} has format {version}, but this tool reads format {FORMAT}.")
        require(report.keys() == {"format", "tool", "runtime", "model", "revision", "first", "think", "files"})
        require(all(isinstance(report[k], str) and report[k] for k in ("tool", "runtime", "model")))
        require(report["revision"] is None or isinstance(report["revision"], str))
        require(report["first"] is None or count(report["first"]) and report["first"] > 0)
        require(type(report["think"]) is bool)
        rows = report["files"]
        require(isinstance(rows, list) and rows[0]["form"] == "careful")
        names = [row["form"] for row in rows]
        require(len(set(names)) == len(names) and set(names[1:]) <= choosing.SCALES.keys())
        for row in rows:
            name = row["form"]
            require(isinstance(row["reason"], str))
            if name == "careful":
                require(row.keys() <= FILE | {"form", "reason", "rounding"} and row.get("rounding", "text") == "text")
            else:
                require(row.keys() <= FILE | FIELDS | {"pieces"} and "rounding" not in row)
                comparison(row, report["first"])
                if row.get("questions") != "CLEAR":
                    require(not FILE & row.keys())
                    continue
            require(row["file"] == name + ".litertlm" and count(row["bytes"]) and row["bytes"] > 0)
            require(re.fullmatch("[0-9a-f]{64}", row["sha256"]))
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError):
        raise Unusable(f"Copy the folder again because {path} is not a complete record of the forms.") from None
    except OSError as why:
        raise Unusable(f"Could not read {path} ({why}).") from None
    return report


def checked(folder, report, work):
    runtime = work.versions["runtime"]
    if report["runtime"] != runtime:
        raise Unusable(f"The answers need LiteRT-LM {report['runtime']}, but this machine has {runtime}.")
    for row in report["files"]:
        if "file" in row:
            file = folder / row["file"]
            if not file.is_file() or file.is_symlink():
                raise Unusable(f"Copy the folder again because {file} is missing or is not a regular file.")
            size = file.stat().st_size
            if size < row["bytes"]:
                raise Unusable(f"Copy the folder again because {file} is truncated.")
            if size != row["bytes"] or work.sums([file])[str(file)] != row["sha256"]:
                raise Unusable(f"Copy the folder again because {file} has changed since the answers were counted.")
        if "questions" in row:
            gpu = (row["gpu"] or {}).get("name") or "a GPU the runtime did not name"
            day = f" on {row['day']}" if row["day"] else ""
            print(f"{row['form']} answers counted on {gpu}{day}.", flush=True)
    if not any("questions" in row for row in report["files"]):
        print("No form reached the questions.", flush=True)


def from_folder(a):
    phone = hasattr(a, "phone")
    if phone:
        from .phone import Phone
    else:
        from .check_opens import check_opens

    if a.old or a.work or a.kv_cache or a.think or a.first or a.kinds is not None or a.hours is not None or a.keep_all or a.forms or getattr(a, "original_side", False):
        raise Unusable("Give --from-folder only the folder and NEW, with --threads or --json if needed.")
    folder, new = Path(a.model).absolute(), a.new.absolute()
    if not phone:
        report = manifest(folder)
    out = a.json.absolute() if a.json else None
    record = Path(str(new) + ".work")
    args = dict(from_folder=str(folder), new=str(new), json=str(out) if out else None, threads=a.threads)
    if phone:
        args.update(phone=True, no_command=True)
    with working(record, args) as work, ExitStack() as session:
        if phone:
            trial = Phone(a, work)
            trial.resume()
            try:
                report = manifest(folder)
            except Unusable:
                if not work.steps:
                    work.cleanup()
                raise
        delivery = work.data.get("delivery")
        if out:
            work.check_target(out)
        if delivery and new.is_file() and not new.is_symlink() and new.stat().st_size:
            if work.digest(new) != delivery["sha256"] or not any(
                    row["form"] == delivery["selected"] and row.get("sha256") == delivery["sha256"] for row in report["files"]):
                raise Unusable(f"Restore the selected model at {new} and its original forms folder before repeating the command.")
            if out:
                work.publish(out, report=delivery)
            work.cleanup()
            print(f"Written   {new}")
            return 0
        work.check_target(new)
        check_names(new, out)
        if out:
            report_path(out, new)
        try:
            checked(folder, report, work)
        except Unusable:
            if not work.steps and "phone_folder" not in work.data:
                work.cleanup()
            raise
        rows = report["files"]
        trial = session.enter_context(trial.connected(folder, rows)) if phone else choosing.Timing(a, work)
        trial.reference = careful = rows[0]
        trial.base = folder / careful["file"]
        passed, table = [], []
        for row in rows:
            if "file" in row:
                path = folder / row["file"]
                if phone and row is careful:
                    continue
                probe = None if phone else check_opens(None, path, asked=True)
                adapter = None if phone else (probe.details.get("adapter") or {}).get("name")
                if not phone and (not probe.passed or probe.details.get("software")):
                    if probe.passed:
                        row["reason"] = f"{path.name} ran on a software driver, so use a hardware GPU for timing."
                    elif probe.details["opened"]:
                        row["reason"] = f"{path.name} failed on the GPU: {probe.sentence}"
                    else:
                        row["reason"] = f"The GPU could not open {path.name}. {probe.sentence}"
                    if row is careful:
                        raise Unusable(row["reason"])
                elif row is careful:
                    work.adapter = adapter
                    if work.steps and (not adapter or work.steps[-1].get("adapter") != adapter):
                        previous = work.steps[-1].get("adapter") or "an unnamed GPU"
                        print(f"Saved times were for {previous}. Timing again on {adapter or 'an unnamed GPU'}.")
                    if not adapter:
                        work.latest.clear()
                    continue
                elif not phone and adapter != work.adapter and not (adapter and work.adapter):
                    row["reason"] = "The GPU name could not be confirmed."
                elif not phone and adapter != work.adapter:
                    raise Unusable("The two files opened on different GPUs.")
                elif trial.time_pair(row["form"], path, row):
                    row["reason"] = row["gain"]
                    passed.append(row)
            if "launches" in row:
                table.append(careful | {"sets": row["reference_sets"], "reason": "paired with " + row["form"]})
            table.append(row if row in passed else row | {"reason": "refused, " + row["reason"]})
        if not any("launches" in row for row in rows):
            careful.update(trial.timing("time-careful", trial.base))
            table.insert(0, careful)
        try:
            winner = trial.answered(passed, careful) if phone else max(passed, key=lambda row: row["reply"], default=careful)
        except Unusable:
            choosing.table([trial.with_gpu(row) for row in table])
            print(f"No file was chosen. All of them are still in {folder}.", flush=True)
            raise
        session.close()
        if winner is careful:
            careful["reason"] = ("the other qualifying files failed the phone question" if phone and passed else
                                 "no other form passed both comparisons and the speed rule")
        for i, row in enumerate(table):
            if row["form"] == winner["form"]:
                table[i] = row | {"form": "* " + row["form"], "reason": winner["reason"]}
                break
        choosing.table([trial.with_gpu(row) for row in table] if phone else table)
        result = dict(selected=winner["form"], file=str(new), files=rows, sha256=winner["sha256"], **work.versions)
        if phone:
            result["phone"] = trial.report()
        work.data["delivery"] = result
        with work.staged(out, report=result) if out else nullcontext() as install:
            work.publish(new, source=folder / winner["file"], expected=winner["sha256"])
            if install:
                install()
        work.cleanup()
        print(f"Chose {winner['form']} for {new} ({winner['reason']}).")
    return 0
