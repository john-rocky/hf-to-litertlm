"""On the overlay file system of a container a folder gets a new number while a run works. The run goes on, and a folder of somebody else stays.
Run with python -m unittest tests.test_own_folder."""
import json
import os
import shutil
import stat
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import choose_steps, learn_again, original_side, own_folder, saved_layers
from fast.errors import Unusable
from tests import test_best_form, test_learn_again

PUBLIC = "fe7800103dcfcd6f9dceba113ffe1a08c8aa8b2980680d9c916a458422fe4c3d"  # the tool of January 2, 2027
NEXT = "bccb1f1259893e7dbf150d1f59044e8cf280f60014cee8dbc820b5225ab670e1"  # and of January 3, with the same record


class Numbers:
    """What such a file system answers: folders have a device of their own, and with `turn` every folder gets another inode number.
    A plain file keeps its number."""

    def __init__(self, test):
        self.turn, self.asleep = 0, False
        for name in ("stat", "lstat", "fstat"):
            test.enterContext(patch.object(os, name, self.asked(getattr(os, name))))
        remove = tempfile.TemporaryDirectory.cleanup

        def cleanup(folder):  # shutil compares these numbers with the ones of os.scandir
            self.asleep = True
            try:
                remove(folder)
            finally:
                self.asleep = False

        test.enterContext(patch.object(tempfile.TemporaryDirectory, "cleanup", cleanup))
        child = choose_steps._own_process

        @contextmanager
        def later(*args, **kwargs):
            self.turn += 1
            with child(*args, **kwargs) as process:
                yield process

        for module in (choose_steps, learn_again):
            test.enterContext(patch.object(module, "_own_process", later))

    def asked(self, ask):
        def answer(*args, **kwargs):
            s = ask(*args, **kwargs)
            if self.asleep or not stat.S_ISDIR(s.st_mode):
                return s
            fields = {name: getattr(s, name) for name in dir(s) if name.startswith("st_")}
            return SimpleNamespace(**fields | {"st_dev": s.st_dev + 1000, "st_ino": s.st_ino + self.turn * 10**9})

        return answer


def number(path):
    s = os.lstat(path)
    return [s.st_dev, s.st_ino]


def as_public(work, tool=PUBLIC):
    """Write the record the way the version of January 2, 2027 did, with the numbers that the folders and files have now."""
    record = work / "steps.json"
    data = json.loads(record.read_text())
    folders = [(Path(step["folder"]), step, "folder_id") for step in data["steps"]] + [(work / name, cache, "id") for name, cache in data["original"].items()]
    for folder, row, field in folders:
        if folder.is_dir():
            if isinstance(row[field], str):
                (folder / row[field]).unlink()
            row[field] = number(folder)
    for step in data["steps"]:
        if "round" in step:
            place = Path(step["folder"]) / "file.litertlm.learn"
            marker = place / learn_again.MARKER
            header, *rows = [json.loads(line) for line in marker.read_text().splitlines() if line]
            header["id"] = step["round"] = [number(place), number(marker)]
            header["facts"]["tool"] = tool
            del header["file"]
            for row in rows:
                if "names" in row:
                    there = [place / name for name in row["names"] if (place / name).exists()]
                    row["id"] = number(there[0]) if there else [0, 0]
            marker.write_text("\n".join(map(json.dumps, [header, *rows])))  # in place, so it keeps its number
        for path, output in step["outputs"].items():
            output["id"] = number(path) if Path(path).exists() else [0, 0]
    for name, cache in data["original"].items():
        log = work / name / ".written"
        cache["log"] = number(log)
        log.write_text(json.dumps(number(log)) + "\n")
    for path, output in data["published"].items():
        output["id"] = number(path)
    lock = work / ".choose.lock"
    data.update(tool_sha256=tool, lock_id=number(lock), journal_id=[[0, 0], number(record)])
    record.write_text(json.dumps(data, indent=1))


class Model(unittest.TestCase):
    """The whole command `model`, with small child processes in place of the long steps."""
    start, run_model, told, calls, left = (getattr(test_best_form.Best, name) for name in ("start", "run_model", "told", "calls", "left"))

    def setUp(self):
        test_best_form.Best.setUp(self)
        self.enterContext(patch("os.fsync"))

    def stopped(self):
        """A run that stops while the files are timed."""
        self.start("stop timing")
        with self.assertRaises(Unusable):
            self.run_model()
        self.work = Path(str(self.new) + ".work")
        (self.folder / "case").write_text("first")
        return self.calls()

    def goes_on(self, before):
        self.assertEqual(self.run_model(), 0)
        again = self.calls()[len(before):]
        self.assertEqual(again[0], before[-1])
        self.assertFalse({key for key in again if not key.startswith("time-")} & set(before))
        self.assertTrue(self.new.read_bytes().startswith(self.told()["choice"]["selected"].encode()))
        self.assertEqual(self.left(), ["new.litertlm"])

    def test_first_run(self):
        self.start()
        numbers = Numbers(self)
        self.assertEqual(self.run_model(), 0)
        self.assertGreater(numbers.turn, 5)
        self.assertEqual(self.left(), ["new.litertlm"])

    def test_stopped_run(self):
        numbers = Numbers(self)
        before = self.stopped()
        numbers.turn += 1
        self.goes_on(before)

    def test_public_record(self):
        for changes, tool in (False, PUBLIC), (True, PUBLIC), (True, NEXT):
            with self.subTest(changes=changes, tool=tool):
                numbers = Numbers(self)
                before = self.stopped()
                as_public(self.work, tool)
                numbers.turn += changes
                self.goes_on(before)
                self.assertEqual("another number than in the record" in self.said.getvalue(), changes)

    def test_public_record_with_a_foreign_folder(self):
        numbers = Numbers(self)
        self.stopped()
        as_public(self.work)
        cache, = self.work.glob("original-*")
        aside = cache.rename(self.folder / "aside")
        cache.mkdir()
        (cache / "mine").write_text("mine")
        (cache / ".written").write_bytes((aside / ".written").read_bytes())  # a copy, so it has another number
        numbers.turn += 1
        self.assertEqual(self.run_model(), 0)
        self.assertIn(f"{cache} is not the folder in the record", self.said.getvalue())
        self.assertEqual((cache / "mine").read_text(), "mine")
        self.assertEqual({p.name for p in cache.iterdir()}, {"mine", ".written"})

    def test_foreign_folders(self):
        self.stopped()
        folders = {next(self.work.glob("original-*")), next(self.work.glob("time-row-1-row-*"))}
        for folder in folders:
            folder.rename(self.folder / folder.name)
            folder.mkdir()
            (folder / "mine").write_text("mine")
        with choose_steps.working(self.work, json.loads((self.work / "steps.json").read_text())["run"]["arguments"]) as work:
            with self.assertRaisesRegex(Unusable, "Move it aside"):
                work.originals({str(self.model / "model.safetensors"): work.digest(self.model / "model.safetensors")}, self.folder)
            work.cleanup()
        for folder in folders:
            self.assertEqual([p.name for p in folder.iterdir()], ["mine"])


def copied(folder):
    """The same folder from a copy, as after `cp -a` or from a saved image of the container: every file and folder has another number."""
    aside = folder.with_name("aside")
    folder.rename(aside)
    shutil.copytree(aside, folder, symlinks=True)
    shutil.rmtree(aside)


class Tuned(unittest.TestCase):
    """The whole command `model` once more, stopped while it tunes."""
    start, run_model, told, calls, left, tune_child = (getattr(test_best_form.Best, name) for name in ("start", "run_model", "told", "calls", "left", "tune_child"))

    def setUp(self):
        test_best_form.Best.setUp(self)
        self.enterContext(patch("os.fsync"))

    def stopped(self, mode="killed"):
        self.tune_child(mode)
        with self.assertRaises(KeyboardInterrupt):
            self.run_model()
        self.mode.write_text("good")
        self.work = Path(str(self.new) + ".work")
        self.round, = self.work.rglob("*.learn")
        return self.round.parent

    def goes_on(self, *runs, left=("new.litertlm",)):
        self.assertEqual(self.run_model(), 0)
        self.assertEqual((self.new.read_bytes(), self.told()["choice"]["selected"]), (b"tuned", "learned"))
        self.assertEqual((self.folder / "calls").read_text().splitlines(), ["tune start", *runs])
        names = set(self.left()) - {"mode", "tune.py", "calls"}
        self.assertTrue(set(left) <= names and (len(left) > 1 or names == set(left)), names)

    def test_public_record(self):
        for mode, tool, runs in (("killed", PUBLIC, ["tune resume"]), ("killed while writing", PUBLIC, ["tune resume"]), ("killed behind the report", PUBLIC, []),
                                 ("killed", NEXT, ["tune resume"])):
            with self.subTest(mode=mode, tool=tool):
                numbers = Numbers(self)
                self.stopped(mode)
                as_public(self.work, tool)
                numbers.turn += 1
                self.goes_on(*runs)
                self.doCleanups()
                self.setUp()

    def test_another_folder_in_its_place(self):
        """A folder that is gone or belongs to somebody else says nothing about the tuning, which starts again in a new one. What lies there stays."""
        def foreign(folder):
            folder.mkdir()
            (folder / "mine").write_text("mine")

        def with_the_mark(folder):
            foreign(folder)
            for path in (self.folder / "aside").glob(".choose-*"):
                shutil.copy(path, folder)

        cases = {"gone": lambda folder: None, "another": foreign, "another with the mark": with_the_mark,
                 "a link": lambda folder: folder.symlink_to(self.folder / "aside"), "empty": lambda folder: folder.mkdir()}
        for name, lay in cases.items():
            with self.subTest(name=name):
                folder = self.stopped()
                folder.rename(self.folder / "aside")
                lay(folder)
                stays = name.startswith("another")
                self.goes_on("tune start", left=("new.litertlm", "aside"))
                self.assertIn(f"look at   {folder} is", self.said.getvalue())
                self.assertEqual((folder / "mine").exists() and (folder / "mine").read_text() == "mine", stays)
                self.assertEqual(self.work.exists(), stays or name == "a link")
                self.doCleanups()
                self.setUp()

    def test_lost_mark(self):
        folder = self.stopped()
        for path in folder.glob(".choose-*"):
            path.unlink()
        self.goes_on("tune resume")
        self.assertIn("has lost its mark", self.said.getvalue())

    def test_copied_folder(self):
        for public in (False, True):
            for mode, runs in ("killed", ["tune resume"]), ("killed while writing", ["tune resume"]), ("killed behind the report", []):
                with self.subTest(mode=mode, public=public):
                    self.stopped(mode)
                    if public:
                        as_public(self.work)
                    copied(self.work)
                    # An earlier version knows its lock and its cache by their numbers alone, so these stay.
                    self.goes_on(*runs, left=("new.litertlm", "new.litertlm.work") if public else ("new.litertlm",))
                    self.doCleanups()
                    self.setUp()

    def test_unknown_file_in_a_round(self):
        """The round is known and one of its files is not: no form is chosen by that, and nothing else is deleted."""
        others = lambda path: {p.name: p.read_bytes() for p in self.round.iterdir() if p.is_file() and p != path}
        for name, copy in (("tuned.litertlm", True), ("tuned.litertlm", False), ("tune.log", False), ("tune.json", True)):
            with self.subTest(name=name, copy=copy):
                self.stopped("killed behind the report")
                if copy:
                    copied(self.work)
                path = self.round / name
                right, before = path.read_bytes(), others(path)
                self.assertIn(b"tuned", [right, *before.values()])
                path.unlink()
                path.write_text("mine")
                if not copy:  # a freed number is given again at once
                    shutil.copy(path, self.round / "other")
                    (self.round / "other").rename(path)
                if name != "tune.log":
                    for _ in range(2):
                        with self.assertRaisesRegex(Unusable, f"{name} is not what this tuning wrote there.*Move it away and repeat"):
                            self.run_model()
                        self.assertEqual((path.read_text(), self.new.exists()), ("mine", False))
                        self.assertEqual({name: now for name, now in others(path).items() if name != "other"}, before)
                    if name == "tune.json":  # from a copy of it: the tuning was complete
                        path.write_bytes(right)
                        self.goes_on()
                    else:
                        path.unlink()
                        self.goes_on("tune resume")
                else:  # the file is complete, and nobody asks for the log
                    self.assertEqual(self.run_model(), 0)
                    self.assertEqual((path.read_text(), self.new.read_bytes()), ("mine", b"tuned"))
                self.doCleanups()
                self.setUp()

    def test_another_way_to_the_file(self):
        """A link in place of the folder of the careful file: the round is for another path, which says nothing about the tuning."""
        self.stopped()
        careful, = self.work.glob("careful-????????")
        careful.rename(self.folder / "aside")
        careful.symlink_to(self.folder / "aside")
        for _ in range(2):
            with self.assertRaisesRegex(Unusable, "keeps a round of another file.*Remove it to start again"):
                self.run_model()
        shutil.rmtree(self.round)
        self.goes_on("tune start", left=("new.litertlm", "aside"))

    def test_stop_while_the_folders_go(self):
        """The mark is gone and the folder is not. An earlier version also left an empty folder that no record names."""
        remove, stops = Path.rmdir, []

        def stop(folder):
            if folder.parent.name.endswith(".work") and len(stops) < 1:
                stops.append(folder)
                raise KeyboardInterrupt
            remove(folder)

        self.stopped()
        orphan = self.work / "eight-a1b2c3d4"
        orphan.mkdir()
        with patch.object(Path, "rmdir", stop), self.assertRaises(KeyboardInterrupt):
            self.run_model()
        self.assertTrue(stops[0].is_dir())
        self.assertFalse(any(stops[0].iterdir()))
        self.goes_on("tune resume")

    def test_empty_folder_of_somebody_else(self):
        self.stopped()
        for name in ("pictures", "my-pictures"):
            (self.work / name).mkdir()
        self.goes_on("tune resume", left=("new.litertlm", "new.litertlm.work"))
        self.assertEqual({p.name for p in self.work.iterdir() if p.is_dir()}, {"pictures", "my-pictures"})


class Stage(unittest.TestCase):
    def test_the_number_changes_while_it_goes(self):
        """shutil.rmtree then takes the folder for a link: "Cannot call rmtree on a symbolic link"."""
        from fast.publish import staging_directory

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        same = os.path.samestat
        for install in (True, False):
            with self.subTest(install=install), patch.object(os.path, "samestat", lambda a, b: not stat.S_ISDIR(a.st_mode) and same(a, b)):
                with staging_directory(root / "new") as (folder, give):
                    for path in (Path(folder) / "copy", Path(folder) / "left", Path(folder) / "inside" / "left"):
                        path.parent.mkdir(exist_ok=True)
                        path.write_text("text")
                    (Path(folder) / "link").symlink_to(root)
                    give(Path(folder) / "copy") if install else os.replace(Path(folder) / "copy", root / "new")
                self.assertEqual([(p.name, p.read_text()) for p in root.iterdir()], [("new", "text")])


class Cache(unittest.TestCase):
    """The saved calculations of the original model, which several steps share."""
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch("os.fsync"))

    def files(self, work):
        folder = work.originals({"weights": "sum"}, self.root)
        token = original_side.folder.set(folder), original_side.written.set({})
        try:
            original_side.answered(lambda *args: [[0], [1]], [[1], [2]], [])
            with patch.object(saved_layers, "identity", return_value="key"):
                saved = saved_layers.Saved(SimpleNamespace(original_side=folder), None, [], False)
            saved.write("x.rows", [7])
            saved.lock.close()
        finally:
            original_side.folder.reset(token[0])
            original_side.written.reset(token[1])
        return folder, saved.path

    def test_removal(self):
        numbers = Numbers(self)
        with choose_steps.working(self.root / "work", {}) as work:
            folder, _ = self.files(work)
            numbers.turn += 1
            self.assertEqual(work.originals({"weights": "sum"}, self.root), folder)
            numbers.turn += 1
            work.cleanup()
        self.assertFalse((self.root / "work").exists())

    def test_public_cache(self):
        for changes in (0, 1):
            with self.subTest(changes=changes):
                numbers = Numbers(self)
                with choose_steps.working(self.root / "work", {}) as work:
                    folder, layers = self.files(work)
                    written = [json.loads(line) for line in (folder / ".written").read_text().splitlines()[1:] if line]
                as_public(self.root / "work")
                with (folder / ".written").open("a") as log:
                    for name, saved in written:
                        log.write(json.dumps([name, number((folder / name).parent), number(folder / name) + saved]) + "\n")
                numbers.turn += changes
                with choose_steps.working(self.root / "work", {}) as work:
                    self.assertEqual(work.originals({"weights": "sum"}, self.root), folder)
                    work.cleanup()
                self.assertFalse((self.root / "work").exists())

    def test_lost_times(self):
        """A copy of the folder without the times of its files: the saved layers are made again."""
        with choose_steps.working(self.root / "work", {}) as work:
            folder, layers = self.files(work)
            kept = {path.name for path in layers.iterdir()}
            for path in layers.iterdir():
                os.utime(path, (10**9, 10**9))
            self.assertEqual(self.files(work), (folder, layers))
            self.assertEqual({path.name for path in layers.iterdir()}, kept)
            for path in layers.iterdir():
                os.utime(path, (2 * 10**9, 2 * 10**9))
            (layers / "x.rows").write_text("mine")
            with self.assertRaisesRegex(Unusable, "changed"):
                self.files(work)
            (layers / "x.rows").unlink()
            self.files(work)
            work.cleanup()
        self.assertFalse((self.root / "work").exists())

    def test_layers_of_somebody_else(self):
        with choose_steps.working(self.root / "work", {}) as work:
            folder, layers = self.files(work)
            layers.rename(self.root / "aside")
            layers.mkdir()
            for path in (self.root / "aside").iterdir():
                if path.name != "source":
                    shutil.copy2(path, layers)  # the same size and time
            kept = {p.name for p in layers.iterdir()}
            self.assertTrue(kept)
            work.cleanup()
        self.assertEqual({p.name for p in layers.iterdir()}, kept)
        self.assertEqual([p.name for p in folder.iterdir()], [layers.name])

    def test_stop_between_mark_and_record(self):
        with choose_steps.working(self.root / "work", {}) as work:
            def stop():
                if next(iter(work.data["original"].values()))["id"]:
                    raise KeyboardInterrupt
                choose_steps.Work.save(work)

            with patch.object(work, "save", stop), self.assertRaises(KeyboardInterrupt):
                work.originals({"weights": "sum"}, self.root)
        left, = (self.root / "work").glob("original-*")
        marks = [p.name for p in left.iterdir()]
        self.assertTrue(own_folder.is_ours(left, marks[0]))
        with choose_steps.working(self.root / "work", {}) as work:
            folder = work.originals({"weights": "sum"}, self.root)
            self.assertEqual({p.name for p in folder.iterdir()}, {*marks, ".written"})
            work.cleanup()
        self.assertFalse((self.root / "work").exists())


class Mark(unittest.TestCase):
    def test_mark(self):
        from fast.own_folder import is_ours, leave, mark

        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        mine, other = root / "mine", root / "other"
        for folder in (mine, other):
            folder.mkdir()
        key = mark(mine)
        self.assertEqual(mark(mine), key)
        self.assertTrue(is_ours(mine, key))
        link = root / "link"
        link.symlink_to(mine)
        for folder in (other, link, root / "absent", mine / key):
            self.assertFalse(is_ours(folder, key))
        for lay in (lambda path: path.symlink_to(mine / key), lambda path: path.write_text("notes"), lambda path: path.mkdir()):
            lay(other / key)
            self.assertFalse(is_ours(other, key))
            self.assertFalse(leave(other))
            (other / key).rename(root / f"aside-{len(list(root.iterdir()))}")
        for wrong in (None, "", ".choose-", "../mine", key[:-1]):
            self.assertFalse(is_ours(mine, wrong))
        (mine / "notes").touch()
        self.assertFalse(leave(mine))
        self.assertTrue(is_ours(mine, key))
        (mine / "notes").unlink()
        self.assertTrue(leave(mine))
        self.assertFalse(mine.exists())


class Tuning(unittest.TestCase):
    """The round of the tune command, whose folder lies in the work folder of `model`."""
    setUp, lay, call, success, calls, names = (getattr(test_learn_again.Learning, name) for name in ("setUp", "lay", "call", "success", "calls", "names"))

    def test_numbers_change(self):
        numbers = Numbers(self)
        for mode in ("stop", "killed while writing", "killed behind the report"):
            with self.subTest(mode=mode):
                with self.assertRaises(KeyboardInterrupt):
                    self.call(mode)
                self.assertTrue((self.work / learn_again.MARKER).is_file())
                numbers.turn += 1
                self.success(self.call())
                self.out.unlink()

    def test_numbers_change_inside_model(self):
        numbers = Numbers(self)
        self.out, self.work = self.root / "file.litertlm", self.root / "file.litertlm.learn"
        step = dict(folder=str(self.root), done=True)
        self.a.selection = SimpleNamespace(latest={"learned": step}, save=lambda: None)
        with self.assertRaises(KeyboardInterrupt):
            self.call("killed while writing")
        numbers.turn += 1
        result = self.call()
        self.assertEqual((result.reason, result.path), (None, self.out))
        self.assertTrue(self.work.exists())  # until the record of `model` holds the file
        numbers.turn += 1
        learn_again.finish_round(step)
        self.assertEqual(self.names(), ["file.litertlm"])


if __name__ == "__main__":
    unittest.main()
