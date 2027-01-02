"""Exercise real processes, signals, the lock and the parsers without a GPU or PyTorch."""
import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import choose_steps, learn_again as learn, tune

# What tune does to its folder, in its order: text and state, a half-written state, a staging folder, the file, the report, the state goes.
CHILD = r"""
import hashlib, json, os, signal, sys, time
from pathlib import Path

sys.path.insert(0, os.getcwd())
from fast.tune_round import made

root = Path(__file__).parent
kind, source, new, *words = sys.argv[1:]
out, mode = Path(new), (root / "mode").read_text()
report = Path(words[words.index("--json") + 1])
state, text = Path(new + ".tune"), Path(new + ".tune.json")
with (root / "calls").open("a") as log:
    print(kind, "resume" if state.exists() else "start", file=log)
if (root / "emptied").exists():
    assert not text.exists()
    (root / "emptied").unlink()
if state.exists():
    assert (state.read_text(), text.read_text()) == ("saved", "texts")
print("working   reading the weights", file=sys.stderr, flush=True)
def save(number, frame):
    state.write_text("saved")
    sys.exit(128 + number)
for number in (signal.SIGINT, signal.SIGTERM):
    signal.signal(number, save)
text.write_text("texts")
made(text)
if mode == "killed before the state":
    os.kill(os.getpid(), signal.SIGKILL)
state.write_text("saved")
step = int((root / "step").read_text()) if (root / "step").exists() else 0
made(state, position=[0, step])
if mode == "wait":
    (root / "waiting").touch()
    for _ in range(1000):
        if (root / "go").exists():
            break
        time.sleep(.01)
if mode in ("stop", "terminate"):
    os.kill(os.getppid(), signal.SIGINT if mode == "stop" else signal.SIGTERM)
    time.sleep(5)
if mode in ("killed", "memory kept"):
    half = Path(str(state) + "a1b2c3d4")
    half.write_text("half")
    made(half)
if mode == "killed":
    os.kill(os.getpid(), signal.SIGKILL)
if mode.startswith("memory"):
    if mode == "memory":
        state.unlink()
        text.unlink()
    print("Too little memory on the GPU. Use a smaller file.\nWARNING: a library says goodbye.", file=sys.stderr)
    sys.exit(2)
if mode == "traceback":
    raise RuntimeError("no answer")
if mode == "kl":
    print("FAILED    Held-back KL did not fall. No new model was written.")
    sys.exit(1)
if mode == "check":
    report.write_text(json.dumps({"exit": 1, "test": {"checks": [{"passed": True, "sentence": "Fine."}, {"passed": False, "sentence": "Scores differ. By far."}]}}))
    made(report)
    sys.exit(1)
if mode == "no answer":
    print("FAILED    With 1 bytes free the runtime did not try the GPU check.")
    report.write_text(json.dumps({"exit": 1, "test": {"passed": None, "checks": [{"passed": None, "sentence": "Not tried."}]}}))
    made(report)
    sys.exit(1)
if mode == "warned":
    print("FAILED    Held-back KL did not fall.\n/x/resource_tracker.py:279: UserWarning: resource_tracker: There appear to be leaks.\n  warnings.warn(1)")
    sys.exit(2)
if mode == "type":
    report.write_text(json.dumps({"why_not": "Tuning does not know this kind of experts.", "exit": 3}))
    made(report)
    sys.exit(3)
staging = Path(new).with_name(".tune-x1")
staging.mkdir()
made(staging)
if mode == "killed while writing":
    temp = Path(new).with_name("tmpa1b2c3_d")
    temp.mkdir()
    made(temp)
(staging / "part").write_bytes(b"tuned")
made(staging / "part", out, finished=mode != "wrong")
if mode == "killed while writing":
    os.kill(os.getpid(), signal.SIGKILL)
os.link(staging / "part", out)
(staging / "part").unlink()
staging.rmdir()
if mode == "killed behind the report":
    temp = Path(new).with_name("tmpa1b2c3_d")
    temp.mkdir()
    made(temp)
if mode == "killed before the report":
    os.kill(os.getpid(), signal.SIGKILL)
report.write_text(json.dumps({"exit": 0, "output": dict(path=new, bytes=5, sha256=hashlib.sha256(b"tuned").hexdigest())}))
made(report, finished=True)
if mode == "killed behind the report":
    os.kill(os.getpid(), signal.SIGKILL)
state.unlink()
text.unlink()
if mode == "wrong":
    out.write_bytes(b"other")
if mode == "changed":
    Path(source).write_bytes(b"newer")
"""
# One call in a process of its own, which ends with kill -9 right before its n-th change on disk.
CALL = r"""
import json, os, signal, sys
from pathlib import Path
from types import SimpleNamespace
from fast import choose_steps, learn_again as learn

root, limit, seen = Path(sys.argv[1]), int(sys.argv[2]), 0
learn.possible = lambda: None
choose_steps.program = lambda kind: [sys.executable, "-B", str(root / "child.py")]
def hook(event, args):
    global seen
    if event == "open":
        if not isinstance(args[0], (str, bytes, os.PathLike)) or not (args[2] or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT) or str(root) not in os.fsdecode(args[0]):
            return
    elif event not in ("os.mkdir", "os.rename", "os.link", "os.remove", "os.rmdir", "subprocess.Popen", "shutil.rmtree"):
        return
    seen += 1
    if seen == limit:
        os.kill(os.getpid(), signal.SIGKILL)
sys.addaudithook(hook)
try:
    r = learn.learned(root / "four.litertlm", "owner/model@revision", root / "new.litertlm", SimpleNamespace(threads=2, room=12))
except KeyboardInterrupt:
    sys.exit(130)
print(json.dumps([r.path and r.path.name, r.reason, seen]))
"""


class Learning(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.stack = stack
        self.lay(self.root)
        self.a = SimpleNamespace(threads=2, room=12, cache="unused", device="auto")
        stack.enter_context(patch.object(choose_steps, "program", lambda kind: [sys.executable, "-B", str(self.root / "child.py")]))
        stack.enter_context(patch.object(learn, "possible", return_value=None))

    def lay(self, root):
        self.root, self.file, self.out = root, root / "four.litertlm", root / "new.litertlm"
        self.work = root / "new.litertlm.learn"
        self.file.write_bytes(b"old")
        (root / "child.py").write_text(CHILD)
        (root / "mode").write_text("good")

    def call(self, mode="good"):
        (self.root / "mode").write_text(mode)
        return learn.learned(self.file, "owner/model@revision", self.out, self.a)

    def calls(self):
        return (self.root / "calls").read_text().splitlines()

    def names(self):
        return sorted(p.name for p in self.root.iterdir() if p.name not in ("child.py", "mode", "calls", "four.litertlm", "waiting", "go"))

    def success(self, result):
        self.assertEqual((result.reason, result.path), (None, self.out))
        self.assertEqual((self.out.read_bytes(), self.file.read_bytes()), (b"tuned", b"old"))
        self.assertEqual(self.names(), ["new.litertlm"])
        json.dumps(result.steps)

    def test_good(self):
        with patch.object(learn.progress, "say") as say:
            result = self.call()
        self.success(result)
        say.assert_any_call("working   reading the weights")
        step, = result.steps
        self.assertEqual((step["exit"], step["words"][1]), (0, str(self.file)))
        self.assertGreater(step["seconds"], 0)

    def test_real_parser(self):
        words = self.call().steps[0]["words"]
        with patch.dict(sys.modules, {"torch": None}):
            parser = argparse.ArgumentParser()
            tune.add_tune_command(parser.add_subparsers())
            a = parser.parse_args(words)
        self.assertEqual((Path(a.old), a.model, a.threads, a.room, a.device), (self.file, "owner/model@revision", 2, 12, "cuda"))
        self.assertFalse(a.no_test or a.no_save)
        self.out.unlink()
        self.a = SimpleNamespace()
        self.assertFalse({"--room", "--threads", "--text"} & set(self.call().steps[0]["words"]))

    def test_verdicts_leave_only_a_log(self):
        for mode, reason in (("type", "Tuning does not know this kind of experts."), ("kl", "Held-back KL did not fall."), ("check", "Scores differ."),
                             ("memory", "Too little memory on the GPU."), ("traceback", "The tune command ended with exit 1. LOG says more.")):
            with self.subTest(mode=mode):
                result = self.call(mode)
                log = Path(result.steps[0]["log"])
                self.assertEqual((result.path, result.reason), (None, reason.replace("LOG", str(log))))
                self.assertIn("working", log.read_text())
                self.assertEqual(self.names(), [log.name])
                log.unlink()

    def test_the_state_is_kept(self):
        for mode, reason in (("memory kept", "Too little memory"),
                             ("no answer", "the runtime did not try"), ("warned", "Held-back KL did not fall.")):
            with self.subTest(mode=mode):
                result = self.call(mode)
                self.assertIsNone(result.path)
                self.assertIn(reason, result.reason)
                self.assertIn(str(self.work), result.reason)
                self.success(self.call())
                self.assertEqual(self.calls()[-2:], ["tune start", "tune resume"])
                self.out.unlink()

    def test_private_round(self):
        self.a.no_command = True
        with self.assertRaises(KeyboardInterrupt):
            self.call("killed")
        marker = self.work / learn.MARKER
        facts = json.loads(marker.read_text().splitlines()[0])["facts"]
        self.assertNotIn("words", facts)
        self.assertEqual(len(facts["options_sha256"]), 64)
        self.a.threads = 3
        self.assertIn("other options", self.call().reason)
        self.a.threads = 2
        self.success(self.call())
        self.assertEqual(self.calls(), ["tune start", "tune resume"])
        self.out.unlink()
        self.a.selection = SimpleNamespace(latest={"learned": {}}, save=lambda: None)
        self.assertIn("Scores differ", self.call("check").reason)
        self.assertNotIn("--original", marker.read_text())

    def test_killed_child(self):
        for mode in ("killed", "killed before the state", "killed while writing", "killed before the report", "killed behind the report"):
            with self.subTest(mode=mode):
                with self.assertRaises(KeyboardInterrupt):
                    self.call(mode)
                self.assertTrue((self.work / learn.STATE[1]).is_file())
                self.success(self.call())
                self.out.unlink()

    def test_unknown_staging_survives_retry(self):
        with self.assertRaises(KeyboardInterrupt):
            self.call("stop")
        folder = self.work / ".tune-notes"
        folder.mkdir()
        (folder / "mine").write_text("mine")
        link = self.work / ".tune-x2"
        link.symlink_to(folder)
        with patch("builtins.print") as said:
            self.assertEqual(self.call().path, self.out)
        self.assertEqual((folder / "mine").read_text(), "mine")
        self.assertIn(str(folder), str(said.call_args_list))
        self.assertTrue(link.is_symlink())
        self.assertIn(str(link), str(said.call_args_list))

    def test_edited_report_stays_on_retry(self):
        from fast import new_file

        report = self.work / learn.REPORT

        def stop(words, folder, marker):
            with patch.dict(os.environ, FAST_TUNE_ROUND=str(folder)):
                new_file.save_report(report, {"exit": 1})
            raise KeyboardInterrupt

        with patch.object(learn, "train", stop), self.assertRaises(KeyboardInterrupt):
            self.call()
        before = report.stat()
        edited = report.read_bytes().replace(b"1", b"2")
        report.write_bytes(edited)
        os.utime(report, ns=(before.st_atime_ns, before.st_mtime_ns))
        result = self.call()
        self.assertIsNone(result.path)
        self.assertIn(str(report), result.reason)
        self.assertEqual(report.read_bytes(), edited)

    def test_round_records_the_writers(self):
        from fast import new_file, pack, tune_train
        from fast.publish import staging_directory

        with learn.private(self.work, {"model": "four"}), patch.dict(os.environ, FAST_TUNE_ROUND=str(self.work)):
            state = self.work / learn.STATE[0]
            teacher = SimpleNamespace(written=lambda *args: [[3, 5]], answered=lambda *args, **kwargs: [])
            tune.own_text(state, teacher, set(), [[3, 4]], [3], 1, [], [], tune.CPU)
            self.assertIn(self.work / learn.STATE[1], learn.inventory(self.work))
            student = SimpleNamespace(parts={}, free=lambda: {}, moments={}, banks={})
            with patch.object(tune_train, "torch") as torch:
                torch.save.side_effect = lambda record, stream: stream.write(b"saved")
                tune_train.Save(state, "four", 0).write(student, dict(group=1, step=23))
            self.assertEqual(learn.inventory(self.work)[state], [1, 23])
            with staging_directory(self.work / learn.TUNED, ".tune-") as (folder, install):
                file = Path(folder) / learn.TUNED
                pack.write_sections(file, [])
                other = Path(folder) / "mine"
                other.write_text("mine")
                install(file)
            new_file.save_report(self.work / learn.REPORT, {"exit": 0})
            with patch("builtins.print") as said:
                learn.drop(self.work)
            self.assertEqual(other.read_text(), "mine")
            self.assertIn(str(other), str(said.call_args_list))
            self.assertEqual(set(self.work.iterdir()), {self.work / learn.MARKER, Path(folder)})

    def test_an_emptied_state_is_no_state(self):
        with self.assertRaises(KeyboardInterrupt):
            self.call("stop")
        (self.work / learn.STATE[1]).write_bytes(b"")
        (self.root / "emptied").touch()
        self.success(self.call())

    def test_a_linked_log_keeps_its_words(self):
        with self.assertRaises(KeyboardInterrupt):
            self.call("stop")
        kept = self.root / "kept.log"
        os.link(self.work / learn.LOG, kept)
        said = kept.read_bytes()
        with self.assertRaises(KeyboardInterrupt):
            self.call("killed")
        self.assertEqual(kept.read_bytes(), said)

    def test_stops(self):
        for mode, error in (("stop", KeyboardInterrupt), ("terminate", SystemExit)):
            with self.subTest(mode=mode):
                with self.assertRaises(error):
                    self.call(mode)
                self.success(self.call())
                self.assertEqual(self.calls()[-2:], ["tune start", "tune resume"])
                self.out.unlink()

    def test_killed_before_every_change(self):
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        def call(limit):
            return subprocess.run([sys.executable, "-B", "-c", CALL, str(self.root), str(limit)], env=environment, capture_output=True, text=True, timeout=300)
        last = json.loads(call(0).stdout)[2]
        self.assertGreaterEqual(last, 10)
        for limit in range(1, last + 1):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as folder:
                self.lay(Path(folder).resolve())
                self.assertEqual(call(limit).returncode, -signal.SIGKILL)
                for _ in range(100):  # the child of the killed call may still work
                    again = call(0)
                    if again.returncode == 130:
                        time.sleep(.05)
                        continue
                    self.assertEqual((again.returncode, again.stderr), (0, ""))
                    path, reason, _ = json.loads(again.stdout.splitlines()[-1])
                    break
                self.assertEqual(self.out.read_bytes(), b"tuned")
                self.assertLessEqual(len(self.calls()), 2)
                if path is None:  # killed between the last three removals
                    self.assertIn("is there already", reason)
                    self.assertLessEqual({p.name for p in self.work.iterdir()} if self.work.exists() else set(), {learn.MARKER})
                elif limit == 2:  # stopped after mkdir, before the marker could record its identity
                    self.assertIn(str(self.work), again.stdout)
                    self.assertEqual(list(self.work.iterdir()), [])
                else:
                    self.assertFalse(self.work.exists())

    def test_the_child_outlives_its_parent(self):
        (self.root / "mode").write_text("wait")
        parent = subprocess.Popen([sys.executable, "-B", "-c", CALL, str(self.root), "0"], env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, stdout=subprocess.DEVNULL)
        self.until("waiting")
        parent.kill()
        parent.wait()
        with self.assertRaises(KeyboardInterrupt):
            self.call("wait")
        (self.root / "go").touch()
        for _ in range(500):
            try:
                result = self.call()
                break
            except KeyboardInterrupt:
                time.sleep(.01)
        self.success(result)
        self.assertEqual(result.steps, [])

    def until(self, name):
        for _ in range(1000):
            if (self.root / name).exists():
                return
            time.sleep(.01)
        self.fail(f"{name} did not come")

    def test_two_calls(self):
        results = []
        first = threading.Thread(target=lambda: results.append(self.call("wait")))
        first.start()
        self.until("waiting")
        with self.assertRaises(KeyboardInterrupt):
            self.call("wait")
        (self.root / "go").touch()
        first.join()
        self.success(results[0])
        self.assertEqual(self.calls(), ["tune start"])

    def test_other_inputs(self):
        with self.assertRaises(KeyboardInterrupt):
            self.call("stop")
        self.file.write_bytes(b"different")
        self.assertIn("Remove it to start again", self.call().reason)
        self.file.write_bytes(b"old")
        self.a.room = 24
        self.assertIn("Remove it to start again", self.call().reason)
        self.a.room = 12
        self.success(self.call())

    def test_the_file_changes_meanwhile(self):
        self.assertIn("changed while tune worked", self.call("changed").reason)
        self.assertFalse(self.out.exists())

    def test_empty_folder_stays(self):
        self.work.mkdir()
        with patch("builtins.print") as said:
            self.assertEqual(self.call().path, self.out)
        self.assertTrue(self.work.is_dir())
        self.assertIn(str(self.work), str(said.call_args_list))

    def test_foreign_things_stay(self):
        other = self.root / "other"
        other.mkdir()
        (other / "mine").write_bytes(b"mine")
        self.work.symlink_to(other)
        self.assertIn(str(self.work), self.call().reason)
        self.work.unlink()
        for lay in (lambda: self.work.write_bytes(b"mine"), lambda: (self.work.mkdir(), (self.work / "mine").write_bytes(b"mine")),
                    lambda: (self.work.mkdir(), (self.work / learn.MARKER).write_text('{"my": "course"}'))):
            lay()
            self.assertIn("Move it away", self.call().reason)
            self.assertTrue(self.work.exists())
            subprocess.run(["rm", "-r", str(self.work)], check=True)
        for name in (learn.TUNED, learn.REPORT, learn.LOG, learn.STATE[0]):
            with self.subTest(name=name):
                with self.assertRaises(KeyboardInterrupt):
                    self.call("stop")
                (self.work / name).unlink(missing_ok=True)
                (self.work / name).symlink_to(other / "mine")
                self.assertIsNone(self.call().path)
                self.assertTrue((self.work / name).is_symlink())
                self.assertEqual((other / "mine").read_bytes(), b"mine")
                subprocess.run(["rm", "-r", str(self.work)], check=True)
        with self.assertRaises(KeyboardInterrupt):
            self.call("stop")
        (self.work / "mine").write_bytes(b"mine")
        self.assertEqual(self.call().path, self.out)
        self.assertEqual((self.work / "mine").read_bytes(), b"mine")

    def test_out_is_taken(self):
        self.out.write_bytes(b"other")
        self.assertIn("is there already", self.call().reason)
        self.assertEqual(self.names(), ["new.litertlm"])
        self.out.unlink()
        name = learn.give_name
        def compete(old, new):
            new.write_bytes(b"other")
            return name(old, new)
        with patch.object(learn, "give_name", compete):
            self.assertIn("is there already", self.call().reason)
        self.assertIn("is there already", self.call().reason)
        self.assertEqual(self.out.read_bytes(), b"other")
        self.out.unlink()
        self.success(self.call())
        self.assertEqual(self.calls(), ["tune start"])

    def test_output_disagrees_with_report(self):
        result = self.call("wrong")
        self.assertEqual((result.path, result.reason), (None, "The new file of the tune command does not agree with its report."))
        self.assertFalse(self.out.exists())


class Probe(unittest.TestCase):
    def test_no_torch(self):
        with patch("importlib.util.find_spec", return_value=None), patch.object(learn, "_own_process") as child:
            self.assertEqual(learn.learned(None, None, None, None), learn.Learned(None, learn.NO_CUDA, []))
        child.assert_not_called()

    def test_cuda(self):
        for available in (False, True):
            with tempfile.TemporaryDirectory() as folder, patch("importlib.util.find_spec", return_value=True), patch.dict(os.environ, PYTHONPATH=folder):
                (Path(folder) / "torch.py").write_text(f"class version:\n    cuda = '12'\nclass cuda:\n    def is_available(): return {available}\n")
                self.assertEqual(learn.possible(), None if available else learn.NO_CUDA)


if __name__ == "__main__":
    unittest.main()
