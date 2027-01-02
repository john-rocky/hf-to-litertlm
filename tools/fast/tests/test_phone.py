"""Use the real folder, journal and selection code with a directory in place of Android."""
import argparse
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from litert_lm_builder import litertlm_builder

from fast import arguments, choosing, interrupted, phone
from fast.errors import Unusable

# The fake adb executes the phone commands locally, including the memory watch.
ADB = r'''
import os, sys

assert sys.argv[1:3] == ["-s", "PRIVATE-SERIAL"] and not sys.stdin.read()
os.chdir(os.environ["FAKE_ANDROID"])
case = open("case").read()
serial = "OTHER-HARDWARE" if case == "other" else "PRIVATE-HARDWARE"
if os.path.exists("offline"):
    sys.exit("adb: device PRIVATE-SERIAL disconnected")
action, *args = sys.argv[3:]
if action == "get-state":
    print("offline" if case == "offline" else "device")
elif action == "push":
    import re
    source, target = args
    assert re.fullmatch(r"/data/local/tmp/fast-[a-f0-9]{12}/[\w.+-]+", target)
    folder, name = target.split("/")[-2:]
    print(name, file=open("copies", "a"))
    if case == "full":
        sys.exit("adb: push failed\nPRIVATE-SERIAL: No space left on device")
    if name.endswith(".litertlm"):
        assert sum(x.endswith(".litertlm") for x in os.listdir(folder)) < 2
    open(folder + "/" + name, "wb").write(open(source, "rb").read())
else:
    assert action == "shell"
    command, = args
    if command == "getprop ro.serialno":
        print(serial)
    elif command.startswith("getprop "):
        print(("x86" if case == "x86" else "arm64-v8a") if command.endswith("abi") else "test")
    elif command.startswith("df "):
        print("disk 12345678 23456", 8388608 if case == "space" else 12000000, "2% /data")
    elif "dumpsys" in command:
        assert all(s in command for s in ("thermalservice", "battery", "policy*", "scaling_max_freq", "cpuinfo_max_freq", "meminfo"))
        poll = os.path.getsize("polls") - 1 if os.path.exists("polls") else -1
        open("polls", "a").write(".")
        hot = case == "hot" or case == "cools" and poll == 0 or case in ("heat", "twice") and poll == 1 or case == "twice" and poll == 3 or case == "warm" and os.path.exists("answers")
        if case == "row heat" and poll in (3, 5):
            hot = True
        if case != "no thermal" and not (case == "retry" and 1 <= poll <= 3):
            print("Thermal Status:", int(hot))
        print("  temperature:", 361 if case == "battery" or case == "cools" and poll == 1 else 360)
        low = case == "memory" or case == "row memory" and 2 <= poll <= 5 or case == "recovers" and poll == 0
        print("MemAvailable:", 1200000 if low else 2000000, "kB")
        if case != "no policies":
            print("policy: 150/150")
            cap = "120/200" if case == "cap" or case == "rises" and poll < 10 else "200/200"
            print("policy:", {2: "120/200", 3: "/", 4: "bad/bad"}.get(poll, cap) if case == "cools" else cap)
        if case == "unplug" and poll == 1:
            open("offline", "w").close()
    elif command.startswith("sha256sum") and ((case == "hash" and command.endswith("row.litertlm")) or
                                              (case == "libhash" and command.endswith("libtest.so"))):
        print("0" * 64)
    else:
        assert command.startswith(("mkdir ", "chmod ", "set -- ", "sha256sum ", "readlink "))
        assert ".." not in command.replace("./..?*", "")
        if "--model_path" in command:
            if case == "killed adb" and "--model_path=row.litertlm" in command:
                os.kill(os.getpid(), 9)
            assert "echo 1000 > /proc/self/oom_score_adj" in command and "sleep 0.5" in command
            if case in ("SIGINT", "SIGTERM"):
                import signal, time
                os.kill(os.getppid(), getattr(signal, case))
                time.sleep(3)
            if case == "oom write":
                command = command.replace("/proc/self/oom_score_adj", "/dev/null/denied")
            command = command.replace("sleep 0.5", "sleep 0.01")
            command = command.replace("/proc/meminfo", '"$FAKE_ANDROID/meminfo"')
            open("meminfo","w").write("MemAvailable: 1000000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n")
        if case.startswith("cut "):
            command = """
n=0
cut_here() { n=$((n+1)); if [ "$n" = %s ]; then exit 99; fi; }
kill() { command kill "$@" && cut_here; }
rm() { command rm "$@" && cut_here; }
rmdir() { command rmdir "$@" && cut_here; }
""" % int(case.split()[1]) + command
        # Only programs of this test count as programs of the phone, not those of another run on this machine.
        command = command.replace("'/(litert_lm_advanced_main", "'^" + os.getcwd() + "/(.*/)?(litert_lm_advanced_main")
        if command.startswith("readlink "):
            # The readlink of a phone passes over the programs of others. That of some Linux systems ends at the first one.
            words = "readlink /proc/[0-9]*/exe 2>/dev/null |"
            assert command.startswith(words)
            with open("running", "w") as running:
                for number in filter(str.isdigit, os.listdir("/proc")):
                    try:
                        print(os.readlink("/proc/" + number + "/exe"), file=running)
                    except OSError:
                        pass
            command = command.replace(words, "cat running |")
            open("asked", "a").write(".")
            if case == "busy later" and 2 <= os.path.getsize("asked") <= 4:
                print("busy", flush=True)
        command = "getprop() { echo " + serial + "; }\n" + command
        os.execl("/bin/sh", "sh", "-c", command.replace("/data/local/tmp/", os.getcwd() + "/"))
'''

ENGINE = r'''
import os, signal, sys, time
home = os.environ["FAKE_ANDROID"] + "/"
case = open(home + "case").read()
assert open("/proc/self/oom_score_adj").read().strip() == "1000"
assert os.getenv("LD_LIBRARY_PATH") == "." and os.path.isfile("libtest.so")
options = sys.argv[1:]
assert all(s in options for s in ("--backend=gpu", "--async=false", "--max_num_tokens=2048"))
name = next(s.split("=")[1] for s in options if s.startswith("--model_path="))
assert os.path.isfile(name)
for cache in ("gpu.bin", ".cache", name + ".cache"):
    open(cache, "x").close()
name = name.split(".")[0]
if "--benchmark" not in options:
    assert all(s in options for s in ("--input_prompt=What is the capital of France? Answer in one word.",
                                      "--max_output_tokens=64", "--sampler_top_k=1"))
    print(name, file=open(home + "answers", "a"))
    bad = case == "none" or case == "careful" and name != "careful" or case == "next" and name == "row"
    print("Rome" if bad else "PaRiS.")
    sys.exit()
assert all(s in options for s in ("--benchmark_prefill_tokens=256", "--benchmark_decode_tokens=64", "--num_iterations=1"))
print(name, file=open(home + "runs", "a"))
if name == "row":
    if case == "failed":
        sys.exit("error_on_invalid_sampled_token_id: false\nE123 old\nE456 failed to open the weights on PRIVATE-SERIAL\ntrailer")
    if case == "last":
        sys.exit("warning\nlast message PRIVATE-HARDWARE\n\n")
    if case == "kernel":
        print("Invalid ShaderModule in a kernel", file=sys.stderr)
    if case == "cpu":
        print("Falling back to CPU sampling", file=sys.stderr)
    if case in ("ram", "swap", "hangup"):
        print(os.getpid(), file=open(home + "pid", "w"))
        if case == "hangup":
            os.kill(os.getppid(), signal.SIGHUP)
        else:
            mem = "MemAvailable: %d kB\nSwapTotal: 1000 kB\nSwapFree: %d kB\n"
            open(home + "next", "w").write(mem % ((999999, 50) if case == "ram" else (1499999, 49)))
            os.replace(home + "next", home + "meminfo")
        time.sleep(3)
        open(home + "survived", "w").close()
log = open(home + "sample").read().replace("27.00", {"careful":"27.00", "row":"44.00"}.get(name, "35.00"))
if case == "count":
    log = log.replace("64 tokens", "63 tokens")
print(log * (2 if case == "blocks" else 1), file=sys.stderr)
'''

SAMPLE = """I0000 00:00:1798590027.807259   24356 litert_lm_lib.cc:582] BenchmarkInfo:
  Init Phases (7):
    - Init Total: 4510.00 ms
  Prefill Turns (Total 1 turns):
    Prefill Turn 1: Processed 256 tokens in 0.400000000s duration.
      Prefill Speed: 640.00 tokens/sec.
--------------------------------------------------
  Decode Turns (Total 1 turns):
    Decode Turn 1: Processed 64 tokens in 2.370000000s duration.
      Decode Speed: 27.00 tokens/sec.
--------------------------------------------------
"""


class PhoneTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, FAKE_ANDROID=str(self.home)))
        self.program = self.home / "program with spaces"
        self.program.mkdir()
        (self.program / phone.PROGRAM).write_text(f"#!{sys.executable} -S\n" + ENGINE)
        (self.program / "libtest.so").write_bytes(b"lib")
        self.adb = self.home / "fake adb"
        self.adb.write_text(f"#!{sys.executable} -S\n" + ADB)
        self.adb.chmod(0o700)
        (self.home / "sample").write_text(SAMPLE)
        self.saved = self.home / "models; echo bad"
        self.saved.mkdir()
        self.new = self.home / "new.litertlm"
        self.out = self.home / "new.json"
        self.journal = Path(str(self.new) + ".work") / "steps.json"
        self.parser = argparse.ArgumentParser()
        arguments.add_choose_command(self.parser.add_subparsers())
        self.options = ["choose", "--from-folder", str(self.saved), str(self.new), "--json", str(self.out)]
        self.extra = ["--phone", "PRIVATE-SERIAL", "--phone-program", str(self.program), "--adb", str(self.adb)]
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))
        self.probe = self.enterContext(patch("fast.check_opens.check_opens", side_effect=AssertionError))
        self.now = 0
        self.enterContext(patch.object(phone, "monotonic", lambda: self.now))
        self.enterContext(patch.object(phone, "sleep", self.advance))
        self.enterContext(patch("os.fsync"))
        self.forms("row")

    def advance(self, seconds):
        self.now += seconds * (50 if seconds == 5 and self.case in ("hot", "memory", "row memory", "battery") else 1)

    def forms(self, *names, gpu="NVIDIA A100", kind="minicpm5"):
        rows = []
        sets = dict(copies=dict(questions=57, right=57, cut=0, broken=0))
        for name in ("careful", *names):
            file = self.saved / (name + ".litertlm")
            if kind == "damaged":
                file.write_bytes(b"damaged")
            else:
                notes = self.home / "notes.pbtext"
                notes.write_text(f'llm_model_type {{ {kind} {{}} }}' if kind else "max_num_tokens: 2048")
                builder = litertlm_builder.LitertLmFileBuilder()
                builder.add_llm_metadata(str(notes))
                with file.open("wb") as stream:
                    builder.build(stream)
            row = dict(form=name, file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest(), bytes=file.stat().st_size, reason="checked")
            if name != "careful":
                row.update(text="CLEAR", text_history=["CLEAR"], questions="CLEAR", questions_history=["CLEAR"],
                           sets=sets, reference_sets=sets, gpu={"name": gpu} if gpu is not None else None, day=None)
            rows.append(row)
        manifest = dict(format=1, files=rows, model="empty", revision=None, first=None, think=False, tool="test", runtime="0.21.0")
        (self.saved / "forms.json").write_text(json.dumps(manifest))

    def lines(self, name="runs"):
        path = self.home / name
        return path.read_text().splitlines() if path.exists() else []

    def linux(self):
        if not Path("/proc/self/stat").exists():
            self.skipTest("the stand-in phone needs the /proc of Linux")

    def choose(self, case="", local=False):
        if not local:
            self.linux()
        self.case = case
        (self.home / "case").write_text(case)
        a = self.parser.parse_args(self.options + ([] if local else self.extra))
        with patch.object(phone.subprocess, "run", wraps=subprocess.run) as run:
            try:
                self.assertEqual(a.run(a), 0)
            finally:
                for call in run.call_args_list:
                    self.assertEqual(call.kwargs["stdin"], subprocess.DEVNULL)
                    self.assertGreater(call.kwargs["timeout"], 0)
                    if "--benchmark" in call.args[0][-1]:
                        self.assertEqual(call.kwargs["timeout"], 600)
                if case not in ("unplug", "other") and not (self.home / "offline").exists():
                    self.assertFalse(list(self.home.glob("fast-*")))
                for path in (self.journal, self.out):
                    if path.exists():
                        self.assertNotIn("PRIVATE-", path.read_text())
                self.assertNotIn("PRIVATE-", self.stdout.getvalue() + self.stderr.getvalue())
        self.assertFalse(self.journal.parent.exists())
        return json.loads(self.out.read_text())

    def test_choice_and_cooling(self):
        self.forms("fit", "row")
        result = self.choose("cools")
        self.assertEqual(result["selected"], "row")
        self.assertEqual(self.lines(), ["careful", "fit"] * 3 + ["careful", "row"] * 3)
        self.assertRegex(self.stdout.getvalue(), r"\* row .*44.0 .*answers counted on NVIDIA A100")
        self.assertEqual(result["files"][2]["launches"]["new"][0], dict(reply=44, prompt=640, reply_tokens=64, prompt_tokens=256))
        info = result["phone"]
        self.assertEqual(info["program_sha256"], hashlib.sha256((self.program / phone.PROGRAM).read_bytes()).hexdigest())
        self.assertTrue(all(info[k] == "test" for k in phone.PROPERTIES))
        self.assertEqual([x["waited_seconds"] for x in info["launches"]], [55] + [30] * 12)
        for launch in info["launches"]:
            for key in ("before", "after"):
                self.assertEqual(launch[key], dict(thermal_status=0, battery_tenths_c=360, mem_available_kb=2000000, cpu_limits=[[150, 150], [200, 200]], full_frequency=True))

    def test_never_ready(self):
        with self.assertRaisesRegex(Unusable, "15 minutes.*thermal status was 1"):
            self.choose("hot")
        self.assertFalse(self.lines())

    def test_retry_heat(self):
        self.forms()
        launches = self.choose("heat")["phone"]["launches"]
        self.assertEqual([x["after"]["thermal_status"] for x in launches], [1, 0, 0])
        self.assertEqual([x["done"] for x in launches], [False, True, True])
        self.assertEqual(self.lines(), ["careful"] * 2)

    def test_heat_twice(self):
        with self.assertRaisesRegex(Unusable, "heated up again"):
            self.choose("twice")
        self.assertEqual(self.lines(), ["careful"] * 2)

    def test_reconnect(self):
        with self.assertRaisesRegex(Unusable, "adb"):
            self.choose("unplug")
        data = json.loads(self.journal.read_text())
        self.assertEqual(data["steps"][0]["phone"]["reply"], 27)
        self.assertTrue(data["steps"][0]["done"])
        self.assertIn(data["phone_folder"][0], self.stderr.getvalue())
        (self.home / "offline").unlink()
        result = self.choose()
        self.assertEqual(self.lines(), ["careful", "row"] * 3)
        self.assertEqual(len(result["phone"]["launches"]), 7)

    def identity(self):
        salt = "a" * 32
        return [salt, hashlib.sha256((salt + "PRIVATE-HARDWARE").encode()).hexdigest()]

    def test_cleanup_needs_full_name_and_owner(self):
        a = SimpleNamespace(cpu=False, adb=str(self.adb), phone="PRIVATE-SERIAL")
        pending = ["/data/local/tmp/fast-a0123456789b", "0" * 32]
        trial = phone.Phone(a, SimpleNamespace(data={"phone_folder": pending, "phone_id": self.identity()}))
        (self.home / "case").write_text("")
        foreign = self.home / "fast-a0123456789b"
        foreign.mkdir()
        (foreign / "other").touch()
        with self.assertRaises(Unusable):
            trial.remove()
        self.assertTrue((foreign / "other").exists())
        pending[0] += "/.."
        with patch.object(trial, "shell", side_effect=AssertionError), self.assertRaises(Unusable):
            trial.remove()

    def test_missing_readings(self):
        for line in ("", "policy: /", "policy: bad/bad", "policy: 0/0", "policy: 1/1\npolicy: 2/"):
            self.assertFalse(phone.readings(line)["full_frequency"])
        self.assertIsNone(phone.readings("  temperature: ?")["battery_tenths_c"])
        self.assertIsNone(phone.readings("Thermal Status: ?")["thermal_status"])

    def test_killed_adb_resumes_the_candidate(self):
        with self.assertRaises(KeyboardInterrupt):
            self.choose("killed adb")
        self.assertFalse(self.new.exists() or self.out.exists())
        self.assertEqual(self.choose()["selected"], "row")
        self.assertEqual(self.lines(), ["careful", "row"] * 3)

    def test_signals(self):
        self.linux()
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(sig, interrupted._stop)
            try:
                with self.subTest(sig=sig), self.assertRaises(SystemExit) as stopped:
                    self.choose(sig.name)
                self.assertEqual(stopped.exception.code, 128 + sig)
            finally:
                signal.signal(sig, previous)
                interrupted._signal = None

    def test_preflight(self):
        for case, reason in (("space", "8 GiB"), ("x86", "arm64"), ("offline", "device"), ("hash", "SHA-256"), ("memory", "MemAvailable was 1200000.*1.5 GB")):
            with self.subTest(case=case), self.assertRaisesRegex(Unusable, reason):
                self.choose(case)
            if case in ("space", "x86", "offline"):
                self.assertFalse(self.lines("copies"))
        self.assertFalse(self.lines())

    def test_bad_block(self):
        self.linux()
        for case, why in (("blocks", "one BenchmarkInfo"), ("count", "64 reply")):
            with self.subTest(case=case), self.assertRaisesRegex(Unusable, why):
                self.choose(case)
        self.assertEqual(json.loads(self.journal.read_text())["steps"][-1]["phone"]["reply_tokens"], 63)

    def test_open_error(self):
        result = self.choose("failed")
        self.assertEqual(result["selected"], "careful")
        self.assertIn("failed to open the weights", result["files"][1]["reason"])

    def test_named_apple(self):
        self.forms("row", "down", "fit", gpu="Apple M4 Max")
        result = self.choose()
        self.assertEqual(result["selected"], "fit")
        for r in result["files"][1:3]:
            self.assertIn("--for-another-gpu", r["reason"])
            self.assertNotIn(r["file"], self.lines("copies"))

    def test_model_type(self):
        for kind, gpu, refuse in (("minicpm5", None, True), ("minicpm5", "", True), ("qwen3", "unknown", True),
                                  ("damaged", "Apple", True), ("damaged", "NVIDIA", False), ("generic_model", "Apple", False),
                                  (None, "Apple", False), ("qwen3", "AMD Radeon", False)):
            self.forms("down", gpu=gpu, kind=kind)
            with self.subTest(kind=kind, gpu=gpu):
                row = json.loads((self.saved / "forms.json").read_text())["files"][1]
                self.assertEqual(phone.needs_recount(self.saved / row["file"], row), refuse)

    def test_options(self):
        for options in (self.options + self.extra[:2], self.options + self.extra[2:], self.options[:1] + self.options[2:] + self.extra):
            with self.subTest(options=options), self.assertRaisesRegex(Unusable, "--phone-program"):
                a = self.parser.parse_args(options)
                a.run(a)

    def cleanup_trial(self):
        a = SimpleNamespace(cpu=False, adb=str(self.adb), phone="PRIVATE-SERIAL")
        pending = ["/data/local/tmp/fast-a0123456789b", "0" * 32]
        work = SimpleNamespace(data={"phone_folder": pending, "phone_id": self.identity()}, save=lambda: None)
        return phone.Phone(a, work), self.home / Path(pending[0]).name, ".owner-" + pending[1]

    def sleeper(self, path):
        """A program that waits. Some systems have one program for sleep, ls and the rest, which goes by its name: a copy of dash runs under any."""
        dash = Path("/bin/dash").exists()
        shutil.copy("/bin/dash" if dash else "/bin/sleep", path)
        process = subprocess.Popen([path, "-c", "read line"] if dash else [path, "3600"], stdin=subprocess.PIPE)
        self.addCleanup(process.stdin.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def test_cut_removal(self):
        self.linux()
        foreign = self.sleeper(self.home / phone.PROGRAM)
        for cut in range(1, 8):
            with self.subTest(cut=cut):
                trial, folder, marker = self.cleanup_trial()
                folder.mkdir()
                (folder / marker).touch()
                (folder / "cache").mkdir()
                (folder / "cache" / "data").touch()
                (folder / ".hidden").touch()
                (folder / "..link").symlink_to(self.saved, target_is_directory=True)
                engine = self.sleeper(folder / phone.PROGRAM)
                # kill, four entries, owner, rmdir
                (self.home / "case").write_text(f"cut {cut}")
                with self.assertRaises(Unusable):
                    trial.remove()
                self.assertEqual(engine.wait(timeout=30), -signal.SIGKILL)
                self.assertEqual((folder / marker).exists(), cut < 6)
                if cut == 6:
                    self.assertFalse(list(folder.iterdir()))
                (self.home / "case").write_text("")
                trial.remove()
                self.assertFalse(folder.exists())
                self.assertTrue((self.saved / "forms.json").is_file())
                self.assertIsNone(foreign.poll())

    def test_deleted_engine_and_empty_folder(self):
        self.linux()
        (self.home / "case").write_text("")
        trial, folder, marker = self.cleanup_trial()
        folder.mkdir()
        (folder / marker).touch()
        engine = self.sleeper(folder / phone.PROGRAM)
        (folder / phone.PROGRAM).unlink()
        trial.remove()
        self.assertEqual(engine.wait(timeout=30), -signal.SIGKILL)
        trial, folder, _ = self.cleanup_trial()
        folder.mkdir()
        trial.remove()
        self.assertFalse(folder.exists())

    def test_foreign_owner_and_link(self):
        trial, folder, marker = self.cleanup_trial()
        (self.home / "case").write_text("")
        (self.saved / marker).touch()
        folder.symlink_to(self.saved)
        with self.assertRaises(Unusable):
            trial.remove()
        folder.unlink()
        folder.mkdir()
        other = folder / (".owner-" + "1" * 32)
        other.touch()
        for both in (False, True):
            if both:
                (folder / marker).touch()
            with self.assertRaises(Unusable):
                trial.remove()
            self.assertTrue(other.exists())
        self.assertTrue((self.saved / marker).exists())

    def test_second_interrupt(self):
        trial, folder, marker = self.cleanup_trial()
        with patch.object(trial, "shell", side_effect=KeyboardInterrupt) as call, self.assertRaises(KeyboardInterrupt):
            trial.remove()
        self.assertEqual(call.call_args.kwargs["timeout"], 120)
        self.assertIn(folder.name, self.stderr.getvalue())
        self.assertIn("-s SERIAL shell", self.stderr.getvalue())
        self.assertNotIn("PRIVATE-", self.stderr.getvalue())
        folder.mkdir()
        (folder / marker).touch()
        command = shlex.split(self.stderr.getvalue().split("\n", 1)[1])
        command[2] = "PRIVATE-SERIAL"
        for case in ("other", ""):
            (self.home / "case").write_text(case)
            result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=5)
            self.assertEqual(result.returncode == 0, not case)
            self.assertEqual(folder.exists(), bool(case))

    def unplug(self):
        with self.assertRaisesRegex(Unusable, "check the phone connection"):
            self.choose("unplug")
        (self.home / "offline").unlink()
        return json.loads(self.journal.read_text())

    def test_other_phone(self):
        data = self.unplug()
        salt, digest = data["phone_id"]
        self.assertEqual(digest, hashlib.sha256((salt + "PRIVATE-HARDWARE").encode()).hexdigest())
        folder = self.home / Path(data["phone_folder"][0]).name
        for pending in (True, False):
            with self.subTest(pending=pending):
                if not pending:
                    with self.assertRaisesRegex(Unusable, "8 GiB"):
                        self.choose("space")
                saved = self.journal.read_bytes()
                with self.assertRaisesRegex(Unusable, "original phone"):
                    self.choose("other")
                self.assertEqual(self.journal.read_bytes(), saved)
                self.assertEqual(folder.exists(), pending)
                self.assertEqual(self.lines(), ["careful"])
        result = self.choose()
        self.assertNotIn(salt, self.out.read_text())
        self.assertNotIn(digest, self.out.read_text())
        self.assertEqual(result["selected"], "row")

    def test_cleanup_before_manifest(self):
        data = self.unplug()
        self.saved.rename(self.home / "moved")
        (self.home / "offline").touch()
        with self.assertRaisesRegex(Unusable, data["phone_folder"][0]):
            self.choose()
        (self.home / "offline").unlink()
        with self.assertRaisesRegex(Unusable, "does not exist"):
            self.choose()
        self.assertFalse((self.home / Path(data["phone_folder"][0]).name).exists())
        self.assertNotIn("phone_folder", json.loads(self.journal.read_text()))

    def test_watchdog(self):
        for case in ("ram", "swap", "hangup"):
            with self.subTest(case=case):
                result = self.choose(case)
                self.assertEqual(result["selected"], "careful")
                if case != "hangup":
                    self.assertEqual(result["files"][1]["reason"], "the phone ran low on memory")
                pid = int((self.home / "pid").read_text())
                self.assertFalse(Path(f"/proc/{pid}/exe").is_symlink())
                self.assertFalse((self.home / "survived").exists())
                self.new.unlink()
                self.out.unlink()

    def test_oom_write_required(self):
        with self.assertRaisesRegex(Unusable, "oom_score_adj|denied"):
            self.choose("oom write")
        self.assertFalse(self.lines())

    def test_adb_failure(self):
        with self.assertRaisesRegex(Unusable, r"^\[phone\]: No space left on device"):
            self.choose("full")

    def test_launch_reasons(self):
        for case, reason in (("failed", "E456 failed to open the weights on [phone] (exit 1)"),
                             ("last", "last message [phone] (exit 1)"),
                             ("kernel", "Invalid ShaderModule"), ("cpu", "Falling back to CPU sampling")):
            with self.subTest(case=case):
                result = self.choose(case)
                self.assertEqual(result["selected"], "careful")
                self.assertIn(reason, result["files"][1]["reason"])
                self.new.unlink()
                self.out.unlink()

    def test_part_of_a_word_is_no_answer(self):
        trial = phone.Phone(SimpleNamespace(cpu=False), None)
        trial.enter = ""
        trial.read = lambda: dict(thermal_status=0, battery_tenths_c=360, mem_available_kb=2000000, cpu_limits=[[1, 1]], full_frequency=True)
        with patch.object(trial, "shell", return_value="In comparison, London."), self.assertRaises(phone.Failed):
            trial.launch("row", {}, True)
        with patch.object(trial, "shell", return_value="It is Paris."):
            trial.launch("row", {}, True)

    def test_next_answer(self):
        self.forms("row", "fit")
        result = self.choose("next")
        self.assertEqual(self.lines("answers"), ["row", "fit"])
        self.assertEqual(self.lines("copies")[-3:], ["fit.litertlm", "row.litertlm", "fit.litertlm"])
        self.assertEqual(result["selected"], "fit")
        self.assertIn("Paris", result["files"][1]["reason"])
        self.assertEqual(result["phone"]["answer"], "PaRiS.")
        self.assertEqual(result["phone"]["launches"][-2]["answer"], "Rome")

    def test_warm_answer(self):
        self.assertEqual(self.choose("warm")["selected"], "row")
        self.assertEqual(self.lines("answers"), ["row"])

    def test_clock_rises(self):
        self.forms()
        info = self.choose("rises")["phone"]
        self.assertEqual(info["cpu_top"], [150, 120])
        self.assertEqual(self.lines(), ["careful"])

    def test_busy_later(self):
        self.forms()
        self.assertGreater(self.choose("busy later")["phone"]["launches"][0]["waited_seconds"], 40)

    def test_answer_careful(self):
        with self.assertRaisesRegex(Unusable, "careful.*Paris but was 'Rome'"):
            self.choose("none")
        self.assertRegex(self.stdout.getvalue(), r"row .*refused, .*Rome")
        self.assertIn(f"still in {self.saved}", self.stdout.getvalue())
        self.assertFalse(self.new.exists() or self.out.exists())
        self.assertEqual(self.choose("careful")["selected"], "careful")
        self.assertEqual(self.lines("answers"), ["row", "careful"] * 2)

    def test_readings_before_copy(self):
        for case, name in (("no thermal", "thermal status"), ("no policies", "CPU frequency")):
            with self.assertRaisesRegex(Unusable, name):
                self.choose(case)
        self.assertFalse(self.lines("copies"))
        with self.assertRaisesRegex(Unusable, "battery temperature was 36.1"):
            self.choose("battery")

    def test_cpu_top(self):
        self.forms()
        info = self.choose("cap")["phone"]
        self.assertEqual(info["cpu_top"], [150, 120])
        self.assertEqual([x["waited_seconds"] for x in info["launches"]], [60, 30])

    def test_retry_reading(self):
        self.forms()
        info = self.choose("retry")["phone"]
        self.assertEqual(len(info["launches"]), 2)
        self.assertEqual(self.now, 66)
        self.assertEqual(self.lines(), ["careful"])

    def test_memory_recovers(self):
        self.forms()
        self.assertEqual(self.choose("recovers")["phone"]["launches"][0]["waited_seconds"], 35)

    def test_candidate_only(self):
        for case, reason in (("row heat", "heated up again"), ("row memory", "MemAvailable")):
            with self.subTest(case=case):
                (self.home / "polls").write_text("")
                result = self.choose(case)
                self.assertEqual(result["selected"], "careful")
                self.assertIn(reason, result["files"][1]["reason"])
                self.new.unlink()
                self.out.unlink()

    def test_plan_and_steps(self):
        with patch.object(phone.progress, "step") as steps:
            self.choose()
        self.assertRegex(self.stdout.getvalue(), r"6 timing launches \(0 saved\) and one answer, 2 model copies .* GB.*at least 3\.5 minutes")
        steps.assert_any_call("copying row.litertlm to the phone")
        steps.assert_any_call("waiting for the phone to cool")

    def test_reserved_library(self):
        (self.program / ".owner-extra.so").write_bytes(b"lib")
        with self.assertRaisesRegex(Unusable, "owner"):
            self.choose()
        self.assertFalse(self.lines("copies"))

    def test_hot_or_throttled_after_timing(self):
        trial = phone.Phone(SimpleNamespace(cpu=False), None)
        trial.enter = ""
        for thermal, temperature, limit, counts in ((1, 360, 200, False), (0, 360, 100, False), (0, 405, 200, True)):
            after = phone.readings(f"Thermal Status: {thermal}\n  temperature: {temperature}\nMemAvailable: 2000000 kB\npolicy: {limit}/200")
            with patch.object(trial, "shell", return_value=SAMPLE), patch.object(trial, "read", return_value=after):
                self.assertEqual(trial.launch("row", {}, False) is not None, counts)

    def test_libraries(self):
        extra = self.program / "extra.so"
        extra.write_bytes(b"first")
        with self.assertRaisesRegex(Unusable, "SHA-256 of libtest.so"):
            self.choose("libhash")
        self.assertFalse(self.lines())
        extra.write_bytes(b"changed")
        with self.assertRaisesRegex(Unusable, "libraries"):
            self.choose()
        extra.write_bytes(b"first")
        result = self.choose()
        self.assertEqual(result["phone"]["libraries"], {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                        for p in self.program.glob("*.so")})

    def test_busy(self):
        for name in (phone.PROGRAM, "litert_lm_main"):
            other = self.sleeper(self.home / name)
            with self.assertRaisesRegex(Unusable, "Another LiteRT-LM"):
                self.choose()
            self.assertFalse(self.lines("copies"))
            self.assertIsNone(other.poll())
            other.terminate()
            other.wait()

    def test_phone_instructions(self):
        doc = (Path(phone.__file__).parent.parent / "CHOOSE.md").read_text()
        section = doc.split("**To time the files on an arm64 Android phone**")[1].split("## Reply attention")[0]
        self.assertLessEqual(len(section.strip().splitlines()), 18)
        for word in ("build-and-run.md", "//runtime/engine:litert_lm_advanced_main", "--config=android_arm64",
                     "the .so files of `prebuilt/android_arm64`", "USB debugging", "same phone", "/data/local/tmp/fast-"):
            self.assertIn(word, section)

    def test_local(self):
        self.forms()
        self.probe.side_effect = None
        self.probe.return_value.passed = True
        self.probe.return_value.details = {"adapter": {"name": "GPU"}}
        with patch.object(choosing.Timing, "timing", return_value=dict(reply=20, prompt=100, reply_tokens=64, prompt_tokens=256)):
            result = self.choose(local=True)
        self.probe.assert_called_once_with(None, self.saved / "careful.litertlm", asked=True)
        self.assertNotIn("phone", result)
        self.assertNotIn("phone", self.stdout.getvalue().replace(str(self.new), "NEW"))
