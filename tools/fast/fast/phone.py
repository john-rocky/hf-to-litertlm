"""Time checked forms on a connected Android GPU, one cold launch at a time."""
import hashlib
import json
import math
import re
import secrets
import shlex
import struct
import subprocess
import sys
from contextlib import contextmanager
from time import monotonic, sleep

from . import choosing, progress, report
from .check_answers import broken_kernel
from .check_stopped import software_adapter
from .container import Container
from .errors import Unusable

PROGRAM = "litert_lm_advanced_main"
MODELS = {name: name + ".litertlm" for name in ("careful", *choosing.SCALES)}
PROPERTIES = ("ro.product.model", "ro.soc.model", "ro.build.version.release")
ROOT = "/data/local/tmp"
FOLDER = re.compile(r"/data/local/tmp/fast-[0-9a-f]{12}")
# An unmatched policy glob produces two empty readings, never a pass.
READINGS = """
timeout 10 dumpsys thermalservice
timeout 10 dumpsys battery
cat /proc/meminfo
for p in /sys/devices/system/cpu/cpufreq/policy*; do
    echo "policy: $(cat "$p/scaling_max_freq")/$(cat "$p/cpuinfo_max_freq")"
done
"""
# Every other file was made by the preceding launch.
COLD = f"find . -type f ! -name {PROGRAM} ! -name '*.so' ! -name '*.litertlm' ! -name '.owner-*' -delete"


# The recovery command must also check the device when run by hand.
GUARD = """
serial=$(getprop ro.serialno) && [ -n "$serial" ] || exit 1
sum=$(printf '%s%s' "$1" "$serial" | sha256sum) || exit 1
[ "${sum%% *}" = "$2" ] || { echo "Reconnect the original phone for $3." >&2; exit 1; }
"""
REMOVE = GUARD + """
dir=$3
owner=.owner-$4
[ ! -L "$dir" ] || exit 1
[ -e "$dir" ] || exit 0
cd "$dir" || exit 1
if [ ! -f "$owner" ] || [ -L "$owner" ]; then
    rmdir "$dir"
    exit $?
fi
for f in .owner-*; do [ "$f" = "$owner" ] || exit 1; done
# One ls for every program: a readlink for each of 700 takes half a minute on a Pixel 8a.
seen=$(ls -l /proc/[0-9]*/exe 2>/dev/null)
set -f
IFS='
'
for line in $seen; do
    exe=${line#* -> }
    case "$exe" in
        "$dir/litert_lm_advanced_main"|"$dir/litert_lm_advanced_main (deleted)")
            link=${line%% -> *}
            link=/proc/${link##*/proc/}
            pid=${link%/exe}
            [ "$(readlink "$link" 2>/dev/null)" = "$exe" ] || continue
            kill -KILL "${pid##*/}" || [ ! -L "$link" ] || exit 1
            while [ "$(readlink "$link" 2>/dev/null)" = "$exe" ]; do sleep 0.1; done ;;
    esac
done
set +f
unset IFS
for f in ./* ./.[!.]* ./..?*; do
    [ "$f" = "./$owner" ] || rm -rf "$f" || exit 1
done
rm -f "$owner" && rmdir "$dir"
"""
BUSY = r"readlink /proc/[0-9]*/exe 2>/dev/null | grep -qE '/(litert_lm_advanced_main|litert_lm_main)( \(deleted\))?$' && echo busy; true"

# The foreground adb shell watches its own direct child. No separate timer or
# background watchdog can outlive it. Check parentage before signalling a PID.
RUN = """
child() {
    read -r stat 2>/dev/null < "/proc/$pid/stat" || return 1
    set -- ${stat##*) }
    [ "$2" = "$$" ] && [ "$1" != Z ]
}
stop() {
    if child; then
        kill -KILL "$pid"
        wait "$pid" 2>/dev/null
    fi
}
read -r start rest < /proc/uptime || exit 1
stopped=no
trap 'stopped=yes' HUP INT TERM PIPE
(
    echo 1000 > /proc/self/oom_score_adj || exit 1
    export LD_LIBRARY_PATH=.
    exec ./litert_lm_advanced_main "$@"
) &
pid=$!
trap 'stop' EXIT
trap 'exit 1' HUP INT TERM PIPE
[ "$stopped" = no ] || exit 1
while child; do
    available= total= free=
    while read -r key value unit; do
        case "$key" in
            MemAvailable:) available=$value ;;
            SwapTotal:) total=$value ;;
            SwapFree:) free=$value ;;
        esac
    done < /proc/meminfo
    if [ -z "$available" ] || [ -z "$total" ] || { [ "$total" != 0 ] && [ -z "$free" ]; }; then
        echo "Cannot read the phone's memory." >&2
        exit 1
    fi
    if [ "$available" -lt 1000000 ] || { [ "$available" -lt 1500000 ] && [ "$total" -gt 0 ] && [ "$((free * 20))" -lt "$total" ]; }; then
        echo "the phone ran low on memory" >&2
        exit 1
    fi
    read -r now rest < /proc/uptime || exit 1
    if [ "$((${now%.*} - ${start%.*}))" -ge 600 ]; then
        echo "The phone did not finish in ten minutes." >&2
        exit 1
    fi
    sleep 0.5
done
trap - EXIT
wait "$pid"
"""
QUESTION = '--input_prompt="What is the capital of France? Answer in one word." --max_output_tokens=64 --sampler_top_k=1'
BENCHMARK = (f"--benchmark --benchmark_prefill_tokens={choosing.PROMPT} --benchmark_decode_tokens={choosing.REPLY} "
             "--num_iterations=1")


class Failed(Unusable):
    """The benchmark failed, as distinct from losing contact with the phone."""


def rates(log):
    if log.count("BenchmarkInfo:") != 1:
        raise Failed("The phone must print exactly one BenchmarkInfo block.")
    block = log.split("BenchmarkInfo:")[1]
    result = {}
    for label, key in (("Prefill", "prompt"), ("Decode", "reply")):
        counts = re.findall(rf"^\s*{label} Turn (\d+): Processed (\d+) tokens\b", block, re.M)
        speeds = re.findall(rf"^\s*{label} Speed: (\d+(?:\.\d+)?) tokens/sec\.?\s*$", block, re.M)
        if len(counts) != 1 or counts[0][0] != "1":
            raise Failed(f"The phone did not give one {key} token count.")
        if len(speeds) != 1 or not 0 < float(speeds[0]) < math.inf:
            raise Failed(f"The phone did not give one usable {key} rate.")
        result[key] = float(speeds[0])
        result[key + "_tokens"] = int(counts[0][1])
    return result


def needs_recount(path, row):
    if row["form"] not in ("row", "down"):
        return False
    gpu = (row["gpu"] or {}).get("name", "").strip()
    if gpu and not re.search(r"apple|\b(unknown|unnamed|unidentified)\b|^M\d+\b|^(none|null|n/a|\?|-)$", gpu, re.I):
        return False
    try:
        return report.model_type(Container(path)) not in (None, "generic_model")
    except (Unusable, OSError, ValueError, IndexError, TypeError, struct.error):
        return True


class LowMemory(Failed):
    """Do not try the same file again after a memory stop."""


def readings(text, top=None):
    def number(pattern):
        found = re.search(pattern, text, re.M)
        return int(found[1]) if found else None

    thermal = number(r"\bThermal Status: (\d+)[ \t]*$")
    battery = number(r"^  temperature: (-?\d+)[ \t]*$")
    memory = number(r"^MemAvailable:[ \t]*(\d+) kB[ \t]*$")
    policies = re.findall(r"^policy: (.*)$", text, re.M)
    valid = policies and all(re.fullmatch(r"[1-9]\d*/[1-9]\d*", pair) for pair in policies)
    limits = [list(map(int, pair.split("/"))) for pair in policies] if valid else []
    top = top or [b for a, b in limits]  # a clock above the learned one is ready too
    full = bool(limits) and len(top) == len(limits) and all(a >= t for (a, b), t in zip(limits, top))
    return dict(thermal_status=thermal, battery_tenths_c=battery, mem_available_kb=memory, cpu_limits=limits, full_frequency=full)


def missing(state):
    for key, name in (("thermal_status", "thermal status"), ("battery_tenths_c", "battery temperature"),
                      ("mem_available_kb", "MemAvailable"), ("cpu_limits", "CPU frequency policies")):
        if state[key] is None or state[key] == []:
            return name


class Phone(choosing.Timing):
    serial = None

    def redact(self, text):
        if self.serial:
            text = text.replace(self.serial, "[phone]")
        return text.replace(self.a.phone, "[phone]")

    def adb(self, *args, timeout=30, launch=False):
        command = [getattr(self.a, "adb", "adb"), "-s", self.a.phone, *args]
        try:
            result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout,
                                    text=True, errors="replace")
        except subprocess.TimeoutExpired:
            if launch:
                raise Failed("The phone did not finish in ten minutes.") from None
            if args == ("shell", READINGS):
                return ""
            raise Unusable("The phone did not answer adb in time.") from None
        except OSError:
            raise Unusable("Could not run adb, so check --adb and repeat the command.") from None
        log = result.stderr.rstrip()
        code = result.returncode
        if code < 0:  # the local adb process was killed
            raise KeyboardInterrupt
        if launch and not re.search(r"^(adb:|error: (device|closed|no devices))", log, re.M):
            fault = broken_kernel(log)
            if "the phone ran low on memory" in log:
                raise LowMemory("the phone ran low on memory")
            if "Falling back to CPU sampling" in log:
                raise Failed("Falling back to CPU sampling")
            if code or launch == "benchmark" and "BenchmarkInfo:" not in log and not fault:
                lines = (log or result.stdout).rstrip().splitlines()
                line = next((s for s in reversed(lines) if re.match(r"^E\d", s)), lines[-1] if lines else "No output")
                raise Failed(f"{self.redact(line)} (exit {code})")
            if fault:
                raise Failed(self.redact(fault))
            if software_adapter(log):
                raise Failed("The phone ran the program on a software driver.")
            return log if launch == "benchmark" else self.redact(result.stdout.strip())
        if code or launch:
            line = self.redact((log or result.stdout.strip() or f"adb exited with code {code}").splitlines()[-1])
            if re.search(r"no devices|device.*(offline|disconnected|not found|gone)|closed|connection reset", line, re.I):
                raise Unusable(f"Please check the phone connection because adb failed ({line}).")
            raise Unusable(line)
        return result.stdout.strip()

    def shell(self, command, **options):
        return self.adb("shell", command, **options)

    def resume(self):
        data = self.work.data
        pending = data.get("phone_folder")
        if not pending and "phone" not in data and "phone_id" not in data:
            return
        try:
            if "phone_id" not in data:
                raise Unusable("The record cannot identify the original phone.")
            self.identify()
        except Unusable as why:
            if pending:
                raise Unusable(f"{str(why).rstrip('.')} before removing {pending[0]}.") from None
            raise
        if pending:
            self.remove()

    def identify(self):
        data = self.work.data
        self.serial = self.shell("getprop ro.serialno")
        if not self.serial or self.serial.lower() == "unknown":
            raise Unusable("The phone did not give ro.serialno, so it cannot be identified.")
        salt = data["phone_id"][0] if "phone_id" in data else secrets.token_hex(16)
        digest = hashlib.sha256((salt + self.serial).encode()).hexdigest()
        if data.setdefault("phone_id", [salt, digest]) != [salt, digest]:
            raise Unusable("Reconnect the original phone to continue this run.")

    def guard(self):
        folder, owner = self.work.data["phone_folder"]
        salt, digest = self.work.data.get("phone_id", ("", ""))
        if not (FOLDER.fullmatch(folder) and re.fullmatch("[0-9a-f]{32}", owner)
                and re.fullmatch("[0-9a-f]{32}", salt) and re.fullmatch("[0-9a-f]{64}", digest)):
            raise Unusable("The record does not name a temporary phone folder, so nothing was removed.")
        return f"set -- {salt} {digest} {folder} {owner}\n"

    def remove(self):
        command = self.guard() + REMOVE
        try:
            self.shell(command, timeout=120)
            del self.work.data["phone_folder"]
            self.work.save()
        except BaseException:
            line = shlex.join([getattr(self.a, "adb", "adb"), "-s", "SERIAL", "shell", command])
            print(f"When the phone is back, replace SERIAL in this command and run it.\n{line}", file=sys.stderr)
            raise

    @contextmanager
    def connected(self, folder, rows):
        data = self.work.data
        if self.adb("get-state") != "device":
            raise Unusable("Connect and authorize the phone so that adb lists it as device.")
        if self.shell("getprop ro.product.cpu.abi") != "arm64-v8a":
            raise Unusable("Give an arm64 Android phone.")
        if not self.serial:
            self.identify()
        info = {name: self.redact(self.shell("getprop " + name)) for name in PROPERTIES}
        program = self.a.phone_program.absolute() / PROGRAM
        if not program.is_file():
            raise Unusable(f"Give --phone-program a folder holding {PROGRAM} and its shared libraries.")
        files = [program, *sorted(program.parent.glob("*.so"))]
        if any(p.name.startswith(".owner-") for p in files):
            raise Unusable("Phone library names must not start with .owner-.")
        if any(not p.is_file() or not re.fullmatch(r"[a-zA-Z0-9_+.-]+\.so", p.name) for p in files[1:]):
            raise Unusable("Give the phone libraries simple .so file names.")
        info["program_sha256"] = self.work.digest(program)
        info["libraries"] = {p.name: self.work.digest(p) for p in files[1:]}
        if data.setdefault("phone", info) != info:
            raise Unusable("Resume with the same phone, program and libraries or give a new output name.")
        self.rows = {r["form"]: r for r in rows if "file" in r}
        self.refused = {name for name, row in self.rows.items() if needs_recount(folder / row["file"], row)}
        copies = [r["bytes"] for n, r in self.rows.items() if n not in self.refused]
        need = copies[0] + max(copies[1:], default=0) + (8 << 30) + sum(p.stat().st_size for p in files)
        disk = self.shell(f"df -k {ROOT}").split("\n")[-1].split()
        if len(disk) < 6 or not disk[-3].isdigit() or int(disk[-3]) * 1024 < need:
            raise Unusable("Allow room on the phone for the program, two model files and 8 GiB more.")
        self.top = data.get("cpu_top")
        self.initial = self.read()
        if name := missing(self.initial):
            raise Unusable(f"The phone did not report its {name}.")
        if self.shell(BUSY):
            raise Unusable("Another LiteRT-LM program is running on the phone, so wait for it to finish.")
        count = max(1, (len(copies) - 1) * 2 * choosing.LAUNCHES)
        saved = sum(s["done"] and k.startswith("time-") for k, s in self.work.latest.items())
        minutes = (max(0, count - saved) + 1) / 2
        print(f"Plan for {count} timing launches ({saved} saved) and one answer, {len(copies)} model copies ({sum(copies)/1e9:.2f} GB) "
              f"and at least {minutes:g} minutes, longer when the phone has to cool or a file needs another copy.", flush=True)
        self.folder = ROOT + "/fast-" + secrets.token_hex(6)
        owner = secrets.token_hex(16)
        data["phone_folder"] = [self.folder, owner]
        self.enter = self.guard() + GUARD + f'cd {self.folder} && [ ! -L {self.folder} ] && [ -f ".owner-$4" ] || exit 1\n'
        self.work.save()
        self.candidate = None
        try:
            self.shell(f"mkdir -m 700 {self.folder} && touch {self.folder}/.owner-{owner}")
            for path in files:
                progress.step(f"copying {path.name} to the phone")
                self.adb("push", str(path.resolve()), self.folder + "/" + path.name, timeout=600)
                self.verify(path.name, info["program_sha256"] if path == program else info["libraries"][path.name])
            self.shell(f"chmod 700 {self.folder}/{PROGRAM}")
            self.copy("careful", folder)
            yield self
        finally:
            self.remove()

    def verify(self, name, digest):
        if self.shell(f"sha256sum {self.folder}/{name}", timeout=600).split()[:1] != [digest]:
            raise Unusable(f"The SHA-256 of {name} on the phone does not match the original.")

    def copy(self, form, folder):
        if form != "careful":
            if self.candidate == form:
                return
            if self.candidate:
                self.shell(self.enter + f"rm -f {MODELS[self.candidate]}")
            self.candidate = form
        name = MODELS[form]
        progress.step(f"copying {name} to the phone")
        self.adb("push", str(folder / name), self.folder + "/" + name, timeout=1800)
        self.verify(name, self.rows[form]["sha256"])

    def time_pair(self, name, path, row):
        if name in self.refused:
            row["reason"] = ("the phone can round inputs to 8 bits for this model type, so count answers on a GPU "
                             "other than Apple's with --for-another-gpu")
            return False
        self.copy(name, path.parent)
        try:
            return super().time_pair(name, path, row)
        except Failed as why:
            row["reason"] = str(why)
            return False

    def read(self, timeout=30):
        return readings(self.shell(READINGS, timeout=timeout), self.top)

    def wait(self, size):
        progress.step("waiting for the phone to cool")
        start = monotonic()
        idle = self.initial if not self.top and self.initial["thermal_status"] == 0 else None
        since = start
        sleep(30)
        reason, error = "readings were unavailable", Unusable
        while (left := 900 - (monotonic() - start)) > 0:
            if self.shell(BUSY):
                idle, error, reason = None, Unusable, "LiteRT-LM was in use by another program"
                sleep(max(0, min(5, 900 - (monotonic() - start))))
                continue
            before = self.read(min(30, left))
            elapsed = monotonic() - start
            limits = before["cpu_limits"]
            if not self.top and not missing(before):
                if before["thermal_status"] != 0:
                    idle = None
                elif not idle or limits != idle["cpu_limits"]:
                    idle, since = before, monotonic()
                if idle and (before["full_frequency"] or monotonic() - since >= 60):
                    self.work.data["cpu_top"] = self.top = [a for a, b in limits]
                    before["full_frequency"] = True
                    self.work.save()
            error = Unusable
            if name := missing(before):
                idle = None
                reason = f"{name} was unavailable"
            elif before["thermal_status"]:
                reason = f"thermal status was {before['thermal_status']}"
            elif before["battery_tenths_c"] > 360:
                reason = f"battery temperature was {before['battery_tenths_c']/10:.1f} degrees"
            elif not before["full_frequency"]:
                reason = "CPU frequency was " + ", ".join(f"{a}/{b}" for a, b in limits)
            elif before["mem_available_kb"] * 1024 <= size + 1_500_000_000:
                error = LowMemory
                reason = f"MemAvailable was {before['mem_available_kb']} kB and the file needs 1.5 GB extra"
            elif elapsed <= 900:
                return before, elapsed
            sleep(max(0, min(5, 900 - elapsed)))
        raise error(f"After 15 minutes the phone's {reason}.")

    def launch(self, form, record, answer):
        options = QUESTION if answer else BENCHMARK
        command = f"set -- --backend=gpu --model_path={MODELS[form]} --async=false --max_num_tokens=2048 {options}\n"
        failure = None
        try:
            log = self.shell(self.enter + command + RUN, timeout=600, launch="answer" if answer else "benchmark")
            result = {"answer": log} if answer else rates(log)
            record.update(result)
            if answer:
                if "paris" not in re.findall(r"\w+", log.casefold()):
                    raise Failed(f"the phone's answer should be Paris but was {log[:80]!r}")
            else:
                for key, expected in (("prompt", choosing.PROMPT), ("reply", choosing.REPLY)):
                    if result[key + "_tokens"] != expected:
                        raise Failed(f"The phone must process exactly {expected} {key} tokens.")
        except Failed as why:
            failure = why
            record["error"] = str(why)
        for retry in range(4):
            if retry:
                sleep(2)
            after = record["after"] = self.read()
            if not (name := missing(after)):
                break
        else:
            raise Unusable(f"The phone did not report its {name} after the launch.")
        if failure:
            raise failure
        # The battery limit is for the start only: every launch warms it, also one that began right at the limit.
        if not answer and (after["thermal_status"] > 0 or not after["full_frequency"]):
            return None
        return result

    def timing(self, key, file, answer=False):
        form = file.stem
        job = self.work.plan(key, ["phone-answer" if answer else "benchmark", file, "OUTPUT", "phone"], [file])
        if job.done:
            return choosing.numbers(job.last)
        for attempt in range(2):
            self.shell(self.enter + COLD)
            try:
                before, waited = self.wait(self.rows[form]["bytes"])
            except LowMemory as why:
                if file == self.base:
                    raise Unusable(str(why)) from None
                raise
            paths, *_ = self.work.prepare(job, None, False)
            entry = job.last
            record = entry["phone"] = dict(key=key, before=before, waited_seconds=waited)
            self.work.save()
            start = monotonic()
            try:
                result = self.launch(form, record, answer)
                if result is None:
                    if not attempt:
                        continue
                    raise Failed("the phone heated up again")
                with paths["OUTPUT"].open("x") as stream:
                    json.dump(result, stream)
                entry["exit"] = 0
                return result
            except Failed as why:
                entry["exit"] = 1
                record["error"] = str(why)
                if attempt or "answer" in record or isinstance(why, LowMemory):
                    if file == self.base:
                        raise Unusable(f"The careful file failed on the phone ({str(why).rstrip('.')}).") from None
                    raise
            finally:
                entry["seconds"] = monotonic() - start
                self.work.record_exit(entry, paths)

    def answered(self, passed, careful):
        for row in [*sorted(passed, key=lambda r: r["reply"], reverse=True), careful]:
            form = row["form"]
            if row is not careful:
                self.copy(form, self.base.parent)
            try:
                result = self.timing("answer-" + form, self.base.parent / row["file"], answer=True)
            except Failed as why:
                row["reason"] = "refused, " + str(why)
                continue
            self.answer = result["answer"]
            return row

    def report(self):
        launches = [s["phone"] | {"done": s["done"]} for s in self.work.steps if "phone" in s]
        return self.work.data["phone"] | dict(cpu_top=self.top, launches=launches, answer=self.answer)

    def with_gpu(self, row):
        gpu = (row.get("gpu") or {}).get("name")
        if gpu and "file" in row and row["form"] not in self.refused:
            return row | {"reason": row["reason"] + f", answers counted on {gpu}"}
        return row
