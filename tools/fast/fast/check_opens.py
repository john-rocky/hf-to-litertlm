"""Ask the released runtime whether its GPU delegate takes the whole file."""
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

from . import progress
from .check import _own_process
from .check_answers import SENTENCES, _adapter
from .check_file import Line
from .check_stopped import TOO_SMALL, WORDS
from .parallel import available

REFUSAL = "Following operations are not supported by GPU delegate"
OPERATOR = re.compile(r"[A-Z][A-Z_0-9.]*: .+")
NO_ADAPTER = re.compile(r"no (?:suitable |compatible |available )?(?:GPU )?adapters? (?:was |were )?found|no (?:GPU )?adapters? available|found no drivers", re.I)
LIMIT = re.compile(r"maxBufferSize|maxStorageBufferBindingSize|buffer size.{0,80}(?:limit|exceed)|(?:limit|exceed).{0,80}buffer size", re.I)
MEMORY = tuple(word.lower() for word in WORDS if word != "DEADLINE_EXCEEDED") + ("outofmemory", "out_of_device_memory", "out_of_host_memory")
PATH_NAMES = {"cpu": "a CPU", "metal": "Metal", "opencl": "OpenCL"}
OPENED = "The GPU path of this machine opened the file whole"
OPEN_CHECK = "the check opens: the released runtime opens the new file on its GPU path"
NOW = "Keep the old file for this GPU and report the unsupported operators if this tool wrote the new one."


class Probe(NamedTuple):
    opened: bool | None
    sentence: str
    adapter: dict | None = None
    reasons: tuple = ()
    says: str | None = None


def _line(probe, begin, passed=None, sentence=None):
    adapter = probe.adapter
    seconds = round(time.monotonic() - begin, 1) if begin is not None else 0
    return Line(passed, sentence or probe.sentence, {
        "opened": probe.opened, "adapter": adapter, "software": adapter["software"] if adapter else None,
        "reasons": list(probe.reasons), "seconds": seconds, "says": probe.says,
    })


def reason_not_to_ask(arguments):
    """The command that writes knows for which way of computing it does so. The released runtime uses WebGPU on this kind of machine."""
    if arguments.path in PATH_NAMES:
        return f"the file is for {PATH_NAMES[arguments.path]}, and the runtime of this machine would use WebGPU."
    return arguments.no_gpu


def check_opens(old, new, gpu=False, no_gpu=False, *, threads=None, asked=False):
    """`asked`: the user wants the GPU, so the size of the file is no reason against it. Only blame the new file when the same probe gets an answer from the old one. `no_gpu` may be the reason in words. Without an old file a refusal has no verdict."""
    def skip(sentence):
        return _line(Probe(None, sentence), None)

    if no_gpu:
        return skip(no_gpu if isinstance(no_gpu, str) else "--no-gpu skips the GPU open check.")
    if gpu:
        return skip("--gpu runs the GPU answer checks.")
    try:
        size = Path(new).stat().st_size
        if not asked and (free := available()) is not None and size > free * 0.4:
            return skip("the file is larger than 40 percent of available memory.")
    except OSError:
        return skip("the file could not be read for the GPU open check.")

    begin = time.monotonic()
    if threads is None:
        progress.step(OPEN_CHECK, f"up to {_timeout(size):.0f} seconds")
    probe = _probe(new, size, threads)
    if probe.opened is False and old is None:
        reasons = "\n".join(f"          {reason}" for reason in probe.reasons)
        return _line(probe, begin, sentence=f"the GPU path of this machine refuses operators of this file, so use it on a CPU here.\n{reasons}")
    if probe.opened is False:
        if threads is None:
            progress.step("the check opens: the released runtime tries the old file on its GPU path")
        try:
            before = _probe(old, Path(old).stat().st_size, threads)
        except OSError:
            before = Probe(None, "the old file could not be read.")
        if before.opened:
            sentence = probe.sentence + " It opened and answered with the old file."
            return _line(probe, begin, False, sentence + "\n" + "\n".join(f"          {reason}" for reason in probe.reasons))
        if before.opened is False:
            return _line(probe, begin, sentence="the GPU path refused operators in both files, so it cannot check this kind of file.")
        return _line(probe, begin, sentence=f"the new file was refused and the old file gave no verdict ({before.sentence.rstrip('.')}).")
    return _line(probe, begin, probe.opened)


def _timeout(size):
    return 180 + 60 * size / 1_000_000_000


def _probe(path, size, threads=None):
    command = [sys.executable, "-m", __name__, str(Path(path).absolute())]
    env = os.environ | {"MESA_SHADER_CACHE_DISABLE": "true"}
    if threads is not None:
        env["LP_NUM_THREADS"] = str(threads)
    try:
        # Mesa has a shader cache of its own.
        with _own_process(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                          env=env,
                          cwd=Path(__file__).resolve().parents[1]) as process:
            stdout, stderr = process.communicate(timeout=_timeout(size))
    except subprocess.TimeoutExpired as why:
        log = why.stderr or ""
        if isinstance(log, bytes):
            log = log.decode(errors="replace")
        return Probe(None, "the GPU open check reached its time limit.", _adapter(log))
    except OSError:
        return Probe(None, "the GPU open process could not start.")
    return _result(process.returncode, stdout, stderr)


def _result(code, stdout, stderr):
    adapter = _adapter(stderr)
    if code == 0:
        for line in stdout.splitlines():
            if line.startswith("OPEN "):
                try:
                    says = json.loads(line[5:])
                except ValueError:
                    continue
                if isinstance(says, str):
                    where = f" ({adapter['name']})" if adapter else ""
                    software = ", using a software driver on the CPU" if adapter and adapter["software"] else ""
                    return Probe(True, f"the runtime opened the whole file on its GPU path{where} and answered{software}.", adapter, says=says)
        return Probe(None, "the GPU open process ended without an answer.", adapter)
    if code < 0:
        try:
            ended = signal.Signals(-code).name
        except ValueError:
            ended = f"signal {-code}"
        return Probe(None, f"the GPU open process ended by {ended}.", adapter)
    if NO_ADAPTER.search(stderr):
        return Probe(None, "the runtime found no GPU adapter.", adapter)
    if TOO_SMALL in stderr or LIMIT.search(stderr):
        return Probe(None, "the file hit a GPU adapter buffer limit.", adapter)
    if "DEADLINE_EXCEEDED" in stderr:
        return Probe(None, "the GPU runtime reached its time limit.", adapter)
    log = stderr.lower()
    if any(word in log for word in MEMORY):
        return Probe(None, "the GPU runtime ran out of memory.", adapter)
    reasons = _reasons(stderr)
    if reasons:
        return Probe(False, "the runtime refused operators in the new file.", adapter, reasons)
    return Probe(None, f"the GPU open process ended with an unrecognized error (exit {code}).", adapter)


def _reasons(stderr):
    """The delegate prints a block of operator names and its reasons before the placement summary."""
    found, listing = [], False
    for line in stderr.splitlines():
        if REFUSAL in line:
            listing = True
        elif listing and line.strip():
            reason = line.strip()
            if not OPERATOR.fullmatch(reason) or reason.startswith(("ERROR:", "WARNING:", "INFO:")):
                listing = False
            elif reason not in found:
                found.append(reason)
                if len(found) == 5:
                    break
    return tuple(found)


def _main(path):
    import litert_lm as lm

    greedy = lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1)
    with lm.Engine(path, backend=lm.Backend.GPU(), cache_dir=":nocache") as engine:
        with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=6) as session:
            session.run_prefill([SENTENCES[0][0]])
            says = session.run_decode().texts[0]
    print("OPEN " + json.dumps(says), flush=True)


if __name__ == "__main__":
    _main(*sys.argv[1:])
