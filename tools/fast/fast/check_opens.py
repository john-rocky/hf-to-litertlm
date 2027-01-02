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
from .answer_tasks import CHAT, SENTENCES
from .check_answers import _adapter, broken_kernel
from .check_file import Line
from .check_stopped import LATE, Limit, TooSlow, context_limit, decoded, delegate_status, gpu_trouble, resource_issue, twice
from .parallel import available

REFUSAL = "Following operations are not supported by GPU delegate"
OPERATOR = re.compile(r"[A-Z][A-Z_0-9.]*: .+")
PATH_NAMES = {"cpu": "a CPU", "metal": "Metal", "opencl": "OpenCL"}
OPENED = "The GPU path of this machine opened the file whole"
TOKENS = 6  # of the short answer
OPEN_CHECK = "the check opens: the released runtime opens the new file on its GPU path"
NOW = "Keep the old file for this GPU and report the unsupported operators if this tool wrote the new one."

NOT_IN_16_BITS = "Do not use the new file on this GPU unless it answers there in 32 bits."


def now(line):
    """What to do after a failure. Only a file that the GPU did not open has operators to report."""
    return NOT_IN_16_BITS if line.details["opened"] else NOW


class Probe(NamedTuple):
    opened: bool | None
    sentence: str
    adapter: dict | None = None
    reasons: tuple = ()
    says: str | None = None
    broken: bool = False  # a kernel of the file does not compile, which is no matter of the machine
    chat: str | None = None  # the beginning of a reply behind the chat template


def _line(probe, begin, passed=None, sentence=None):
    adapter = probe.adapter
    seconds = round(time.monotonic() - begin, 1) if begin is not None else 0
    return Line(passed, sentence or probe.sentence, {
        "opened": probe.opened, "adapter": adapter, "software": adapter["software"] if adapter else None,
        "reasons": list(probe.reasons), "seconds": seconds, "says": probe.says,
    })


def ran_on_gpu(checks):
    """The short open check also asks for an answer. A software driver does not count."""
    return any(c.get("gpu") is True or (c.get("opened") and c.get("software") is False) for c in checks)


def reason_not_to_ask(arguments):
    """The command that writes knows for which way of computing it does so. The released runtime uses WebGPU on this kind of machine."""
    if not arguments.no_gpu and arguments.path in PATH_NAMES:
        return f"the file is for {PATH_NAMES[arguments.path]}, and the runtime of this machine would use WebGPU."
    return arguments.no_gpu


def check_opens(old, new, gpu=False, no_gpu=False, *, threads=None, asked=False):
    """`asked`: the user wants the GPU, so the size of the file is no reason against it. Only blame the new file when the same probe gets an answer from the old one. `no_gpu` may be the reason in words. Without an old file a refusal has no verdict."""
    def skip(sentence, **details):
        line = _line(Probe(None, sentence), None)
        return line._replace(details=line.details | details)

    if no_gpu:
        return skip(no_gpu) if isinstance(no_gpu, str) else skip("--no-gpu skips the GPU open check.", reason="--no-gpu")
    if gpu:
        return skip("--gpu runs the GPU answer checks.", full_check=True)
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
    if probe.opened and overflowed(probe.chat):
        return _compared(probe, old, new, size, threads, begin)
    if asked and isinstance(probe.sentence, TooSlow):
        probe = _probe(new, size, threads)
        if isinstance(probe.sentence, TooSlow):
            text, _ = twice("the GPU open check", probe.sentence)
            probe = probe._replace(sentence=Limit(text))
    if probe.broken and old is None:
        return _line(probe, begin, False)
    if probe.opened is False and old is None:
        reasons = "\n".join(f"          {reason}" for reason in probe.reasons)
        from .check_file import File

        advice = "" if File(new).only_on_a_gpu else ", so use it on a CPU here"
        return _line(probe, begin, sentence=f"the GPU path of this machine refuses operators of this file{advice}.\n{reasons}")
    if probe.opened is False:
        if threads is None:
            progress.step("the check opens: the released runtime tries the old file on its GPU path")
        try:
            before = _probe(old, Path(old).stat().st_size, threads)
        except OSError:
            before = Probe(None, "the old file could not be read.")
        if before.opened or probe.broken and before.opened is None:
            sentence = probe.sentence + (" It opened and answered with the old file." if before.opened else "")
            return _line(probe, begin, False, sentence + "".join(f"\n          {reason}" for reason in probe.reasons if reason not in sentence))
        if probe.broken and before.broken:
            return _line(probe, begin, sentence="one kernel does not compile in either file, so replies on this GPU path can be wrong or empty with both.")
        if before.opened is False:
            reason = (probe.reasons or (probe.sentence,))[0].rstrip(".")
            return _line(probe, begin, sentence=f"the GPU path refuses the old file as well as the new one ({reason}). "
                                                "If this tool wrote the old file, make it again with this version.")
        return _line(probe, begin, sentence=f"the new file was refused and the old file gave no verdict ({before.sentence.rstrip('.')}).")
    return _line(probe, begin, probe.opened)


def repeated(text):
    """One token, as many times as the check asks for. A GPU says this too when its numbers ran over: then it picks the first token of the vocabulary."""
    return bool(text) and text == text[:len(text)//TOKENS]*TOKENS


def overflowed(text):
    """The first token of the vocabulary can also end a reply, as in Granite 3.3, and then nothing is left of it. None: the chat could not be asked."""
    return text == "" or repeated(text)


def _compared(probe, old, new, size, threads, begin):
    """Only a file that says something else on a CPU is at fault: a small model can repeat itself."""
    other = _probe(new, size, threads, on_cpu=True)
    if not other.chat or repeated(other.chat):
        return _line(probe, begin, True)
    words = f"asked in a chat, the file answers {probe.chat!r} on this GPU and {other.chat!r} on the CPU"
    if old is not None:
        before = _probe(old, Path(old).stat().st_size, threads)
        if overflowed(before.chat):
            return _line(probe, begin, True, f"{words}. The old file does no better on this GPU, so use neither there.")
    return _line(probe, begin, False, f"{words}. Its numbers may not fit 16 bits. To find out, ask it with "
                                      "litert-lm run FILE --backend gpu --activation-data-type fp32.")


def _timeout(size):
    return 180 + 60 * size / 1_000_000_000


def _probe(path, size, threads=None, on_cpu=False):
    command = [sys.executable, "-m", __name__, str(Path(path).absolute()), *(["cpu"] if on_cpu else [])]
    env = os.environ | {"MESA_SHADER_CACHE_DISABLE": "true"}
    if threads is not None:
        env["LP_NUM_THREADS"] = str(threads)
    try:
        # Mesa has a shader cache of its own.
        with _own_process(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env=env,
                          cwd=Path(__file__).resolve().parents[1]) as process:
            stdout, stderr = process.communicate(timeout=_timeout(size))
    except subprocess.TimeoutExpired as why:
        said, log = (x.decode(errors="replace") if isinstance(x, bytes) else x or "" for x in (why.stdout, why.stderr))
        probe = _result(1, said, log)  # the answer before the chat stands
        return probe if probe.opened or probe.broken else Probe(None, "the GPU open check reached its time limit.", _adapter(log))
    except OSError as error:
        return Probe(None, resource_issue(error) or "the GPU open process could not start.")
    return _result(process.returncode, *decoded(process.returncode, stdout, stderr))


def _broken(log):
    fault = broken_kernel(log)
    return fault and Probe(False, f"{fault}.", _adapter(log), (fault,), broken=True)


def _result(code, stdout, stderr):
    if broken := _broken(stderr):
        return broken
    adapter = _adapter(stderr)
    said, asked = {}, False
    for line in stdout.splitlines():
        what, _, text = line.partition(" ")
        asked |= what == "TALK"
        if what in ("OPEN", "CHAT"):
            try:
                text = json.loads(text)
            except ValueError:
                continue
            if isinstance(text, str) or what == "CHAT" and text is None:
                said[what] = text
    if "OPEN" in said and (code == 0 or asked and "CHAT" not in said):  # a chat that ends the process is no matter of the graph
        where = f" ({adapter['name']})" if adapter else ""
        software = ", using a software driver on the CPU" if adapter and adapter["software"] else ""
        return Probe(True, f"the runtime opened the whole file on its GPU path{where} and answered{software}.", adapter, says=said["OPEN"], chat=said.get("CHAT"))
    if code == 0:
        return Probe(None, "the GPU open process ended without an answer.", adapter)
    if code < 0:
        try:
            ended = signal.Signals(-code).name
        except ValueError:
            ended = f"signal {-code}"
        return Probe(None, f"the GPU open process ended by {ended}.", adapter)
    if issue := resource_issue(stderr):
        return Probe(None, issue, adapter)
    if why := context_limit(stderr):
        return Probe(None, Limit(why), adapter)
    if any(word in stderr for word in LATE):
        return Probe(None, TooSlow("the GPU runtime stopped making progress."), adapter)
    if why := gpu_trouble(stderr, adapter["name"] if adapter and adapter["software"] else None):
        return Probe(None, Limit(why), adapter)
    if "DEADLINE_EXCEEDED" in stderr:
        return Probe(None, "the GPU runtime reached its time limit.", adapter)
    if status := delegate_status(stderr):
        return Probe(False, "the GPU delegate refused the new file.", adapter, (status[0].strip(),))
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


def _main(path, on="gpu"):
    import litert_lm as lm

    greedy = lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1)
    backend = lm.Backend.GPU() if on == "gpu" else lm.Backend.CPU()
    with lm.Engine(path, backend=backend, cache_dir=":nocache") as engine:
        with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=TOKENS) as session:
            session.run_prefill([SENTENCES[0][0]])
            says = session.run_decode().texts[0]
        print("OPEN " + json.dumps(says) + "\nTALK", flush=True)
        text = None
        try:
            with engine.create_conversation(sampler_config=greedy) as talk:
                reply = talk.send_message(CHAT[0], max_output_tokens=TOKENS)
            # A thought stands in a channel of its own, and it is an answer too.
            text = "".join([*(part.get("text", "") for part in reply["content"]), *(reply.get("channels") or {}).values()])
        except Exception:
            pass  # Other checks judge the template.
        print("CHAT " + json.dumps(text), flush=True)


if __name__ == "__main__":
    _main(*sys.argv[1:])
