"""Independent prompt proofs on Linux. Only a length and a choice of mask travel to a worker.

The workers inherit the read-only mapping and the stand-ins made for decode. In particular
a job never serializes a graph or its weights. Leave one process for the caller.
"""
import contextlib
import ctypes
import os
import signal
import sys
import threading
from pathlib import Path

from . import progress, tiles
from .errors import Refused

PR_SET_PDEATHSIG = 1  # of linux/prctl.h: the signal that a process gets when the one that started it has ended
SPLIT = 64  # below this length read the graph only once, for all masks together


def memory(c, longest):
    """Estimated bytes per proof worker, including the full attention if shortening is unsafe."""
    from .lengths import Unsure, short_cache

    prompt = 32 * 8 * longest * getattr(c, "channels", c.hidden)
    slots = short_cache(c, longest).get(c.cache)
    if slots is not None and not isinstance(slots, Unsure):
        return prompt
    # With 128 tokens, 2,048 slots and eight heads the peak was three float64
    # arrays at exp: the scores, the shifted scores and their exponentials.
    return prompt + 3 * 8 * longest * c.cache * c.heads


def advice(c, longest):
    """Leave the requested context on the file even when its proof may need the full cache."""
    from .given import opened
    from .lengths import without_doubles

    if opened(c.cache) != c.cache:
        return
    shorter = without_doubles(c).cache
    if shorter < c.cache:
        gb = memory(c, longest) / 1e9
        return (f"Context {c.cache} matches another model size, so the graph check can take about ten times "
                f"as long and need about {gb:.2g} GB per process. Use --context {shorter} for a shorter check.")


def available():
    """How much memory processes can still take, in bytes, or None where the system does not say. A container may have less than the machine."""
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        free = next(int(line.split()[1]) * 1024 for line in lines if line.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return None
    with contextlib.suppress(OSError, ValueError):  # the word "max" stands there where the container has no limit
        free = min(free, int(Path("/sys/fs/cgroup/memory.max").read_text()) - int(Path("/sys/fs/cgroup/memory.current").read_text()))
    return free


def workers(c, longest):
    """As many processes as there are cores, and memory for."""
    count = min(cores(c, longest), tiles.current.get().workers or 8)
    if count == 1 or (free := available()) is None:
        return count
    return max(1, min(count, 1 + int(free // memory(c, longest))))


def cores(c, longest):
    """Only large linear layers have enough array arithmetic to pay for starting workers, and only Linux starts them."""
    if sys.platform != "linux" or not c.linear_heads or longest * len(c.conv_layers) * c.linear_heads * c.linear_value < 1 << 20:
        return 1
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        count = min(count, len(os.sched_getaffinity(0)))
    return max(1, min(8, count))


def _start(run, stop, notices):
    global _run
    # Where the system ends one worker, the pool ends the others with this signal and waits for them. The command turns it into an
    # exception (interrupted.py), and a worker would survive that. It also has to end when the command itself is killed.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    _run = run
    progress.worker(stop, notices)


def _one(n, part):
    if part is None:
        return 0, _run(n, None)
    try:
        return _run(n, part)
    except Refused:
        return None  # take the refusal in the order of the single-core proof


def _wait(jobs, notices):
    from concurrent.futures import FIRST_COMPLETED, wait

    pending = set(jobs)
    while pending:
        done, pending = wait(pending, timeout=.5, return_when=FIRST_COMPLETED)
        progress.read(notices)
        for job in done:
            error = job.exception()
            if error is not None and not isinstance(error, Exception):
                raise error  # an interruption does not wait for an earlier graph


def _submit(count, lengths, run):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    context, others = multiprocessing.get_context("fork"), multiprocessing.active_children()
    stop, groups = context.RawValue("b"), {}
    # The longest graph can have as many tokens as all the others together.
    # Run its two masks and the padded proof independently.
    work = {n: ("short", "start", "end") if n >= SPLIT else (None,) for n in reversed(lengths)}
    size = min(count - 1, sum(map(len, work.values())))
    with contextlib.closing(context.Queue()) as notices, ProcessPoolExecutor(
        size, mp_context=context, initializer=_start, initargs=(run, stop, notices)
    ) as pool:
        try:
            for n, parts in work.items():
                groups[n] = [pool.submit(_one, n, part) for part in parts]
            _wait([job for group in groups.values() for job in group], notices)
        except BaseException:
            # Where a process can not start, nobody ends those before it, and Python would wait for them at its own end.
            for child in multiprocessing.active_children():
                if child not in others:
                    child.kill()
            raise
        finally:
            stop.value = 1
            for group in groups.values():
                for job in group:
                    job.cancel()
    return groups


def prompts(lengths, run, count):
    """Every mask must pass on the same trial, including any shortening of the
    graph or cache. Otherwise retry together in the order of the single-core proof."""
    if not lengths or count <= 2 or sys.platform != "linux" or threading.current_thread() is not threading.main_thread():
        return [run(n, None) for n in lengths]
    from concurrent.futures.process import BrokenProcessPool

    # A worker that is killed, or cannot start, says nothing about the file: memory may be short, and one process needs less of it.
    # Some systems have no semaphores for processes at all.
    lost, groups = (BrokenProcessPool, OSError, MemoryError, ImportError, NotImplementedError), None
    # Do not fork a process that has other threads, even our own progress watcher.
    with progress.paused(), contextlib.suppress(*lost):
        groups = _submit(count, lengths, run) if threading.active_count() == 1 else None
    answers = []
    for n in lengths:
        results = []
        with contextlib.suppress(*lost):
            results = [job.result() for job in groups[n]] if groups else []
        if None in results or len({trial for trial, _ in results}) != 1:
            answers.append(run(n, None))
        else:
            answers.append(max(worst for _, worst in results))
    return answers
