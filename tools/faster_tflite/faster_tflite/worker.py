"""Isolate native code that may abort or exceed its time limit."""

import multiprocessing
import os
import tempfile

from .model import Error


def _worker(pipe, work, function, args):
    # Keep native logs, scratch files and any crash dumps away from the caller.
    os.chdir(work)
    tempfile.tempdir = str(work)
    with open(os.devnull, "w") as quiet:
        os.dup2(quiet.fileno(), 2)
        try:
            pipe.send((True, function(*args)))
        except Exception as exc:
            pipe.send((False, str(exc) or type(exc).__name__))
        finally:
            pipe.close()


def _answered(reader, timeout):
    """Wait in short steps, so that the time in which this process is stopped, as by Ctrl-Z, does not count."""
    while timeout > 0:
        if reader.poll(min(timeout, 1)):
            return True
        timeout -= 1
    return False


def isolated(function, *args, timeout=None):
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(writer, tempfile.gettempdir(), function, args))
    with reader, writer:
        try:
            process.start()
            writer.close()
            try:
                if timeout is not None and not _answered(reader, timeout):
                    raise Error(f"Time limit reached after {timeout:g} seconds")
                ok, result = reader.recv()
            except EOFError:
                ok, result = False, "No result from the backend"
            process.join(timeout)
            if process.is_alive():
                raise Error(f"Time limit reached after {timeout:g} seconds")
            if process.exitcode:
                raise Error(f"Backend process exited with code {process.exitcode}")
            if not ok:
                raise Error(result)
            return result
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
