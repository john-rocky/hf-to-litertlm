"""Work that goes on at the same time: the original reads the next layer of the text while the matrices of this one are rounded.

Threads of this process and processes of their own share the cores that the command may use. None of this changes a number: every sum is added in the
order of the text, and the rows of a matrix do not depend on each other."""
import signal
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from queue import Full, Queue
from threading import BoundedSemaphore, Event, Lock, Thread


class Ended(RuntimeError):
    """Another job has failed, or the command was stopped."""


class Cores:
    """At most `count` jobs at once, whichever pool does them."""

    def __init__(self, count):
        self.free, self.unwanted = BoundedSemaphore(count), Event()

    def of(self, pool):
        """The pool again, with a `map` that waits for a free core before it hands out a job."""
        return Shared(self, pool)

    def submit(self, pool, function, *args):
        self.free.acquire()
        try:
            if self.unwanted.is_set():
                raise Ended("The command is about to end.")
            job = pool.submit(function, *args)
        except BaseException:
            self.free.release()
            raise
        job.add_done_callback(lambda _: self.free.release())
        return job


class Shared:
    def __init__(self, cores, pool):
        self.cores, self.pool = cores, pool

    def map(self, function, *rows):
        jobs = deque(self.cores.submit(self.pool, function, *args) for args in zip(*rows))
        return (jobs.popleft().result() for _ in range(len(jobs)))


def ahead(reading, room=2):
    """The same sums, made by a thread of their own: the next layer is read while the caller rounds the matrices of this one. At most `room` sums wait."""
    ready = Queue(room)

    def put(*x):
        while not reading.unwanted.is_set():
            try:
                return ready.put(x, timeout=0.2)
            except Full:
                pass

    def work():
        try:
            for found in reading:
                put(found, None)
                if reading.unwanted.is_set():
                    return
            put(None, None)
        except BaseException as fault:  # the caller shall see it
            put(None, fault)

    thread = Thread(target=work, daemon=True)
    thread.start()
    try:
        while (x := ready.get())[0] is not None:
            yield x[0]
        if x[1] is not None:
            raise x[1]
    finally:
        reading.unwanted.set()
        thread.join()


def deaf():
    """The processes that this thread starts do not hear Ctrl-C, from their first moment on. The main thread hears it."""
    if hasattr(signal, "pthread_sigmask"):  # not on Windows
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})


def several(items, work, count, stop):
    """work(item) of every item in the order of the items, `count` of them at the same time. `stop` is called once: when the caller leaves early, or as soon
    as something fails, also while the next item is not there yet."""
    begun, ended = deque(), Lock()

    def end(job=None):
        if (job is None or not job.cancelled() and job.exception() is not None) and ended.acquire(blocking=False):
            stop()

    with ThreadPoolExecutor(count, initializer=deaf) as threads:
        try:
            for item in items:
                begun.append(threads.submit(work, item))
                begun[-1].add_done_callback(end)
                item = None
                while len(begun) > count or begun and begun[0].done():
                    yield begun.popleft().result()
            while begun:
                yield begun.popleft().result()
        except BaseException as why:
            end()
            threads.shutdown(cancel_futures=True)
            if isinstance(why, Ended):  # what came first, and not what followed from it
                for job in begun:
                    if not job.cancelled() and (first := job.exception()) is not None and not isinstance(first, Ended):
                        raise first
            raise
