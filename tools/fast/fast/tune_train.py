"""One schedule from the warm-up to its end. The numbers in its middle say little about those behind it, so only the end is judged."""
import math
import os
import pickle
import random
import signal
import tempfile
import time
from contextlib import contextmanager

from .optional_torch import no_grad, torch

from .errors import Unusable
from .tune_round import made

LEAST = 100  # a shorter schedule is over before its warm-up has done anything


class Save:
    """A signal in backward must wait until all matrices have moved."""

    def __init__(self, path, identity, interval):
        self.path, self.identity, self.interval = path, identity, interval
        self.last, self.stop = time.monotonic(), False

    @contextmanager
    def listening(self):
        def request(*args):
            self.stop = True

        # A closed window or a lost connection sends SIGHUP, which a Windows machine does not have.
        numbers = [getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name)]
        previous = {s: signal.signal(s, request) for s in numbers if signal.getsignal(s) != signal.SIG_IGN}
        try:
            yield
        finally:
            for s, handler in previous.items():
                signal.signal(s, handler)

    def write(self, student, state, force=False):
        if self.stop and not self.path:
            print("Stopped. --no-save kept nothing.", flush=True)
            raise KeyboardInterrupt
        if not self.path or not (force or self.stop or time.monotonic() - self.last >= self.interval):
            return
        record = dict(identity=self.identity, state=state, parts={n: m.state for n, m in student.parts.items()},
                      norms={n: p.detach() for n, p in student.free().items()}, moments=student.moments, banks={n: b.scales for n, b in student.banks.items()})
        with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=self.path.name, delete=False) as f:
            try:
                made(f.name, self.path, position=[state["group"], state["step"]])
                torch.save(record, f)
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(f.name, self.path)
            finally:
                if os.path.exists(f.name):
                    os.unlink(f.name)
        print(f"saved     {self.path}, completed groups {state['group']}, steps in progress {state['step']}", flush=True)
        self.last = time.monotonic()
        if self.stop:
            print("Run the same command to continue.", flush=True)
            raise KeyboardInterrupt

    @no_grad
    def restore(self, student):
        if not self.path or not self.path.exists():
            return
        try:
            found = torch.load(self.path, weights_only=True, map_location="cpu", mmap=True)
        except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError):
            raise Unusable(f"Cannot read the tuning state in {self.path}. Use another NEW to start again.") from None
        if not isinstance(found, dict) or found.get("identity") != self.identity:
            raise Unusable(f"{self.path} belongs to a different run. Use the same inputs, settings and device or another NEW.")
        for name, m in student.parts.items():
            m.state = {k: x.to(student.device) for k, x in found["parts"][name].items()}
        for name, bank in student.banks.items():
            bank.scales = found["banks"][name].to(student.device)
        for name, p in student.free().items():
            p.copy_(found["norms"][name])
        student.moments = {n: tuple(x.to(student.device) for x in values) for n, values in found["moments"].items()}
        state = found["state"]
        print(f"resuming  completed groups {state['group']}, steps in progress {state['step']}", flush=True)
        return state


def height(i, steps):
    return min(1., (i + 1) / (.03 * steps)) * .5 * (1 + math.cos(math.pi * i / max(1, steps - 1)))


class Training:
    """held = how many pieces at the end are only measured. Without a number every eighth is."""

    def __init__(self, student, source, pieces, targets, plan, settings, save, held=None):
        self.student, self.source, self.plan, self.settings, self.save = student, source, plan, settings, save
        self.batch = list(zip(pieces, targets, strict=True))
        back = set(range(7, len(self.batch), 8) if held is None else range(len(self.batch) - held, len(self.batch)))
        self.held = [p for i, p in enumerate(self.batch) if i in back]
        self.learn = [p for i, p in enumerate(self.batch) if i not in back]

    def measure(self, label):
        size = self.settings.batch
        parts = [self.held[i : i + size] for i in range(0, len(self.held), size)]
        value = sum(self.student.distance(*zip(*p)) * len(p) for p in parts) / len(self.held)
        print(f"held back {len(self.held)} pieces, KL per token {label} {value:.8g}", flush=True)
        return value

    def step(self, i, steps, rate):
        size = min(self.settings.batch, len(self.learn))
        epoch, at = divmod(i, len(self.learn) // size)
        if not at or not hasattr(self, "order"):
            self.order = list(self.learn)
            random.Random(3 + epoch).shuffle(self.order)
        torch.manual_seed(5 + i)
        h = height(i, steps)
        return self.student.distance(*zip(*self.order[at * size : (at + 1) * size]), (i + 1, h * rate, h * self.settings.gain_rate))

    def practice(self, state):
        group, steps, rate = state["group"], state["steps"], self.settings.rate
        if not state["step"]:
            self.student.begin(self.source, self.plan.groups[group], self.settings.start, bool(rate))
        start, first = time.monotonic(), state["step"]
        for i in range(first, steps):
            loss = self.step(i, steps, rate)
            state["step"] = i + 1
            if i == first or (i + 1) % 16 == 0 or i + 1 == steps:
                seconds = (time.monotonic() - start) / (i + 1 - first)
                print(f"step      {i + 1}/{steps} in group {group + 1}, KL {loss:.6g}, {seconds:.3f} s/step, {(steps - i - 1) * seconds / 60:.1f} min left here", flush=True)
            if not math.isfinite(loss):
                return False
            self.save.write(self.student, state)
        return True

    def start(self, steps, minutes):
        state = dict(before=self.measure("before"), group=0, step=0, steps=steps)
        if not steps:
            return state
        groups, rate = len(self.plan.groups), self.settings.rate
        self.student.begin(self.source, self.plan.groups[0], self.settings.start, bool(rate))
        self.step(0, 1, rate)  # a card loads its kernels in the first
        start = time.monotonic()
        for i in range(1, 3):
            self.step(i, 3, rate)
        seconds = (time.monotonic() - start) / 2
        self.student.load()
        if minutes:
            state["steps"] = max(LEAST, round(minutes * 60 / seconds / groups))
        print(f"estimate  {seconds:.3f} s/step, {state['steps']} steps for each of {groups} groups, about {groups * state['steps'] * seconds / 60:.1f} minutes plus checks and saves", flush=True)
        return state

    def run(self, steps, minutes=None):
        """(KL before, KL after, state)"""
        state = self.save.restore(self.student) or self.start(steps, minutes)
        before = state["before"]
        if not state["steps"] or not math.isfinite(before):
            return before, before, state
        for group in range(state["group"], len(self.plan.groups)):
            if not self.practice(state):
                return before, math.inf, state
            self.student.finish()
            state.update(group=group + 1, step=0)
            self.save.write(self.student, state)
        return before, self.measure("after"), state
