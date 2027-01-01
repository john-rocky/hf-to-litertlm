"""Paired comparisons. The timer knows the file and the search knows only names and rates."""
import time
from dataclasses import dataclass
from math import expm1, log
from statistics import mean, median

from .errors import Refused

METRICS = ("reply", "prompt")
OLD = None


class Expired(Exception):
    pass


def label(names):
    return "old" if names is OLD else " ".join(names) or "defaults"


@dataclass(frozen=True)
class Move:
    name: str
    places: tuple

    @property
    def part(self):
        return self.name.rpartition(":")[2].split(".")[0]


@dataclass(frozen=True)
class Rule:
    screen: int = 5
    pairs: int = 16
    gain: float = 0.009
    passes: int = 2

    def describe(self, prefer):
        return (
            f"Alternate AB and BA. Check after {self.screen} pairs. With four clean pairs stop below 0.2% or for a safe gain above 2.5%. Otherwise take {self.pairs} pairs.\n"
            f"Drop pairs with a log rate more than 0.04 from its own median. Show median rates and the geometric mean of paired ratios. "
            f"Keep gains of at least {self.gain:.1%}.\n"
            "With fewer than four clean pairs at the end use the median log ratio and require 75% wins.\n"
            f"Judge the changed graph. For both use {prefer or 'the larger gain'} and allow at most 1% loss on either. "
            f"Stop after {self.passes} passes or a pass without a change."
        )


def estimate(a, b, metric):
    left, right = ([log(r[metric]) for r in rates] for rates in (a, b))
    x, y = median(left), median(right)
    clean = [v - u for u, v in zip(left, right) if abs(u - x) <= .04 and abs(v - y) <= .04]
    value = mean(clean) if len(clean) >= 4 else median(v - u for u, v in zip(left, right))
    return expm1(min(700, value)), len(clean)


class Search:
    def __init__(self, base, moves, timer, prefer=None, rule=Rule(), tell=print, prepare=None):
        self.base, self.moves = base, sorted(moves, key=lambda m: m.part)
        self.timer, self.prepare = timer, prepare
        self.prefer, self.rule, self.tell = prefer, rule, tell
        self.best, self.winners, self.failed = OLD, [], set()
        self.seen = set()
        self.count = 0
        self.scores = {OLD: dict.fromkeys(METRICS, 1.)}

    @property
    def maximum(self):
        return 1 + 2 * self.rule.pairs * (1 + self.rule.passes * len(self.moves))

    def measure(self, names):
        self.count += 1
        try:
            return self.timer(names)
        except Refused as e:
            self.failed.add(names)
            self.tell(f"{self.count:4}  {label(names)}  refused  {e}")
            raise

    def compare(self, names, places):
        best = self.best
        if names in self.failed or best == names or (best, names) in self.seen:
            return
        self.seen.add((best, names))
        self.seen.add((names, best))
        if self.prepare:
            try:
                self.prepare(names)
            except Refused as why:
                self.tell(f"      {label(names)}  skipped  {why}")
                self.failed.add(names)
                return
        rates = {best: [], names: []}
        rule = self.rule
        start = self.count
        for i in range(rule.pairs):
            try:
                for key in ((names, best) if i % 2 else (best, names)):
                    rates[key].append(self.measure(key))
            except Expired:
                self.tell(f"{start + 1:4}-{self.count:<4}  incomplete  {label(best)} | {label(names)}")
                raise
            except Refused:
                if best in self.failed:
                    self.best = next((w for w in reversed(self.winners) if w not in self.failed), OLD)
                    if self.best in self.failed:
                        raise
                return
            if i + 1 not in (rule.screen, rule.pairs):
                continue
            samples = {m: estimate(rates[best], rates[names], m) for m in METRICS}
            gains = {m: pair[0] for m, pair in samples.items()}
            judge = places[0] if len(places) == 1 else self.prefer or max(gains, key=gains.get)
            score = gains[judge]
            safe = len(places) == 1 or min(gains.values()) >= -.01
            enough = all(samples[m][1] >= 4 for m in places)
            if enough and (score < .002 or score > .025 and safe):
                break
        if not enough:
            enough = sum(b[judge] > a[judge] for a, b in zip(rates[best], rates[names])) >= .75 * rule.pairs
        # Chain only measured comparisons. A losing replacement can still beat
        # OLD if the incumbent fails proof. Never predict an untried combination.
        replaced = best and set(best) - set(names)
        if enough and safe and (replaced or score >= rule.gain):
            self.scores[names] = {m: self.scores[best][m] * (1 + gains[m] if m in places else 1) for m in METRICS}
        if enough and safe and score >= rule.gain:
            self.best = names
            self.winners.append(names)
        numbers = "  ".join(f"{median(r[m] for r in rates[best]):9.2f} {median(r[m] for r in rates[names]):9.2f} {gains[m]:+7.2%}" for m in METRICS)
        decision = "keep" if self.best == names else "skip"
        self.tell(f"{start + 1:4}-{self.count:<4}  {numbers}  {decision}  {label(best)} | {label(names)}")

    def run(self):
        self.tell(self.rule.describe(self.prefer))
        self.tell(f"Plan up to {self.maximum} timings. The first measures the old file.")
        try:
            start = time.monotonic()
            first = self.measure(OLD)
            seconds = time.monotonic() - start
            self.tell(f"The first took {seconds:.2f} seconds. At that rate the full plan takes {self.maximum * seconds / 60:.1f} minutes before checks.")
            self.tell(f"   1  old  reply {first['reply']:.2f}  prompt {first['prompt']:.2f} tokens/s")
            self.tell("Timings      Reply A       B    gain    Prompt A       B    gain           A | B")
            self.compare(self.base, METRICS)
            by_name = {m.name: m for m in self.moves}
            for _ in range(self.rule.passes):
                before = self.best
                for move in self.moves:
                    current = self.best or self.base
                    kept = [name for name in current if name not in by_name or
                            by_name[name].part != move.part or set(by_name[name].places).isdisjoint(move.places)]
                    if move.name in current:
                        continue
                    self.compare(tuple([*kept, move.name]), move.places)
                if self.best == before:
                    break
        except Expired:
            self.tell("The time limit was reached.")
        self.tell(f"{self.count} timings started.")
        if self.best is OLD:
            return []

        def rank(names):
            speeds = self.scores[names]
            return speeds[self.prefer] if self.prefer else speeds["reply"] * speeds["prompt"]

        others = [names for names, speeds in self.scores.items() if names is not OLD and names != self.best and names not in self.failed
                  and (names in self.winners or min(speeds.values()) >= .99 and max(speeds.values()) >= 1 + self.rule.gain)]
        return [self.best, *sorted(others, key=rank, reverse=True)]
