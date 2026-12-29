"""Uncertainty in the change of accuracy over independent pairs of answers."""
import math


def interval(n, wins, losses):
    """Invert the paired score test. Under each proposed difference d, fit the disagreement q."""
    difference = (wins - losses) / n
    observed = (wins + losses) / n

    def edge(end):
        inside = difference
        for _ in range(48):
            d = (inside + end) / 2
            # The likelihood is proportional to (q+d)^wins (q-d)^losses (1-q)^ties.
            b = observed + d * difference
            c = d * difference - (1 - observed) * d * d
            q = (b + math.sqrt(max(0, b * b - 4 * c))) / 2
            if n * (difference - d) ** 2 <= 1.959964 ** 2 * (q - d * d):
                inside = d
            else:
                end = d
        return 100 * inside

    return edge(-1), edge(1)
