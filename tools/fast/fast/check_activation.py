"""Compare the two activations after the same down projection, before adding experts."""
import numpy as np

from .check_file import Line

LIMIT = .01
EXPERT_LIMIT = .05


def energy(x):
    return float(np.square(x, dtype="f8").sum())


def relative(error, reference):
    if not np.isfinite(error) or not np.isfinite(reference):
        return np.inf
    if not error:
        return 0.
    return float(np.sqrt(error / reference)) if reference else np.inf


class Activation:
    def __init__(self):
        self.layers, self.experts = {}, {}

    def record(self, layer, errors, samples, counts):
        n = len(counts)
        for part, values in (("routed", errors[:, :n]), ("dense", errors[:, n:])):
            if values.size:
                self.layers[f"{part} experts of layer {layer}"] = relative(*values.sum(axis=1))
        error, reference = samples
        floor = .0001 * np.median(reference / counts)
        ratios = [relative(a, max(b, floor * count)) for a, b, count in zip(error, reference, counts)]
        e = int(np.argmax(ratios))
        self.experts[layer] = e, ratios[e]

    def line(self, rounding=None):
        if not self.layers:
            return rounding or Line(False, "No expert answers were sampled.")
        finite = lambda v: v if np.isfinite(v) else None
        details = {"activation_error": {k: finite(v) for k, v in self.layers.items()},
                   "activation_experts": {i: dict(expert=e, error=finite(v)) for i, (e, v) in self.experts.items()}}
        cases = {f"expert {e} of layer {i}": v for i, (e, v) in self.experts.items()}
        layer = max(self.layers, key=self.layers.get)
        worst = max(cases, key=cases.get)
        error, individual = self.layers[layer], cases[worst]
        part = layer.replace("dense experts", "shared part")
        text = (f"The file computes squared ReLU with GELU. The largest layer error is {error * 100:.2f} % "
                f"for the {part} (allowed: {LIMIT * 100:g} %). The largest individual error is "
                f"{individual * 100:.2f} % for {worst} (allowed: {EXPERT_LIMIT * 100:g} %)")
        if rounding:
            details.update(rounding.details)
            details.pop("shown", None)
            text += ". " + rounding.sentence[:1].upper() + rounding.sentence[1:]
        return Line(error <= LIMIT and individual <= EXPERT_LIMIT and (rounding is None or rounding.passed), text, details)
