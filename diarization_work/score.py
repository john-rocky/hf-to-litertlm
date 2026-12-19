"""DER with optimal one-to-one assignment, zero collar, overlap scored."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from diarization_work import run


def parse(text):
    rows = (line.split() for line in text.splitlines() if line.strip())
    return [(float(r[3]), float(r[3]) + float(r[4]), r[7]) for r in rows]


def aligned(ref, hyp):
    """Binary activity by label on every interval between successive boundaries."""
    edges = np.unique([point for group in (ref, hyp) for a, b, _ in group for point in (a, b)])
    weights = np.diff(edges)

    def indicator(group):
        names = {s: i for i, s in enumerate(sorted(set(s for _, _, s in group)))}
        result = np.zeros((len(weights), len(names)))
        for a, b, s in group:
            result[np.searchsorted(edges, a) : np.searchsorted(edges, b), names[s]] = 1.0
        return result

    return weights, indicator(ref), indicator(hyp)


def activity_error(truth, turns):
    # Standalone labels are speech and overlap, with no global speaker identity.
    weights, r, h = aligned(truth, turns)
    count = np.minimum(r.sum(1), 2)
    return float(weights @ abs(count - h.sum(1))), float(weights @ count)


def der(ref, hyp):
    weights, r, h = aligned(ref, hyp)
    matrix = (r.T * weights) @ h
    match = matrix[linear_sum_assignment(matrix, maximize=True)].sum()
    duration = float(weights @ r.sum(1))
    error = max(0.0, float(weights @ np.maximum(r.sum(1), h.sum(1)) - match))
    return error / duration if duration else float(error > 0), error, duration


def cosine(left, right):
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("invalid embedding output")
    if not left.size:
        return 1.0
    a, b = left.astype(float), right.astype(float)
    lengths = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if np.any(lengths == 0):
        raise ValueError("undefined cosine for zero vector")
    return float(np.min((a * b).sum(-1) / lengths))


def compare(name, cfg, raw, expected, turns, reference, truth, embeddings=None, target=None):
    if raw.shape != expected.shape:
        raise ValueError("missing chunks or invalid segmentation shape")
    same = np.all(run.decode(raw, cfg) == run.decode(expected, cfg), axis=-1)
    row = dict(
        frames=same.size,
        matched=int(same.sum()),
        frame_agreement=float(same.mean()),
        speech=bool(turns),
        reference_speech=bool(reference),
        error=None,
        output=run.rttm(name, turns),
        reference=run.rttm(name, reference),
        truth=run.rttm(name, truth),
        embedding_cosine=None,
        der=None,
    )
    if cfg["pipeline"]:
        row.update(
            embedding_cosine=cosine(embeddings, target),
            embeddings=int(np.prod(embeddings.shape[:-1])),
            expected_embeddings=int(np.prod(target.shape[:-1])),
            speakers=len(set(s for a, b, s in turns)),
            reference_speakers=len(set(s for a, b, s in reference)),
        )
        row["der"], row["der_error"], row["reference_time"] = der(reference, turns)
        row["truth_der"], row["truth_der_error"], row["truth_time"] = der(truth, turns)
        row["reference_der"], row["reference_der_error"], _ = der(truth, reference)
    else:
        row["reference_activity_error"], row["activity_time"] = activity_error(truth, reference)
        row["activity_error"], _ = activity_error(truth, turns)
    return row
