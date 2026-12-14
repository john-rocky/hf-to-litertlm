"""Strict CPU comparison of the stage 2 logits and free-running codebook tokens."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrt3_work.check import FixtureError, require_shape
from mrt3_work.host import CLIPS, PROMPTS, Runner, initial
from mrt3_work.limits import GENERATOR_FRAMES, MAX_STEP_LOGIT_ERROR, generator_accepted

STYLES = (*PROMPTS, "vibeace.wav")
LOGIT_SHAPE = (1, 1, 12, 1024)
OFFSETS = 6 + 1024 * np.arange(12, dtype=np.int32)
SAMPLE = np.full((1, 12), -1, np.int32)


def raw_codes(name, value, shape):
    require_shape(name, value, shape)
    if value.dtype.kind not in "iu" or np.any(value < 0) or np.any(value >= 1024):
        raise FixtureError(f"Invalid {name} codebook indices")
    return value.astype(np.int32, copy=False)


def condition(style, audio, *, midi=False):
    if midi:
        pitches_and_drum = np.full(129, 6, np.int32)
        guidance = np.array([26, 16, 8], np.int32)
        return np.concatenate((raw_codes("style", style, (12,)) + 7, pitches_and_drum, guidance))[None, None]
    values = np.concatenate(
        (
            raw_codes("style", style, (12,)) + 7,
            raw_codes("audio", audio, (8,)) + 7,
            np.array([6, 26, 16, 21], np.int32),
        )
    )
    return values[None, None, :]


def score_pair(expected, actual, source_logits, actual_logits, precision, step_error=0.0):
    for values in (expected, actual):
        raw_codes("generated tokens", values, (GENERATOR_FRAMES, 12))
    for values in (source_logits, actual_logits):
        require_shape("codebook logits", values, LOGIT_SHAPE)
        if values.dtype != np.float32 or not np.isfinite(values).all():
            raise FixtureError("Expected finite float32 codebook logits")
    matches = int(np.count_nonzero(expected == actual))
    error = float(np.max(np.abs(source_logits.astype(np.float64) - actual_logits)))
    return dict(
        matches=matches,
        positions=actual.size,
        agreement=matches / actual.size,
        max_logit_error=error,
        **{"pass": generator_accepted(matches, error, precision, step_error)},
    )


class GeneratorRunner(Runner):
    def __call__(self, *inputs):
        if len(inputs) != len(self.inputs):
            raise FixtureError("Unexpected generator input count")
        for spec, value in zip(self.inputs, inputs, strict=True):
            require_shape(spec["name"], value, tuple(spec["shape"]))
            if value.dtype != spec["dtype"]:
                raise FixtureError(f"Unexpected dtype {value.dtype} for {spec['name']}")
        return super().__call__(*inputs)


SAMPLING = {"checked": {"temperature": 0, "top_k": 1}, "upstream_default": {"temperature": 1.3, "top_k": 40}}
PROBES = ("forced", "forced_next", "bass", "musiccoca", "audio", "role")


MIDI_PROBES = ("forced", "forced_next", "note_on", "drum_hit", "musiccoca", "notes", "drums")


def validate_decisions(ids, scores, force):
    require_shape("unique token frame", ids, (1, 1, 12))
    require_shape("step logits", scores, LOGIT_SHAPE)
    if scores.dtype != np.float32 or not np.isfinite(scores).all():
        raise FixtureError("Expected finite float32 step logits")
    choices = np.where(force == -1, np.argmax(scores, axis=-1) + OFFSETS, force)
    if ids.dtype != np.int32 or not np.array_equal(ids, choices):
        raise FixtureError("Emitted IDs disagree with argmax or forced tokens")


def checked_step(runner, inputs, force, state):
    require_shape("forced tokens", force, (1, 12))
    if force.dtype != np.int32 or np.any((force != -1) & ((force < OFFSETS) | (force >= OFFSETS + 1024))):
        raise FixtureError("Forced ID outside its codebook window")
    outputs = runner(inputs, force, *state)
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 2 + len(state):
        raise FixtureError("Wrong number of generator outputs")
    if not all(isinstance(value, np.ndarray) for value in outputs):
        raise FixtureError("Expected generator tensor outputs")
    ids, scores, *following = outputs
    validate_decisions(ids, scores, force)
    for i, (old, new) in enumerate(zip(state, following, strict=True)):
        require_shape(f"next state {i}", new, old.shape)
        if new.dtype != old.dtype or (new.dtype.kind == "f" and not np.isfinite(new).all()):
            raise FixtureError(f"Invalid dtype or nonfinite next state {i}")
    return ids, scores, following


def max_error(actual, expected):
    require_shape("reference logits", expected, actual.shape)
    if expected.dtype != np.float32 or not np.isfinite(expected).all():
        raise FixtureError("Expected finite float32 reference logits")
    return float(np.max(np.abs(actual.astype(np.float64) - expected)))


def compare_probes(runner, starting_state, archive, names, precision):
    forced_state = None
    results = {}
    for name in names:
        force = archive[name + "_force"]
        inputs = archive[name + "_condition"]
        state = forced_state if name == "forced_next" else starting_state
        ids, scores, following = checked_step(runner, inputs, force, state)
        if name == "forced":
            greedy = int(np.argmax(scores[0, 0, 0]) + OFFSETS[0])
            if force[0, 0] in (-1, greedy) or np.any(force[0, 1:] != -1):
                raise FixtureError("Probe must force a non-greedy first token")
            forced_state = following
        reference_scores = archive[name + "_scores"]
        expected = archive[name + "_ids"]
        validate_decisions(expected, reference_scores, force)
        if name == "forced" and force[0, 0] == np.argmax(reference_scores[0, 0, 0]) + OFFSETS[0]:
            raise FixtureError("Expected a non-greedy upstream forced ID")
        error = max_error(scores, reference_scores)
        require_shape("probe IDs", expected, ids.shape)
        if not np.array_equal(ids, expected) or error > MAX_STEP_LOGIT_ERROR.get(precision, np.inf):
            raise FixtureError(f"{name} probe disagrees with upstream (maximum logit error {error})")
        results[name] = {
            "max_logit_error": error,
            "ids": ids.ravel().tolist(),
            ("drum_and_guidance_ids" if inputs.shape[-1] == 144 else "role_and_guidance_ids"): inputs[0, 0, -4:].tolist(),
        }
        if name == "forced":
            results[name].update(greedy_id=greedy, forced_id=int(force[0, 0]))
    return results


def rollout(runner, starting_state, codes, style, archive, precision, *, midi=False):
    count = GENERATOR_FRAMES
    source = raw_codes("source frames", archive["tokens"], (count, 12))
    logits = archive["rollout_logits"]
    require_shape("source rollout scores", logits, (count, 12, 1024))
    if not np.array_equal(source, np.argmax(logits, axis=-1)):
        raise FixtureError("Upstream greedy IDs disagree with logits")
    if midi:
        _, _, starting_state = checked_step(
            runner, condition(style, None, midi=True), codes[0:1, :12] + OFFSETS, starting_state
        )
    state = shared = starting_state
    frames, errors = [], []
    first_difference = None
    for n, frame in enumerate(codes[:count]):
        inputs = condition(style, frame[:8], midi=midi)
        ids, scores, state = checked_step(runner, inputs, SAMPLE, state)
        frames.append(ids[0, 0] - OFFSETS)
        differences = np.flatnonzero(frames[-1] != source[n])
        prefix_error = 0.0
        if first_difference is None and len(differences):
            level = int(differences[0])
            first_difference = {"frame": n, "codebook": level}
            prefix_error = max_error(scores[0, 0, : level + 1], logits[n, : level + 1])
        force = source[n : n + 1] + OFFSETS
        # Both trajectories share one call until a token differs. Then carry
        # a second LiteRT state forced to upstream IDs, including this frame.
        if first_difference is None:
            shared = state
        else:
            _, scores, shared = checked_step(runner, inputs, force, shared)
        errors.append(max(prefix_error, max_error(scores[0, 0], logits[n])))
        if n == 0:
            _, fixed, _ = checked_step(runner, inputs, force, starting_state)
    ids, scores, _ = checked_step(runner, condition(style, codes[count, :8], midi=midi), SAMPLE, state)
    continuation_ids = archive["continuation_ids"]
    continuation_logits = archive["continuation_logits"]
    validate_decisions(continuation_ids, continuation_logits, SAMPLE)
    continuation_error = max_error(scores, continuation_logits)
    row = score_pair(source, np.stack(frames), archive["logits"], fixed, precision, max(errors))
    continued = np.array_equal(ids, continuation_ids) and continuation_error <= MAX_STEP_LOGIT_ERROR.get(
        precision, np.inf
    )
    row.update(
        first_difference=first_difference,
        step_logit_errors=errors,
        shared_prefix_max_logit_error=max(errors),
        continuation_matches=int(np.sum(ids == continuation_ids)),
        continuation_max_logit_error=continuation_error,
    )
    row["pass"] = bool(row["pass"] and continued)
    return row


def check(graphs, reference, precision, result, variant="mrt3_base"):
    midi = variant.startswith("mrt2_")
    comparison = {"generator": {}, "generator_precision": precision, "sampling": SAMPLING}
    comparison["conditioning"] = {
        "style_codes": 12,
        "audio_codes": 8,
        "role": "masked",
        "guidance": {"musiccoca": 3, "audio": 1, "role": 2},
    }
    if midi:
        comparison["conditioning"] = {
            "style_codes": 12, "notes": "masked", "drums": "masked",
            "forced_clip_prefix_frames": 1, "guidance": {"musiccoca": 3, "notes": 1, "drums": 1},
        }
    comparison["scope"] = (
        "Parity covers the greedy step with the measured conditioning (temperature 0, top-k 1). "
        "The upstream default sampler (temperature 1.3, top-k 40) samples differently by design."
    )
    passed = True
    try:
        if len(CLIPS) != 4 or len(set(CLIPS)) != 4 or len(STYLES) != 5 or len(set(STYLES)) != 5:
            raise FixtureError("Expected four distinct clips crossed with five distinct prompts")
        runner = GeneratorRunner(graphs / "generator.tflite")
        state = initial(graphs, "generator")
        for clip in CLIPS:
            rows = comparison["generator"][clip] = {}
            codes = raw_codes("source codec", np.load(reference / clip / "codes.npy"), (100, 64))
            for i, prompt in enumerate(STYLES):
                with np.load(reference / f"style-{i}.npz") as data:
                    style = data["tokens"]
                with np.load(reference / clip / f"generator-{i}.npz") as archive:
                    row = rollout(runner, state, codes, style, archive, precision, midi=midi)
                rows[prompt] = row
                passed &= row["pass"]
                print(clip, prompt, row["matches"], row["shared_prefix_max_logit_error"], flush=True)
        with np.load(reference / "generator-probes.npz") as data:
            comparison["generator_probes"] = compare_probes(runner, state, data, MIDI_PROBES if midi else PROBES, precision)
    except FixtureError as exc:
        comparison["error"] = str(exc)
        passed = False
    result.write_text(json.dumps(comparison, allow_nan=False, indent=2) + "\n")
    return passed


if __name__ == "__main__":
    sys.exit(0 if check(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), *sys.argv[5:]) else 1)
