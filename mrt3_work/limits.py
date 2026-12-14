"""Acceptance thresholds for the pinned Magenta RealTime 3 codec and style model."""

import math

MIN_ROUNDTRIP_SNR_DB = 40.0
MIN_TOKEN_AGREEMENT = {"float32": 0.999, "int8": 0.95}
MIN_CHANNEL_SNR_DB = {"float32": 40.0, "int8": 20.0}
MAX_FLOAT32_EMBEDDING_ERROR = 0.001
MAX_MUSICCOCA_EMBEDDING_ERROR = 0.00001


def stereo_passes(values, minimum):
    return len(values) == 2 and all(math.isfinite(v) and v >= minimum for v in values)


def accepted(row, precision):
    return (
        MIN_TOKEN_AGREEMENT[precision] <= row["token_agreement"] <= 1
        and (precision != "float32" or row["max_embedding_error"] <= MAX_FLOAT32_EMBEDDING_ERROR)
        and stereo_passes(row["snr_db"], MIN_CHANNEL_SNR_DB[precision])
        and (precision != "float32" or stereo_passes(row.get("roundtrip_snr_db", ()), MIN_ROUNDTRIP_SNR_DB))
    )


def style_accepted(exact_tokens, embedding_error):
    return exact_tokens and embedding_error <= MAX_MUSICCOCA_EMBEDDING_ERROR


# One row per clip and prompt, with all twelve codebooks at every 25 Hz frame.
GENERATOR_FRAMES = 50
MAX_GENERATOR_LOGIT_ERROR = 1e-3
MIN_GENERATOR_AGREEMENT = {"float32": 0.999, "float16": 0.999, "int8": 0.95}


# A 3072-term float32 dot product has n*u about 0.00018 (u=2^-24).
# Across 50 state updates, 0.01 allows about 50 such absolute unit-scale
# perturbations. This is an engineering tolerance, not a network error bound.
# Binary16 weights introduce relative rounding up to 2^-11. Budget four
# projections per block across 26 blocks at unit scale, plus rollout drift:
# 0.01 + 4*26*2^-11 < 0.061. Round up to 0.0625 logit units.
MAX_STEP_LOGIT_ERROR = {"float32": 0.01, "float16": 0.0625}


def generator_accepted(matches, logit_error, precision, step_error=0.0):
    entries = GENERATOR_FRAMES * 12
    step_limit = MAX_STEP_LOGIT_ERROR.get(precision, math.inf)
    fixed_limit = MAX_GENERATOR_LOGIT_ERROR if precision == "float32" else step_limit
    return (
        0 <= matches <= entries
        and matches / entries >= MIN_GENERATOR_AGREEMENT[precision]
        and math.isfinite(logit_error)
        and 0 <= logit_error <= fixed_limit
        and math.isfinite(step_error)
        and 0 <= step_error <= step_limit
    )
