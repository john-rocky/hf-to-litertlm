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
