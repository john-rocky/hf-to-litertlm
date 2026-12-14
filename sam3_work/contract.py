"""Pinned image-segmentation comparison, one image and one phrase per call."""

PINS = {
    "facebook/sam3": "3c879f39826c281e95690f02c7821c4de09afae7",
    "facebook/sam3.1": "daa63191845a41281374e725f4c9e51c7a824460",
}
# Both recipes require exact instance counts on every pair.
LIMITS = {
    "float32": {"min_iou": 0.98, "max_corner_px": 1.0, "max_score_error": 1e-3},
    "int8": {"min_iou": 0.90, "max_corner_px": 2.0, "max_score_error": 0.05},
}
# Twice the worst measured int8 max-abs, rounded up first to one significant digit.
INT8_RAW_LIMITS = {"pred_logits": 4., "presence_logits": 0.6, "pred_boxes": 2.,
                   "pred_masks": 120., "semantic_seg": 14.}
# Calibrated on all eight pairs. See docs/sam3.md for the measured errors.
FLOAT32_RAW_LIMITS = {"pred_logits": 1e-3, "presence_logits": 1e-3, "pred_boxes": 1e-3,
                      "pred_masks": 0.1, "semantic_seg": 0.004}
RAW_LIMITS = {"int8": INT8_RAW_LIMITS, "float32": FLOAT32_RAW_LIMITS}
PAIRS = [
    ("chelsea", "cat", "airplane"),
    ("camera", "person", "elephant"),
    ("coffee", "coffee cup", "bicycle"),
    ("horse", "horse", "refrigerator"),
]
