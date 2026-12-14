"""Pinned image-segmentation comparison, one image and one phrase per call."""

PINS = {
    "facebook/sam3": "3c879f39826c281e95690f02c7821c4de09afae7",
    "facebook/sam3.1": "daa63191845a41281374e725f4c9e51c7a824460",
}
# Changed-pixel fractions use the full source image for each individual mask.
LIMITS = {
    "float32": {"min_iou": 0.99, "max_changed_share": 0.001, "max_corner_px": 1.0, "max_score_error": 1e-3},
    "int8": {"min_iou": 0.95, "max_changed_share": 0.01, "max_corner_px": 2.0, "max_score_error": 0.05},
}
RAW_LIMITS = {
    "float32": {"pred_logits": 0.001, "presence_logits": 0.001, "pred_boxes": 0.001},
    "int8": {},
}
PAIRS = [
    ("chelsea", "cat", "airplane"),
    ("camera", "person", "elephant"),
    ("coffee", "coffee cup", "bicycle"),
    ("horse", "horse", "refrigerator"),
]
