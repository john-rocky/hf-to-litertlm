"""Inputs for Mistral Multimodal Embed 1B. Tokenizer is the original tokenizer.json."""
import numpy as np


def text_input(tokenizer, text):
    ids = tokenizer.encode(text).ids
    if not ids or ids[0] != 1 or ids[-1] != 2:
        raise ValueError("Expected the checkpoint tokenizer with BOS and EOS")
    if len(ids) > 64:
        raise ValueError("Text exceeds 64 tokens including BOS and EOS")
    return {"input_ids": np.array([ids + [11] * (64 - len(ids))], np.int32)}


def image_input(image):
    """PIL image to NHWC and a 16 x 16 valid mask in merged-patch coordinates."""
    import cv2
    image = image.convert("RGB")
    scale = 448 / max(image.size)

    def extent(size):
        return ((max(1, round(size * scale)) + 27) // 28) * 28

    w, h = map(extent, image.size)
    rgb = np.asarray(image, np.float32) / np.float32(255)
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
    pixels = np.zeros((1, 448, 448, 3), np.float32)
    pixels[0, :h, :w] = (resized - mean) / std
    valid = np.zeros((1, 16, 16, 1), np.float32)
    valid[0, :h//28, :w//28] = 1
    return {"pixel_values": pixels, "valid": valid}
