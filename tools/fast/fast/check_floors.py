"""Count nonzero expert rows whose natural INT8 step is below the scale floor."""
import math

import numpy as np

from .quantize import to_bfloat16


def count(table, expert, x, scales):
    if table.bits != 8:
        return
    peaks = np.abs(x).reshape(*scales.shape, -1).max(axis=2)
    natural = to_bfloat16(peaks / np.float32(127))
    raised = (peaks > 0) & (natural < table.minimum) & (scales == table.minimum)
    table.rows_at_floor[expert] += int(raised.any(axis=1).sum()), int(peaks.any(axis=1).sum())


def describe(decoded, details):
    layers = {}
    for layer, tables in decoded.items():
        if tables["up"].bits != 8:
            continue
        layers[layer] = {}
        for part, table in tables.items():
            if part == "gate" and tables["up"].shared:
                continue
            raised, rows = map(int, table.rows_at_floor.sum(axis=0))
            layers[layer][part] = dict(raised=raised, rows=rows, floor=float(table.minimum))
    if not layers:
        return ""
    details["expert_floors"] = layers
    descriptions, warnings = [], []
    for part, item in next(iter(layers.values())).items():
        total = sum(layer[part]["raised"] for layer in layers.values())
        floor = int(math.log2(item["floor"]))
        descriptions.append(f"{part} 2^{floor}" + (f" ({total:,} rows raised)" if total else ""))
        for layer, parts in layers.items():
            raised, rows = (parts[part][key] for key in ("raised", "rows"))
            if raised > .05 * rows:
                warnings.append((raised / rows, layer, part, raised, rows))
    if warnings:
        _, layer, part, raised, rows = max(warnings)
        details["floor_warning"] = (f"In layer {layer}, {raised:,} of {rows:,} rows of the experts' {part} have such small weights "
                                    "that they got larger steps than they need. Compare the answers with the original's.")
    return ". Expert scale floors are " + ", ".join(descriptions)
