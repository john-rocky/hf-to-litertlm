"""Prepare serialized tokenizer JSON for single runtime prompts."""
import json
from pathlib import Path


def clear_tokenizer_batch_options(data, output, report):
    """Write a runtime copy only when the source enables batch options."""
    keys = [k for k in ("padding", "truncation") if isinstance(data, dict) and data.get(k) is not None]
    if keys:
        for key in keys:
            data[key] = None
        Path(output).write_text(json.dumps(data, ensure_ascii=False))
        if report is not None:
            report["decisions"]["tokenizer_batch_options_cleared"] = keys
    return keys
