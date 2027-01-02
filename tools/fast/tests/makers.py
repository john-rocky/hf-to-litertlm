"""Settings, chat templates and the names, types and shapes of the weights of published models, as their makers wrote them.

makers.json holds them, with a long list of names as ranges: ["model.layers.{}.o.weight", [[0, 28]], ...]."""

import atexit
import json
import shutil
import tempfile
from functools import cache
from itertools import product
from pathlib import Path


@cache
def folders():
    """One folder for each model, for as long as the tests run."""
    root = Path(tempfile.mkdtemp(prefix="fast-makers-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    found = {}
    for model, files in json.loads(Path(__file__).with_name("makers.json").read_text(encoding="utf-8")).items():
        found[model] = root / model
        found[model].mkdir()
        for name, content in files.items():
            if isinstance(content, dict) and "packed" in content:
                content = {key.format(*at): value for key, spans, value in content["packed"] for at in product(*(range(*span) for span in spans))}
            (found[model] / name).write_text(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False), encoding="utf-8")
    return found


def of_kind(kind):
    """The folder of the first model with this model_type."""
    return next(p for p in folders().values() if json.loads((p / "config.json").read_text())["model_type"] == kind)
