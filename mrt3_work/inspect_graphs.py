"""Record the repository's static GPU checks for each codec and style graph."""
from contextlib import redirect_stdout
from io import StringIO
import json
import mmap
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pixai_work.check import inspect
from scripts.check_gpu_graph import fb, inspect_graph


def inspect_all(directory):
    results = {}
    for path in sorted(directory.glob("*.tflite")):
        report = inspect(path)
        listing = StringIO()
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            with redirect_stdout(listing):
                report["violations"] = inspect_graph(fb.Model.GetRootAsModel(data))
        report["violation_details"] = [line for line in listing.getvalue().splitlines() if line.startswith("ERROR")]
        results[path.name] = report
    return results


if __name__ == "__main__":
    directory, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(inspect_all(directory), indent=2) + "\n")
