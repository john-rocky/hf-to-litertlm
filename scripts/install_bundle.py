"""Install a checked bundle and its flat directory of build products together."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def install_bundle(bundle, out):
    import fcntl

    stage = bundle.parent
    build = stage / "build.json"
    if build.exists():
        record = json.loads(build.read_text())
        for key in ("bundle", "tflite"):
            if record.get(key) and Path(record[key]).parent == stage:
                record[key] = str(out / Path(record[key]).name)
        build.write_text(json.dumps(record, indent=2) + "\n")
    files = [p for p in stage.iterdir() if p != bundle] + [bundle]
    # Serialize installers without leaving a lockfile in the deliverables.
    fd = os.open(out, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with TemporaryDirectory(dir=stage) as saved:
            backup = Path(saved)
            installed = []
            try:
                for src in files:
                    dst = out / src.name
                    if dst.exists():
                        os.link(dst, backup / dst.name)
                    installed.append(dst)
                    src.replace(dst)
            except BaseException:
                for dst in reversed(installed):
                    previous = backup / dst.name
                    if previous.exists():
                        os.replace(previous, dst)
                    else:
                        dst.unlink(missing_ok=True)
                raise
    finally:
        os.close(fd)
    return out / bundle.name
