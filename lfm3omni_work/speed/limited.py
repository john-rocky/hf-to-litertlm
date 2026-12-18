"""Run one step and stop it when its resident memory plus swap reaches 29 GB."""
from pathlib import Path
import subprocess
import sys
import time

proc = subprocess.Popen(sys.argv[1:])
print("stage pid", proc.pid, flush=True)
last = 0
while proc.poll() is None:
    try:
        fields = Path(f"/proc/{proc.pid}/status").read_text().splitlines()
    except FileNotFoundError:
        break
    rss = sum(int(line.split()[1]) for line in fields if line.startswith(("VmRSS:", "VmSwap:")))
    if rss > last + 1024**2:
        last = rss
        print("RSS + swap KiB", rss, flush=True)
    if rss * 1024 >= 29_000_000_000:
        print("STOP memory limit", rss, "KiB", flush=True)
        proc.terminate()
        proc.wait()
        sys.exit(44)
    time.sleep(.2)
sys.exit(proc.wait())
