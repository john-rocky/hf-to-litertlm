"""Sample Linux process-tree memory and stop the command if a limit is exceeded."""
import datetime
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PROC = Path('/proc')
AVAILABLE_FLOOR = 8 * 1024**2  # /proc uses KiB


def fields(path, keys):
    result = {}
    for line in path.read_text().splitlines():
        key, _, val = line.partition(':')
        if key in keys:
            result[key] = int(val.split()[0])
    return result


def tree(pid):
    processes = {}
    for status in PROC.glob('[0-9]*/status'):
        try:
            processes[int(status.parent.name)] = fields(status, {'PPid', 'VmRSS', 'RssAnon'})
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    members = {pid}
    while added := {p for p, row in processes.items() if row.get('PPid') in members} - members:
        members.update(added)
    return {p: processes.get(p, {}) for p in members}


def main():
    limit_gib, log, *cmd = sys.argv[1:]
    start = time.monotonic()
    limit = int(limit_gib) * 1024**2  # KiB
    with open(log, 'x', buffering=1) as out:
        print('utc\telapsed_s\tVmRSS_KiB\tRssAnon_KiB\tMemAvailable_KiB\tSwapFree_KiB\tevent', file=out)
        child = subprocess.Popen(cmd, start_new_session=True)
        while True:
            procs = tree(child.pid)
            mem = fields(PROC/'meminfo', {'MemAvailable', 'SwapFree'})
            rss, anon = (sum(r.get(k, 0) for r in procs.values()) for k in ('VmRSS','RssAnon'))
            line = '\t'.join(map(str, [datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                      round(time.monotonic()-start,3), rss, anon, mem['MemAvailable'], mem['SwapFree']]))
            failed = (mem['MemAvailable'] < AVAILABLE_FLOOR or anon > limit)
            if failed:
                reason = 'MemAvailable < 8 GiB' if mem['MemAvailable'] < AVAILABLE_FLOOR else f'RssAnon > {limit_gib} GiB'
                print(line, 'GUARD_KILL ' + reason, sep='\t', file=out)
                for target in [-child.pid, *procs]:
                    try:
                        os.kill(target, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                child.wait()
                return 137
            rc = child.poll()
            print(line, 'SAMPLE' if rc is None else f'EXIT {rc}', sep='\t', file=out)
            if rc is not None:
                return rc
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass


if __name__ == '__main__':
    sys.exit(main())
