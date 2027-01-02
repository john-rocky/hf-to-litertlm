# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#     'numpy==2.5.5',
#     'flatbuffers==26.12.11',
#     'protobuf==7.37.1',
#     'litert-lm-builder==0.21.0',
#     'huggingface-hub==2.8.0',
#     'jinja2==3.1.6',
#     'sentencepiece==0.2.3',
#     'tokenizers==1.0.1',
#     'ai-edge-litert==2.5.0; sys_platform != "darwin" or platform_machine == "arm64"',
#     'litert-lm==0.21.0; sys_platform != "darwin" or platform_machine == "arm64"',
# ]
# ///
"""Runs the tests, every module in a process of its own and several at once. No model and no download.

    python tests/run.py                          the quick ones, for every change
    python tests/run.py --all                    all of them, before you hand a change on
    python tests/run.py test_forms test_lists    these

One line for each module, with its time. Ends with 1 when a test failed, and then prints what that module said."""
import argparse
import importlib.util
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Only --all runs these: together they take more time than all the others. They run whole checks and proofs many times over.
LONG = "test_model_graph", "test_rounding", "test_check", "test_original"


def modules():
    """The long ones first and then by size: a long module that begins last would keep everybody waiting."""
    names = [path.stem for path in sorted(HERE.glob("test_*.py"), key=lambda path: -path.stat().st_size)]
    return sorted(names, key=lambda name: LONG.index(name) if name in LONG else len(LONG))


def processors():
    """Those that this process may use, which can be fewer than the machine has."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def run(module):
    """(did it pass, how many tests, seconds, what it said)"""
    # A product of matrices takes every processor when nobody stops it, and here several modules run side by side.
    few = {name: "2" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    command = [sys.executable, "-m", "unittest", "discover", "-v", "-s", str(HERE), "-p", f"{module}.py"]
    begin = time.monotonic()
    done = subprocess.run(command, cwd=HERE.parent, env=few | os.environ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    found = re.findall(r"^Ran (\d+) tests? in ", done.stdout, re.M)
    count = int(found[-1]) if found else 0
    # A module in which no test ran has shown nothing.
    return done.returncode == 0 and count > 0, count, time.monotonic() - begin, done.stdout


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("modules", nargs="*", metavar="MODULE", help="only these, such as test_forms")
    p.add_argument("--all", action="store_true", help="every module")
    p.add_argument("--at-once", type=int, default=max(2, processors() // 2), metavar="N", help="modules side by side (here: %(default)s)")
    a = p.parse_args()
    there, wanted = modules(), {name.removesuffix(".py") for name in a.modules}
    if unknown := sorted(wanted - set(there)):
        p.error(f"there is no {', '.join(unknown)} in {HERE}")
    if a.at_once < 1:
        p.error("--at-once needs a number above 0")
    if not importlib.util.find_spec("litert_lm_builder"):
        p.error("the packages are not installed here: uv run tests/run.py, or pip install -r requirements.txt")
    chosen = [name for name in there if a.all or (name in wanted if wanted else name not in LONG)]

    begin, failed, tests = time.monotonic(), [], 0
    print(f"{len(chosen)} of {len(there)} modules, {a.at_once} at once", flush=True)
    with ThreadPoolExecutor(a.at_once) as pool:
        running = {pool.submit(run, name): name for name in chosen}
        try:
            for done in as_completed(running):
                passed, count, seconds, said = done.result()
                tests += count
                print(f"{'ok' if passed else 'FAILED':<8}{running[done]:<24}{count:>4} tests {seconds:>6.0f} s", flush=True)
                if passed and running[done] == "test_draft_kernels":
                    for line in said.splitlines():
                        if line.startswith("GPU open  "):
                            print(line, flush=True)
                if not passed:
                    failed.append(running[done])
                    print(said, flush=True)
        except KeyboardInterrupt:
            pool.shutdown(cancel_futures=True)
            sys.exit("stopped")
    rest = "" if len(chosen) == len(there) else "; --all runs every module"
    print(f"{'FAILED: ' + ', '.join(sorted(failed)) if failed else 'ok'}: {tests} tests in {time.monotonic() - begin:.0f} s{rest}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
