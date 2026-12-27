"""Which loops NumPy and OpenBLAS run on an x86 processor under Linux. Used before NumPy is loaded, so nothing here imports it at the top.

A sum of floats depends in its last bits on the order in which a loop adds. Both libraries pick their loops by the processor, and on some newer
processors of AMD, OpenBLAS also adds in larger blocks. The rounding by a text decides by such sums, so the same command can write other weights on
another processor. For it the command `model` therefore runs the loops for AVX2, in the usual blocks, wherever the processor has all that they need,
also on one that has more. `--loops avx` runs those of a processor without AVX2. Settings of the two libraries that the shell brings along stay as
they are, unless `--loops` asks for others."""
import argparse
import os

FASTER = "X86_V4 AVX512_ICL AVX512_SPR"  # NumPy's names for loops that some processors with AVX2 have besides
# OpenBLAS 0.3.34 takes the larger blocks, with any of its loops, where it finds a processor of AMD with AVX-512, 1,024 KB of L2 cache and a multiple of
# 32 MB of L3 cache. Naming another L2 size, in KB, keeps the usual blocks, and with the loops below it changes nothing else.
BLOCKS = {"OPENBLAS_L2_SIZE": "512"}
LOOPS = {
    "avx2": {"OPENBLAS_CORETYPE": "Haswell", "NPY_DISABLE_CPU_FEATURES": FASTER} | BLOCKS,
    "avx": {"OPENBLAS_CORETYPE": "Sandybridge", "NPY_DISABLE_CPU_FEATURES": f"X86_V3 {FASTER}"} | BLOCKS,
}
NEEDED = {"avx2", "fma", "f16c", "bmi1", "bmi2", "abm", "movbe"}  # what NumPy wants to see before it runs its loops for AVX2, in the words of Linux


def add_loops(parser):
    parser.add_argument("--loops", choices=tuple(LOOPS), help="only with --rounding text, under Linux on an x86 processor: which loops of NumPy and OpenBLAS add the sums behind the rounding. Other loops can round some weights in another way. avx2 is the default where the processor can run it, and avx is what one without AVX2 runs")


def processor():
    """What an x86 processor under Linux names as its abilities; nothing on another machine."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
            return next((set(line.split()) for line in f if line.startswith("flags")), set())
    except OSError:
        return set()


def choose(argv):
    """Tells both libraries, before they are loaded, which loops to run."""
    has = processor()
    if "avx" not in has:
        return
    p = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    p.add_argument("--loops")
    p.add_argument("--rounding")
    try:
        asked = p.parse_known_args(argv)[0]
    except argparse.ArgumentError:
        return  # the parser of the command says what is wrong
    if asked.loops or (asked.rounding == "text" and not any(name in os.environ for name in LOOPS["avx"])):
        os.environ.update(LOOPS["avx" if asked.loops == "avx" or not NEEDED <= has else "avx2"])


def running():
    """The word for `--loops` that stands for the loops of this process, or None: on a processor of another kind, or with settings from the shell."""
    from numpy._core._multiarray_umath import __cpu_features__ as has

    name = next((name for ability, name in (("X86_V4", "avx512"), ("X86_V3", "avx2"), ("AVX", "avx")) if has.get(ability)), None)
    settings = LOOPS.get(name)
    return name if settings and all(os.environ.get(x) == value for x, value in settings.items()) else None
