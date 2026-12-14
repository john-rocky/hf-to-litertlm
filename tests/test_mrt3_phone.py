import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mrt3_work.phone.compare_rollout import compare

PHONE = ROOT / "mrt3_work/phone"


@pytest.mark.parametrize("target,identifier,flag", [("linux", "cpu_options", "-pthread"),
                                                   ("android", "xnnpack", "-static-libstdc++")])
def test_runner_build_dispatch(tmp_path, target, identifier, flag):
    ndk = tmp_path / "ndk"
    compiler = (ndk / "toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++"
                if target == "android" else tmp_path / "c++")
    compiler.parent.mkdir(parents=True, exist_ok=True)
    compiler.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    compiler.chmod(0o755)
    env = dict(os.environ, SDK=str(tmp_path), NDK=str(ndk), CXX=str(compiler), CPU_OPTIONS_ID="cpu_options")
    proc = subprocess.run([PHONE / "paged/build.sh", target, "out file"], cwd=tmp_path,
                          env=env, text=True, check=True, capture_output=True)
    args = proc.stdout.splitlines()
    assert f'-DCPU_OPTIONS_IDENTIFIER="{identifier}"' in args
    assert flag in args
    assert args[-2:] == ["-o", "out file"]


def test_build_rejects_unknown_target():
    assert subprocess.run([PHONE / "paged/build.sh", "other", "out"]).returncode == 2


def test_pixel_rollout_arguments(tmp_path):
    script = tmp_path / "run-pixel.sh"
    shutil.copy(PHONE / script.name, script)
    (tmp_path / "runner").mkdir()
    runner = tmp_path / "runner/ftfl_paged"
    runner.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    runner.chmod(0o755)
    (tmp_path / "manifest.json").write_text("{}")
    for extra in (["--rollout"], ["--rollout", "0"], ["--rollout", "-1"], ["--rollout", "2.5"], ["--typo", "4"]):
        assert subprocess.run(["sh", script, "libri1", "bad", *extra]).returncode == 2
    assert not (tmp_path / "results/bad").exists()
    for label, options in (("single", []), ("multi", ["--rollout", "4"])):
        proc = subprocess.run(["sh", script, "libri1", label, *options], capture_output=True, check=True, text=True)
        args = proc.stdout.splitlines()
        assert args[2] == str(tmp_path / "fixtures/libri1/inputs")
        assert args[3] == str(tmp_path / f"results/{label}/tensors")
        assert args[5:] == (options + [str(tmp_path / "fixtures/libri1/conditions.i32")] if options else [])


def test_compare_rollout(tmp_path):
    path = tmp_path / "ids.i32"
    frames = [list(range(i, i + 12)) for i in (6, 18, 30)]
    ref = {"clip": "libri1", "prompt": "prompt", "start_frame": 15, "steps": [
        {"ids": ids, "top2_margins": [i + q / 100 for q in range(12)]} for i, ids in enumerate(frames)]}
    missing = compare(ref, path)
    assert missing["exact_ids_per_step"] == [0, 0, 0]
    assert missing["first_difference"]["step"] == 1
    actual = bytearray().join(struct.pack("<12i", *ids) for ids in frames)
    path.write_bytes(actual)
    assert compare(ref, path)["passed"]
    struct.pack_into("<i", actual, (12 + 3) * 4, 998)
    path.write_bytes(actual)
    result = compare(ref, path)
    assert result["exact_ids_per_step"] == [12, 11, 12]
    assert result["first_difference"] == {"step": 2, "frame": 16, "codebook": 3, "host_id": 21,
                                          "actual_id": 998, "host_top2_logit_margin": 1.03}
    assert not result["passed"]
    path.write_bytes(actual[:49])
    result = compare(ref, path)
    assert result["exact_ids_per_step"] == [12, 0, 0]
    assert result["first_difference"]["actual_id"] is None
    assert not result["passed"]
    path.write_bytes(b"".join(struct.pack("<12i", *ids) for ids in frames) + b"x")
    result = compare(ref, path)
    assert result["first_difference"]["step"] == 4
    assert not result["passed"]


def test_native_rollout_args(tmp_path):
    # Argument and condition-file errors must precede any LiteRT load or cache creation.
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("C++ compiler required for the native CLI test")
    stub = tmp_path / "backend.cc"
    stub.write_text('#include "bench_common.h"\n#include <cstdlib>\nBackend* MakeLiteRtBackend() { std::abort(); }\n')
    binary = tmp_path / "ftfl_paged"
    src = PHONE / "paged"
    subprocess.run([cxx, "-std=c++17", "-I", src, src / "once.cc", stub, "-o", binary], check=True)
    cache = tmp_path / "weights"
    rows = tmp_path / "conditions.i32"
    rows.write_bytes(bytes(96))
    args = [binary, tmp_path, "graph", "inputs", tmp_path, cache]
    for extra in (["--rollout"], ["--rollout", "1"], ["--unknown", "1", rows],
                  ["--rollout", "0", rows], ["--rollout", "-1", rows], ["--rollout", "1x", rows],
                  ["--rollout", "999999999999", rows], ["--rollout", "2", rows]):
        assert subprocess.run(args + extra).returncode == 2
    rows.write_bytes(bytes(97))
    assert subprocess.run(args + ["--rollout", "1", rows]).returncode == 2
    assert not Path(str(cache) + ".lock").exists()

@pytest.mark.parametrize("clip", ["libri1", "vibeace"])
def test_compare_shipped_reference_cli(tmp_path, clip):
    reference = json.loads((PHONE / "fixtures" / clip / "rollout.json").read_text())
    rows = [frame["ids"] for frame in reference["steps"]]
    assert len(rows) == 4
    path = tmp_path / "ids.i32"
    path.write_bytes(b"".join(struct.pack("<12i", *row) for row in rows))
    cmd = [sys.executable, PHONE / "compare_rollout.py", clip, tmp_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout)["exact_ids_per_step"] == [12, 12, 12, 12]
    path.write_bytes(path.read_bytes()[:-4])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 1
    first = json.loads(proc.stdout)["first_difference"]
    assert first["step"] == 4 and first["codebook"] == 11
    assert first["host_top2_logit_margin"] == reference["steps"][3]["top2_margins"][11]
