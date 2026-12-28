"""No file of the user is lost, and a name is given only to what has passed."""

import numpy as np
import pytest
from ai_edge_litert import schema_py_generated as S

from faster_tflite.cli import main
from faster_tflite.model import Model

from test_cut import attention, small_graph

B = S.BuiltinOperator


def names(folder):
    return sorted(path.name for path in folder.iterdir())


@pytest.mark.parametrize("basename,marked", [("result", "result.unchecked"), ("a.b.tflite", "a.b.unchecked.tflite")])
def test_cut_publishes_only_after_comparison_in_another_directory(tmp_path, basename, marked, monkeypatch):
    from faster_tflite import cli

    source = attention(tmp_path / "full.tflite", pooled=B.MEAN)
    original = source.read_bytes()
    output = tmp_path / "other"
    output.mkdir()
    target = output / basename

    def interrupt(*args, **kwargs):
        assert not target.exists() and not (output / marked).exists()
        raise KeyboardInterrupt

    with monkeypatch.context() as context:
        context.setattr(cli, "compare_on_random_inputs", interrupt)
        assert main(["cut", str(source), str(target), "16=6"]) == 130
    assert names(output) == [] and source.read_bytes() == original
    assert main(["cut", str(source), str(target), "16=6"]) == 1
    assert names(output) == [marked]
    assert main(["cut", str(source), str(target), "16=6"]) == 2


def test_failed_write_cleans_up_a_partial_cut(tmp_path, monkeypatch):
    import errno

    from faster_tflite import cut as cutter

    _, x, _, add, files = small_graph(tmp_path)
    src, dst = files(add(B.NEG, [x], (8,)))
    original = src.read_bytes()

    def disk_full(path, *args):
        path.write_bytes(b"partial")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(cutter, "write_verified", disk_full)
    assert main(["cut", str(src), str(dst), "8=4"]) == 2
    assert src.read_bytes() == original and names(tmp_path) == [src.name]


def test_two_cuts_do_not_remove_or_replace_each_others_files(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from faster_tflite import cli

    _, x, _, add, files = small_graph(tmp_path)
    src, dst = files(add(B.NEG, [x], (8,)))
    original = src.read_bytes()
    compare = cli.compare_on_random_inputs
    ready = Barrier(2)

    def overlap(*args, **kwargs):
        ready.wait(timeout=10)
        return compare(*args, **kwargs)

    monkeypatch.setattr(cli, "compare_on_random_inputs", overlap)
    with ThreadPoolExecutor(2) as pool:
        command = ["cut", str(src), str(dst), "8=4"]
        assert sorted(future.result(timeout=15) for future in [pool.submit(main, command), pool.submit(main, command)]) == [0, 2]
    assert src.read_bytes() == original and names(tmp_path) == sorted([src.name, dst.name])
    assert Model(dst).signatures.keys() == {"main"}


def test_disk_full_during_sync_does_not_publish_a_model(tmp_path, monkeypatch):
    import errno

    from faster_tflite import model

    _, x, _, add, files = small_graph(tmp_path)
    src, dst = files(add(B.NEG, [x], (8,)))

    def disk_full(fd):
        raise OSError(errno.ENOSPC, "No space left on device")

    original = src.read_bytes()
    monkeypatch.setattr(model.os, "fsync", disk_full)
    assert main(["cut", str(src), str(dst), "8=4"]) == 2
    assert src.read_bytes() == original and names(tmp_path) == [src.name]


def test_timing_never_replaces_an_output_created_during_the_run(tmp_path, monkeypatch):
    from faster_tflite import cli

    source = attention(tmp_path / "full.tflite")
    report = tmp_path / "time.json"
    publish = cli.publish

    def get_there_first(path, destination):
        if destination == report:
            report.write_bytes(b"existing")
        publish(path, destination)

    monkeypatch.setattr(cli, "publish", get_there_first)
    assert main(["time", str(source), "--rounds", "2", "--output", str(report)]) == 2
    assert names(tmp_path) == sorted([source.name, report.name]) and report.read_bytes() == b"existing"


@pytest.mark.parametrize("interrupted", [True, False])
def test_timing_keeps_its_last_complete_round_after_an_interrupted_write(tmp_path, monkeypatch, interrupted):
    import errno
    import json

    from faster_tflite import cli

    source = attention(tmp_path / "full.tflite")
    report = tmp_path / "time.json"
    save = cli._timing_report

    def stop(path, data):
        if data["rounds"] == 2:
            if interrupted:
                raise KeyboardInterrupt
            raise OSError(errno.ENOSPC, "No space left on device")
        save(path, data)

    monkeypatch.setattr(cli, "_timing_report", stop)
    assert main(["time", str(source), "--rounds", "2", "--output", str(report)]) == (130 if interrupted else 2)
    assert names(tmp_path) == sorted([source.name, report.name])
    assert json.loads(report.read_text())["rounds"] == 1
