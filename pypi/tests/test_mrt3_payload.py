from pathlib import Path
import runpy


def test_codec_and_reference_are_packaged():
    root = Path(__file__).resolve().parents[2]
    payload = set(runpy.run_path(str(root / "pypi/build.py"))["PAYLOAD"])
    work = root / "mrt3_work"
    required = {p.relative_to(root).as_posix() for p in work.glob("*.py")}
    required.update(p.relative_to(root).as_posix() for p in (work / "fixtures").iterdir())
    required.update(
        {
            "mrt3_work/source/uv.lock",
            "mrt3_work/source/pyproject.toml",
            "scripts/mrt3_route.py",
            "mrt3_work/phone/once.cc",
            "mrt3_work/phone/ordinals.py",
            "mrt3_work/LICENSE",
            "mrt3_work/ATTRIBUTION.md",
            "mrt3_work/source-sha256.json",
        }
    )
    assert required <= payload
    assert all((root / p).is_file() for p in required)



def test_midi_recipe_files_are_packaged():
    root = Path(__file__).resolve().parents[2]
    payload = set(runpy.run_path(str(root / "pypi/build.py"))["PAYLOAD"])
    required = {p.relative_to(root).as_posix() for p in (root / "mrt2_work").iterdir() if p.is_file()}
    assert required | {"docs/mrt2.md", "mrt3_work/variants.py"} <= payload
