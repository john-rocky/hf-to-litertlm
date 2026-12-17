"""The route must work with a non-UTF-8 default text encoding."""
import ast
import io
import locale
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ocr_check


def route_sources():
    paths = [ROOT / "scripts/ocr_check.py", *ROOT.glob("scripts/paddleocr_vl_*.py"),
             *ROOT.glob("ocr_pages/*.py"), *ROOT.glob("tests/test_ocr_*.py"),
             *ROOT.glob("tests/test_paddle*.py")]
    for path in paths:
        yield path, path.read_text(encoding="utf-8")
    # Include the Python snippets that verify the SDK and write the build manifest.
    build = ROOT / "ocr_pages/build_reader.sh"
    for source in re.findall(r"<<'PY'\n(.*?)\nPY\n", build.read_text(encoding="utf-8"), re.S):
        yield build, source


def test_route_text_io():
    errors = []
    for path, source in route_sources():
        for call in ast.walk(ast.parse(source)):
            if not isinstance(call, ast.Call):
                continue
            func = call.func
            name = getattr(func, "attr", getattr(func, "id", None))
            if name not in {"open", "read_text", "write_text"}:
                continue
            options = {kw.arg: getattr(kw.value, "value", None) for kw in call.keywords}
            if name == "open":
                if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "Image":
                    continue  # Pillow decodes binary image files.
                index = 0 if isinstance(func, ast.Attribute) else 1
                mode = options.get("mode", getattr(call.args[index], "value", "") if len(call.args) > index else "")
                if isinstance(mode, str) and "b" in mode:
                    continue
            if options.get("encoding") != "utf-8" or (name == "write_text" and options.get("newline") != "\n"):
                errors.append(f"{path.relative_to(ROOT)}:{call.lineno} {ast.unparse(call)}")
    assert not errors, "\n".join(errors)


def test_fixtures_cp1252(monkeypatch):
    monkeypatch.setattr(locale, "getencoding", lambda: "cp1252")
    # CPython's native default bypasses the Python locale module. Patch pathlib's
    # encoding selection too, so an omitted encoding really would use cp1252.
    monkeypatch.setattr(io, "text_encoding", lambda encoding, *args: encoding or locale.getencoding())
    rows = list(ocr_check.fixtures(ocr_check.EXTRA))
    assert len(rows) == 17
    chinese, = (row for row in rows if row["language"] == "zh")
    assert "error" not in chinese and "社区图书馆通知" in chinese["units"]
