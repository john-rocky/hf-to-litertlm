"""Exercise the page checks in the worker environment with small controlled outputs."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "openocr_work"))
import check
import contract
import ocr
from graph import Graph
from safetensors.numpy import save_file


def main(work):
    det = dict(image_size=1600, stride=4, score_threshold=0.2, nms_threshold=0.5, max_candidates=2)
    rec = dict(characters=["blank", "x"])
    for name, cfg in (("det", det), ("rec_ctc", rec)):
        (work / name).mkdir()
        contract.save(work / name / "config.json", cfg)
    contract.save(work / "source.json", {})
    pages = [dict(file=name, language=lang, units=["x"]) for name, lang in
             [("paragraph.png", "en"), ("chinese.png", "zh"), ("table.png", "en")]]
    contract.save(work / "coverage.json", dict(pages=["chinese.png"]))
    box = dict(quad=[[0, 0], [8, 0], [8, 8], [0, 8]])
    reference = {k: {p["file"]: dict(regions=[box], text=["x"]) for p in pages}
                 for k in contract.canvases(det)}
    # A perfect in-scope original with poor text elsewhere.
    reference["full"]["paragraph.png"]["text"] = ["wrong"]
    reference["scene"]["paragraph.png"] = dict(regions=[], text=[])
    contract.save(work / "reference.json", dict(pages=reference, square_max={}))
    save_file({}, work / "model.safetensors")

    class Reader:
        config = dict(shapes=contract.canvases(det))

        def detect(self, name, profile, observe):
            self.lines = reference[profile][name]["text"]
            regions = reference[profile][name]["regions"]
            observe({}, np.zeros(1), dict(count=len(regions)))
            return regions

        def recognize(self, crops, observe=None):
            if observe and crops:
                observe({}, np.zeros(1), dict(count=len(crops)))
            return [(line, 1) for line in self.lines]

    for case in ("overflow", "nonfinite", "structure", "bad_original", "missing", "no_strips"):
        kit = work / case
        kit.mkdir()
        attempts = []

        def export(source, path, cfg, precision, scales):
            attempts.append(precision)
            if case == "structure":
                raise ValueError("bad shape")
            if case == "overflow":
                graph = Graph(work, precision)
                graph.start("ctc")
                graph.weight(np.float32([70000]), "bias")
            if case == "nonfinite" and precision == "fp16":
                ocr.run(lambda: {"output": np.float32([np.inf])}, {})

        if case == "bad_original":
            reference["full"]["chinese.png"]["text"] = [""]
        else:
            reference["full"]["chinese.png"]["text"] = ["x"]
        if case == "missing":
            for p in reference["scene"].values():
                p.update(regions=[], text=[])
        if case == "no_strips":
            for profile in reference.values():
                for name, p in profile.items():
                    p.update(regions=[box], text=["x"])
        contract.save(work / "reference.json", dict(pages=reference, square_max={}))
        with (
            patch.object(check, "pages", return_value=pages),
            patch.object(check.export_det, "export"),
            patch.object(check.export_rec, "export", export),
            patch.object(check, "prove", return_value={}),
            patch.object(ocr.H, "_read", side_effect=lambda path, color: path.name),
            patch.object(ocr, "crop", side_effect=lambda rgb, regions: [np.zeros(1) for r in regions]),
            patch.object(ocr, "OCR", return_value=Reader()),
        ):
            if case == "structure":
                try:
                    check.check(work, work, kit)
                except ValueError as exc:
                    assert str(exc) == "bad shape" and attempts == ["fp16"]
                    continue
                raise AssertionError("structural error accepted")
            if case == "no_strips":
                with patch.object(Reader, "recognize", return_value=[("x", 1)]):
                    result = check.check(work, work, kit)
                assert result["missing_example"] and "strips" in result["reason"]
                continue
            result = check.check(work, work, kit)
        if case == "bad_original":
            assert result["reason"] == "the original does not read the check pages"
        elif case == "missing":
            assert result["missing_example"] and "det_scene" in result["reason"]
        else:
            assert attempts == ["fp16", "fp32"] and case in result["mixed_failure"]["reason"]
            assert result["passed"] and result["default"] == "scene"
            assert result["examples"]["det_scene"]["page"] == "chinese.png"
            assert result["examples"]["det_document"]["page"] == "paragraph.png"
            assert result["original_full"]["chars"] == 1
            for row in result["signatures"].values():
                assert row["pages"] == len(pages) and row["truth"]["chars"] == 1


if __name__ == "__main__":
    main(Path(sys.argv[1]))
