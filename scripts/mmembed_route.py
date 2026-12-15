"""Pinned Mistral Multimodal Embed 1B route, including its paired CPU check."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "mmembed_work"
MODEL = "mistralai/Mistral-Multimodal-Embed-1B"
PIN = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
MEDIA = "efb6abb3c548c395a31062c6f64a798ea57381aa"
TASK = "multimodal-embed"
ARTIFACTS = ("text.tflite", "image.tflite", "text.litertlm", "tokenizer.json", "LICENSE")
CHECKS = ("comparison.json", "card.json", "reference.npz", "embeddings.npz", "inputs.npz",
          "phone-texts.txt", "phone-reference.npy")


def run(cv, args, report, out):
    command = cv.lock_command(MODEL, PIN, TASK, args.recipe)

    def refuse(reason, detail):
        cv.refuse(report, "mmembed_" + reason, detail, command)

    def stage(name):
        report["stage"] = name
        cv.write_report(report)

    if args.model != MODEL or args.revision not in (None, PIN):
        refuse("source", f"Expected {MODEL} at {PIN}")
    if args.recipe not in ("float32", "int8"):
        refuse("precision", "Choose float32 or int8")
    if args.reference or args.source_check or args.check_script or args.smoke or args.curated:
        refuse("check", "This route checks paired text and image embeddings")
    if not (args.check or args.build_only):
        try:
            import cv2  # noqa: F401
        except ImportError:
            cv.refuse(report, "mmembed_dependency", "The reference uses OpenCV", "uv sync --extra segmentation")

    hashes = json.loads((WORK / "source.json").read_text())
    names = ["LICENSE", "config.json", "preprocessor_config.json"] if args.check else list(hashes)
    local = os.getenv("MMEMBED_SNAPSHOT")
    if local:
        root = Path(local).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(MODEL, revision=PIN, allow_patterns=names, token=False))
    for name in names:
        path = root / name
        if not path.is_file() or cv.sha256_file(path) != hashes[name]:
            refuse("digest", f"Missing or different pinned file {name}")

    report.update(revision=PIN)
    report["decisions"].update(task=TASK, model_type="mistral_contrastive", verified_source=names,
                               text_length=64, image_size=448, check_backend="cpu")
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    from mmembed_writer import export
    out = out.resolve()
    with TemporaryDirectory(dir=out) as scratch:
        temp = Path(scratch)
        if not args.build_only:
            stage("reference")
            assets = Path(os.environ.get("MMEMBED_ASSETS", temp / "assets")).resolve()
            base = f"https://raw.githubusercontent.com/mistralai/mistral-multimodal-embed/{MEDIA}/assets"
            for name, digest in json.loads((WORK / "assets.json").read_text()).items():
                path = assets / name
                if "MMEMBED_ASSETS" not in os.environ:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    urlretrieve(f"{base}/{name}", path)
                if not path.is_file() or cv.sha256_file(path) != digest:
                    refuse("asset", f"Missing or different reference asset {name}")
            # Give AutoModel only the reviewed files, even in a local snapshot
            # with other code, adapters or weight shards.
            reviewed = temp / "clipstral"
            reviewed.mkdir()
            for name in names:
                (reviewed / name).symlink_to((root / name).resolve())
            subprocess.run([sys.executable, WORK / "reference.py", reviewed, assets, temp], check=True,
                           env={**os.environ, "HF_HUB_OFFLINE": "1"})
        stage("export")
        export(root, temp, args.recipe, cv.pin_system_metadata)
        for name in ("tokenizer.json", "LICENSE"):
            shutil.copyfile(root / name, temp / name)
        if not args.build_only:
            stage("compare")
            shutil.copyfile(WORK / "texts.txt", temp / "phone-texts.txt")
            result = subprocess.run([sys.executable, WORK / "check.py", temp, assets, args.recipe])
            if result.returncode:
                if (temp / "comparison.json").exists():
                    (temp / "comparison.json").replace(out / "failed-comparison.json")
                cv.fail("Mistral multimodal embedding comparison failed", stage="compare", code=1)
            report["comparison"] = str(out / "comparison.json")
        stage("pack")
        files = {name: dict(size=(temp / name).stat().st_size, sha256=cv.sha256_file(temp / name))
                 for name in ARTIFACTS}
        dependencies = [Path(__file__), ROOT / "scripts/mmembed_writer.py", ROOT / "scripts/wemm_writer.py",
                        ROOT / "embedding_engine_work/gate_embedding_engine.py", *WORK.glob("*.py"),
                        WORK / "assets.json", WORK / "texts.txt"]
        scripts = {p.relative_to(ROOT).as_posix(): cv.sha256_file(p) for p in sorted(dependencies)}
        lock = out / (MODEL.split("/")[-1] + ".lock.json")
        publish = ARTIFACTS if args.build_only else ARTIFACTS + CHECKS
        for name in publish:
            (temp / name).replace(out / name)
        cv.write_lock(lock, dict(lock_version=cv.LOCK_VERSION, task=TASK, command=command,
                                 source=dict(repo=MODEL, revision=PIN, files=hashes),
                                 recipe=dict(id=args.recipe, scripts=scripts),
                                 toolchain=cv.toolchain_info(), converter=cv.converter_info(), artifacts=files))
        report.update(status="built" if args.build_only else "converted_pass", stage=None, lock=str(lock))
        cv.write_report(report)
        print(f"{report['status']} {out}")
    return 0
