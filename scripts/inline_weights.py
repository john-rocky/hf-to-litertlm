"""Inline flags for builder output and launchers with multi-word CLI commands."""
import inspect
import subprocess
import sys

from bundle_types import inline_pack_flags


def inline_flags(command, subcommand="pack"):
    """Probe the actual packer, including any interpreter or uvx prefix."""
    if subcommand == "pack" and len(command) == 1:
        return inline_pack_flags(command[0])
    help_text = subprocess.run([*command, subcommand, "--help"], check=True,
                               capture_output=True, text=True).stdout
    return ["--weights-in-model-graph=true"] if "--weights-in-model-graph" in help_text else []


def builder_flags(builder):
    return inline_flags([builder], "output")


def inline_export_options():
    """Leave family-specific defaults alone on historical HF exporters."""
    from litert_torch.generative.export_hf.export import export

    return {"externalize_weights": False} if "externalize_weights" in inspect.signature(export).parameters else {}


def inline_export_flags():
    return ["--externalize_weights=False"] if inline_export_options() else []


if __name__ == "__main__":
    if sys.argv[1] == "export_hf":
        print(*inline_export_flags())
    else:
        print(*inline_flags(sys.argv[2:], sys.argv[1]))
