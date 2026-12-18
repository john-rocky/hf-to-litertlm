#!/usr/bin/env python3
"""Use the source identity instead of the builder's random UUID and clock."""
import os

from litert_lm_builder import litertlm_builder as lb
from litert_lm_builder.litertlm_builder_cli import run


def metadata(system_metadata):
    kept = [m for m in system_metadata if m.key not in ("uuid", "creation_timestamp")]
    return kept + [lb.Metadata(key=key, value=os.environ[key.upper()], dtype=lb.DType.STRING)
                   for key in ("uuid", "creation_timestamp")]


if __name__ == "__main__":
    lb.populate_system_metadata = metadata
    run()
