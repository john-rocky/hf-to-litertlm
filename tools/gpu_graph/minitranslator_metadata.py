#!/usr/bin/env python3
"""Set MiniTranslator-2B's context limit and model type in a freshly swapped bundle."""
import argparse
from pathlib import Path

from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata
from litertlm_section_swap import litertlm_core, read_header


def update(path):
    sections = [o for o in read_header(path).sectionMetadata.objects
                if litertlm_core.any_section_data_type_to_string(o.dataType) == "LlmMetadataProto"]
    if len(sections) != 1:
        raise ValueError("expected one LlmMetadataProto section")
    section = sections[0]
    size = section.endOffset - section.beginOffset
    with path.open("r+b") as f:
        f.seek(section.beginOffset)
        old = f.read(size)
        md = LlmMetadata.FromString(old)
        if len(old) != size or md.SerializeToString() != old:
            raise ValueError("LlmMetadata does not round-trip byte for byte")
        if md.max_num_tokens != 4096 or not md.llm_model_type.HasField("generic_model"):
            raise ValueError("expected max_num_tokens=4096 and generic_model")
        md.max_num_tokens = 2048
        md.llm_model_type.minicpm5.SetInParent()  # replaces generic_model in the oneof
        new = md.SerializeToString()
        if len(new) != size:
            raise ValueError("cannot change the section length in place")
        f.seek(section.beginOffset)
        f.write(new)
        f.seek(section.beginOffset)
        if f.read(size) != new:
            raise OSError("LlmMetadata readback failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="new .litertlm file to edit in place")
    update(parser.parse_args().bundle)
