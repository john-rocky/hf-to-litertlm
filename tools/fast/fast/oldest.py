"""The first LiteRT-LM that opens a file. A file says it in its notes about the model."""
from google.protobuf.message import DecodeError
from litert_lm_builder.runtime.proto.embedding_metadata_pb2 import EmbeddingMetadata
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

from .container import KIND_NAMES
from .errors import Unusable
from .forms import OLDEST_RUNTIME, version


def notes_about_model(kind, data):
    """The notes about the model as a message, or None for a section of another kind. Only an engine for embeddings reads the notes for one: where other bytes
    stand under that name, as in one public file, a text model is not damaged."""
    proto = {"LlmMetadataProto": LlmMetadata, "EmbeddingMetadataProto": EmbeddingMetadata}.get(KIND_NAMES.get(kind, kind))
    if proto is None:
        return None
    try:
        return proto.FromString(bytes(data))
    except DecodeError:
        if proto is EmbeddingMetadata:
            return None
        raise Unusable("the file is damaged: its notes about the model can not be read") from None


def oldest_runtime(container, first=OLDEST_RUNTIME):
    """The first runtime that can open the new file: `first`, for its graph, or a later one if the old file asks for it."""
    found = (notes_about_model(s.number, container.data(s)) for s in container.sections if "MetadataProto" in s.kind)
    asked = [notes.min_runtime_version for notes in found if notes is not None and notes.min_runtime_version]
    return max([first, *asked], key=version)


def with_oldest_runtime(kind, data, first=OLDEST_RUNTIME):
    """The notes about the model, with the first runtime that can open the file."""
    notes = notes_about_model(kind, data)
    if notes is None:
        return data
    if notes.min_runtime_version and version(notes.min_runtime_version) >= version(first):
        return data
    notes.min_runtime_version = first
    return notes.SerializeToString(deterministic=True)
