"""Add shorter forms to a LiteRT-LM model section."""

from collections import Counter
import io
import mmap
from pathlib import Path
import re
import tempfile

import flatbuffers
import numpy as np
from litert_lm_builder import externalize_tflite_flatbuffer, litertlm_core as core
from litert_lm_builder import litertlm_header_schema_py_generated as header_schema
from litert_lm_builder.litertlm_peek import get_model_type, read_litertlm_header

from .cut import compare_cut, compare_on_random_inputs, cut
from .model import (
    Error, Model, append_buffer, digest, ensure_destination, equal_payloads, fixed, items, name, schema,
    shape, staging, write_verified,
)
from .transforms import join


MODEL = header_schema.AnySectionDataType.TFLiteModel
WEIGHTS = header_schema.AnySectionDataType.TFLiteWeights
WEIGHT_GROUP = "tflite_weights"
MIN_DB = 60
AOT = "Choose a bundle with portable TFLite graphs because this bundle contains a chip-compiled model section"


def _mapped(path):
    with path.open("rb") as stream:
        return mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)


def _pack(obj):
    builder = flatbuffers.Builder(1024)
    builder.Finish(obj.Pack(builder))
    return builder.Output()


def _entries(get, count):
    # Builder 0.21.0's generated KeyValuePairT unpacker misspells VdataCreator.
    return [header_schema.KeyValuePairT(item.Key(), item.ValueType(),
                                      header_schema.VdataCreator(item.ValueType(), item.Value()))
            for item in map(get, range(count))]


class BundleFile:
    def __init__(self, path):
        self.data = _mapped(path)
        self.prefix = self.data[:core.HEADER_END_LOCATION_BYTE_OFFSET]
        header_end = int.from_bytes(self.data[len(self.prefix):core.HEADER_BEGIN_BYTE_OFFSET], "little")
        if not core.HEADER_BEGIN_BYTE_OFFSET < header_end <= len(self.data):
            raise Error(f"Provide a bundle with a complete header in {path}")
        header = read_litertlm_header(str(path), io.StringIO())
        system = header.SystemMetadata()
        metadata = None
        if system is not None:
            entries = None if system.EntriesIsNone() else _entries(system.Entries, system.EntriesLength())
            metadata = header_schema.SystemMetadataT(entries)
        directory = header.SectionMetadata()
        self.sections, self.types, self.payloads = [], [], []
        end = header_end
        for i in range(directory.ObjectsLength()):
            section = directory.Objects(i)
            begin, stop = section.BeginOffset(), section.EndOffset()
            if not end <= begin <= stop <= len(self.data):
                raise Error(f"Provide valid bundle section offsets in {path}")
            entries = None if section.ItemsIsNone() else _entries(section.Items, section.ItemsLength())
            self.sections.append(header_schema.SectionObjectT(entries, begin, stop, section.DataType()))
            self.types.append(get_model_type(section))
            self.payloads.append(memoryview(self.data)[begin:stop])
            end = stop
        self.header = header_schema.LiteRTLMMetaDataT(metadata, header_schema.SectionMetadataT(self.sections))

    def write(self, path, replacements, model_index):
        # Use the builder's wire schema directly so protobuf metadata and opaque sections
        # can be copied verbatim. A TOML round trip reserializes them.
        sections, payloads, changed = list(self.sections), list(self.payloads), []
        for i, replacement in replacements.items():
            payload = _mapped(replacement)
            if i == len(sections):
                model_type = next(item for item in self.sections[model_index].items
                                  if name(item.key) == "model_type")
                sections.append(header_schema.SectionObjectT(items=[model_type], dataType=WEIGHTS))
                payloads.append(payload)
                changed.append(f"TFLiteWeights {name(model_type.value.value)}")
            elif not equal_payloads(payloads[i], payload):
                payloads[i] = payload
                kind = core.any_section_data_type_to_string(sections[i].dataType)
                changed.append(f"{kind} {self.types[i] or f'#{i}'}")
                for item in items(sections[i].items):
                    if name(item.key) == "sha256":
                        item.value.value = digest(payload).hex().encode()

        self.header.sectionMetadata.objects = sections
        for section in sections:
            section.beginOffset = section.endOffset = 1
        start = core.HEADER_BEGIN_BYTE_OFFSET
        block = core.BLOCK_SIZE
        first = (start + len(_pack(self.header)) + block - 1) // block * block
        with path.open("wb") as stream:
            end = first
            for section, payload in zip(sections, payloads, strict=True):
                offset = (end + block - 1) // block * block
                stream.seek(offset)
                stream.write(payload)
                section.beginOffset, section.endOffset = offset, stream.tell()
                end = section.endOffset
            stream.truncate(end)
            packed = _pack(self.header)
            if start + len(packed) > first:
                raise Error("The rebuilt bundle header exceeds its reserved space")
            stream.seek(0)
            stream.write(self.prefix)
            stream.write((start + len(packed)).to_bytes(8, "little"))
            stream.write(packed)

        output = BundleFile(path)
        if (output.prefix != self.prefix or _pack(output.header) != packed
                or len(output.payloads) != len(payloads)
                or any(not equal_payloads(a, b) for a, b in zip(output.payloads, payloads))):
            raise Error("The rebuilt bundle failed its section and metadata check")
        return len(output.data), changed


def _portable(payload):
    if payload[4:8] != b"TFL3":
        raise Error(AOT)
    graph = schema.Model.GetRootAs(payload)
    if (any(graph.OperatorCodes(i).CustomCode() == b"DISPATCH_OP" for i in range(graph.OperatorCodesLength()))
            or any(graph.Metadata(i).Name() == b"LiteRtStamp" for i in range(graph.MetadataLength()))):
        raise Error(AOT)
    return graph


def _inline(source, owner, weights):
    model = source.model
    entries = {entry.id: entry for entry in items(model.externalBuffers)}
    restored = {}
    for graph in model.subgraphs:
        for tensor in graph.tensors:
            identifier = tensor.externalBuffer
            if not identifier:
                continue
            entry = entries.get(identifier)
            groups = items(model.externalBufferGroups)
            if entry is None or not 0 <= entry.group < len(groups):
                raise Error("Provide a graph with valid external weight references")
            group, _, target = name(groups[entry.group].name).partition(":")
            key = target or owner
            payload = weights.get(key) if group == WEIGHT_GROUP else None
            end = entry.offset + entry.length
            if (payload is None or end > len(payload) or not entry.length
                    or name(entry.packing) not in ("", "unpacked")):
                raise Error("Provide a bundle with all external weights in unpacked form")
            region = key, entry.offset, end
            if region not in restored:
                restored[region] = append_buffer(model, np.frombuffer(payload[entry.offset:end], np.uint8))
            tensor.buffer, tensor.externalBuffer = restored[region], 0
    model.externalBuffers = model.externalBufferGroups = None


def _form(source, signature, axes):
    candidates = []
    has_dimensions = False
    for key, sig in source.signatures.items():
        if signature is not None and key != signature:
            continue
        tensors = source.model.subgraphs[sig.graph].tensors
        inputs = {label: tensors[i] for label, i in sig.inputs.items()}
        if not all(fixed(t) for t in inputs.values()):
            continue
        counts = Counter(d for t in inputs.values() for d in set(shape(t)) if d > 1)
        has_dimensions |= bool(counts)
        suffix = re.fullmatch(r"(.*?)([0-9]+)", key)
        if axes:
            dimensions = set()
            for label, selected in axes.items():
                dims = shape(inputs[label]) if label in inputs else ()
                dimensions.update(dims[a] if -len(dims) <= a < len(dims) else 0 for a in selected)
        elif suffix and int(suffix[2]) in counts:
            dimensions = {int(suffix[2])}
        else:
            repeats = max(counts.values(), default=0)
            dimensions = {d for d, count in counts.items() if count == repeats}
        if len(dimensions) == 1 and (length := next(iter(dimensions))) > 1:
            prefix = suffix[1] if suffix and int(suffix[2]) == length else key + "_"
            candidates.append((length, key, prefix))
    if signature is not None and signature not in source.signatures:
        raise Error(f"Choose a signature from {', '.join(source.signatures)}")
    if not candidates:
        if has_dimensions:
            if axes:
                raise Error("Choose input axes that have the same fixed length")
            raise Error("Use --axis to identify the fixed length of the signature")
        raise Error("The selected model section has no fixed-length signature")
    if len({prefix for _, _, prefix in candidates}) > 1:
        raise Error("Use --signature to choose the fixed-length form to shorten")
    return min(candidates)


def bundle(src, dst, lengths, model_type, signature, axes, inputs):
    ensure_destination(dst, [src])
    original = BundleFile(src)
    models, weights = {}, {}
    for i, (section, owner) in enumerate(zip(original.sections, original.types, strict=True)):
        if section.dataType == MODEL:
            models[i] = _portable(original.payloads[i])
        elif section.dataType == WEIGHTS:
            if owner in weights:
                raise Error("Provide a bundle with one weight section per model type")
            weights[owner] = i
    selected = [i for i in models if model_type is None or
                name(original.types[i]).removeprefix("tf_lite_") == model_type.removeprefix("tf_lite_")]
    there = ", ".join(name(original.types[i]).removeprefix("tf_lite_") for i in models)
    if not selected:
        raise Error(f"The requested TFLite model section is missing from the bundle, which has {there or 'none'}")
    if len(selected) != 1:
        raise Error(f"Use --model-type to select one TFLite model section from the bundle, which has {there}")
    index = selected[0]
    owner = original.types[index]

    with tempfile.TemporaryDirectory(prefix=f".{dst.name}.", dir=dst.parent) as directory:
        work = Path(directory)
        extracted, full, joined = (work / f"{label}.tflite" for label in ("extracted", "full", "joined"))
        extracted.write_bytes(original.payloads[index])
        source = Model(extracted)
        old, key, prefix = _form(source, signature, axes)
        if lengths[-1] >= old:
            raise Error(f"Choose lengths smaller than {old} for signature {key}")
        _inline(source, owner, {k: original.payloads[i] for k, i in weights.items()})
        write_verified(full, source.model, source.archive())
        originals = [key, *(k for k in source.signatures if k != key)]
        specs = [f"{k}={full}:{k}" for k in originals]
        notes = set()
        for length in lengths:
            label, short = f"{prefix}{length}", work / f"{length}.tflite"
            if label in source.signatures:
                raise Error(f"Signature {label} already exists in the selected model section")
            try:
                result = cut(full, short, old, length, key, axes)
                # Check the shipped CPU execution path, including XNNPACK.
                if inputs:
                    rows = compare_cut(full, short, inputs, key)
                else:
                    # The runtime uses a form up to its last place, so it has to be right when it is full.
                    rows, most = compare_on_random_inputs(full, short, key, old, axes, (length, length), MIN_DB)
                for case, output, (db, *_) in rows:
                    if not db >= MIN_DB:
                        raise Error(f"the outputs differ on {case} for {output}, with agreement of {db:.2f} dB")
                if not rows or not inputs and not most:
                    raise Error("random inputs did not settle whether the outputs agree, so use --inputs")
            except (Error, KeyError, OSError, RuntimeError, ValueError) as error:
                raise Error(f"The {length}-entry form failed its check ({error})") from error
            notes.update(result["notes"])
            specs.append(f"{label}={short}:{key}")
        forms = join(joined, specs)["signatures"]
        replacements = {index: joined}
        if owner:
            weight_index = weights.get(owner)
            shared = (WEIGHT_GROUP + ":" + owner).encode()
            existing = None
            if weight_index is not None and any(
                graph.ExternalBufferGroups(j).Name() == shared
                for i, graph in models.items() if i != index
                for j in range(graph.ExternalBufferGroupsLength())
            ):
                existing = work / "shared.weights"
                existing.write_bytes(original.payloads[weight_index])
            external = work / "external"
            externalize_tflite_flatbuffer.externalize(joined, external, WEIGHT_GROUP, 256, existing_weights=existing)
            replacements[index] = external / "model.tflite"
            weights_file = external / WEIGHT_GROUP
            if weights_file.stat().st_size:
                replacements[len(original.sections) if weight_index is None else weight_index] = weights_file
        if list(Model(replacements[index]).signatures) != forms:
            raise Error("The rebuilt model failed its signature check")
        with staging(dst, [src]) as staged:
            size, changed = original.write(staged, replacements, index)

    for section in changed:
        print(f"Changed section {section}.")
    for note in sorted(notes):
        print(note)
    print(f"Bundle size {len(original.data):,} to {size:,} bytes.")
    print(f"Forms {', '.join(forms)}.")
    print("For text embeddings, LiteRT-LM picks the smallest form that fits.")
