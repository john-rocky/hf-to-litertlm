"""Make the picture sections before the language model gets its name."""
import argparse
import math
import re
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import check_pictures, check_qwen_eye, forms, hf_config, metadata, pack, picture_chat, picture_graph, pixtral, progress, qwen_eye, qwen_graph, read_hf
from . import check_minicpm, check_ocr, check_picture_numbers, minicpm_eye, minicpm_graph, ocr, ocr_eye, ocr_graph
from .given import opened
from .picture_numbers import ACCUM, HALF
from .arguments import CPU_TABLE, above_zero, picture_forms
from .container import Container
from .embedder import table_of
from .errors import Refused, Unusable
from .media import Media, RUNS_ON, SECTIONS, own_file

BUDGETS = {"phone": 196, "computer": 784}
ENCODER, ADAPTER = SECTIONS["picture"].values()
HALF_CELLS = 64  # The check of half precision follows each sum number by number.
PIXTRAL_OR_QWEN = {CPU_TABLE, ACCUM, *picture_graph.TILED}


def text_only(container, command):
    if any(s.model_type in (ENCODER, ADAPTER) for s in container.sections):
        raise Refused(f"{command} needs a text-only file. Use a base file without pictures.")


def drafted(container):
    """Decoder notes of a picture file with drafts."""
    if any(s.model_type == ENCODER for s in container.sections):
        return next((s.items for s in container.sections if "model_drafts" in s.items), None)


def budget(value):
    return tuple(sorted({BUDGETS[x] if x in BUDGETS else above_zero(x) for x in value.split(",")}))


def grid(text):
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Give rows x columns, such as 3x2.")
    return tuple(map(above_zero, parts))


def options(parser):
    parser.add_argument("--picture-mode", choices=("4x", "16x", "prepared"),
                        help="MiniCPM patches per token (default from the checkpoint). prepared: DeepSeek-OCR reads tiled images made by ocr_eye.prepare_page")
    parser.add_argument("--picture-grid", type=grid, metavar="ROWSxCOLS",
                        help="MiniCPM overview and 2 to 9 fixed slices. Give a square cell count per slice. Other aspect ratios stretch to fit.")
    parser.add_argument("--pictures", action="store_true",
                        help="build the picture encoder for Pixtral, LightOn OCR, Qwen 3.5, Qwen3-VL, MiniCPM-V, MiniCPM-OCR, DeepSeek-OCR, Unlimited-OCR or Unlimited-SVG")
    parser.add_argument("--picture-cells", type=budget, metavar="SIZE[,SIZE...]",
                        help="with --pictures, phone (196 cells), computer (784), or a positive cell count. Pixtral and Qwen default to phone. "
                             "MiniCPM defaults to 64 cells at 16x or 256 at 4x per view or slice. "
                             "For DeepSeek-OCR, Unlimited-OCR or Unlimited-SVG choose one of 256 (default), 656, 856 or 1156. "
                             "The runtime can enlarge a small picture before choosing the smallest size that fits.")
    parser.add_argument("--picture-default", type=above_zero, metavar="SIZE",
                        help="which of several --picture-cells a request takes that names none (default the largest). The runtime opens no larger one "
                             "unless the engine gets max_vision_tokens_per_image")
    parser.add_argument("--picture-bits", type=int, choices=(8, 16), help="bits per encoder weight with --pictures (default 8)")
    parser.add_argument("--picture-weights", choices=("outside", "inside"),
                        help="with --pictures or --media, where the large matrices of these graphs lie. outside (default): in a section of their own, which needs less "
                             "memory on a GPU. inside (default with --path cpu): in the graph, for a CPU, which can compute with outside matrices of 8 bits less exactly")


def choose(a):
    a.picture_forms = frozenset(picture_forms(a.form))
    if not getattr(a, "pictures", False):
        if getattr(a, "picture_grid", None) or getattr(a, "picture_mode", None):
            raise Unusable("--picture-grid and --picture-mode need --pictures.")
        if a.picture_forms:
            raise Unusable("Picture forms need --pictures.")
        if getattr(a, "picture_weights", None) and not getattr(a, "media", None):
            raise Unusable("--picture-weights needs --pictures or --media.")
        if any(getattr(a, name, None) for name in ("picture_cells", "picture_default", "picture_bits")):
            raise Unusable("--picture-cells, --picture-default and --picture-bits need --pictures.")
        return
    if str(getattr(a, "model", "")).endswith(".litertlm") and Path(a.model).is_file():
        raise Unusable("Build pictures from the original checkpoint with model --pictures before adding drafts.")
    if a.media or a.spread or a.layers_from or a.type != "generic_model":
        raise Unusable("Use --pictures without --media, --spread, --layers-from or another --type.")
    if a.runtime:
        try:
            if forms.version(forms.wanted(a.runtime)) < forms.version("0.21.0"):
                raise Unusable("Pictures need LiteRT-LM 0.21.0 or later.")
        except forms.LedgerError as error:
            raise Unusable(str(error)) from None
    a.automatic_cells = a.default_cells = not a.picture_cells
    a.picture_cells = a.picture_cells or (BUDGETS["phone"],)
    a.picture_bits = a.picture_bits or 8
    if not a.automatic_cells and (usual := getattr(a, "picture_default", None)) and usual not in a.picture_cells:
        raise Unusable(f"--picture-default {usual} has to be one of the sizes of --picture-cells: {', '.join(map(str, a.picture_cells))}.")


def memory(c):
    """Estimate live tensors with two attention maps and without backend-specific packing. A GPU keeps the tensors of every size."""
    if isinstance(c, minicpm_eye.Vision):
        return minicpm_eye.memory(c)
    if isinstance(c, ocr_eye.Vision):
        return ocr_graph.costs(c)
    estimate = qwen_eye.memory if isinstance(c, qwen_eye.Vision) else pixtral_memory
    sizes = [one for _, one in c.graphs()]
    *smaller, found = map(estimate, sizes)
    more = sum(x["live_bytes"] for x in smaller)
    extra = sum(picture_graph.mask_constants(one) for one in sizes[:-1])
    if isinstance(c, qwen_eye.Vision):
        extra += 4*c.head*sum(c.smaller)
    extra = 4*extra + len(smaller)*found.pop("scale_bytes")
    largest = max(x["attention_bytes"] for x in (*smaller, found))
    if "largest_bytes" in found:
        found["largest_bytes"] = max(x["largest_bytes"] for x in (*smaller, found))
    # Each signature has its own DEQUANTIZE outputs even when the input buffers are shared.
    expanded = sum(x["expanded_bytes"] for x in (*smaller, found))
    live, stored = found["live_bytes"] + more, found["stored_bytes"] + extra
    return found | dict(live_bytes=live, stored_bytes=stored, attention_bytes=largest,
                        expanded_bytes=expanded, estimated_bytes=stored+live+expanded)


def check_page(model, image):
    if not model.image_enabled or (model.image_tensor_height, model.image_tensor_width) != image:
        raise Refused("The file has the wrong page size.")
    mark = picture_chat.PAD
    try:
        separated = re.split(model.delimiter_regex, "a" + mark + mark + "b")
        correct = re.fullmatch(model.image_token_regex, mark) and separated == ["a", mark, "", mark, "b"]
        # Two adjacent pages leave an empty part. The question begins with a newline.
        for text in ("", "a", "\nRead page 2"):
            if re.fullmatch(model.image_token_regex, text) or re.split(model.delimiter_regex, text) != [text]:
                correct = False
    except re.error:
        correct = False
    if not correct or model.add_image_end:
        raise Refused("The file has the wrong image marks for a document.")


def parts_note(c, model):
    """Compare every attention shape in the encoder with the default cuts."""
    name = next((s for s in c.forms if s.startswith("picture_parts.")), None)
    if not name:
        return
    if tiles := picture_graph.TILED.intersection(c.forms):
        return f"{min(tiles)} takes precedence over {name}."
    rows = ocr_graph.query_rows if isinstance(c, ocr_eye.Vision) else picture_graph.map_rows
    for sub in model.subgraphs:
        for op in sub.operators:
            if model.operatorCodes[op.opcodeIndex].builtinCode == picture_graph.OP.SOFTMAX:
                _, heads, _, n = map(int, sub.tensors[op.outputs[0]].shape)
                if rows(heads, n, c.forms) != rows(heads, n, ()):
                    return
    return f"{name} leaves the attention maps unchanged at these sizes."


def pixtral_memory(c):
    n, d = 4*c.cells, c.hidden
    filters, pixels = picture_graph.patch_shape(c)
    rows = filters + d + 2*c.text + c.layers * (5*d + 2*c.inner)
    count = filters*pixels + c.layers * (4*d*d + 3*d*c.inner)
    count += 4*d*d + c.text*(d + c.text)
    gains = d * (2 + 2*c.layers) + 2*c.text + filters + picture_graph.mask_constants(c)
    if "picture_rotation.shared" in c.forms:
        gains += c.head
    scales = rows*12 if c.bits == 8 else 0
    stored = count*c.bits//8 + scales + 4*gains
    heads = picture_graph.map_heads(c)
    scores = heads*n*picture_graph.map_rows(heads, n, c.forms)
    # Positions, input pixels, output features and mask, plus rotary tables and key mask.
    ports = c.slots*(4*(2+c.pixels+c.text) + 1)
    inner = 3 if "picture_feed_forward.joined" in c.forms else 4
    feed = inner*n*c.inner + 2*n*d
    vectors = 3
    if picture_graph.TILED.intersection(c.forms):
        # State, normalized input and collected rows, plus one part.
        feed = 3*n*d + c.cells*(d + inner*c.inner)
        vectors = 5  # state, queries, keys, values and collected rows
    working = picture_graph.workspace(c, scores, vectors, feed, c.cells*c.slots + n*d + 4*c.slots*d,
                                      c.slots*max(8*d, 3*c.text), c.cells*c.pixels + n*d) + 2*c.cells
    live = ports + 4*working
    return dict(matrix_values=count, scale_bytes=scales, stored_bytes=stored, attention_bytes=4*scores,
                live_bytes=live, expanded_bytes=4*count, estimated_bytes=stored+live+4*count)


class Pictures(Media):
    document = False
    constraints = {ADAPTER: {"backend_constraint": "cpu"}}

    def __init__(self, folder):
        self.folder, self.between, self.usual = folder, "", None
        self.kinds = {"picture": {"mark": "PIXTRAL_IMAGE_PART", "text": "{mark}"}}

    def configure(self, settings, config, a):
        outer = read_hf.read_json(self.folder, "config.json")
        kind = outer.get("model_type")
        self.document = kind in ocr.KINDS
        mini = kind in minicpm_eye.KINDS
        mode = getattr(a, "picture_mode", None)
        if mode == "prepared" and not self.document:
            raise Unusable("--picture-mode prepared needs a tiled document model.")
        if not mini and (mode in ("4x", "16x") or getattr(a, "picture_grid", None)):
            raise Unusable("--picture-grid and --picture-mode are for MiniCPM.")
        if self.document or mini:
            if unsupported := a.picture_forms & PIXTRAL_OR_QWEN:
                raise Unusable(f"Omit --form {min(unsupported)}. It needs a Pixtral or Qwen picture encoder.")
        if getattr(a, "automatic_cells", False) and getattr(a, "picture_default", None) and a.picture_default not in minicpm_eye.budgets(a, outer):
            raise Unusable("--picture-default has to be one of the sizes of --picture-cells.")
        self.context = opened(config.cache)
        if self.document:
            self.places = False
            c = ocr_eye.settings(self.folder, config, a.picture_cells, a.picture_bits, a.picture_forms)
            if mode == "prepared":
                if not c.grid[0]:
                    raise Unusable("--picture-mode prepared needs --picture-cells 656, 856 or 1156.")
                c = replace(c, prepared=True)
            self.config = c
            self.info = dict(cells=c.cells, max_tokens=c.slots, bits=c.bits, image=c.image, forms=sorted(c.forms), **memory(c))
        elif mini:
            minicpm_eye.configure(self, self.folder, config, a, outer)
        else:
            self.standard(outer, config, a)
        c = self.config
        self.form_notes = [f"{name} does not apply to {c.name}." for name in sorted(a.picture_forms - c.forms)]
        if c.forms and a.why:
            self.form_notes.extend(f"{e['id']}  {e['why']}" for e in forms.load()["forms"] if e["id"] in c.forms)
        config = replace(config, prefill_input="embeddings", decode_input="embeddings" if CPU_TABLE in c.forms else "tokens")
        if not self.places:
            return config
        return self.positioned(settings, config, c)

    def standard(self, outer, config, a):
        found = outer.get("vision_config")
        self.places = isinstance(found, dict) and found.get("model_type", outer.get("model_type")) in qwen_eye.KINDS
        *smaller, cells = a.picture_cells
        reader = qwen_eye if self.places else pixtral
        c = reader.settings(self.folder, config, cells, a.picture_bits, smaller)
        other = "picture_feed_forward.joined" if self.places else "picture_norm.mean_first"
        c = self.config = replace(c, forms=a.picture_forms - {other})
        if "picture_feed_forward.joined" in c.forms and c.inner % 4:
            raise Refused(f"Omit --form picture_feed_forward.joined. It needs a gate width divisible by 4. This model has width {c.inner}.")
        if HALF in c.forms and cells > HALF_CELLS:
            raise Refused(f"Leave out --form {HALF}. Its check takes days with {cells:,} cells. Up to {HALF_CELLS} it can be asked for.")
        if HALF in c.forms:
            self.constraints = {name: notes | {"prefer_activation_type": "fp16"}
                                for name, notes in ((ENCODER, RUNS_ON), (ADAPTER, {"backend_constraint": "cpu"}))}
        if ACCUM in c.forms:
            self.constraints = {**self.constraints, ENCODER: RUNS_ON | {"prefer_activation_type": "fp16_fp32_accum"}}
        side = math.isqrt(c.cells)
        self.sizes = *smaller, cells
        self.usual = getattr(a, "picture_default", None) or cells
        self.info = dict(cells=c.cells, **(dict(sizes=self.sizes) if smaller else {}), max_tokens=c.slots, square_tokens=side*(side if self.places else side+1), bits=c.bits, **memory(c))
        if self.usual != cells:
            self.info["default"] = self.usual
        if c.forms:
            self.info["forms"] = sorted(c.forms)
            self.info["parts"] = []
            for _, one in c.graphs():
                n, heads = one.cells, picture_graph.map_heads(one)
                rows = picture_graph.map_rows(heads, 4*n, c.forms)
                part = dict(cells=n, rows=rows, count=-(-4*n // rows))
                if heads < c.heads:
                    part["groups"] = -(-c.heads // heads)
                self.info["parts"].append(part)

    def positioned(self, settings, config, c):
        rope = hf_config.rope_settings(settings) or {}
        sections = rope.get("mrope_section", [24, 20, 20] if c.deepstack else None)
        if (not isinstance(sections, list) or len(sections) != 3 or not all(type(n) is int and n > 0 for n in sections)
                or 2 * sum(sections) > config.head_dim):
            raise Refused(f"Give three positive integers in mrope_section with a sum of at most {config.head_dim // 2} pairs per head.")
        if rope.get("mrope_interleaved", True) is not True:
            raise Refused("The picture decoder needs mrope_interleaved set to true.")
        between = tuple(range(min(config.layers, len(c.deepstack))))
        return replace(config, places=tuple(sections), **dict(vectors_between=between) if between else {})

    def front(self):
        return picture_chat.FRONT

    def describe(self, meta, chat, tokenizer):
        if not self.document:
            return picture_chat.describe(self, meta, chat, tokenizer)
        picture_chat.adapt(self, chat, "<image>")
        meta.jinja_prompt_template = chat.template
        generic = meta.llm_model_type.generic_model
        generic.image_enabled, generic.add_image_end = True, False
        generic.image_token_regex = r"<\|image_pad\|>"
        generic.delimiter_regex = "(" + generic.image_token_regex + ")"
        generic.image_tensor_height, generic.image_tensor_width = self.config.image

    def open_weights(self):
        self.weights = pixtral.Weights(self.config, read_hf.read_tensors(self.folder, keep_rotary=True))

    def note(self, text):
        what = "picture encoder" if self.places or self.document or isinstance(self.config, minicpm_eye.Vision) else "Pixtral encoder and a CPU reshape for the marked rows"
        return text.replace("The file holds its language part only.", f"The file includes its {what}.")

    def words(self):
        c, info = self.config, self.info
        if c.forms:
            yield "pictures  " + ", ".join(sorted(c.forms))
        for line in self.form_notes:
            yield f"pictures  {line}"
        if self.document:
            h, w = c.image
            yield f"pictures  {w} by {h} RGB pixels, {c.bits}-bit matrices, {c.slots} tokens"
            if c.prepared:
                yield f"look at   Save ocr_eye.prepare_page(rgb, {c.cells}, size={c.size}) as PNG before sending each page."
            if not c.grid[0]:
                yield "look at   Center the page on a square background of RGB (127, 127, 127) before the runtime resizes it."
            yield f"encoder   {info['operators']} operators, largest activation or port {info['largest_bytes']:,} bytes"
            yield f"memory    about {info['estimated_bytes']/2**20:.1f} MiB including expanded matrices"
            if c.slots >= self.context:
                yield f"look at   A page fills the context of {self.context:,} tokens. Use fewer cells or a longer context."
            return
        side = math.isqrt(c.cells)
        sizes = " or ".join(filter(None, (", ".join(f"{n:,}" for n in self.sizes[:-1]), f"{c.cells:,}")))
        yield (f"pictures  {sizes} cells of {2*c.patch} by {2*c.patch} pixels, {c.bits}-bit encoder matrices")
        if isinstance(c, minicpm_eye.Vision):
            yield f"pictures  {c.name}, {c.factor**2}x, {c.grid or 'one view'}, up to {c.tokens} tokens"
            if c.grid:
                h, w = c.views[1]
                yield f"look at   Use the grid's aspect ratio. Other pictures stretch to {w*c.grid[1]} by {h*c.grid[0]} cells at the largest size."
            if self.usual != c.cells:
                yield f"pictures  The default is {self.usual} cells in total. Set max_vision_tokens_per_image={c.cells} to open all sizes."
            yield f"memory    about {info['estimated_bytes'] / 2**20:,.1f} MiB with encoder matrices expanded to 32 bits for each size"
            if c.tokens >= self.context:
                yield f"look at   A picture can fill the context of {self.context:,} tokens."
            return
        if self.places and c.deepstack:
            yield f"pictures  {c.width:,} numbers per token. Videos are not supported."
        if c.forms:
            for entry in info["parts"]:
                parts = "part" if entry["count"] == 1 else "parts"
                groups = f"{entry['groups']} head groups of " if "groups" in entry else ""
                yield f"maps      {entry['cells']:,} cells, {groups}{entry['count']:,} query {parts} of up to {entry['rows']:,} patches"
        if self.usual != c.cells:
            yield f"pictures  a request that names no size takes {self.usual:,} cells. An engine with max_vision_tokens_per_image={c.cells} also opens the larger ones."
        counted = "one per cell" if self.places else "cells plus one mark per row"
        yield (f"tokens    {counted}, {info['square_tokens']:,} for {side} by {side} cells, at most {c.slots:,} per picture")
        if c.slots >= self.context:
            yield f"look at   A tall picture can fill the context of {self.context:,} tokens. Use fewer cells or a longer context."
        yield (f"memory    encoder weights {info['stored_bytes']:,} bytes plus about {info['live_bytes']:,} bytes of live tensors in 32 bits")
        if "largest_bytes" in info:
            yield (f"          the largest activation or port takes {info['largest_bytes']:,} bytes")
        yield (f"          the largest attention map of {info['attention_bytes']:,} bytes needs another of the same size for the softmax")
        yield (f"          about {info['estimated_bytes'] / 2**20:,.1f} MiB in total if matrices expand to 32 bits for each size")

    def write(self, path, plan, matrices, items, a):
        c, weights = self.config, self.weights
        with TemporaryDirectory(dir=Path(path).parent) as directory:
            progress.step("building the picture graphs")
            mini = isinstance(c, minicpm_eye.Vision)
            if self.document:
                encoder, check = ocr_graph.encoder(c, weights), check_ocr.verify
                given = c, weights
            elif mini:
                marks = self.marks(plan.original.weights["embed"])
                encoder, check = minicpm_graph.encoder(c, weights, marks), check_minicpm.verify
                given = c, weights, marks
                self.info["graphs"] = minicpm_graph.statistics(encoder.model)
            elif self.places:
                encoder, check = qwen_graph.encoder(c, weights), check_qwen_eye.verify
                given = c, weights
            else:
                marks = self.marks(plan.original.weights["embed"])
                encoder, check = picture_graph.encoder(c, weights, marks), check_pictures.verify
                given = c, weights, marks
            from .check_conditions import check_new

            if a.path != "cpu" and (notice := check_new(plan.graph, encoder)):
                self.info["texture"] = notice
            if note := parts_note(c, encoder.model):
                self.info["parts_note"] = note
                print(f"pictures  {note}", flush=True)
            source = Path(directory) / "encoder.tflite"
            with source.open("wb") as stream:
                stream.writelines(encoder.graph())
            if HALF in c.forms or ACCUM in c.forms:
                progress.step("checking the ranges of the picture encoder")
                scaled = check_picture_numbers.fit(c, source)
                if scaled != c:
                    encoder = qwen_graph.encoder(scaled, weights) if self.places else picture_graph.encoder(scaled, weights, marks)
                    if a.path != "cpu":
                        check_new(plan.graph, encoder, announced="texture" in self.info)
                    source = Path(directory) / "scaled.tflite"
                    with source.open("wb") as stream:
                        stream.writelines(encoder.graph())
                progress.step("checking half precision on the packed picture encoder")
                self.info["half"] = dict(divisor=scaled.divisor, route=getattr(scaled, "route", 1),
                                         up_divisor=getattr(scaled, "up_divisor", 1),
                                         checks=check_picture_numbers.verify(scaled, weights, source))
            self.graphs = {ENCODER: source}
            if mini or not self.places and not self.document:
                self.graphs[ADAPTER] = Path(directory) / "rows.tflite"
                self.graphs[ADAPTER].write_bytes(minicpm_graph.adapter(c) if mini else picture_graph.output_rows(c.cells, c.text, c.graphs()[-1][0]))
            progress.step("checking the picture graphs against the original weights")
            checks = check(*given, self.graphs.values(), a.threads)
            self.info.update(checks=checks, encoder_bytes=self.graphs[ENCODER].stat().st_size)
            if ADAPTER in self.graphs:
                self.info.update(adapter_bytes=self.graphs[ADAPTER].stat().st_size)
            errors = ", ".join(f"{key} {max(row[key] for row in checks):.4g}" for key in ("encoder", "combined", "unexplained") if key in checks[0])
            print(f"pictures  {len(checks)} grids, largest relative errors over the grids, {errors}", flush=True)
            print(f"pictures  lowest real attention score {min(row['lowest_score'] for row in checks):.4g}", flush=True)
            for line in self.weights_in_words(a):
                print(line, flush=True)
            progress.step("writing the new file")
            result = super().write(path, plan, matrices, items, a)
            with own_file(path):
                self.check_file(path, plan.chat)
                if self.places and c.deepstack:
                    table_of(Container(path), plan.config, padding=c.width - c.text)
            return result

    def marks(self, embed):
        """The vectors of the words behind a line and behind the last one."""
        marks = np.vstack([embed.rows(i, 1) for i in self.ids[1:]])
        if not np.isfinite(marks).all():
            raise Refused("The picture marks need finite token embeddings.")
        return marks

    def check_file(self, path, chat):
        box = Container(path)
        for name, source in self.graphs.items():
            sections = [s for s in box.sections if s.kind == "TFLiteModel" and s.model_type == name]
            if len(sections) != 1:
                raise Refused(f"The file needs one {name}.")
            section = sections[0]
            notes = self.constraints.get(name, RUNS_ON)
            if section.items.get("prefer_activation_type") != notes.get("prefer_activation_type"):
                raise Refused(f"The file has the wrong picture precision for {name}.")
            backend = notes["backend_constraint"]
            if section.items.get("backend_constraint") != backend:
                raise Refused(f"The file does not hold the checked {name}.")
        data = next(box.data(s) for s in box.sections if s.kind == "LlmMetadataProto")
        meta = metadata.LlmMetadata.FromString(bytes(data))
        q = meta.llm_model_type.qwen4
        c = self.config
        if self.document:
            check_page(meta.llm_model_type.generic_model, c.image)
        elif (q.patch_height, q.patch_width, q.pooling_kernel_size, q.max_num_patches) != (c.patch, c.patch, 2, 4*(self.usual or c.cells)):
            raise Refused("The file has the wrong picture settings.")
        if meta.jinja_prompt_template != chat.template or (meta.supports_function_calling and not meta.tool_call_config.fence_end):
            raise Refused("Check the picture template and the closing mark for tool calls.")
