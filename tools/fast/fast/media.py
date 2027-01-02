"""Pictures and sound: finished graphs that go into the file beside the language model.

    fast.py model CHECKPOINT NEW.litertlm --bits 4 --media PARTS.json

This tool writes language models. What makes vectors out of a picture or a sound comes as .tflite files, and PARTS.json names them and says how
the author's chat speaks of them. Paths start at the folder of PARTS.json:

    {"picture": {"encoder": "eye.tflite", "height": 896, "width": 896,
                 "mark": "(<image>./</image>)", "text": "<image_id>{number}</image_id>{mark}"},
     "sound": {"encoder": "ear.tflite", "rate": 16000, "frame": 160,
               "mark": "<audio>./</audio>", "text": "<|audio_start|>{mark}<|audio_end|>", "switch": "use_tts_template"},
     "between": "\\n", "stop": ["<|tts_eos|>"]}

    mark     what the author's program writes into a message in the place of a picture or a sound. The runtime puts the vectors there
    text     what the model reads around it. {number} counts the pictures, or the sounds, of the whole talk from 0
    adapter  a second graph between the encoder and the language model. The runtime runs it on the CPU whatever the user asks for (0.21.0, read in its
             code), so one graph that does both is better: then the encoder gives the vectors of the language model itself, and this name is left out
    switch   a name that the author's program sets for the chat template as soon as a talk has a picture, or a sound
    between  what stands between the parts of one message
    stop     more tokens at which an answer ends

The sound encoder takes a wave of 1.0 at most in frames of `frame` numbers. Where the checkpoint turns the heads of a picture's tokens by three
positions, every vector ends with four numbers that say where its token stands (places.py), also those that the finished graphs give.

Every part of such a file names the GPU first and the CPU behind it. The released command opens a part on the first of them, unless its user names
another one; without the note a picture is looked at on the CPU while the language model runs on the GPU.
"""
import json
import os
import re
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import embedder, hf_config, outside_weights, pack, places
from .chat_template import FRONT, SWITCHES, SYSTEM, TemplateError, render
from .container import Source
from .errors import Refused, Unusable
from .graph import INT32, OP, Model
from .old_graph import Model as StoredModel
from .publish import is_still

SECTIONS = {"picture": {"encoder": "tf_lite_vision_encoder", "adapter": "tf_lite_vision_adapter"}, "sound": {"encoder": "tf_lite_audio_encoder_hw"}}
KEYS = {"picture": {"encoder", "adapter", "height", "width", "mark", "text", "switch"}, "sound": {"encoder", "rate", "frame", "mark", "text", "switch"}}
MAY_LACK = {"switch", "adapter"}
TYPE = {"picture": "image", "sound": "audio"}  # as the runtime calls the parts of a message
SAID = {"picture": "pictures", "sound": "sound"}
RUNS_ON = {"backend_constraint": "gpu, cpu"}
QUESTION = "What is this?"


class Media:
    constraints, graphs = {}, {}

    def __init__(self, path):
        try:
            given = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise Unusable(f"{path} can not be read: {e}") from None
        self.between, self.stop = given.pop("between", ""), given.pop("stop", [])
        if not given or given.keys() - KEYS.keys():
            raise Unusable(f"{path} has to name a picture part, a sound part or both, and holds {', '.join(given) or 'none'}.")
        for kind, part in given.items():
            if (keys := part.keys() ^ KEYS[kind]) - MAY_LACK:
                raise Unusable(f"{path}: the part {kind} needs exactly {', '.join(sorted(KEYS[kind] - MAY_LACK))}, and may have {' and '.join(sorted(KEYS[kind] & MAY_LACK))}. "
                               f"Look at {', '.join(sorted(keys - MAY_LACK))}.")
            if "{mark}" not in part["text"] or not part["mark"].strip():
                raise Unusable(f"{path}: the text of the part {kind} has to hold {{mark}}, and a mark can not be empty.")
        self.kinds = given
        self.graphs = {name: Path(path).parent / part[key] for kind, part in given.items() for key, name in SECTIONS[kind].items() if key in part}

    def configure(self, settings, config, a):
        """The Config of a graph whose prompts take vectors. The answers go on with tokens."""
        if a.type != "generic_model":
            raise Unusable("Pictures and sound need --type generic_model. Leave --type out.")
        if a.spread or a.layers_from:
            raise Unusable("--media does not go together with --spread or --layers-from.")
        sections = (hf_config.rope_settings(settings) or {}).get("mrope_section") or ()
        config = replace(config, prefill_input="embeddings", decode_input="tokens", places=tuple(int(n) for n in sections))
        between = SECTIONS["picture"]["encoder"] if SECTIONS["picture"]["adapter"] in self.graphs else None  # its vectors go to the adapter
        for name, path in self.graphs.items():
            wide = {x.shape[-1] for x in outputs(path) if x.type == "FLOAT32"}
            if name != between and wide != {places.width(config)}:
                raise Refused(f"{path.name} gives vectors of {sorted(wide)} numbers, and the prompts of this model take {places.width(config)}.")
        return config

    # The chat

    def front(self, lines=FRONT):
        """The lines that turn the parts of a message into text, as FRONT does it, with the marks in their places. `lines` may hold more of them than FRONT."""
        branches, counters, switches = "", "", ""
        for kind, part in self.kinds.items():
            text = [json.dumps(x, ensure_ascii=False) for x in part["text"].replace("{mark}", part["mark"]).split("{number}")]
            branches += (f"            {{%- elif part.type == '{TYPE[kind]}' -%}}\n"
                         f"                {{%- set here.text = {f' ~ plain.{kind} ~ '.join(text)} -%}}\n"
                         f"                {{%- set plain.{kind} = plain.{kind} + 1 -%}}\n")
            counters += f", {kind}=0"
            if part.get("switch"):
                switches += f"{{%- set {part['switch']} = plain.{kind} > 0 -%}}\n"
        changed = {
            "namespace(messages=[])": f"namespace(messages=[]{counters})",
            "namespace(text='', emitted=false)": "namespace(text='', emitted=false, parts=0)",
            "            {%- if part is string -%}\n                {%- set words.text = words.text + part -%}\n"
            "            {%- elif part.type == 'text' -%}\n                {%- set words.text = words.text + part.text -%}\n":
                "            {%- set here = namespace(text=none) -%}\n            {%- if part is string -%}\n                {%- set here.text = part -%}\n"
                "            {%- elif part.type == 'text' -%}\n                {%- set here.text = part.text -%}\n" + branches,
            "            {%- endif -%}\n        {%- endfor -%}\n":
                "            {%- endif -%}\n            {%- if here.text is not none -%}\n"
                f"                {{%- set words.text = words.text + ({json.dumps(self.between)} if words.parts else '') + here.text -%}}\n"
                "                {%- set words.parts = words.parts + 1 -%}\n            {%- endif -%}\n        {%- endfor -%}\n",
        }
        for old, new in changed.items():
            if lines.count(old) != 1:
                raise AssertionError("the lines in front of a template have changed")
            lines = lines.replace(old, new)
        return lines + switches

    def talks(self):
        """{what: messages with parts as an application hands them over}"""
        text = lambda words: {"type": "text", "text": words}
        media = [{"type": TYPE[kind], "path": "/a file"} for kind in self.kinds]
        said = {"role": "assistant", "content": [text("A cat.")]}
        user = lambda *content: {"role": "user", "content": [*content]}
        found = {"both parts and a question": [user(*media, text(QUESTION))]} if len(media) > 1 else {}
        for kind, part in zip(self.kinds, media):
            found |= {
                f"a {kind} and a question": [user(part, text(QUESTION))], f"a question and a {kind}": [user(text(QUESTION), part)], f"a {kind} alone": [user(part)],
                f"two of the kind {kind}": [user(part, part, text(QUESTION))],
                f"a system message and a {kind}": [{"role": "system", "content": [text(SYSTEM["content"])]}, user(part, text(QUESTION))],
                f"a {kind} in the second question": [user(text(QUESTION)), said, user(part, text(QUESTION))],
                f"a second question behind a {kind}": [user(part, text(QUESTION)), said, user(text("And now?"))],
                f"a {kind} in both questions": [user(part, text(QUESTION)), said, user(part, text(QUESTION))],
            }
        return found

    def wanted(self, chat, messages, **context):
        """The prompt that the author's program makes: it writes the marks into the messages, asks the template, and puts its own words around the marks."""
        plain, seen = [], set()
        for m in messages:
            kinds = [next((k for k in self.kinds if TYPE[k] == part["type"]), None) for part in m["content"]]
            seen.update(kinds)
            plain.append(m | {"content": self.between.join(part["text"] if kind is None else self.kinds[kind]["mark"] for kind, part in zip(kinds, m["content"]))})
        switches = {part["switch"]: True for kind, part in self.kinds.items() if part.get("switch") and kind in seen}
        text = chat.expected(plain, **context, **switches)
        for part in self.kinds.values():
            first, *others = text.split(part["mark"])
            text = first + "".join(part["text"].replace("{number}", str(i)).replace("{mark}", part["mark"]) + other for i, other in enumerate(others))
        return text

    def check(self, chat):
        for what, messages in self.talks().items():
            for context in SWITCHES:
                try:
                    wanted = self.wanted(chat, messages, **context)
                    got = render(chat.template, messages, add_generation_prompt=True, **context)
                except TemplateError as e:
                    got, wanted = f"an error, {e}", None
                if got != wanted:
                    raise Refused(f"The chat template can not be taken over. For {what} the file writes {got[-150:]!r}, and the author's program {str(wanted)[-150:]!r}.")

    def describe(self, meta, chat, tokenizer):
        """What the runtime has to know to put vectors in the place of the marks."""
        self.check(chat)
        for word in self.stop:
            if word not in tokenizer.ids:
                raise Refused(f"The tokenizer does not know {word}, at which an answer shall end.")
            if tokenizer.ids[word] not in [i for t in meta.stop_tokens for i in t.token_ids.ids]:
                meta.stop_tokens.add().token_ids.ids.append(tokenizer.ids[word])
        generic = meta.llm_model_type.generic_model
        marks = {kind: re.sub(r"([\\.^$|()\[\]{}*+?])", r"\\\1", part["mark"]) for kind, part in self.kinds.items()}
        generic.delimiter_regex = f"({'|'.join(marks.values())})"  # the runtime takes what stands in the parentheses
        if part := self.kinds.get("picture"):
            generic.image_enabled, generic.add_image_end, generic.image_token_regex = True, False, marks["picture"]
            generic.image_tensor_height, generic.image_tensor_width = part["height"], part["width"]
        if part := self.kinds.get("sound"):
            generic.audio_enabled, generic.add_audio_end, generic.audio_token_regex = True, False, marks["sound"]
            generic.skip_mel_spectrogram_extraction = True
            generic.audio_sample_rate_hz, generic.audio_num_channels = part["rate"], 1
            generic.audio_frame_length = generic.audio_hop_length = part["frame"]
            generic.audio_input_scale = 1.0

    # The file

    def note(self, text):
        """What the settings say about a model whose file would hold nothing but its language part."""
        return text.replace("The file holds its language part only.", f"The file gets its language part and the given graphs for {' and '.join(SAID[k] for k in self.kinds)}.")

    def words(self):
        for name, path in self.graphs.items():
            yield f"part      {name.removeprefix('tf_lite_').replace('_', ' ')}: {path.name}, {path.stat().st_size:,} bytes"

    def parts(self, a):
        """{graph: its matrices in a section of their own, or None where they stay inside}"""
        where = getattr(a, "picture_weights", None)
        if where == "inside" or not where and getattr(a, "path", None) == "cpu":
            return dict.fromkeys(self.graphs)
        found = {name: outside_weights.apart(outside_weights.open_file(path)) for name, path in self.graphs.items()}
        for name, part in found.items():
            half = outside_weights.in_16_bits(name, getattr(self, "constraints", {}).get(name, {}))
            if part and half and where:
                raise Refused("Leave out --picture-weights outside. With 16-bit numbers, a GPU then read a page wrongly in our test.")
            if part and not where and (outside_weights.stays(name, part) or half):
                found[name] = None
        return found

    def weights_in_words(self, a):
        for name, part in self.parts(a).items():
            if part:
                yield (f"outside   {name.removeprefix('tf_lite_').replace('_', ' ')}: {part.size:,} bytes of matrices lie in a section of their own"
                       + (". A CPU computes with them less exactly. For a CPU, add --picture-weights inside" if part.rounds else ""))

    def write(self, path, plan, matrices, items, a):
        """The token table lies in the embedder's section, from its first byte on, and the graph of an answer reads it there."""
        token = pack.Binder(token_graph(plan.config), matrices)
        elsewhere = {"embed": (embedder.EMBEDDER, 0)}
        if matrices["embed"] is matrices["head"]:
            elsewhere["head"] = elsewhere["embed"]
        outside = self.parts(a)
        media = [x for name, p in self.graphs.items() for x in outside_weights.sections(name, self.constraints.get(name, RUNS_ON), p, outside[name])]
        extra = [len(token.graph_header), token.weights.size, *(size for *_, size in media)]

        def room(size):
            need = pack.next_page(size) + pack.file_size(extra) - pack.PAGE
            pack.need_room(path, need, 0 if a.no_test else need)

        items = (items or {"model_type": "tf_lite_prefill_decode"}) | RUNS_ON
        parts = pack.file_parts(plan.graph, matrices, plan.sections, items, None, elsewhere, None, plan.oldest_runtime, room=room)
        notes = {"model_type": embedder.EMBEDDER}
        parts += [("TFLiteModel", notes, token.graph), ("TFLiteWeights", notes, token.weights.pieces)]
        parts += [(kind, notes, data) for kind, notes, data, _ in media]
        result = pack.write_sections(path, parts, a.origin)
        with own_file(path):
            self.placement = outside_weights.check_file(path, self.graphs, outside)
        return result


@contextmanager
def own_file(path):
    """The file just written goes away when its check fails, but not one that somebody else has put there since."""
    mine = os.lstat(path)
    try:
        yield
    except BaseException:
        if is_still(mine, path):
            os.unlink(path)
        raise


def outputs(path):
    model = StoredModel(Source(path))
    return [x for name in model.signature_names for x in model.signature(name).outputs.values()]



def token_graph(config):
    """The runtime asks for the vector of one token at a time."""
    model, more = Model(), places.width(config) - config.hidden
    g = model.graph("decode_embedder")
    ids = g.tensor([1, 1], INT32, "token_ids")
    vector = g.op(OP.EMBEDDING_LOOKUP, [g.reshape(ids, [1]), g.weight("embed", [config.vocab, config.hidden])], [1, config.hidden])
    if more:  # a token of a text stands where the runtime counts it
        vector = g.concat([vector, g.constant(np.zeros((1, more)), [1, more])], 1)
    model.signature(g, {"token_ids": ids}, {"embeddings": g.reshape(vector, [1, 1, config.hidden + more])})
    return model.serialize()
