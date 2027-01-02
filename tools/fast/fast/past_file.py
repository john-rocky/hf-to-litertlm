"""Update the chat metadata of a finished file."""
from . import pack
from .errors import Refused
from .past import COST, NAME
from .past_template import update
from .plans import CopySections
from .report import tool, versions
from .stop_list import StopList


class Past(CopySections):
    keep_notes = keep_system = True

    def __init__(self, container):
        sections = [s for s in container.sections if s.kind == "LlmMetadataProto"]
        if len(sections) != 1:
            raise Refused("OLD needs exactly one LlmMetadataProto section.")
        section, = sections
        meta = pack.notes_about_model(section.kind, container.data(section))
        inputs = meta.llm_model_type.generic_model
        if inputs.image_enabled or inputs.audio_enabled:
            raise Refused("Keep OLD for image or audio input. Replaying a turn would process the media twice.")
        self.start = update(meta)
        self.runtime = pack.oldest_runtime(container, meta.min_runtime_version)
        data = meta.SerializeToString(deterministic=True)
        self.stops = StopList(container, data)
        super().__init__(container, {section: self.stops.packed or data})

    def report(self):
        return {
            "tool": tool(), "versions": versions(), "taken": False, "changed": True, "rewrite": "past",
            **self.stops.report(),
            "meant_for": {"oldest_runtime": self.runtime},
            "past": {"start": self.start, "end": "", "channel": NAME}, "look_at": [COST],
            "needs": {"output_bytes": self.output_bytes(), "with_test": {"temporary_disk_bytes": 0}},
        }

    def words(self, report, why=False):
        yield "what      Update the chat template, channels and minimum runtime. No model is run."
        yield f"runtime   LiteRT-LM {self.runtime} or later"
        yield f"channel   {NAME} starts with {self.start!r} and ends immediately."
        yield "look at   " + COST
