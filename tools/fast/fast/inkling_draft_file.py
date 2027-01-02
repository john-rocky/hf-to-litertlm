"""Reopen the text-only graph by its complete description, then add the draft block."""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from . import draft_range, draft_settings, inkling_drafted, inkling_verify, progress, prove_hand_out, small_table, text_inputs
from .bailing_file import reread
from .check_draft_source import base_history
from .check_file import File
from .container import Container, Source
from .dflash2_settings import with_kernels
from .drafted import write_drafted
from .drafter import Checkpoint
from .drafter_weights import matrices
from .drafting import Both, fixed_context
from .errors import Refused
from .forms import version, wanted
from .hand_out import sections
from .inkling import Inkling
from .inkling_graph import write
from .inkling_stored import decoder
from .inkling_weights import layout, precision
from .kinds import check_signatures
from .line_ends import LineEnds
from .old_graph import GraphNotes, Model
from .prove import Weights
from .record import Config
from .rewrite import Rewrite


def descriptors(c):
    small, _ = layout(c)
    found = {name: SimpleNamespace(shape=shape, inkling=name in small) for name, shape in inkling_verify.sizes(c).items()}
    m = c.mixture
    for i in c.expert_layers:
        for role in ("up", "down", "gate"):
            rows, width = (c.hidden, c.ffn) if role == "down" else (c.ffn, c.hidden)
            p = f"{i}.expert_{role}"
            found[p + "_codes"] = SimpleNamespace(shape=(rows*m.experts, width), inside=True)
            found[p + "_scales"] = SimpleNamespace(shape=(rows*m.experts, width // (m.block_for(i) or width)), inside=True)
    return found


class Language:
    def __init__(self, file):
        self.container = Container(file.path)
        self.section = next(s for s in self.container.sections if s.begin == file.decoder.begin)
        history, self.asked = base_history(self.container)
        if history:
            raise Refused("Use an Inkling file without rollback across turns.")
        self.lengths = check_signatures(file.decoder.signatures)
        try:
            self.config = c = Config.from_dict(json.loads(self.section.items["inkling2_loop"]))
            if not isinstance(c, Inkling) or len(file.decoder.ports("decode")[0]) != 4 + 6*len(c.order):
                raise ValueError("the state count does not match the visits")
            graph = write(c, self.lengths)
            found = reread(file.path, graph, descriptors(c))
            found.model.check_constants(Model(Source(graph)))
            self.model, self.matrices = found.model, found.matrices
            for name, matrix in self.matrices.items():
                bits = precision(name)
                if bits and (matrix.bits != bits or matrix.block):
                    raise Refused(f"Inkling needs {bits} bits for {name}. Rebuild OLD from the original weights.")
            for key in layout(c)[0]:
                if key != "kv_messages":
                    self.matrices[key].inkling = True
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as why:
            raise Refused(f"Check the Inkling description and graph in OLD. {why}") from None

    def stand_ins(self):
        return Weights(inkling_verify.sizes(self.config)), None


class Plan(Rewrite):
    def __init__(self, a):
        if a.form or a.author:
            raise Refused("Inkling takes all target weights from OLD. Omit --form and --original.")
        if a.runtime and version(wanted(a.runtime)) < version("0.21.0"):
            raise Refused("Inkling drafts need LiteRT-LM 0.21.0 or later.")
        self.old = Language(File(a.old))
        self.graph_notes = GraphNotes(self.old.model, {"CONVERSION_METADATA"})
        self.lines = LineEnds(self.old.container)
        self.lengths = self.old.lengths
        self.original_cache = self.old.config.cache
        self.old.config = fixed_context(self.old.config, self.old.asked, self.lengths, self.old.config.mixture)
        self.oldest_runtime = "0.21.0"
        self.automatic_table, self.notes, self.biases = None, {}, {}
        self.form = {kind: {"decoder": "inkling"} for kind in ("prompt", "decode")}
        self.reasons = ["The next input position decides how many tentative rows enter each convolution."]


class Combined(Both):
    def __init__(self, a, source):
        if source is None:
            raise Refused("Give a DFlash 2 draft model for Inkling instead of copy.")
        self.a, self.source, self.plan = a, source, Plan(a)
        self.turned, self.asked, self.gpu_only, self.look = False, None, False, None
        c = self.plan.old.config
        self.original_cache = self.plan.original_cache
        raw = draft_settings.checked_settings(a, source.folder)
        settings = inkling_drafted.read(raw, c, mask_token=getattr(a, "mask_token", None))
        d = inkling_drafted.build(settings, c)
        if getattr(a, "inkling_embedding_norm", False):
            d = replace(d, embed_eps=c.norm_eps)
        self.drafts = inkling_drafted.count(c, d, a.drafts)
        self._check_parent(settings, source, self._calibration_parts(), False)
        source.get_weights(self._say)
        self.drafter = with_kernels(Checkpoint(source.folder, d))
        self.check = "pairs" if a.path == "metal" else "one_operator"
        prove_hand_out.built(sections(c.output, self.drafts, c), c.output, self.drafts, self.plan.old)

    def words(self, why=False):
        yield from super().words(why)
        visits = len(self.plan.old.config.order)
        yield f"look at   Visits 0 through {visits-1} give the block sums. Visit {visits} gives the normalized final output."
        how = "after the target's embedding norm" if self.drafter.embed_eps else "directly from the table"
        yield f"look at   The draft reads embeddings {how}. Its training choice is unknown."

    def report(self):
        report = super().report()
        report["drafts"].update(tokens_known=self.plan.old.config.output, embedding_norm=bool(self.drafter.embed_eps))
        return report

    def read_weights(self, pool):
        old = self.plan.old
        c, d = old.config, self.drafter
        added = matrices(Checkpoint(self.source.folder, d), pool)
        progress.step("reading the calibration text with the stored Inkling layers")
        prompt = draft_range.prompt_length(self.plan.lengths, c.cache, self.drafts + 1)
        n = max(text_inputs.LONG, prompt + draft_range.PASSES * (self.drafts + 1))
        tokens = small_table.sample(old, 1, n)[0]
        taps = {}

        def save(j, x):
            if j in d.taps:
                taps[j] = x

        decoder(self.a.old, c).run(tokens[:min(c.cache, text_inputs.LONG)], logits=False, tap=save)
        sample = [(tokens, np.concatenate([taps[j] for j in d.taps], axis=1))]
        self.drafter, self.new, self.tokens, self.range = draft_range.prepare(old, d, self.drafts, added, sample, self.plan.lengths)
        self._range_prompts(old)
        self.matrices = old.matrices | self.new
        self.graph = write_drafted(c, self.plan.form, self.plan.lengths, self.drafter, self.drafts, self.check)
        if self.a.path != "cpu":
            from .check_conditions import check_new

            check_new(self.graph, announced=getattr(self.a, "texture_notice", None))
