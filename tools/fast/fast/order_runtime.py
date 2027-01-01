"""Check the finished graphs with their real constants and state ports."""
from . import contract, convolutions, forms, mamba
from .errors import Refused, Unusable
from .fields import open_graph
from .lists import each_once
from .steps import unsafe


def runtime(model, requested):
    if requested and "custom operator moe" in model.codes:
        try:
            version = forms.wanted(requested)
        except forms.LedgerError as e:
            raise Unusable(str(e)) from None
        if forms.version(version) < forms.version(forms.EXPERT_RUNTIME):
            raise Unusable(f"Ordering experts requires LiteRT-LM {forms.EXPERT_RUNTIME} or later.")


def gpu(model):
    each_once(model.table)
    for fault in contract.broken(model):
        if fault.effect in (contract.REFUSED, contract.WRONG):
            raise Refused(f"The ordered graph breaks a GPU rule at {fault}")


def finished(container, config=None):
    for section in container.sections:
        if section.kind != "TFLiteModel":
            continue
        model = open_graph(container, section).places
        signatures = model.table.tables(7)
        if not signatures:
            continue
        if any(unsafe(model, s.number(4, "I"), set()) for s in signatures):
            continue  # An opaque graph is copied whole.
        gpu(model)
        if "decode" not in model.signature_names:
            continue
        if config is None and any(k.startswith(("kv_cache_c_", "kv_cache_lc_", "kv_cache_mc_")) for k in model.signature("decode").inputs):
            from .read_lm import OldFile
            old = OldFile(container)
            model, config = old.model, old.config
        if config and config.conv_layers:
            for name in model.signature_names:
                (mamba if config.mamba_heads else convolutions).ports(model.signature(name), config)
