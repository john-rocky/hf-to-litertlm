"""Pinned inputs and graph dimensions for each GPU bundle."""
from __future__ import annotations

from dataclasses import dataclass

BASE = "Qwen3.5-4B-3D-Coder"


@dataclass(frozen=True)
class BundlePin:
    revision: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Variant:
    kv: int
    prefill: tuple[int, ...]
    donor: BundlePin
    published: BundlePin

    @property
    def signatures(self):
        return {"decode": 1, **{f"prefill_{n}": n for n in self.prefill}}

    @property
    def donor_name(self):
        return f"{BASE}_mixed_int4_ekv{self.kv}.litertlm"

    @property
    def published_name(self):
        return f"{BASE}_mixed_int4_ekv{self.kv}_gpu_composite_v0200.litertlm"


DEFAULT = Variant(
    16384, (256, 16, 1),
    donor=BundlePin("4e0adf7ca4d790b3cb4206dbfea2ae80a0db5cd5", 2_710_552_576,
                    "9e4dba63891773e1ebcfb977004d709235535a5b5518936acc7eca92ec4728e0"),
    published=BundlePin("e9bfce328e267d29f3c7b4ca3a8ab95c4fe96d0a", 2_691_792_896,
                        "db758a1df202c8190e7bc4dd527ff00e4f8478e662977fbe5b471f7e652028fb"),
)
VARIANTS = {str(variant.kv): variant for variant in (
    DEFAULT,
    Variant(
        32768, (1024, 256, 64, 16, 4, 1),
        donor=BundlePin("4e0adf7ca4d790b3cb4206dbfea2ae80a0db5cd5", 2_767_618_048,
                        "02cdcef47ca2b74ac0fcd9804ecb784f42fba0e4d31f6e1239c10aa7874f5611"),
        published=BundlePin("1a0bb539dd7e7047f13ceffca36b0177742e2923", 2_713_190_400,
                            "15c19b48a2739adf6461bc967ff4f46d24499d84171d89a27c923f258d8524c5"),
    ),
)}


def select_variant(kv):
    try:
        return VARIANTS[kv]
    except KeyError:
        raise SystemExit(f"invalid KV cache length {kv!r}. Choose {' or '.join(VARIANTS)}.") from None
