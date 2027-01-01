"""Sizes chosen before starting a CPU reading or conversion."""
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class Tiles:
    bytes: int = 8 << 20
    workers: int = 0

    @property
    def tokens(self):
        return min(128, max(1, self.bytes // 16384))

    @property
    def text(self):
        return max(400, self.bytes // 512)

    def rows(self, width, max_weights=None):
        size = self.bytes // 4
        if max_weights is not None:
            size = min(size, max_weights)
        return min(1024, max(1, size // width))


current = ContextVar("tiles", default=Tiles())
