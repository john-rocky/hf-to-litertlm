# Line images

All text was written for these checks. The Arabic typeface is Noto Naskh Arabic
Regular. Noto Sans Regular supplies the Latin word and ASCII brackets missing
from that face. Both are under the SIL Open Font License 1.1. No font files
are included.

Extract Ubuntu 24.04's `fonts-noto-core` (20201225-2) with `dpkg-deb -x`.
From the checkout root run
`uv run --frozen --project waraqa_work python waraqa_work/render.py DIR/usr/share/fonts/truetype/noto`
with DIR replaced by the extraction directory. Rendering uses Pillow with libraqm.
