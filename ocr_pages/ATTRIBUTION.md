# Page sources

All text was written for this suite. The PNGs use Noto Sans Regular, Noto Sans
Arabic, Bengali, Devanagari and Thai Regular and Noto Sans CJK Regular (JP, KR,
SC faces), under the SIL Open Font License 1.1. No font binaries are included.

To regenerate with Pillow 13.0.0 and libraqm, extract the Ubuntu 24.04 packages
`fonts-noto-core` (20201225-2) and `fonts-noto-cjk` (1:20230817+repack1-3)
into the same directory with `dpkg-deb -x`. From the checkout root run
`uv run --frozen python ocr_pages/render.py DIR/usr/share/fonts`, substituting
the extraction directory for DIR. The photo uses seed 3791.
