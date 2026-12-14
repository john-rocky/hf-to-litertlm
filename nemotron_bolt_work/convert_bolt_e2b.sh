#!/usr/bin/env bash
# Usage: PY=/path/to/python convert_bolt_e2b.sh OUTDIR [fetch shim int4 sections]
# Use a separate output directory per model. Interpreter pins are in convert_bolt_e4b.sh.
REPO=nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16
REV=a72c56a64fbff24246ca8ffb44e7e445c1d08631
NAME=NVIDIA-Nemotron-3.5-Bolt-E2B
source "$(dirname "$0")/convert_bolt_common.sh"
