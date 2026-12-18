#!/usr/bin/env bash
# Isolated build stages, plus the Transformers release used by the author.
set -euo pipefail
cd "$(dirname "$0")"
root=$1
mkdir -p "$root"
for stage in export bundle externalize reference; do
    v=$root/$stage
    uv venv --python 3.12 --allow-existing "$v"
    install=(uv pip install --python "$v/bin/python")
    if [[ $stage == export || $stage == reference ]] && [[ $(uname -s) == Linux ]]; then
        "${install[@]}" --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu torchvision==0.28.0+cpu
    fi
    "${install[@]}" -r "requirements-$stage.txt"
    if [[ $stage == export ]]; then
        "${install[@]}" --no-deps -r requirements-export-nodeps.txt
    fi
    uv pip freeze --python "$v/bin/python" > "$root/$stage.txt"
done
