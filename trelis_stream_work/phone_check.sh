#!/usr/bin/env bash
# phone_check.sh SERIAL OUT BACKEND VARIANT
set -eu
work=$(cd "$(dirname "$0")" && pwd)
export PATH="$PATH:$HOME/.local/bin"
python=python3
if [[ -n ${UV_PROJECT_ENVIRONMENT:-} && -x $UV_PROJECT_ENVIRONMENT/bin/python ]]; then
    python=$UV_PROJECT_ENVIRONMENT/bin/python
fi
if ! "$python" -c 'import numpy; from hashlib import file_digest' 2>/dev/null; then
    python=$(uv run --frozen --project "$work/.." python -c 'import sys; print(sys.executable)')
fi
exec "$python" "$work/phone_check.py" "$@"
