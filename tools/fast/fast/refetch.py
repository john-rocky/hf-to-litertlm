"""Give the owner of a damaged shard a reproducible recovery command."""
import shlex

from .errors import Unusable


def retry(file, source=None):
    if source and source.revision:
        command = shlex.join(["hf", "download", source.name, file, "--revision", source.revision, "--force-download"])
        return f"To refresh that cached shard, run {command}"
    return ('Set REPO_ID and REVISION to the original repository and revision. Fetch a separate copy with '
            f'hf download "$REPO_ID" {shlex.quote(file)} --revision "$REVISION" --force-download --local-dir "$(mktemp -d)"')


def damaged(file, why, source=None):
    return Unusable(f"{file} {why}. Download it again. {retry(file, source)}")
