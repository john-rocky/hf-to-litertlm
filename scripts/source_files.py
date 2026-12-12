"""Authenticate snapshot files against entries from a pinned Hub tree."""
import hashlib


def verified_tree_files(snap, revision, tree, names):
    """Return lock rows for the named files, or raise ValueError on the first mismatch."""
    rows = []
    for name in names:
        path, entry = snap / name, tree.get(name)
        if entry is None or not path.is_file():
            raise ValueError(f"{name}: not in the snapshot or not in the Hub tree at {revision}")
        size = path.stat().st_size
        if size != entry.size:
            raise ValueError(f"{name}: size mismatch (local {size:,} B, the Hub {entry.size:,} B)")
        h256 = hashlib.sha256()
        h1 = None if entry.lfs else hashlib.sha1(f"blob {size}\0".encode())
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h256.update(chunk)
                if h1:
                    h1.update(chunk)
        if entry.lfs and h256.hexdigest() != entry.lfs.sha256:
            raise ValueError(f"{name}: sha256 mismatch (local {h256.hexdigest()}, the Hub {entry.lfs.sha256})")
        if h1 and h1.hexdigest() != entry.blob_id:
            raise ValueError(f"{name}: blob sha1 mismatch (local {h1.hexdigest()}, the Hub {entry.blob_id})")
        rows.append({"path": name, "size": size, "sha256": h256.hexdigest(), "lfs": bool(entry.lfs)})
    return rows
