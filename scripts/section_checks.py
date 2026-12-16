"""Compare section metadata across checksum-aware LiteRT-LM repacks."""


def same_section_items(source, destination, source_digest, destination_digest):
    """Allow a new or recomputed sha256, never a lost one or a stale value."""
    def checked(items, digest):
        for item in items:
            if item["key"] == "sha256" and item["value"] != digest:
                raise ValueError("Wrong section hash")
        return [item for item in items if item["key"] != "sha256"]

    before = checked(source, source_digest)
    after = checked(destination, destination_digest)
    source_hashes = len(source) - len(before)
    destination_hashes = len(destination) - len(after)
    return before == after and destination_hashes >= source_hashes
