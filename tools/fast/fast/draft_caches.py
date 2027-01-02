"""The notes about the caches in the header of a file with a draft model."""
from .given import opened

CACHES = (("k", "TYPE_GLOBAL_KEY_CACHE", 2), ("v", "TYPE_GLOBAL_VALUE_CACHE", 3))


def scratch(rows):
    """Room behind the final verifier row, rounded to whole groups of four slots."""
    return (rows + 3) // 4 * 4


def with_caches(data, config, layers, original=None, *, rows=0):
    """The notes about the caches, with those of the draft model behind them."""
    from litert_lm_builder.runtime.proto.executor_metadata_pb2 import ExecutorMetadata, StateBuffer

    meta = ExecutorMetadata.FromString(data)
    for state in meta.llm_executor_metadata.state_buffers:
        if (original and original != config.cache and state.maximum_sequence_length in (original, opened(original))
                and state.type in (StateBuffer.TYPE_GLOBAL_KEY_CACHE, StateBuffer.TYPE_GLOBAL_VALUE_CACHE)):
            state.maximum_sequence_length = config.cache
    for i in range(config.draft_start, config.draft_start + layers):
        for name, kind, axis in CACHES:
            port = f"kv_cache_{name}_{i}"
            meta.llm_executor_metadata.state_buffers.add(
                prefill_input_name=port, prefill_output_name=port, decode_input_name=port, decode_output_name=port,
                type=getattr(StateBuffer, kind), sequence_axis=axis, maximum_sequence_length=config.cache + scratch(rows),
            )  # fmt: skip
    if config.conv_layers or getattr(config, "inkling", False):
        from .late import queues

        for port in queues(config, layers):
            meta.llm_executor_metadata.state_buffers.add(
                prefill_input_name=port, prefill_output_name=port, decode_input_name=port, decode_output_name=port,
                type=StateBuffer.TYPE_LINEAR_ATTENTION,
            )
    data = meta.SerializeToString(deterministic=True)
    return lambda: (data,)
