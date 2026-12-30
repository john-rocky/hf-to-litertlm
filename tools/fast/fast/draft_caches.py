"""The notes about the caches in the header of a file with a draft model."""
CACHES = (("k", "TYPE_GLOBAL_KEY_CACHE", 2), ("v", "TYPE_GLOBAL_VALUE_CACHE", 3))


def with_caches(data, config, layers, original=None):
    """The notes about the caches, with those of the draft model behind them."""
    from litert_lm_builder.runtime.proto.executor_metadata_pb2 import ExecutorMetadata, StateBuffer

    meta = ExecutorMetadata.FromString(data)
    for state in meta.llm_executor_metadata.state_buffers:
        if (original and original != config.cache and state.maximum_sequence_length == original
                and state.type in (StateBuffer.TYPE_GLOBAL_KEY_CACHE, StateBuffer.TYPE_GLOBAL_VALUE_CACHE)):
            state.maximum_sequence_length = config.cache
    for i in range(config.layers, config.layers + layers):
        for name, kind, axis in CACHES:
            port = f"kv_cache_{name}_{i}"
            meta.llm_executor_metadata.state_buffers.add(
                prefill_input_name=port, prefill_output_name=port, decode_input_name=port, decode_output_name=port,
                type=getattr(StateBuffer, kind), sequence_axis=axis, maximum_sequence_length=config.cache,
            )  # fmt: skip
    if config.linear_heads:
        from .late import queues

        for port in queues(config, layers):
            meta.llm_executor_metadata.state_buffers.add(
                prefill_input_name=port, prefill_output_name=port, decode_input_name=port, decode_output_name=port,
                type=StateBuffer.TYPE_LINEAR_ATTENTION,
            )
    data = meta.SerializeToString(deterministic=True)
    return lambda: (data,)
