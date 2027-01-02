"""Library loading and execution options. The writer checks model classes separately and uses its own precision and attention operators."""
REMARKS = frozenset("""
    _attn_implementation _attn_implementation_autoset _attn_implementation_internal _commit_hash _flash_attn_2_enabled _from_model_config
    _name_or_path architectures attn_implementation dtype torch_dtype transformers_version
""".split())
