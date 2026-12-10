"""Package a quantized text decoder with its token table inside the graph.

Pass the export flags and set PACK_DECODER to the quantized TFLite file.
The stock tokenizer and packaging tasks need only the checkpoint metadata.
"""
import copy
import dataclasses
import json
import os
import sys
import types

import transformers
from litert_torch.generative.export_hf import export as lib
from litert_torch.generative.export_hf import export_main
from litert_torch.generative.export_hf import export_utils
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import litert_lm_builder

DECODER = os.environ['PACK_DECODER']
EXPECTED_TASKS = ['export_additional_models', 'export_text_prefill_decode_model', 'export_tokenizer', 'package_model']


def light_artifacts(model_path, export_config):
  """What export_lib.load_model returns for TEXT_GENERATION, minus the weights (model = config + generation config)."""
  task = export_config.task
  config = export_lib._load_hf_config(model_path, export_config, trust_remote_code=False, task=task)
  if hasattr(config, 'allow_global_per_layer_attribute_access'):
    config.allow_global_per_layer_attribute_access = True
  if hasattr(config, 'text_config') and hasattr(config.text_config, 'allow_global_per_layer_attribute_access'):
    config.text_config.allow_global_per_layer_attribute_access = True
  config._attn_implementation = 'lrt_transposed_attention'
  if export_config.moe_exports_implementation:
    config._experts_implementation = export_config.moe_exports_implementation
    if hasattr(config, 'text_config'):
      config.text_config._experts_implementation = export_config.moe_exports_implementation
  gen_cfg = transformers.GenerationConfig.from_pretrained(model_path)
  orig_gen_cfg = copy.deepcopy(gen_cfg)
  gen_cfg.cache_implementation = 'static'
  gen_cfg.do_sample = False
  tokenizer = export_lib._load_tokenizer(model_path, False)
  if not getattr(tokenizer, 'chat_template', None):
    template_file = os.path.join(model_path, 'chat_template.json')
    with open(template_file) as f:
      tokenizer.chat_template = json.load(f)['chat_template']
  model = types.SimpleNamespace(config=config, generation_config=gen_cfg)
  return export_lib.SourceModelArtifacts(
      model=model, model_config=config, text_model_config=getattr(config, 'text_config', config),
      tokenizer=tokenizer, generation_config=orig_gen_cfg)


def run_export_tasks(export_tasks, export_config, source_model_artifacts=None):
  sma = light_artifacts(export_config.model, export_config)
  updated = export_lib.update_export_config(export_config, sma)
  if updated is not export_config:
    for field in dataclasses.fields(export_config):
      setattr(export_config, field.name, getattr(updated, field.name))
    export_utils.validate_pipeline_config(export_config)
  if export_config.externalize_embedder:
    raise SystemExit('externalize_embedder is True after update_export_config: this tool packs no embedder')
  names = [t.__name__ for t in lib._build_export_tasks(export_config)[0]]
  print('STOCK_TASKS', names, flush=True)
  if names != EXPECTED_TASKS:
    raise SystemExit(f'unexpected stock task list {names}')
  ema = export_lib.ExportedModelArtifacts(prefill_decode_model_path=DECODER, embedder_model_path=None)
  ema = export_lib.export_tokenizer(sma, export_config, ema)
  ema = litert_lm_builder.package_model(sma, export_config, ema)
  print('PACKED', ema.litert_lm_model_path, flush=True)
  return ema


lib.run_export_tasks = run_export_tasks

if __name__ == '__main__':
  export_main.main(None)
