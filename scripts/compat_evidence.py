"""Display the measurement behind a matched edge-compat row."""

# Some pinned rows record only a number. Supply its runtime from the row's
# conditions or the corresponding device/probe runner, never the snapshot version.
LM_BUILDS = {
    ("gpu_metal_mac", "0.14.0"),
    ("gpu_metal_mac", "0.15.0"),
    ("gpu_mldrift", "0.16.0"),
}

BARE_VERSIONS = {
    ("gpu_mldrift", "2.1.3"): "LiteRT {} OpenCL",
    ("gpu_mldrift", "2.1.5"): "LiteRT {} OpenCL",
    ("gpu_mldrift", "2.1.6"): "LiteRT {} OpenCL",
    ("gpu_mldrift", "2.2.0"): "LiteRT {} OpenCL",
    ("gpu_metal_mac", "2.3.0"): "ai-edge-litert {} CompiledModel Metal",
    ("gpu_metal_mac", "2.4.0.dev20261022"): "ai-edge-litert-nightly {} CompiledModel Metal",
    ("webgpu_mac", "2.1.6"): "ai-edge-litert {} CompiledModel Metal",
    ("cpu_xnnpack", "2.1.6"): "ai-edge-litert {} Interpreter",
    ("webgpu_mldrift", "2.5.3"): "@litertjs/core {} WebGPU",
    ("wasm_xnnpack", "2.5.3"): "@litertjs/core {} WebAssembly",
}


def measurement(backend, row):
    evidence = row["evidence"]
    source = evidence["source_model"]
    version = evidence.get("litert_version", "")
    runtime = version
    is_lm = version.lower().startswith("litert-lm ")
    if (backend, version) in LM_BUILDS and not source.startswith("probe:"):
        runtime = f"litert-lm {version}"
        is_lm = True
    elif not version or (version[:1].isdigit() and " " not in version):
        template = BARE_VERSIONS.get((backend, version), "an unspecified runtime (evidence version {})")
        runtime = template.format(version or "unspecified")

    # Two FC rows target the same Qualcomm compiler version. Only the
    # on-phone JIT was hosted by LiteRT-LM. The int16 test was an offline AOT.
    if backend == "npu_qnn_htp_android" and source.startswith("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 rev "):
        is_lm = True
        source = "a converted build of " + source.split(" rev ")[0] + " (unpublished dynamic-range int8)"
        runtime = ("self-built LiteRT-LM main (at or before b12c62c7) with the "
                   f"LiteRT {version} Qualcomm compiler plugin (QAIRT 2.47, Galaxy S26)")
    elif backend == "npu_qnn_htp_android" and source.startswith("LiquidAI/LFM3-VL-2B @"):
        source = "a converted build of LiquidAI/LFM3-VL-2B (unpublished tiny int16 decoder probe)"
        runtime = (f"ai-edge-litert {version} + ai-edge-litert-sdk-qualcomm {version}, "
                   "QAIRT 2.47.0.260601114230 (Mac AOT for SM8850)")
    elif backend == "gpu_mldrift_android" and row["provenance"] == "inferred":
        runtime = f"the CLASSIC benchmark_model delegate (version unreported, row inferred for litert-lm {version})"
    elif backend == "cpu_xnnpack" and source.startswith("nvidia/nemotron-3.5-asr-streaming-0.6b @ea30d66d"):
        if row["op"] == "BATCH_MATMUL":
            runtime = f"LiteRT {version} CompiledModel"
            source = "the bmm_constB.tflite control for nvidia/nemotron-3.5-asr-streaming-0.6b @ea30d66d"
        else:
            runtime = f"ai-edge-litert {version} Interpreter"
            source = "a converted build of " + source
    if source.startswith("LiquidAI/LFM3-1.7B @"):
        source = "a converted build of " + source
    return source, runtime, is_lm and row["provenance"] == "measured"
