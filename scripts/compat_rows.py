"""Reviewed non-probe rows at the table pin. Hashes cover the original JSON row."""

ROWS = {
    ('cpu_xnnpack', '2.3.0', 'BATCH_MATMUL', '2b326126b4ba1387'):
        ('flag7_bmm', 'runtime [8,4,128] times constant [8,128,119] with XNNPACK flags 7'),
    ('cpu_xnnpack', '2.3.0', 'CONCATENATION', '2f8bf4f8c7cbc381'):
        ('concat24', '24 float32 inputs stacked into [24,8,56,128] or [24,1024,8]'),
    ('gpu_metal_ios', '0.15.0', 'GRAPH_IO', '0a258ceb78caf257'):
        (None, 'host I/O buffers supplied to a Metal-compiled graph at runtime'),
    ('gpu_metal_ios', '0.15.0', 'GRAPH_IO', '6bedc8286c95d729'):
        (None, 'runtime buffer allocation type and requested byte size'),
    ('gpu_metal_ios', '0.15.0', 'GRAPH_IO', '241e3af0fba664e6'):
        (None, 'cumulative live managed buffers across graphs'),
    ('gpu_metal_ios', '0.15.0', 'SOFTMAX', '004867c5a0598f93'):
        (None, 'attention chunking and wired kernel memory under device pressure'),
    ('gpu_metal_mac', '0.14.0', 'ADD', '8cf3b40902dca928'):
        ('int64', 'int64 data tensor'),
    ('gpu_metal_mac', '0.14.0', 'CAST', 'f3838296729c32e3'):
        ('int64', 'int64 data tensor'),
    ('gpu_metal_mac', '0.14.0', 'GATHER_ND', '029deb2105ab0e8d'):
        (None, 'exporter-specific lowering; the failing operand layout is unspecified'),
    ('gpu_metal_mac', '0.14.0', 'GREATER_EQUAL', '6922ced4269b7a1a'):
        ('const_comparison', 'comparison with a constant bound'),
    ('gpu_metal_mac', '0.14.0', 'LESS_EQUAL', '11977ab990b626ae'):
        ('const_comparison', 'comparison with a constant bound'),
    ('gpu_metal_mac', '0.14.0', 'STABLEHLO_COMPOSITE', '863f3c4d82b1a06c'):
        ('odml', 'odml.softmax composite'),
    ('gpu_metal_mac', '0.14.0', 'SUM', '63aaa961a51e8310'):
        ('int64', 'int64 data tensor'),
    ('gpu_metal_mac', '0.15.0', 'ADD', '8b35ea8303fac4e0'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_metal_mac', '0.15.0', 'BROADCAST_TO', 'e511af7549409491'):
        (None, 'exporter-specific lowering; the failing operand layout is unspecified'),
    ('gpu_metal_mac', '0.15.0', 'CUMSUM', 'cc95a2c6fc8216fc'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_metal_mac', '0.15.0', 'EMBEDDING_LOOKUP', '60b770b7aae20c04'):
        ('external_embedding', 'float32 table stored in an external weights buffer'),
    ('gpu_metal_mac', '0.15.0', 'EXP', 'ce4c1c5cdd343f35'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_metal_mac', '0.15.0', 'MUL', '29ebd6d70f7af6c7'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_metal_mac', '0.15.0', 'PAD', '060613038aa9d20b'):
        ('pad2', 'rank-2 input with a [2,2] paddings tensor'),
    ('gpu_metal_mac', '0.15.0', 'RESHAPE', '17404dc39fad6358'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_metal_mac', '0.15.0', 'SELECT_V2', '5365bfed0c9ef9cd'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_metal_mac', '0.15.0', 'SELECT_V2', '3b984e10d9773057'):
        ('select', 'invalid condition dtype or a branch differing from the output shape other than a constant scalar'),
    ('gpu_metal_mac', '0.15.0', 'STABLEHLO_COMPOSITE', '7f307638f1e7f387'):
        ('odml', 'odml.softmax composite'),
    ('gpu_metal_mac', '0.15.0', 'STABLEHLO_PAD', '36b89326b06209a2'):
        (None, 'exporter-specific lowering; the failing operand layout is unspecified'),
    ('gpu_metal_mac', '0.15.0', 'SUM', '36ee381202d42c50'):
        ('input6', 'rank-6 reduction input'),
    ('gpu_metal_mac', '0.15.0', 'TRANSPOSE', '49e546da573faf9f'):
        (None, 'Mamba scan rejected a permutation whose values were never recorded'),
    ('gpu_metal_mac', '0.16.0', 'ADD', 'f1655792eb007662'):
        ('scalar', 'runtime rank-0 operand in broadcast arithmetic'),
    ('gpu_metal_mac', '0.16.0', 'PAD', 'a5ebcb68f02cb6d8'):
        ('nonfinal_pad', 'rank-3 input with padding on a non-final axis'),
    ('gpu_metal_mac', '0.16.0', 'RESHAPE', '5360585f5c8abc05'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_metal_mac', '0.16.0', 'TOPK_V2', '5f6deeb02698f470'):
        ('topk', 'source channel count indivisible by four'),
    ('gpu_metal_mac', '0.16.0', 'BROADCAST_TO', '0bad70289e75a7ca'):
        ('broadcast4', 'rank-4 tensor expanded twice along its last axis'),
    ('gpu_metal_mac', '0.16.0', 'CONCATENATION', '16773dcd0eb250d6'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_metal_mac', '0.16.1', 'DIV', 'e48a3bae1acd4e55'):
        ('rank0', 'runtime rank-0 scalar statistic'),
    ('gpu_metal_mac', '0.16.1', 'MUL', 'c4fe301646d20ad5'):
        ('rank0', 'runtime rank-0 scalar statistic'),
    ('gpu_metal_mac', '2.1.6', 'BROADCAST_TO', 'c22458b1df54a870'):
        ('output5', 'rank-5 GQA expansion along the group-replication axis'),
    ('gpu_metal_mac', '2.1.6', 'FULLY_CONNECTED', '9fb1dd083eb69e01'):
        ('head_fc', 'dynamic-range int8 weights with 161 or 128802 output channels'),
    ('gpu_metal_mac', '2.1.6', 'ADD', '46e7e50070f4dc39'):
        ('rank2_table', 'runtime [N,C] plus a same-shape constant table'),
    ('gpu_metal_mac', '2.1.6', 'ADD', '22dafde84ff27f85'):
        ('mixed_table', 'runtime [N,C] plus constant [1,N,C]'),
    ('gpu_metal_mac', '2.2.0', 'PAD', '523601d68f2d85ce'):
        ('nonfinal_pad', 'rank-3 input with padding on a non-final axis'),
    ('gpu_metal_mac', '2.2.0', 'SUM', 'f617c30f67aaba8e'):
        (None, 'fp16 running sum exceeds 65504; activation values depend on execution'),
    ('gpu_metal_mac', '2.2.0', 'ADD', '0ebf2f9b9f5165fe'):
        ('sam_table', 'runtime [4096,256] plus constant [4096,256]'),
    ('gpu_metal_mac', '2.2.0', 'MUL', 'd0913105955a685b'):
        ('channel_mul', 'runtime [N,C] times constant [1,1,C]'),
    ('gpu_metal_mac', '2.2.0', 'BATCH_MATMUL', 'f54cdfcf4b10fc3a'):
        ('bmm40', 'runtime batched matmul at a failing batch and M remainder with output width 40'),
    ('gpu_metal_mac', '2.2.0', 'DYNAMIC_UPDATE_SLICE', '7d44c89b0a89df3f'):
        (None, 'CPU-resident update in a mixed GPU/CPU partition'),
    ('gpu_metal_mac', '2.2.0', 'MUL', '9c197c1ae9774385'):
        (None, 'GroupNorm tail at fp16; failing op changes with the exposed intermediate'),
    ('gpu_metal_mac', '2.2.0', 'FULLY_CONNECTED', '194763165b8a62bf'):
        ('frame_fc', 'runtime [63,1024] with per-channel dynamic-range int8 weights'),
    ('gpu_metal_mac', '2.2.0', 'ADD', '0415c86f90b217f2'):
        ('mixed_table', 'runtime [N,C] plus constant [1,N,C]'),
    ('gpu_metal_mac', '2.3.0', 'ADD', '6be3848905daafeb'):
        ('rank2_table', 'runtime [N,C] plus a same-shape constant table'),
    ('gpu_metal_mac', '2.3.0', 'MUL', '8b1315f82665b6f4'):
        ('rotary_mul', 'runtime [N,h,d] times constant [N,1,d]'),
    ('gpu_metal_mac', '2.4.0.dev20261022', 'BATCH_MATMUL', '7e2bf9e58046cba7'):
        (None, 'ring-cache batched matmul needs the runtime one-hot slot selector'),
    ('gpu_metal_mac', '2.4.0.dev20261022', 'FULLY_CONNECTED', 'fab167cae11a6db6'):
        ('weight_only_fc', 'int8 DEQUANTIZE feeding FC weights [2048,7680] or [2048,2048]'),
    ('gpu_mldrift', '0.16.0', 'ADD', 'b317b7bbaea924ed'):
        ('int64', 'int64 data tensor'),
    ('gpu_mldrift', '0.16.0', 'CAST', 'd70492a730ebafa2'):
        ('int64', 'int64 data tensor'),
    ('gpu_mldrift', '0.16.0', 'DYNAMIC_UPDATE_SLICE', 'a85066d561ab98d2'):
        ('slice_size', 'updated slice exceeds the destination shape'),
    ('gpu_mldrift', '0.16.0', 'GATHER_ND', '82c4fd8835e1f2a4'):
        (None, 'exporter-specific lowering; the failing operand layout is unspecified'),
    ('gpu_mldrift', '0.16.0', 'GREATER_EQUAL', 'c95e7bddf0c051a9'):
        ('const_comparison', 'comparison with a constant bound'),
    ('gpu_mldrift', '0.16.0', 'LESS_EQUAL', '76a3b0c7333814bd'):
        ('const_comparison', 'comparison with a constant bound'),
    ('gpu_mldrift', '0.16.0', 'SUM', 'e1e6902c6457b9e4'):
        ('int64', 'int64 data tensor'),
    ('gpu_mldrift', '2.1.3', 'RESHAPE', '7d59d5ad03396765'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_mldrift', '2.1.3', 'FULLY_CONNECTED', 'e04360ba90795026'):
        ('residual_fc', 'per-channel dynamic-range int8 FC on [1,T,C] feeding ADD'),
    ('gpu_mldrift', '2.1.3', 'CAST', '0771eec81cc5cf40'):
        ('int64', 'int64 data tensor'),
    ('gpu_mldrift', '2.1.3', 'CONV_2D', '6dd64e7dbdd5a8b8'):
        ('const_only', 'all inputs constant'),
    ('gpu_mldrift', '2.1.3', 'DIV', 'ce896109dd5ca359'):
        ('const_only', 'all inputs constant'),
    ('gpu_mldrift', '2.1.3', 'EMBEDDING_LOOKUP', 'f64b6d091ddc486f'):
        ('fp16_embedding', 'float16 constant table with empty quantization parameters'),
    ('gpu_mldrift', '2.1.3', 'MEAN', 'b963ae069c3a0020'):
        ('const_only', 'all inputs constant'),
    ('gpu_mldrift', '2.1.3', 'RESIZE_BILINEAR', 'fb702e70db57f810'):
        ('size_input', 'runtime resize size'),
    ('gpu_mldrift', '2.1.3', 'SELECT', '729b0cf61eac28d5'):
        ('const_only', 'all inputs constant'),
    ('gpu_mldrift', '2.1.3', 'SUM', '8be06a164697e8bb'):
        (None, 'multi-axis reduction over approximately 65k elements; failing extents unspecified'),
    ('gpu_mldrift', '2.1.3', 'TRANSPOSE_CONV', '38ca8b4e1759b72a'):
        (None, 'Pixel 8a rejected a transposed convolution; operand layout unspecified'),
    ('gpu_mldrift', '2.1.5', 'FULLY_CONNECTED', 'e04360ba90795026'):
        ('residual_fc', 'per-channel dynamic-range int8 FC on [1,T,C] feeding ADD'),
    ('gpu_mldrift', '2.1.5', 'MUL', '3ee9d9a13c50a72f'):
        ('dim1', 'same-rank operands broadcasting only along dimension 1'),
    ('gpu_mldrift', '2.1.6', 'ADD', '0d0f5a74aa0d9dec'):
        ('pos677', 'patch tokens plus a baked [1,677,384] position table'),
    ('gpu_mldrift', '2.1.6', 'BATCH_MATMUL', '6d7a8ec1e3a89b9a'):
        ('bmm3', 'rank-3 runtime matmul adjacent to the attention softmax'),
    ('gpu_mldrift', '2.1.6', 'FULLY_CONNECTED', 'b4fee1350f47cd80'):
        (None, 'incorrect baked [1,100,256] FFN chain depends on compilation context'),
    ('gpu_mldrift', '2.1.6', 'MUL', 'aa6fa371f2da0767'):
        ('layerscale', 'runtime features times a baked [384] scale feeding ADD'),
    ('gpu_mldrift', '2.2.0', 'BATCH_MATMUL', '602bf64822bdc9a1'):
        ('const_bmm', 'constant left operand and runtime right operand'),
    ('gpu_mldrift', '2.2.0', 'DEQUANTIZE', 'ad8b9a6cb1c3af12'):
        ('dequant_fc', 'int8 [4096,4096] weight dequantized into a single-token float32 FC'),
    ('gpu_mldrift', '2.2.0', 'SQUARED_DIFFERENCE', '71f4cbbc4c814acb'):
        (None, 'squared differences overflow for particular fp16 activations'),
    ('gpu_mldrift_android', '0.16.0', 'ADD', '632049aef517a024'):
        ('scalar', 'runtime rank-0 operand in broadcast arithmetic'),
    ('gpu_mldrift_android', '0.16.0', 'ADD', '607ede4fa576abb2'):
        ('int64', 'int64 data tensor'),
    ('gpu_mldrift_android', '0.16.0', 'BROADCAST_TO', 'bc7d7522709d957d'):
        ('output5', 'rank-5 GQA expansion along the group-replication axis'),
    ('gpu_mldrift_android', '0.16.0', 'BROADCAST_TO', '1d728e05732fdb35'):
        ('broadcast', 'float32 BROADCAST_TO rejected at any rank'),
    ('gpu_mldrift_android', '0.16.0', 'CAST', '8bd33cdb00e10ac9'):
        ('int64', 'int64 data tensor'),
    ('gpu_mldrift_android', '0.16.0', 'CONCATENATION', 'dec514b0172edd0c'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_mldrift_android', '0.16.0', 'CUMSUM', 'c71d6f5e4efd4a13'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_mldrift_android', '0.16.0', 'EXP', 'bab510262d7a2c67'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_mldrift_android', '0.16.0', 'FULLY_CONNECTED', 'd8c328d503f9be63'):
        ('head_fc', 'dynamic-range int8 weights with 161 or 128802 output channels'),
    ('gpu_mldrift_android', '0.16.0', 'GATHER_ND', '291353521d62d088'):
        (None, 'exporter-specific lowering; the failing operand layout is unspecified'),
    ('gpu_mldrift_android', '0.16.0', 'GREATER_EQUAL', '9e8dbd8a7a20f868'):
        ('const_comparison', 'comparison with a constant bound'),
    ('gpu_mldrift_android', '0.16.0', 'LESS_EQUAL', '981142b2c0847cb0'):
        ('const_comparison', 'comparison with a constant bound'),
    ('gpu_mldrift_android', '0.16.0', 'MUL', '1a429c6b0bcf21b5'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_mldrift_android', '0.16.0', 'PAD', 'b909b208051f60b9'):
        ('pad2', 'rank-2 input with a [2,2] paddings tensor'),
    ('gpu_mldrift_android', '0.16.0', 'RESHAPE', '61dc5c08637a29fa'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_mldrift_android', '0.16.0', 'SELECT_V2', '0cd19ae0e49df0d1'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('gpu_mldrift_android', '0.16.0', 'SLICE', '3d45de7bc6e93b70'):
        ('input5', 'input of rank 5 or higher'),
    ('gpu_mldrift_android', '0.16.0', 'STABLEHLO_COMPOSITE', '55a750d767dbc5fb'):
        ('odml', 'odml.softmax composite'),
    ('gpu_mldrift_android', '0.16.0', 'SUM', '5d1853b00f066bf1'):
        ('int64', 'int64 data tensor'),
    ('gpu_mldrift_android', '0.16.0', 'TRANSPOSE', '19e735c0e8bd486d'):
        (None, 'Mamba scan rejected a permutation whose values were never recorded'),
    ('gpu_webgpu_mac', '0.18.1', 'FULLY_CONNECTED', '7ce7e1594dd9acda'):
        ('weight_only_fc', 'int8 DEQUANTIZE feeding FC weights [2048,7680] or [2048,2048]'),
    ('npu_qnn_htp_android', '2.2.0', 'FULLY_CONNECTED', '23028d638c024605'):
        ('drq_fc', 'unquantized float32 activation and result with per-channel dynamic-range int8 weights'),
    ('npu_qnn_htp_android', '2.2.0', 'FULLY_CONNECTED', '1016284144532681'):
        ('int16_fc', 'quantized int16 activation and result with signed per-channel int16 weights'),
    ('npu_qnn_htp_android', 'selfbuilt-2978f98', 'ADD', '5dc436f9c59a89bb'):
        ('concat_bytes', 'int16 concatenation operand at or above the smallest measured failing size (1,081,344 bytes)'),
    ('webgpu_mldrift', '2.5.3', 'ARG_MAX', '7c75ee2824d6934c'):
        ('argmax64', 'rank-0 int64 argmax result'),
    ('webgpu_mldrift', '2.5.3', 'BROADCAST_TO', '84e228cca94231d8'):
        ('broadcast', 'float32 BROADCAST_TO rejected at any rank'),
    ('webgpu_mldrift', '2.5.3', 'GATHER_ND', '9a34e97e36194166'):
        (None, 'reflect-padding or computed embedding-index lowering; failing indices unspecified'),
    ('webgpu_mldrift', '2.5.3', 'RESHAPE', '8ee6534081e8c93d'):
        ('rank5', 'tensor of rank 5 or higher'),
    ('webgpu_mldrift', '2.5.3', 'STABLEHLO_PAD', '123c7bcfd514f735'):
        (None, 'reflect padding lowering; pad mode and failing extents unspecified'),
}
