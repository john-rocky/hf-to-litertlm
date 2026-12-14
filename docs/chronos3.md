# Chronos-3 time-series forecasts

The converter exports Amazon’s pinned Chronos-3 models to float32 and dynamic-int8 LiteRT graphs and checks their CPU forecasts on held-out observations. Give it one numeric history to forecast 103 quantiles for the next 1,024 steps.

```sh
uv run python scripts/convert.py amazon/chronos-3-base --revision 82143e8cca0640097599f53020829e66423e1f20
```

For large, substitute `amazon/chronos-3-large` and revision `7145d9f8c5e26d06b13dd03a26cb3276e22be9f6`. The route accepts these two revisions. Use the source pipeline for grouped series, covariates, text, aggregation or a different model horizon. For a shorter forecast from this graph, take the first steps of its output. [Pinned source pipeline](https://github.com/amazon-science/chronos-forecasting/tree/e92ce1f306e69c4a2f734057178dc33b7d11e218/src/chronos/chronos3)

## Run a forecast

Pass a one-dimensional float32 history to the supplied host implementation. NaN marks missing observations. The result has shape `[1, 103, 1024]` in the original units. Index 51 is the median. The levels in order are 0.001, 0.005, every percentile from 0.01 through 0.99, 0.995 and 0.999.

```python
from ai_edge_litert.interpreter import Interpreter
from chronos3_work.forecast import predict

interpreter = Interpreter(model_path="out/chronos-3-base/forecast-f32.tflite", num_threads=8)
interpreter.allocate_tensors()
quantiles = predict(interpreter, history)
```

The host takes the last 32,768 steps and normalizes observed values by their mean and population standard deviation. A constant history uses its value and scale 0.00001. An entirely missing history uses zero and one. It applies the inverse hyperbolic sine, left-pads missing steps and divides the result into 2,048 patches of width 16. The source pipeline supports separate rows for a target and its covariates. This graph represents a single target with unknown future values. [Source normalization and patching](https://github.com/amazon-science/chronos-forecasting/blob/e92ce1f306e69c4a2f734057178dc33b7d11e218/src/chronos/chronos3/layers.py#L25-L90)

| Float32 graph input | Shape | Contents |
|---|---|---|
| `patches` | 2048 × 48 | Per patch, 16 time indices divided by 8,192, 16 normalized values with zero for missing, then 16 observation indicators |
| `frame` | 1 × 11 | Level and scale features, including spreads over the last full, half, quarter and eighth of the observed history span |
| `mask` | 1 × 1 × 1 × 2116 | Additive attention mask for three prefix tokens, context patches, one register and 64 future patches |
| `cos`, `sin` | 1 × 1 × 2116 × 64 each | Rotary position factors at the positions of the left-padded source sequence |
| `length_scale` | 1 | Logarithmic attention scale from the count of kept tokens preceding the future |

The graph runs the patch and frame embeddings, transformer blocks and output projection. In the base int8 graph, each dense layer stores int8 weights and one float32 scale per output row and quantizes activations at execution. Large uses this quantization only on the transformer block linear layers. Its input and frame embeddings, output head and all normalization stay float32. The output `quantile_head` has shape `[64, 1648]`. Reshape its channels into 103 quantiles by 16 steps and concatenate patches along time. The middle channel is the median in transformed units. Apply softplus to the other channels, multiply by the gaps between standard-normal quantiles divided by ln(2), and cumulatively subtract or add these increments moving outward from the median. Apply sinh and undo the normalization. For symmetric averaging, run a sign-reversed history and subtract its reversed quantile axis before dividing by two. Skip the second call when the observed minimum is zero. Clip nonnegative series at zero, round integer-valued series and return zeros for a wholly missing history. [Host implementation](../chronos3_work/forecast.py)

## The H-step check

The final H observations of each public R series are the test set. Each forecast sees only the preceding context. The H-step scores use the first H steps of the default 1,024-step forecast. Requesting a shorter horizon from the PyTorch pipeline can change its forecast. H is 12 for monthly and quarterly series. LakeHuron and lh have frequency one in the fixtures. MASE uses the seasonal lag of the **training** history. [R datasets](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/00Index.html) · [Fixture values](../chronos3_work/fixtures/series.csv)

| Series | Context points | H | MASE lag |
|---|---:|---:|---:|
| austres | 77 | 12 | 4 |
| nottem | 228 | 12 | 12 |
| JohnsonJohnson | 72 | 12 | 4 |
| LakeHuron | 97 | 1 | 1 |
| lh | 47 | 1 | 1 |
| UKgas | 96 | 12 | 4 |

The check left-pads each context with NaNs to the graph’s fixed length. It runs the pinned float32 PyTorch pipeline with one and eight threads, verifies identical preprocessed inputs and retains the head from each signed pass. The raw-head comparison replays all six captured inputs from each eight-thread call in LiteRT. A separate end-to-end comparison runs the route’s host `predict()` on the original fixture history, including its own input preparation, both signed graph calls, decoding and symmetric averaging. Its reference is the default forecast saved directly from the eight-thread pipeline.

For every series and quantile, the check records the maximum absolute end-to-end difference over H and over all 1,024 steps, divided by the positive source call’s scale. Float32 must stay within 0.001 source scales over H. The full-horizon magnitudes are descriptive. Both precisions require finite raw heads and decoded values on each signed call and a finite combined forecast across all 103 quantiles and 1,024 steps.

For each of the 103 raw head channels, take the largest absolute difference across series, signed calls and steps. The first 64 steps of the two PyTorch runs establish the noise floor for that channel. At both H and 64 steps, float32 must be within the larger of 0.001 and three times that floor. The report includes the full 1,024-step differences for diagnosis and the PyTorch noise in original units over H.

End-to-end forecast quality uses the nine deciles from 0.1 through 0.9 in original units. For each series, WQL is twice the sum of pinball loss over the holdout, averaged over the nine levels and divided by the sum of absolute held-out observations. MASE divides the median forecast’s mean absolute error by the mean absolute seasonal difference in the context. Each series has equal weight in the final means. Float32 mean WQL must be within 1% of PyTorch. Int8 permits up to a 5% increase in mean WQL and a 15% increase for any individual series. Improvements pass both int8 rules.

The following captured-input replay measurements guided graph selection. Base ships its original int8 graph. On large, all-linear int8 raised austres WQL from 0.00180962 to 0.00225577 (+24.65%). The shipped block-only variant brought it to 0.00186095 (+2.84%), its largest series increase. Both models write the selected int8 graph as `forecast-int8.tflite`.

| Checkpoint | Precision | Raw head max at H | Raw head max at 64 | PyTorch mean WQL | LiteRT mean WQL | Largest series WQL increase |
|---|---|---:|---:|---:|---:|---:|
| base | f32 | 1.764297e-05 | 2.002716e-05 | 0.03637243 | 0.03637245 | +0.00014% |
| base | int8 | 0.15672 | 0.2707096 | 0.03637243 | 0.03718451 | +3.83% |
| large | f32 | 3.147125e-05 | 3.147125e-05 | 0.04160255 | 0.04160246 | +0.00000% |
| large | all-linear int8 (rejected) | 0.171159 | 0.2533642 | 0.04160255 | 0.04202436 | +24.65% |
| large | block-only int8 | 0.1654668 | 0.1654668 | 0.04160255 | 0.04206854 | +2.84% |

The command writes graphs, a build lock and `check/compare.json` under `out/chronos-3-base/` or `out/chronos-3-large/`. The checked lock records graph sizes and SHA-256, source and toolchain identities, scoring rules, horizons, mean scores and the SHA-256 of the comparison. Repeating the command reuses graph files with the pinned SHA-256 and reruns the source and LiteRT comparisons. Static inspection covers operators, rank and shapes. The end-to-end measurements use the LiteRT CPU interpreter. [Reference capture](../chronos3_work/fixtures/reference.py) · [Scoring code](../chronos3_work/check.py)

To verify graph reproducibility in a fresh directory, run `uv run python scripts/verify_lock.py out/chronos-3-base/chronos-3-base.lock.json`.

After a checked conversion, run `chronos3_work/phone_check.sh SERIAL out/chronos-3-base [cpu|gpu] [f32|int8]` (default `cpu f32`). Set `FORECAST_RUNNER` to the Android LiteRT CompiledModel runner and `FORECAST_RUNNER_LIBS` to its library directory. The script header lists the runner arguments. The script uses `adb` to replay the eight-thread PyTorch inputs for both signs of each series, then pulls the raw heads for decoding and scoring on the host. To exercise the same files with the host CPU interpreter, replace `SERIAL` with `--host`. Both modes write `check/phone_<variant>_<backend>.json` with the run mode and scores, and exit 0 when the captured-input replay passes its raw-head and WQL checks.

## Pixel 11 Pro

**Run it on the CPU.** On 2026-12-14 the route’s phone check replayed the signed fixture inputs with LiteRT 2.3.2 CompiledModel. The GPU used OpenCL at default precision. Percentages below compare mean held-out WQL with the eight-thread PyTorch reference.

| Checkpoint | Precision | CPU | GPU |
|---|---|---|---|
| Base | Float32 | Passed (+0.00007%) | Failed the raw-head and mean WQL limits (+4.88924%). UKgas rose 8.01249% and JohnsonJohnson rose 6.01410%. |
| Base | Int8 | Passed (+1.70846%) | Failed (+5.27107% mean WQL, +26.17048% on austres). |
| Large | Float32 | Not run | Failed to load. `LiteRtCreateCompiledModel` returned status 3 after the delegate failed to apply. |
| Large | Block-only int8 | Passed (+0.00272%) | Not run |
