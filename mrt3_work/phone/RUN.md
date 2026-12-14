# Run the stage 2 generator on Android CPU

The folder contains a mixed float16-weight generator, LiteRT 2.3.2 for Android arm64, and two warm fixtures. Allow 13 GiB of device storage plus headroom for the bundle, packed weights, and results. The runner uses four CPU threads and prints its peak RSS in KiB. A file lock protects cache construction and the successful run publishes the cache for later invocations.

Each fixture starts just before frame 15 (zero-based). The default four-step reference covers frames 15 through 18. For a kit rebuilt with a different step count, use that count in both rollout commands. Each step consumes the clip's next eight audio codes and the pair's twelve style codes. The graph chooses its twelve unique IDs greedily with all forced IDs set to −1. The runner feeds all 186 next-state tensors into the next step.

| Fixture | Checker prompt |
| --- | --- |
| libri1 | Soft brushed jazz drums |
| vibeace | SOLO cello in a stone chapel |

On x86, steps 2–4 took 0.318–0.347 s each. Warm single-step processes took 13.42 s and 11.59 s in repeated measurements. Scaling each pair's subsequent steps by 24 s divided by its warm host time gives an estimated 52 s for the cold libri1 rollout and 26 s for the warm vibeace rollout. Budgeting the full Pixel 8a single-step time for every additional step gives 122 s cold and 96 s warm, or 3 min 38 s for both. The on-device measurements cover single steps. Rollout times are estimates.

## Copy and verify on the Mac

Run these commands in the directory containing the `phone` folder with the intended phone connected. Use a fresh device directory to measure cache creation. Keep the same shell for the commands below.

```sh
device=/data/local/tmp/mrt3-phonekit
adb shell df -h /data/local/tmp
adb shell "mkdir '$device'" &&
  adb push phone/. "$device/" &&
  adb shell "cd '$device' && chmod 755 run-pixel.sh runner/ftfl_paged && sha256sum -c SHA256SUMS"
```

## Single step

```sh
adb shell "cd '$device' && ./run-pixel.sh libri1 cold-libri1"
adb shell "cd '$device' && ./run-pixel.sh vibeace warm-vibeace"
```

Each command writes all 188 outputs. The second run should log `Reusing packed cache`. Use a fresh label each time so previous runs stay available.

## Greedy rollout

```sh
adb shell "cd '$device' && ./run-pixel.sh libri1 rollout-libri1 --rollout 4"
adb shell "cd '$device' && ./run-pixel.sh vibeace rollout-vibeace --rollout 4"
```

The native command is `ftfl_paged LIBDIR MODEL INPUTDIR OUTPUTDIR CACHEFILE [--rollout N CONDITIONS.i32]`. The shell wrapper creates the output and cache directories. Each conditioning row holds 24 little-endian int32 values. Row zero must match the single-step input. N can range from one to the number of supplied rows. Each rollout writes `ids.i32` (N consecutive frames of twelve little-endian int32 unique IDs) and the 186 final state files under their output ordinals from `manifest.json`.

## Pull and compare on the Mac

Use Python 3.11 or later. Single-step comparison requires exact integer outputs and allows up to 0.000040 absolute float32 error (the largest measured was 0.000039100647). Omit `--float-atol` for byte-for-byte Linux replay. Rollout comparison checks the complete packaged reference and reports the exact count out of twelve at each step. A mismatch reports the first step (one-based), clip frame and codebook (zero-based), and that codebook's host top-1 minus top-2 logit margin.

```sh
pulled=$(mktemp -d "$PWD/pixel-results.XXXXXX")
adb pull "$device/results/." "$pulled/"
python3 phone/compare.py libri1 "$pulled/cold-libri1/tensors" --float-atol 0.000040
python3 phone/compare.py vibeace "$pulled/warm-vibeace/tensors" --float-atol 0.000040
python3 phone/compare_rollout.py libri1 "$pulled/rollout-libri1/tensors"
python3 phone/compare_rollout.py vibeace "$pulled/rollout-vibeace/tensors"
cat "$pulled"/*/run.log
```

After pulling the results, remove the bundle, generated cache, and outputs from the device.

```sh
adb shell 'rm -rf /data/local/tmp/mrt3-phonekit'
```
