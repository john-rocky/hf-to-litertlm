# Evaluation audio

VoxConverse test v0.3, CC BY 4.0, used for research. Copyright remains
with the original video owners. Joon Son Chung, Jaesung Huh, Arsha Nagrani,
Triantafyllos Afouras and Andrew Zisserman, “Spot the conversation:
speaker diarisation in the wild,” Interspeech 2020.
[Upstream license and citation](https://github.com/joonson/voxconverse/blob/24bf60be297701cd7e4ef18550c6d390c1b87365/README.md)
and [download card](https://huggingface.co/datasets/ggfox00000/dia-voxconverse-test/blob/7e3ea2807400b9ed79451e20513f7a50ac4fd846/README.md).
The first 220 seconds of bjruf, bidnq and dgvwu are clipped with their
annotations. These are the first test filenames in alphabetical order
for each of 2, 3 and 4 speakers with over 12 turns, over one second of
overlap and annotations spanning the end of the excerpt. Full source
RTTMs were compared to the upstream release.

FLEURS, Google, “FLEURS: Few-shot Learning Evaluation of Universal
Representations of Speech,” English and French test subsets.
[License and dataset card](https://huggingface.co/datasets/google/fleurs/blob/70bb2e84b976b7e960aa89f1c648e09c59f894dd/README.md),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The mixtures use one utterance per gender and language, trimmed at the
start and cut to seven seconds, repeated or combined with pauses and
overlap, peak normalized and converted to mono PCM16. Each inserted clip
defines one reference turn, including pauses within the sentence.
Run `uv run --frozen --project diarization_work/reference python diarization_work/audio.py`
to recreate the short files. Source parquet hashes are in asr/fleurs_test.json.
The full-size VoxConverse downloads and every evaluation input are pinned
in audio/pins.json.

The numerical VBx port follows the Apache-2.0 implementation in
[pyannote.audio](https://github.com/pyannote/pyannote-audio/blob/4.0.4/src/pyannote/audio/utils/vbx.py),
derived from BUTSpeechFIT/VBx, with the transition-free prior update.
See the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
