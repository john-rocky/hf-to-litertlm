# Changelog

## 0.2.4 — 2026-12-24 (source release)

- Add `Variant.platforms` for `variants[].platforms` (manifest 0.1.6), the platforms a file is made for; `null` when the manifest has no list. `resolve` considers such a file only when the requested platform is in its list, and not when no platform is requested. If that leaves no file at all, the field is ignored.
- `fromJson` checks the elements of `platforms` like those of the other string lists.
- Manifests without the field resolve as before.

## 0.2.3 — 2026-10-07 (source release)

- Add `LitertlmManifest.thinkingControl` and `Capabilities.thinkingControl` for `model.capabilities.thinking.control` (manifest 0.1.3): `switch`, `always`, `never` or `model`. An absent value, or one this reader does not know, is `null`; parsing does not fail on it.
- Resolution is unchanged.

## 0.2.2 — 2026-09-08 (source release)

- Report missing, empty or non-string `repo` and variant `file` values with descriptive `FormatException`s.
- Add optional `sourceRepo` to `LitertlmManifest.fromJson` so forked manifests resolve downloads from their fetch source. Existing calls still use the manifest's `repo`; revision precedence is unchanged.
- Exclude backend lists emptied after parsing; return `null` if no candidates remain.
- Document local path installation and include the package license and third-party notice.

Adapted from @hung-yueh's [manifest resolver hardening](https://github.com/hung-yueh/react-native-litert-lm/commit/09f44d348014a213593d40f63ff784e32b70dde3), released in [react-native-litert-lm 0.7.0](https://github.com/hung-yueh/react-native-litert-lm/releases/tag/v0.7.0) under MIT. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Thinking markers and declared channels retain their existing behavior.
