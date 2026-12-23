/// litertlm_manifest — reference reader for `litertlm_manifest.json`
/// (the deployment manifest shipped at the root of .litertlm model repos).
///
/// Core is IO-free: pass a parsed manifest map (or JSON string); do the HTTP
/// with whatever stack your app already uses. No dependencies beyond dart:convert.
///
/// Spec: https://github.com/john-rocky/hf-to-litertlm/blob/main/manifest/SCHEMA.md
library litertlm_manifest;

import 'dart:convert';

String _requireNonEmptyString(dynamic value, String field) {
  if (value is! String || value.trim().isEmpty) {
    throw FormatException(
        '$field must be a non-empty string (required for download URLs)');
  }
  return value;
}

class ThinkingChannel {
  final String start;
  final String end;
  const ThinkingChannel(this.start, this.end);
}

/// One entry of the bundle's declared channel set (manifest 0.1.1+).
class DeclaredChannel {
  final String name;
  final String start;
  final String end;
  final bool isReasoning;
  const DeclaredChannel(this.name, this.start, this.end, {this.isReasoning = false});
}

class Capabilities {
  final bool vision;
  final bool audio;
  final bool thinkingDeclared;
  final ThinkingChannel? thinkingChannel;

  /// What the bundle's template does about thinking (manifest 0.1.3+):
  /// `switch` — it reads `enable_thinking`, so set that per turn; `always` —
  /// every reply starts inside the thought channel; `never` — no reply does;
  /// `model` — the template leaves it to the model. Null when the manifest
  /// does not say, or says a value this reader does not know.
  final String? thinkingControl;

  static const _thinkingControls = {'switch', 'always', 'never', 'model'};

  /// Full bundle-declared channel set (0.1.1+) — thinking, tool-call, or
  /// anything else a model declares. Empty for 0.1.0 manifests; fall back to
  /// [thinkingChannel] plus your runtime's default channels.
  final List<DeclaredChannel> channels;

  const Capabilities({
    this.vision = false,
    this.audio = false,
    this.thinkingDeclared = false,
    this.thinkingChannel,
    this.thinkingControl,
    this.channels = const [],
  });

  factory Capabilities.fromJson(Map<String, dynamic>? j) {
    if (j == null) return const Capabilities();
    final t = j['thinking'] as Map<String, dynamic>?;
    final ch = t?['channel'] as Map<String, dynamic>?;
    final control = t?['control'];
    return Capabilities(
      vision: j['vision'] == true,
      audio: j['audio'] == true,
      thinkingDeclared: t?['declared'] == true,
      thinkingChannel: ch == null
          ? null
          : ThinkingChannel(ch['start'] as String? ?? '', ch['end'] as String? ?? ''),
      thinkingControl:
          control is String && _thinkingControls.contains(control) ? control : null,
      channels: ((j['channels'] as List?) ?? const [])
          .map((e) => e as Map<String, dynamic>)
          .map((e) => DeclaredChannel(
                e['name'] as String? ?? '',
                e['start'] as String? ?? '',
                e['end'] as String? ?? '',
                isReasoning: e['is_reasoning'] == true,
              ))
          .toList(),
    );
  }
}

class Recommendation {
  final String platform;
  final String? deviceClass;
  final String backend;
  final String? reason;
  const Recommendation(this.platform, this.deviceClass, this.backend, this.reason);

  factory Recommendation.fromJson(Map<String, dynamic> j) => Recommendation(
        j['platform'] as String,
        j['device_class'] as String?,
        j['backend'] as String,
        j['reason'] as String?,
      );
}

class Variant {
  final String file;
  final String? sha256;
  final int? sizeBytes;
  final String quantization;
  final List<String> backends;
  final String? defaultBackend;

  /// The platforms this file is made for (manifest 0.1.6+), for example
  /// `['macos']`. Null when the manifest has no list: every platform.
  final List<String>? platforms;
  final String? minRuntimeVersion;
  final List<Recommendation> recommended;
  final List<String> platformNotes;
  final List<String> knownIssues;
  final Map<String, dynamic> raw;

  Variant.fromJson(Map<String, dynamic> j)
      : file = _requireNonEmptyString(j['file'], 'variant.file'),
        sha256 = j['sha256'] as String?,
        sizeBytes = j['size_bytes'] as int?,
        quantization = j['quantization'] as String? ?? '',
        backends = _requireBackends(j),
        defaultBackend = j['default_backend'] as String?,
        platforms = (j['platforms'] as List?)?.cast<String>().toList(),
        minRuntimeVersion = j['min_runtime_version'] as String?,
        recommended = ((j['recommended'] as List?) ?? const [])
            .map((e) => Recommendation.fromJson(e as Map<String, dynamic>))
            .toList(),
        // `.toList()` after `.cast<String>()` on purpose: the cast alone is lazy,
        // so a non-string element would surface at first use (inside resolve())
        // instead of failing here, at parse.
        platformNotes = (((j['requirements'] as Map<String, dynamic>?)?['platform_notes'])
                    as List?)
                ?.cast<String>().toList() ??
            const [],
        knownIssues = (j['known_issues'] as List?)?.cast<String>().toList() ?? const [],
        raw = j;

  static List<String> _requireBackends(Map<String, dynamic> j) {
    final b = (j['backends'] as List?)?.cast<String>().toList();
    if (b == null || b.isEmpty) {
      throw FormatException(
          'variant ${j['file']} lists no backends (schema requires minItems: 1)');
    }
    return b;
  }
}

class LitertlmManifest {
  final String schemaVersion;
  /// Download repo: [fromJson] uses the supplied sourceRepo when present.
  final String repo;
  final String displayName;
  final int? contextLength;
  final Capabilities capabilities;
  final Map<String, dynamic>? sessionDefaults;
  final List<Variant> variants;

  /// Not part of the file: the revision the manifest was fetched at (the app
  /// does its own HTTP), so resolve() URLs follow a pinned fetch. Defaults to
  /// "main".
  final String? revision;

  LitertlmManifest._(this.schemaVersion, this.repo, this.displayName, this.contextLength,
      this.capabilities, this.sessionDefaults, this.variants, this.revision);

  /// Parse a manifest. Supply [sourceRepo] and [revision] from your HTTP request
  /// so a fork's copied manifest resolves files from the repo you fetched.
  /// Without [sourceRepo], the file's required repo field is used. The input
  /// map is not modified; sourceRepo and revision are not manifest fields.
  factory LitertlmManifest.fromJson(dynamic input,
      {String? sourceRepo, String? revision}) {
    final m = (input is String ? jsonDecode(input) : input) as Map<String, dynamic>;
    final schema = m['manifest_schema'] as String?;
    final vs = m['variants'] as List?;
    if (schema == null || vs == null || vs.isEmpty) {
      throw const FormatException(
          'not a litertlm_manifest.json (missing manifest_schema or variants)');
    }
    if (!schema.startsWith('0.1.')) {
      throw FormatException('unsupported manifest_schema $schema (reader supports 0.1.x)');
    }
    final declaredRepo = _requireNonEmptyString(m['repo'], 'manifest.repo');
    final downloadRepo = sourceRepo == null
        ? declaredRepo
        : _requireNonEmptyString(sourceRepo, 'sourceRepo');
    final model = m['model'] as Map<String, dynamic>? ?? const {};
    return LitertlmManifest._(
      schema,
      downloadRepo,
      model['display_name'] as String? ?? declaredRepo,
      model['context_length'] as int?,
      Capabilities.fromJson(model['capabilities'] as Map<String, dynamic>?),
      model['session_defaults'] as Map<String, dynamic>?,
      vs.map((e) => Variant.fromJson(e as Map<String, dynamic>)).toList(),
      revision,
    );
  }

  /// The model's declared thinking markers (exact strings, whitespace included).
  ThinkingChannel? get thinkingMarkers =>
      capabilities.thinkingDeclared ? capabilities.thinkingChannel : null;

  /// What the bundle's template does about thinking (manifest 0.1.3+); see
  /// [Capabilities.thinkingControl]. Null when absent or unknown.
  String? get thinkingControl => capabilities.thinkingControl;

  /// The bundle's full declared channel set (manifest 0.1.1+). Empty for
  /// 0.1.0 manifests — fall back to [thinkingMarkers] plus your runtime's
  /// default channels.
  List<DeclaredChannel> get declaredChannels => capabilities.channels;

  /// Pick the variant + backend for a device. v0.1 algorithm, deterministic —
  /// identical to the TypeScript reference:
  ///
  /// 1. A variant with `platforms` (manifest 0.1.6+) competes only when
  ///    [platform] is in that list; with no platform requested it does not
  ///    compete. When this leaves no variant at all, all of them compete.
  /// 2. An explicit [backend] request is a filter, not a score: only variants
  ///    listing it compete, the result keeps that backend, and resolve()
  ///    returns null when no competing variant lists it — it never substitutes
  ///    another backend.
  /// 3. A variant with a `recommended` entry matching [platform] wins;
  ///    matching [deviceClass] too ranks higher. When a backend was requested,
  ///    only recommendations naming that backend count.
  /// 4. Otherwise the smallest variant (by size_bytes), on the requested
  ///    backend (else its default_backend, else the first listed backend).
  ///
  /// Ties break toward the smaller file. Never returns a backend absent from
  /// the variant's verified `backends` list — recommendations naming an
  /// unlisted backend are ignored.
  Resolution? resolve(
      {String? platform, String? backend, String? deviceClass, String? revision}) {
    // Null platforms = every platform. If every variant is made for other platforms, all compete.
    final onPlatform = variants
        .where((v) => v.platforms == null || v.platforms!.contains(platform))
        .toList();
    // Public backend lists can be mutated after parsing; an empty list cannot compete.
    final candidates = (onPlatform.isNotEmpty ? onPlatform : variants)
        .where((v) => v.backends.isNotEmpty &&
            (backend == null || v.backends.contains(backend)))
        .toList();
    if (candidates.isEmpty) return null;

    final scored = <_Scored>[];
    for (final v in candidates) {
      var score = 0;
      String? chosen = backend;
      var reason = backend != null
          ? 'supports requested backend $backend'
          : 'fallback: smallest variant';
      if (platform != null && v.recommended.isNotEmpty) {
        final recs = v.recommended
            .where((r) =>
                r.platform == platform &&
                v.backends.contains(r.backend) &&
                (backend == null || r.backend == backend))
            .toList();
        Recommendation? classRec;
        if (deviceClass != null) {
          for (final r in recs) {
            if (r.deviceClass == deviceClass) {
              classRec = r;
              break;
            }
          }
        }
        Recommendation? classFree;
        for (final r in recs) {
          if (r.deviceClass == null || deviceClass == null) {
            classFree = r;
            break;
          }
        }
        final rec = classRec ?? classFree ?? (recs.isNotEmpty ? recs.first : null);
        if (rec != null) {
          score = classRec != null ? 300 : 200;
          chosen = backend ?? rec.backend;
          final classNote = classRec == null && deviceClass != null && rec.deviceClass != null
              ? ' (no $deviceClass entry; using the ${rec.deviceClass} recommendation)'
              : '';
          reason = 'recommended for $platform'
              '${classRec != null ? "/$deviceClass" : ""}$classNote: ${rec.reason ?? ""}';
        }
      }
      chosen ??= (v.defaultBackend != null && v.backends.contains(v.defaultBackend))
          ? v.defaultBackend!
          : v.backends.first;
      scored.add(_Scored(v, chosen, score, reason.trim()));
    }
    scored.sort((a, b) {
      final s = b.score.compareTo(a.score);
      if (s != 0) return s;
      return (a.variant.sizeBytes ?? 1 << 62).compareTo(b.variant.sizeBytes ?? 1 << 62);
    });
    final best = scored.first;
    final v = best.variant;
    final rev = Uri.encodeComponent(revision ?? this.revision ?? 'main');
    return Resolution(
      file: v.file,
      // Encode per path segment so a repo that nests variants in subfolders
      // (file containing '/') keeps its structure — '%2F' would 404.
      url:
          'https://huggingface.co/$repo/resolve/$rev/${v.file.split('/').map(Uri.encodeComponent).join('/')}',
      backend: best.backend,
      variant: v,
      sessionDefaults: sessionDefaults,
      capabilities: capabilities,
      thinkingChannel: thinkingMarkers,
      contextLength: contextLength,
      notes: [...v.platformNotes, ...v.knownIssues],
      reason: best.reason,
    );
  }
}

class _Scored {
  final Variant variant;
  final String backend;
  final int score;
  final String reason;
  _Scored(this.variant, this.backend, this.score, this.reason);
}

class Resolution {
  final String file;
  final String url;
  final String backend;
  final Variant variant;
  final Map<String, dynamic>? sessionDefaults;
  final Capabilities capabilities;
  final ThinkingChannel? thinkingChannel;
  final int? contextLength;
  final List<String> notes;
  final String reason;
  const Resolution({
    required this.file,
    required this.url,
    required this.backend,
    required this.variant,
    this.sessionDefaults,
    required this.capabilities,
    this.thinkingChannel,
    this.contextLength,
    required this.notes,
    required this.reason,
  });
}
