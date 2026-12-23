import 'dart:convert';
import 'dart:io';

import 'package:litertlm_manifest/litertlm_manifest.dart';
import 'package:test/test.dart';

// Fixtures are the real shipped manifests in ../../manifest/examples/.
LitertlmManifest load(String name) {
  final path = '../../manifest/examples/$name';
  return LitertlmManifest.fromJson(
      jsonDecode(File(path).readAsStringSync()) as Map<String, dynamic>);
}

Map<String, dynamic> fixture() => {
      'manifest_schema': '0.1.0', 'repo': 'fixture/origin', 'generated': '2026-09-08',
      'model': {'display_name': 'Fixture'},
      'variants': [
        <String, dynamic>{'file': 'model.litertlm', 'quantization': 'int4', 'backends': ['cpu']},
      ],
    };

void main() {
  final lfm = load('litert-community__LFM2.5-1.2B-Instruct.json');
  final qwen = load('litert-community__Qwen3-4B-Thinking-2507.json');

  test('LFM android midrange -> GPU re-export on gpu', () {
    final r = lfm.resolve(platform: 'android', deviceClass: 'midrange-2023+')!;
    expect(r.file, 'LFM2.5-1.2B-Instruct_int4_gpu.litertlm');
    expect(r.backend, 'gpu');
  });

  test('LFM ios -> cpu, never Metal', () {
    final r = lfm.resolve(platform: 'ios')!;
    expect(r.backend, 'cpu');
  });

  test('explicit gpu request survives the variant pick', () {
    final r = lfm.resolve(platform: 'android', backend: 'gpu')!;
    expect(r.file, 'LFM2.5-1.2B-Instruct_int4_gpu.litertlm');
    expect(r.backend, 'gpu');
  });

  test('explicit backend wins over the platform recommendation; caveats surface in notes', () {
    final r = lfm.resolve(platform: 'ios', backend: 'gpu')!;
    expect(r.file, 'LFM2.5-1.2B-Instruct_int4_gpu.litertlm');
    expect(r.backend, 'gpu');
    expect(r.variant.backends, contains(r.backend));
    expect(r.notes.any((n) => n.contains('Metal')), isTrue);
  });

  test('explicit backend counts only recommendations naming it', () {
    final r = lfm.resolve(platform: 'macos', backend: 'cpu')!;
    expect(r.file, 'LFM2.5-1.2B-Instruct_int8.litertlm');
    expect(r.backend, 'cpu');
  });

  test('backend no variant lists resolves to null, never a substitute', () {
    expect(lfm.resolve(backend: 'npu'), isNull);
    expect(lfm.resolve(platform: 'android', backend: 'npu'), isNull);
  });

  test('gpu-only request picks a gpu-capable variant', () {
    final r = lfm.resolve(backend: 'gpu')!;
    expect(r.file, 'LFM2.5-1.2B-Instruct_int4_gpu.litertlm');
    expect(r.backend, 'gpu');
  });

  test('deviceClass with no matching entry falls back with a note in reason', () {
    final r = lfm.resolve(platform: 'android', deviceClass: 'budget-2019')!;
    expect(r.reason, contains('no budget-2019 entry; using the midrange recommendation'));
  });

  test('resolution URLs follow the fetched revision', () {
    final base = {
      'manifest_schema': '0.1.0',
      'repo': 'test/rev',
      'generated': '2026-08-27',
      'model': {'display_name': 'Rev'},
      'variants': [
        {
          'file': 'a.litertlm',
          'quantization': 'q',
          'backends': ['cpu'],
        },
      ],
    };
    final pinned = LitertlmManifest.fromJson(base, revision: 'abc123');
    expect(pinned.resolve()!.url, contains('/resolve/abc123/'));
    expect(pinned.resolve(revision: 'deadbeef')!.url, contains('/resolve/deadbeef/'));
    expect(lfm.resolve()!.url, contains('/resolve/main/'));
  });

  test('parse reports missing, empty or non-string repo and file', () {
    for (final field in ['repo', 'file']) {
      for (final value in [null, '', '  ', 42, false, [], {}]) {
        final input = fixture();
        final target = field == 'repo' ? input : input['variants'][0] as Map;
        target[field] = value;
        final error = isA<FormatException>().having(
            (e) => e.message, 'message', contains('$field must be a non-empty string'));
        for (final raw in [input, jsonEncode(input)]) {
          expect(() => LitertlmManifest.fromJson(raw), throwsA(error));
        }
        target.remove(field);
        expect(() => LitertlmManifest.fromJson(input), throwsA(error));
      }
    }
  });

  test('sourceRepo and revision keep a copied manifest on the fetched repo', () {
    final input = fixture();
    input['variants'][0]['file'] = 'int4/model v2.litertlm';
    input['revision'] = 'stale-revision';
    final pinned = LitertlmManifest.fromJson(input,
        sourceRepo: 'fixture/fork', revision: 'refs/pr/12');
    expect(pinned.repo, 'fixture/fork');
    expect(pinned.revision, 'refs/pr/12');
    expect(pinned.resolve()!.url,
        'https://huggingface.co/fixture/fork/resolve/refs%2Fpr%2F12/int4/model%20v2.litertlm');
    expect(pinned.resolve(revision: 'release/v2')!.url,
        'https://huggingface.co/fixture/fork/resolve/release%2Fv2/int4/model%20v2.litertlm');
    expect(pinned.resolve()!.backend, 'cpu');
    expect(LitertlmManifest.fromJson(jsonEncode(input), sourceRepo: 'fixture/fork')
        .resolve()!.url,
        'https://huggingface.co/fixture/fork/resolve/main/int4/model%20v2.litertlm');
    expect(input['repo'], 'fixture/origin');
    expect(LitertlmManifest.fromJson(input).repo, 'fixture/origin');
    for (final source in ['', '  ']) {
      expect(() => LitertlmManifest.fromJson(input, sourceRepo: source),
          throwsFormatException);
    }
    input.remove('repo');
    expect(() => LitertlmManifest.fromJson(input, sourceRepo: 'fixture/fork'),
        throwsFormatException);
  });

  test('resolve excludes backends emptied after parse, including defaults and recommendations', () {
    final input = fixture();
    input['variants'][0].addAll({
      'size_bytes': 1, 'default_backend': 'cpu',
      'recommended': [{'platform': 'android', 'backend': 'cpu'}],
    });
    final manifest = LitertlmManifest.fromJson(input);
    manifest.variants.single.backends.clear();
    expect(manifest.resolve(), isNull);
    expect(manifest.resolve(platform: 'android'), isNull);
    expect(manifest.resolve(backend: 'cpu'), isNull);
    expect(manifest.resolve(backend: 'gpu'), isNull);
    manifest.variants.add(Variant.fromJson({
      'file': 'gpu.litertlm', 'quantization': 'int4', 'backends': ['gpu'], 'size_bytes': 2,
    }));
    for (final r in [manifest.resolve()!, manifest.resolve(platform: 'android')!,
        manifest.resolve(backend: 'gpu')!]) {
      expect(r.file, 'gpu.litertlm');
      expect(r.backend, 'gpu');
      expect(r.variant.backends, contains(r.backend));
    }
    expect(manifest.resolve(backend: 'cpu'), isNull);
  });

  test('parse rejects a variant with no backends (schema minItems: 1)', () {
    Map<String, dynamic> withVariants(List<Map<String, dynamic>> vs) => {
          'manifest_schema': '0.1.0',
          'repo': 't/x',
          'generated': '2026-08-27',
          'model': {'display_name': 'X'},
          'variants': vs,
        };
    expect(
        () => LitertlmManifest.fromJson(withVariants([
              {'file': 'a.litertlm', 'quantization': 'q', 'backends': <String>[]},
            ])),
        throwsFormatException);
    expect(
        () => LitertlmManifest.fromJson(withVariants([
              {'file': 'a.litertlm', 'quantization': 'q'},
            ])),
        throwsFormatException);
  });

  test('parse checks string-list elements eagerly: a non-string in backends, platforms, '
      'platform_notes or known_issues fails at parse, not inside resolve()', () {
    Map<String, dynamic> withVariant(Map<String, dynamic> v) => {
          'manifest_schema': '0.1.0',
          'repo': 't/x',
          'generated': '2026-08-29',
          'model': {'display_name': 'X'},
          'variants': [v],
        };
    for (final v in <Map<String, dynamic>>[
      {'file': 'a.litertlm', 'quantization': 'q', 'backends': ['cpu', 42]},
      {'file': 'a.litertlm', 'quantization': 'q', 'backends': ['cpu'], 'platforms': ['macos', 42]},
      {'file': 'a.litertlm', 'quantization': 'q', 'backends': ['cpu'], 'platforms': 'macos'},
      {
        'file': 'a.litertlm',
        'quantization': 'q',
        'backends': ['cpu'],
        'requirements': {'platform_notes': ['ok', 42]},
      },
      {
        'file': 'a.litertlm',
        'quantization': 'q',
        'backends': ['cpu'],
        'known_issues': ['ok', 42],
      },
    ]) {
      expect(() => LitertlmManifest.fromJson(withVariant(v)), throwsA(isA<TypeError>()),
          reason: jsonEncode(v));
    }
  });

  test('Qwen thinking markers keep exact whitespace', () {
    final t = qwen.thinkingMarkers;
    expect(t, isNotNull);
    expect(t!.start, '<think>\n');
    expect(t.end, '\n</think>');
  });

  test('0.1.3 thinking control: shipped values, each known value, absent and unknown -> null', () {
    expect(qwen.thinkingControl, 'always');
    expect(lfm.thinkingControl, 'model');
    expect(qwen.resolve()!.capabilities.thinkingControl, 'always');
    LitertlmManifest withControl(Object? control, {bool present = true}) {
      final m = fixture();
      m['model'] = <String, dynamic>{
        'display_name': 'Fixture',
        'capabilities': <String, dynamic>{
          'thinking': <String, dynamic>{
            'declared': true,
            'channel': {'start': '<think>', 'end': '</think>'},
            if (present) 'control': control,
          },
        },
      };
      return LitertlmManifest.fromJson(m);
    }

    for (final c in ['switch', 'always', 'never', 'model']) {
      expect(withControl(c).thinkingControl, c);
    }
    expect(withControl(null, present: false).thinkingControl, isNull);
    // A value a later 0.1.x adds, or a wrong type, is no statement — never a parse error.
    for (final c in <Object?>['budget', '', 1, null]) {
      expect(withControl(c).thinkingControl, isNull, reason: jsonEncode(c));
    }
    expect(LitertlmManifest.fromJson(fixture()).thinkingControl, isNull);
  });

  test('Qwen session defaults carry the 2048 output budget', () {
    final r = qwen.resolve(platform: 'macos')!;
    expect(r.sessionDefaults?['max_output_tokens_min'], 2048);
  });

  test('Qwen ios recommendation picks the block-128 file', () {
    final r = qwen.resolve(platform: 'ios')!;
    expect(r.file, 'model.litertlm');
  });

  test('0.1.1 declared channel set flows through, tool-call included; absent -> empty', () {
    final m = LitertlmManifest.fromJson({
      'manifest_schema': '0.1.1',
      'repo': 'test/channels',
      'generated': '2026-08-27',
      'model': {
        'display_name': 'Channels',
        'capabilities': {
          'thinking': {
            'declared': true,
            'channel': {'start': '<think>', 'end': '</think>'},
          },
          'channels': [
            {'name': 'thought', 'start': '<think>', 'end': '</think>', 'is_reasoning': true},
            {'name': 'tool_call', 'start': '<tool_call>', 'end': '</tool_call>'},
          ],
        },
      },
      'variants': [
        {
          'file': 'a.litertlm',
          'quantization': 'q',
          'backends': ['cpu'],
        },
      ],
    });
    expect(m.declaredChannels.length, 2);
    expect(m.declaredChannels[1].name, 'tool_call');
    expect(m.declaredChannels[0].isReasoning, isTrue);
    // "absent" is checked on an inline manifest: the fixtures are real shipped manifests and may
    // declare channels (LFM2.5-1.2B-Instruct does since its 0.1.2 update on 2026-09-05).
    final bare = LitertlmManifest.fromJson({
      'manifest_schema': '0.1.0',
      'repo': 'test/no-channels',
      'generated': '2026-08-27',
      'model': {'display_name': 'Bare'},
      'variants': [
        {'file': 'b.litertlm', 'quantization': 'q', 'backends': ['cpu']},
      ],
    });
    expect(bare.declaredChannels, isEmpty);
    expect(bare.thinkingMarkers, isNull);
    expect(bare.resolve()!.thinkingChannel, isNull);
  });

  test('recommended row naming an unverified backend is ignored', () {
    final m = LitertlmManifest.fromJson({
      'manifest_schema': '0.1.0',
      'repo': 'test/malformed',
      'generated': '2026-08-26',
      'model': {'display_name': 'Malformed'},
      'variants': [
        {
          'file': 'm.litertlm',
          'quantization': 'int8',
          'backends': ['cpu'],
          'default_backend': 'cpu',
          'recommended': [
            {'platform': 'android', 'backend': 'gpu'},
          ],
        },
      ],
    });
    final r = m.resolve(platform: 'android')!;
    expect(r.backend, 'cpu');
  });

  test('nested variant paths keep their structure in the url', () {
    final m = LitertlmManifest.fromJson({
      'manifest_schema': '0.1.0',
      'repo': 'test/nested',
      'generated': '2026-08-27',
      'model': {'display_name': 'Nested'},
      'variants': [
        {
          'file': 'int4/model v2.litertlm',
          'quantization': 'int4',
          'backends': ['cpu'],
          'default_backend': 'cpu',
        },
      ],
    });
    expect(
        m.resolve()!.url,
        'https://huggingface.co/test/nested/resolve/main/'
        'int4/model%20v2.litertlm');
  });

  test('identity fields survive', () {
    final r = lfm.resolve(platform: 'android')!;
    expect(r.variant.sha256, matches(RegExp(r'^[0-9a-f]{64}$')));
    expect(r.variant.sizeBytes, greaterThan(0));
  });

  // A repo with one file for every platform and a smaller one made for a Mac's GPU.
  const general = <String, dynamic>{
    'file': 'model.litertlm', 'quantization': 'int4', 'backends': ['cpu', 'gpu'],
    'default_backend': 'cpu', 'size_bytes': 1000,
  };
  const macFile = <String, dynamic>{
    'file': 'model_mac_gpu.litertlm', 'quantization': 'int4', 'backends': ['gpu'],
    'default_backend': 'gpu', 'size_bytes': 900, 'platforms': ['macos'],
  };
  LitertlmManifest repoWith(List<Map<String, dynamic>> variants) => LitertlmManifest.fromJson(
      {...fixture(), 'manifest_schema': '0.1.6', 'variants': variants});

  test('0.1.6 platforms: named and in the list, the file competes like any other', () {
    final r = repoWith([general, macFile]).resolve(platform: 'macos')!;
    expect(r.file, macFile['file']);
    expect(r.backend, 'gpu');
    expect(r.variant.platforms, ['macos']);
    expect(repoWith([general]).variants.single.platforms, isNull);
    final two = {...macFile, 'platforms': ['macos', 'ios']};
    expect(repoWith([general, two]).resolve(platform: 'ios')!.file, macFile['file']);
    // The list admits the file, it does not prefer it: another file's recommendation still wins.
    final recommended = {
      ...general,
      'recommended': [{'platform': 'macos', 'backend': 'cpu'}],
    };
    expect(repoWith([recommended, macFile]).resolve(platform: 'macos')!.file, general['file']);
  });

  test('0.1.6 platforms: named and not in the list, the file is left out with its recommendations', () {
    final misplaced = {
      ...macFile,
      'recommended': [
        for (final p in ['android', 'ios', 'windows', 'linux']) {'platform': p, 'backend': 'gpu'},
      ],
    };
    for (final platform in ['android', 'ios', 'windows', 'linux']) {
      for (final v in [macFile, misplaced]) {
        final r = repoWith([general, v]).resolve(platform: platform)!;
        expect(r.file, general['file']);
        expect(r.backend, 'cpu');
      }
    }
  });

  test('0.1.6 platforms: no platform named, the file is left out', () {
    final m = repoWith([general, macFile]);
    expect(m.resolve()!.file, general['file']);
    expect(m.resolve(deviceClass: 'laptop')!.file, general['file']);
  });

  test('0.1.6 platforms: only files made for other platforms in the repo -> all of them compete', () {
    final windowsFile = {
      ...macFile,
      'file': 'model_windows_gpu.litertlm', 'size_bytes': 950, 'platforms': ['windows'],
    };
    final m = repoWith([windowsFile, macFile]);
    expect(m.resolve(platform: 'windows')!.file, windowsFile['file']);
    expect(m.resolve(platform: 'linux')!.file, macFile['file']);
    expect(m.resolve()!.file, macFile['file']);
    expect(m.resolve(platform: 'linux', backend: 'cpu'), isNull);
  });

  test('0.1.6 platforms: an explicit backend stays a filter, null when only a left-out file lists it', () {
    final both = repoWith([general, macFile]);
    expect(both.resolve(platform: 'macos', backend: 'gpu')!.file, macFile['file']);
    expect(both.resolve(platform: 'macos', backend: 'cpu')!.file, general['file']);
    expect(both.resolve(platform: 'windows', backend: 'gpu')!.file, general['file']);
    expect(both.resolve(backend: 'gpu')!.file, general['file']);
    final cpuOnly = repoWith([{...general, 'backends': ['cpu']}, macFile]);
    expect(cpuOnly.resolve(platform: 'macos', backend: 'gpu')!.file, macFile['file']);
    expect(cpuOnly.resolve(platform: 'windows', backend: 'gpu'), isNull);
    expect(cpuOnly.resolve(backend: 'gpu'), isNull);
  });
}
