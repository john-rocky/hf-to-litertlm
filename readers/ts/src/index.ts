/**
 * litertlm-manifest — reference reader for `litertlm_manifest.json`
 * (the deployment manifest shipped at the root of .litertlm model repos).
 *
 * Core is IO-free: pass a parsed manifest (or JSON string). A convenience
 * `fetchManifest()` uses global fetch. No dependencies.
 *
 * Spec: https://github.com/john-rocky/hf-to-litertlm/blob/main/manifest/SCHEMA.md
 */

export type Backend = "cpu" | "gpu" | "npu";
export type Platform = "android" | "ios" | "macos" | "windows" | "linux";

export interface ThinkingChannel {
  start: string;
  end: string;
}

/** What the bundle's template does about thinking (manifest 0.1.3+); see thinkingControl(). */
export type ThinkingControl = "switch" | "always" | "never" | "model";

/** One entry of the bundle's declared channel set (manifest 0.1.1+). */
export interface DeclaredChannel {
  name: string;
  start: string;
  end: string;
  is_reasoning?: boolean;
}

export interface Capabilities {
  vision?: boolean;
  audio?: boolean;
  /** `control` (0.1.3+) is the file's raw string; thinkingControl() returns it only when known. */
  thinking?: { declared: boolean; channel?: ThinkingChannel; control?: string };
  /** Full bundle-declared channel set (0.1.1+); `thinking` mirrors the first entry. */
  channels?: DeclaredChannel[];
}

export interface Recommendation {
  platform: Platform;
  device_class?: string;
  backend: Backend;
  reason?: string;
}

export interface MeasuredRow {
  device: string;
  os?: string;
  backend: Backend;
  runtime: string;
  prompt_tokens?: number;
  decode_tokens?: number;
  prefill_tps?: number | string;
  decode_tps?: number | string;
  ttft_s?: number | string;
  max_num_tokens?: number;
  cache?: string;
  runs?: number;
  /** Engine load time in seconds under the row's `cache` condition (manifest 0.1.2+). */
  load_s?: number;
  /** Peak resident memory during the run, in MB (manifest 0.1.2+). */
  peak_memory_mb?: number;
  date: string;
  source: string;
}

export interface Variant {
  file: string;
  sha256?: string;
  size_bytes?: number;
  quantization: string;
  backends: Backend[];
  default_backend?: Backend;
  /** The platforms this file is made for (manifest 0.1.6+); absent = every platform. */
  platforms?: Platform[];
  min_runtime_version?: string;
  recommended?: Recommendation[];
  requirements?: { peak_ram_mb?: number; platform_notes?: string[] };
  measured?: MeasuredRow[];
  known_issues?: string[];
  sections?: { type: string; size_bytes?: number; model_type?: string; backend_constraint?: string }[];
}

export interface Manifest {
  manifest_schema: string;
  /** Download repo; fetchManifest() replaces the file's value with the fetch source. */
  repo: string;
  generated: string;
  /**
   * Not part of the file: the revision the manifest was fetched at, stamped by
   * fetchManifest() so resolve() URLs follow a pinned fetch. Defaults to "main".
   */
  revision?: string;
  model: {
    display_name: string;
    base_model?: string;
    architecture?: string;
    parameters_b?: number;
    license?: string;
    context_length?: number;
    capabilities?: Capabilities;
    session_defaults?: Record<string, unknown>;
  };
  variants: Variant[];
}

export interface ResolveOptions {
  platform?: Platform;
  /**
   * Explicit backend request. A filter, not a preference: only variants listing
   * it are considered, and resolve() returns null when no competing variant lists it.
   */
  backend?: Backend;
  deviceClass?: string;
  /** Repo revision for the download URL; overrides the manifest's fetched revision (default "main"). */
  revision?: string;
}

export interface Resolution {
  /** File name inside the repo; url uses the fetched revision or the resolve override. */
  file: string;
  url: string;
  backend: Backend;
  variant: Variant;
  sessionDefaults?: Record<string, unknown>;
  capabilities?: Capabilities;
  thinkingChannel?: ThinkingChannel;
  contextLength?: number;
  /** platform_notes + known_issues of the chosen variant — surface these to the app developer. */
  notes: string[];
  /** Why this variant/backend was chosen (for logs). */
  reason: string;
}

function requireNonEmptyString(value: unknown, field: string): string {
  if (typeof value !== "string" || value.trim() === "") {
    throw new Error(`${field} must be a non-empty string (required for download URLs)`);
  }
  return value;
}

export function parseManifest(input: string | object): Manifest {
  const m = (typeof input === "string" ? JSON.parse(input) : input) as Manifest;
  if (!m || typeof m !== "object" || !m.manifest_schema || !Array.isArray(m.variants) || m.variants.length === 0) {
    throw new Error("not a litertlm_manifest.json (missing manifest_schema or variants)");
  }
  if (!/^0\.1\./.test(m.manifest_schema)) {
    throw new Error(`unsupported manifest_schema ${m.manifest_schema} (reader supports 0.1.x)`);
  }
  requireNonEmptyString(m.repo, "manifest.repo");
  for (const [index, v] of m.variants.entries()) {
    requireNonEmptyString(v?.file, `variants[${index}].file`);
    if (!Array.isArray(v.backends) || v.backends.length === 0) {
      throw new Error(`variant ${v?.file ?? "?"} lists no backends (schema requires minItems: 1)`);
    }
    // String lists are checked here, at parse, so a wrong-typed element fails
    // before it can reach a resolve() result (same rule as the Dart reader).
    const lists: [string, unknown][] = [
      ["backends", v.backends],
      ["platforms", v.platforms],
      ["requirements.platform_notes", v.requirements?.platform_notes],
      ["known_issues", v.known_issues],
    ];
    for (const [name, list] of lists) {
      if (list !== undefined && (!Array.isArray(list) || list.some((s) => typeof s !== "string"))) {
        throw new Error(`variant ${v?.file ?? "?"}: ${name} must be a list of strings`);
      }
    }
  }
  return m;
}

/** Fetch from the Hugging Face Hub. resolve() URLs follow this source repo and revision. */
export async function fetchManifest(repo: string, revision = "main"): Promise<Manifest> {
  requireNonEmptyString(repo, "source repo");
  const url = `https://huggingface.co/${repo}/resolve/${encodeURIComponent(revision)}/litertlm_manifest.json`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`no litertlm_manifest.json at ${url} (HTTP ${res.status})`);
  const m = parseManifest(await res.text());
  // A copied manifest can still name its origin; downloads belong to the fetch source.
  m.repo = repo;
  m.revision = revision;
  return m;
}

interface Scored {
  variant: Variant;
  backend: Backend;
  score: number;
  reason: string;
}

/**
 * Pick the variant + backend for a device. v0.1 algorithm, deterministic:
 *
 * 1. A variant with `platforms` (manifest 0.1.6+) competes only when the
 *    requested platform is in that list; with no platform requested it does not
 *    compete. When this leaves no variant at all, all of them compete.
 * 2. An explicit `backend` request is a filter, not a score: only variants
 *    listing it compete, the result keeps that backend, and resolve() returns
 *    null when no competing variant lists it — it never substitutes another backend.
 * 3. A variant with a `recommended` entry matching the requested platform wins;
 *    matching device_class too ranks higher. When a backend was requested,
 *    only recommendations naming that backend count.
 * 4. Otherwise the smallest variant (by size_bytes), on the requested backend
 *    (else its default_backend, else the first listed backend).
 *
 * Ties break toward the smaller file. The resolver never returns a backend
 * absent from the variant's verified `backends` list — recommendations naming
 * an unlisted backend are ignored.
 */
export function resolve(manifest: Manifest, opts: ResolveOptions = {}): Resolution | null {
  const requested = opts.backend;
  // Absent platforms = every platform. If every variant is made for other platforms, all compete.
  const onPlatform = manifest.variants.filter(
    (v) => !v.platforms || (opts.platform !== undefined && v.platforms.includes(opts.platform)),
  );
  // Also exclude empty lists in manually constructed or subsequently mutated manifests.
  const candidates = (onPlatform.length > 0 ? onPlatform : manifest.variants).filter(
    (v) => v.backends.length > 0 && (!requested || v.backends.includes(requested)),
  );
  if (candidates.length === 0) return null;

  const scored: Scored[] = candidates.map((v) => {
    let score = 0;
    let backend: Backend | undefined = requested;
    let reason = requested ? `supports requested backend ${requested}` : "fallback: smallest variant";
    if (opts.platform && v.recommended) {
      const recs = v.recommended.filter(
        (r) => r.platform === opts.platform && v.backends.includes(r.backend) && (!requested || r.backend === requested),
      );
      const classRec = opts.deviceClass ? recs.find((r) => r.device_class === opts.deviceClass) : undefined;
      const rec = classRec ?? recs.find((r) => !r.device_class || !opts.deviceClass) ?? recs[0];
      if (rec) {
        score = classRec ? 300 : 200;
        backend = requested ?? rec.backend;
        const classNote =
          !classRec && opts.deviceClass && rec.device_class
            ? ` (no ${opts.deviceClass} entry; using the ${rec.device_class} recommendation)`
            : "";
        reason = `recommended for ${opts.platform}${classRec ? `/${opts.deviceClass}` : ""}${classNote}: ${rec.reason ?? ""}`.trim();
      }
    }
    if (!backend) backend = v.default_backend && v.backends.includes(v.default_backend) ? v.default_backend : v.backends[0];
    return { variant: v, backend, score, reason };
  });

  scored.sort(
    (a, b) => b.score - a.score || (a.variant.size_bytes ?? Infinity) - (b.variant.size_bytes ?? Infinity),
  );
  const best = scored[0];
  const v = best.variant;
  const caps = manifest.model.capabilities;
  const revision = encodeURIComponent(opts.revision ?? manifest.revision ?? "main");
  return {
    file: v.file,
    // Encode per path segment so a repo that nests variants in subfolders
    // (file containing '/') keeps its structure — '%2F' would 404.
    url: `https://huggingface.co/${manifest.repo}/resolve/${revision}/${v.file.split("/").map(encodeURIComponent).join("/")}`,
    backend: best.backend,
    variant: v,
    sessionDefaults: manifest.model.session_defaults,
    capabilities: caps,
    thinkingChannel: caps?.thinking?.declared ? caps.thinking.channel : undefined,
    contextLength: manifest.model.context_length,
    notes: [...(v.requirements?.platform_notes ?? []), ...(v.known_issues ?? [])],
    reason: best.reason,
  };
}

/**
 * The model's declared thinking-channel markers (exact strings, whitespace
 * included) — e.g. for wiring a streaming parser. Undefined when the model
 * declares no thinking channel.
 */
export function thinkingMarkers(manifest: Manifest): ThinkingChannel | undefined {
  const t = manifest.model.capabilities?.thinking;
  return t?.declared ? t.channel : undefined;
}

const THINKING_CONTROLS: readonly string[] = ["switch", "always", "never", "model"];

/**
 * What the bundle's template does about thinking (manifest 0.1.3+):
 * "switch" — it reads `enable_thinking`, so set that per turn; "always" —
 * every reply starts inside the thought channel; "never" — no reply does;
 * "model" — the template leaves it to the model. Undefined when the
 * manifest does not say, or says a value this reader does not know.
 */
export function thinkingControl(manifest: Manifest): ThinkingControl | undefined {
  const c = manifest.model.capabilities?.thinking?.control;
  return typeof c === "string" && THINKING_CONTROLS.includes(c) ? (c as ThinkingControl) : undefined;
}

/**
 * The bundle's full declared channel set (manifest 0.1.1+) — thinking,
 * tool-call, or anything else a model declares. Empty for 0.1.0 manifests;
 * fall back to thinkingMarkers() plus your runtime's default channels.
 */
export function declaredChannels(manifest: Manifest): DeclaredChannel[] {
  return manifest.model.capabilities?.channels ?? [];
}
