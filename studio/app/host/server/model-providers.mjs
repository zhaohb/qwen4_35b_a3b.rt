/**
 * Saved model connections (the shape of Strata's server/model-providers.mjs: kind, protocol, baseUrl, apiKey, models from
 * GET {base}/models). Rewritten for Q4RT Studio; the built-in connection is a q4rt server on this machine.
 * Keys never leave the host: the page only learns `apiKeySet`.
 */
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { readJson, writeAtomic, HttpError } from './util.mjs';

export const PROTOCOLS = ['openai-chat', 'openai-responses', 'anthropic'];
/** How a connection takes the thinking level. `q4rt` = reasoning_effort + chat_template_kwargs.enable_thinking (our server). */
export const REASONING_FORMATS = ['q4rt', 'effort', 'none'];

export const Q4RT_PRESET = Object.freeze({
  id: 'q4rt-local',
  kind: 'custom',
  name: 'Q4RT (local)',
  protocol: 'openai-chat',
  baseUrl: 'http://127.0.0.1:8011/v1',
  apiKey: '',
  reasoningFormat: 'q4rt',
  vision: true,
  builtin: true,
});

export const PROVIDER_CATALOG = [
  { id: 'q4rt', name: 'Q4RT server', baseUrl: 'http://127.0.0.1:8011/v1', protocol: 'openai-chat', reasoningFormat: 'q4rt' },
  { id: 'q4rt-local', name: 'Q4RT (this PC, mock or tunnel)', baseUrl: 'http://127.0.0.1:8011/v1', protocol: 'openai-chat', reasoningFormat: 'q4rt' },
  { id: 'openai', name: 'OpenAI', baseUrl: 'https://api.openai.com/v1', protocol: 'openai-chat', reasoningFormat: 'effort' },
  { id: 'anthropic', name: 'Anthropic', baseUrl: 'https://api.anthropic.com/v1', protocol: 'anthropic', reasoningFormat: 'none' },
  { id: 'deepseek', name: 'DeepSeek', baseUrl: 'https://api.deepseek.com', protocol: 'openai-chat', reasoningFormat: 'effort' },
  { id: 'openrouter', name: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1', protocol: 'openai-chat', reasoningFormat: 'effort' },
];

export function normalizeBaseUrl(value) {
  let url;
  try { url = new URL(String(value ?? '').trim()); } catch { throw new HttpError(400, 'Enter a full http:// or https:// API address.'); }
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) throw new HttpError(400, 'Use an HTTP or HTTPS base URL without credentials, a query, or a fragment.');
  if (/\/(chat\/completions|responses|messages|models)\/?$/.test(url.pathname)) throw new HttpError(400, 'Enter the API base URL, without /chat/completions, /responses, /messages or /models.');
  return url.href.replace(/\/+$/, '');
}

/** The server root for a base URL (…/v1 -> …), where q4rt serves /health, /tokenize. */
export const serverRoot = baseUrl => String(baseUrl).replace(/\/v1\/?$/, '');

const publicConnection = ({ apiKey, ...c }) => ({ ...c, apiKeySet: !!apiKey });

export function authHeaders(conn) {
  if (!conn.apiKey) return {};
  return conn.protocol === 'anthropic' ? { 'x-api-key': conn.apiKey, 'anthropic-version': '2023-06-01' } : { authorization: `Bearer ${conn.apiKey}` };
}

export function createModelProviders({ directory, fetchImpl = fetch }) {
  const file = join(directory, 'model-providers.json');
  let connections = readJson(file, null);
  if (!Array.isArray(connections)) { connections = [{ ...Q4RT_PRESET }]; writeAtomic(file, JSON.stringify(connections, null, 2)); }
  const persist = () => writeAtomic(file, JSON.stringify(connections, null, 2));

  const get = id => connections.find(c => c.id === id) ?? null;
  const must = id => { const c = get(id); if (!c) throw new HttpError(404, 'This connection no longer exists.', 'connection-missing'); return c; };

  function save(body) {
    const existing = body.id ? get(body.id) : null;
    const protocol = PROTOCOLS.includes(body.protocol) ? body.protocol : 'openai-chat';
    const next = {
      id: existing?.id ?? `c-${randomUUID().slice(0, 8)}`,
      kind: 'custom',
      name: String(body.name ?? '').trim().slice(0, 80) || 'Connection',
      protocol,
      baseUrl: normalizeBaseUrl(body.baseUrl),
      // an empty key field on edit keeps the saved key unless clearKey is set
      apiKey: typeof body.apiKey === 'string' && body.apiKey ? body.apiKey.trim() : body.clearKey ? '' : existing?.apiKey ?? '',
      reasoningFormat: REASONING_FORMATS.includes(body.reasoningFormat) ? body.reasoningFormat : 'effort',
      vision: body.vision !== false,
      contextMax: Number(body.contextMax) > 0 ? Math.floor(Number(body.contextMax)) : null,
      ...(existing?.builtin ? { builtin: true } : {}),
    };
    connections = existing ? connections.map(c => (c.id === existing.id ? next : c)) : [...connections, next];
    persist();
    return publicConnection(next);
  }

  function remove(id) {
    must(id);
    connections = connections.filter(c => c.id !== id);
    persist();
  }

  /** GET {base}/models -> [{id, contextMax}] */
  async function models(id, { timeoutMs = 8000 } = {}) {
    const conn = must(id);
    const url = conn.protocol === 'anthropic' ? `${conn.baseUrl}/models` : `${conn.baseUrl}/models`;
    let res;
    try { res = await fetchImpl(url, { headers: authHeaders(conn), signal: AbortSignal.timeout(timeoutMs) }); }
    catch (e) { throw new HttpError(502, `The server at ${conn.baseUrl} is not reachable (${e?.cause?.code ?? e?.name ?? e?.message}).`, 'unreachable'); }
    if (!res.ok) throw new HttpError(502, `GET /models answered HTTP ${res.status}.`, 'models-failed');
    const body = await res.json().catch(() => ({}));
    const list = Array.isArray(body?.data) ? body.data : Array.isArray(body?.models) ? body.models : [];
    return list.map(m => ({
      id: String(m.id ?? m.name ?? ''),
      contextMax: Number(m.max_model_len ?? m.context_length ?? m.context_window ?? conn.contextMax) || null,
      ownedBy: m.owned_by ?? null,
    })).filter(m => m.id);
  }

  /** The engine panel: /health and /models of a connection, with the measured latency. */
  async function engineInfo(id) {
    const conn = must(id);
    const root = serverRoot(conn.baseUrl);
    const started = Date.now();
    let health = null;
    try {
      const res = await fetchImpl(`${root}/health`, { headers: authHeaders(conn), signal: AbortSignal.timeout(5000) });
      const text = await res.text();
      let body = null; try { body = JSON.parse(text); } catch { body = text.slice(0, 400); }
      health = { status: res.status, ok: res.ok, loading: res.status === 503, body, latencyMs: Date.now() - started };
    } catch (e) {
      health = { status: 0, ok: false, loading: false, error: e?.cause?.code ?? e?.name ?? String(e?.message ?? e), latencyMs: Date.now() - started };
    }
    let list = null, modelsError = null;
    try { list = await models(id, { timeoutMs: 5000 }); } catch (e) { modelsError = e.message; }
    return { connection: publicConnection(conn), root, health, models: list, modelsError, checkedAt: new Date().toISOString() };
  }

  return {
    list: () => ({ catalog: PROVIDER_CATALOG, connections: connections.map(publicConnection) }),
    all: () => connections,          // host-internal (with keys)
    get, must, save, remove, models, engineInfo,
  };
}
