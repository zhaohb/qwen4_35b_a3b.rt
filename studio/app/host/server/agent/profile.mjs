// Partly ported from Strata app/host/server/agent/profile.mjs (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors). See THIRD_PARTY.md.
// Kept: the patch shape (agent-default-model, llm-pi-ai providers, permission presets, gate insert, preset row), MODE_PRESETS,
// THINKING_COMPAT, the Qwen4 effort table, output budget and compaction headroom arithmetic, MCP rows with secrets by env name.
// Dropped: local Strata instances, the forwarding proxy, memory / visual browser / admin / custom tools / web search plugins.
/**
 * The Harness profile for Q4RT Studio: one route per saved connection model, the three chat modes as permission presets,
 * the approval gate, and the agent preset. Secrets: a route names its key by an environment-variable NAME; the values are
 * returned in `env` for the host to hand to the agent process and are never written to the profile file.
 */
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { standardPreset } from './preset.mjs';
import { pathForm } from './plugins/q4rt-gate.mjs';

const PROTOCOL = { 'openai-chat': 'openai-completions', 'openai-responses': 'openai-responses', anthropic: 'anthropic-messages' };
export const ASSUMED_API_CONTEXT = 32_768;

export const MODE_PRESETS = Object.freeze({
  manual: { key: 'q4rt-manual', sandbox: 'danger-full-access', approval: 'ask', name: 'Manual', description: 'Asks before changing a file or running a command that changes anything.' },
  plan: { key: 'q4rt-plan', sandbox: 'read-only', approval: 'never', name: 'Plan', description: 'Read-only. Nothing is changed and no approval prompts appear.' },
  bypass: { key: 'q4rt-bypass', sandbox: 'danger-full-access', approval: 'never', name: 'Bypass', description: 'Full access without approval prompts.' },
});
export const DEFAULT_MODE = 'manual';
export const modeOf = value => (Object.hasOwn(MODE_PRESETS, value) ? value : DEFAULT_MODE);

export const GATE_PLUGIN = fileURLToPath(new URL('./plugins/q4rt-gate.mjs', import.meta.url));

/** Qwen4-35B-A3B levels (Strata's QWEN4_LOCAL_EFFORTS): Off, Low, High, X-High; Medium goes to high. q4rt also accepts medium. */
export const Q4RT_EFFORTS = Object.freeze({ off: null, low: 'low', medium: 'medium', high: 'high', max: 'xhigh' });
const EFFORT_API_LEVELS = Object.freeze({ off: 'none', low: 'low', medium: 'medium', high: 'high', max: 'high' });
/** The chat's thinking word to the Harness level name. */
export const effortOf = value => ({ off: 'off', low: 'low', medium: 'medium', high: 'high', xhigh: 'max', max: 'max' }[String(value ?? '').toLowerCase()] ?? null);

/** Our server reads the thinking level from chat_template_kwargs (enable_thinking, reasoning_effort). */
const THINKING_COMPAT = { supportsStore: false, thinkingFormat: 'chat-template', chatTemplateKwargs: { enable_thinking: { $var: 'thinking.enabled' }, reasoning_effort: { $var: 'thinking.effort', omitWhenOff: true } } };
const AGENT_RETRY_POLICY = { mode: 'normal', retryableCodes: ['RATE_LIMIT', 'SERVER', 'TIMEOUT', 'TRANSPORT'], backoff: {} };

/** Reply room for a model of this window: 30 percent, between 4K and 32K (Strata's localOutputBudget). */
export function outputBudget(context) {
  const c = Number.isFinite(context) && context > 0 ? context : 32768;
  return Math.max(4096, Math.min(32768, Math.floor(c * 0.3)));
}
/** Compaction headroom: an eighth of what the window has left after the reply (Strata's compactionHeadroom). */
export function compactionHeadroom(context, out) {
  const room = Math.max(0, (Number.isFinite(context) && context > 0 ? context : 32768) - out);
  return Math.max(512, Math.min(65536, Math.floor(room * 0.125)));
}

/** A model server on this computer or the local network (reached directly, never through a proxy). */
export function isPrivateHost(hostname) {
  const h = String(hostname ?? '').replace(/^\[|\]$/g, '').toLowerCase();
  if (!h) return false;
  if (h === 'localhost' || h === '::1' || h.endsWith('.local') || !h.includes('.') && !h.includes(':')) return true;
  const m = /^(\d+)\.(\d+)\.\d+\.\d+$/.exec(h);
  if (!m) return /^f[cd][0-9a-f]{2}:/.test(h) || h.startsWith('fe80:');
  const [a, b] = [Number(m[1]), Number(m[2])];
  return a === 10 || a === 127 || (a === 192 && b === 168) || (a === 172 && b >= 16 && b <= 31) || (a === 169 && b === 254);
}

/** NO_PROXY for the agent: what the environment had, plus every private model-server host (dsh matches exact hosts, not CIDR). */
export function agentNoProxy(baseUrls, env = process.env) {
  const entries = new Set(String(env.no_proxy ?? env.NO_PROXY ?? '').split(/[,\s]+/).filter(Boolean));
  for (const u of baseUrls) { try { const h = new URL(u).hostname.replace(/^\[|\]$/g, ''); if (isPrivateHost(h)) entries.add(h); } catch { /* not a URL */ } }
  for (const h of ['localhost', '127.0.0.1', '::1']) entries.add(h);
  return [...entries].join(',');
}

const slug = value => String(value).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 24) || 'x';
const MCP_NAME = /^[A-Za-z0-9_-]{1,32}$/;

/** MCP servers from Settings as Harness client rows; secrets travel as env values named in the row. */
export function mcpRows(servers, env) {
  const rows = [];
  let index = 0;
  for (const [name, server] of Object.entries(servers ?? {})) {
    if (!server || server.disabled === true || !MCP_NAME.test(name) || (!server.command && !server.url)) continue;
    const token = (kind, key, value) => {
      const variable = `Q4RT_MCP_${index}_${kind}_${slug(key).replace(/-/g, '_').toUpperCase()}`;
      env[variable] = String(value);
      return `@@JS:process.env.${variable}@@`;
    };
    const timeoutMs = Number(server.timeoutSec) > 0 ? Math.round(Number(server.timeoutSec) * 1000) : undefined;
    const config = {
      serverName: name,
      ...(timeoutMs ? { toolCallTimeoutMs: timeoutMs } : {}),
      ...(server.command
        ? { transport: 'stdio', command: String(server.command), args: Array.isArray(server.args) ? server.args.map(String) : [], ...(server.cwd ? { cwd: String(server.cwd) } : {}),
          ...(server.env && Object.keys(server.env).length ? { env: Object.fromEntries(Object.entries(server.env).map(([k, v]) => [k, token('E', k, v)])) } : {}) }
        : { transport: 'streamable-http', url: String(server.url), ...(server.headers && Object.keys(server.headers).length ? { headers: Object.fromEntries(Object.entries(server.headers).map(([k, v]) => [k, token('H', k, v)])) } : {}) }),
    };
    rows.push({ id: `mcp-${slug(name)}`, name: '@deepseek-ai/dsh-mcp-client', config });
    index += 1;
  }
  return rows;
}

/**
 * @param {{routes: Array<{connection: object, modelId: string, contextMax?: number|null}>, tools: object, mcpServers: object, gate?: boolean}} input
 *   routes: one entry per (connection, model) the app knows; the first is the default
 */
export function buildProfile({ routes: wanted = [], tools = {}, mcpServers = {}, gate = true, skillsDir = null }) {
  const providers = {};
  const env = {};
  const routes = [];
  const compaction = [];
  for (const { connection: conn, modelId, contextMax } of wanted) {
    const api = PROTOCOL[conn.protocol];
    if (!api || !modelId) continue;
    const route = `c-${slug(conn.id).slice(0, 16)}`;
    const keyEnv = `Q4RT_KEY_${slug(conn.id).replace(/-/g, '_').toUpperCase().slice(0, 16)}`;
    // pi-ai's OpenAI client refuses to send without some key; a keyless server gets a placeholder.
    env[keyEnv] = conn.apiKey || 'not-needed';
    const window = Number(contextMax) > 0 ? Number(contextMax) : conn.contextMax ?? ASSUMED_API_CONTEXT;
    const out = outputBudget(window);
    const q4rt = conn.reasoningFormat === 'q4rt';
    const model = {
      id: modelId, name: modelId, contextWindow: window, maxTokens: out,
      input: conn.vision !== false && api !== 'anthropic-messages' ? ['text', 'image'] : ['text'],
      ...(q4rt ? { reasoning: true, reasoningEfforts: Q4RT_EFFORTS } : conn.reasoningFormat === 'effort' ? { reasoning: true, reasoningEfforts: EFFORT_API_LEVELS } : {}),
    };
    if (providers[route]) { if (!providers[route].models.some(m => m.id === modelId)) providers[route].models.push(model); }
    else {
      providers[route] = {
        displayName: conn.name,
        api,
        baseURL: api === 'anthropic-messages' ? conn.baseUrl.replace(/\/v1\/?$/, '') : conn.baseUrl,
        apiKeyEnv: keyEnv,
        retryPolicy: AGENT_RETRY_POLICY,
        // a long prompt read sends no tokens for a while; one hour is a backstop (Strata #3623)
        streamIdleTimeoutMs: 60 * 60_000,
        ...(api === 'openai-completions' ? { compat: q4rt ? THINKING_COMPAT : { supportsStore: false, ...(conn.reasoningFormat === 'effort' ? { supportsReasoningEffort: true } : {}) } } : {}),
        models: [model],
      };
    }
    compaction.push({ provider: route, model: modelId, headroomTokens: compactionHeadroom(window, out), thresholdRatio: 0.8 });
    routes.push({ route, connectionId: conn.id, modelId, contextWindow: window, vision: model.input.includes('image'), fp: createHash('sha256').update(JSON.stringify(providers[route])).update(env[keyEnv]).digest('hex').slice(0, 16) });
  }
  const noProxy = agentNoProxy(wanted.map(w => w.connection.baseUrl));
  env.NO_PROXY = noProxy; env.no_proxy = noProxy;
  const off = new Set(tools.off ?? []);
  const mcp = mcpRows(mcpServers, env);
  const defaultRoute = routes[0] ?? null;
  const entries = [
    ...(defaultRoute ? [{ id: 'agent-default-model', name: '@deepseek-ai/dsh-agent-default-model', config: { provider: defaultRoute.route, model: defaultRoute.modelId } }] : []),
    { id: 'llm-pi-ai', name: '@deepseek-ai/dsh-llm-pi-ai', config: { providers } },
    { id: 'permission', config: { presets: Object.fromEntries(Object.values(MODE_PRESETS).map(({ key, sandbox, approval, name, description }) => [key, { sandbox, approval, name, description }])), defaultPreset: MODE_PRESETS[DEFAULT_MODE].key } },
    // q4rt runs 8 slots with a queue of 16: helpers queue on the server (429 is retried by the Harness)
    { id: 'subagent', config: { maxActiveSubagents: 4 } },
    ...(gate ? [{ insert: [{ id: 'q4rt-gate', name: GATE_PLUGIN, config: { web: { provider: 'the web', skipAsk: tools.webWithoutAsking === true }, blocked: (tools.blockedFolders ?? []).map(f => ({ shown: f, forms: [pathForm(f).replace(/(.)\/+$/, '$1')] })) } }] }] : []),
    ...(mcp.length ? [{ insert: mcp }] : []),
    { id: 'web-search-deepseek', disabled: true },
    { id: 'preset-standard', name: '@deepseek-ai/dsh-agent-preset', config: standardPreset({ off, search: false, compaction, modelNames: false, skillsDir, skillTool: true }) },
    { id: 'session-title-llm', disabled: true },
    { id: 'office-to-pdf', disabled: true },
  ];
  const json = JSON.stringify(entries, null, 2).replace(/"@@JS:([A-Za-z0-9_.]+)@@"/g, '!!js $1');
  const patch = `# Generated by the Q4RT Studio host. Contains credential NAMES only, never values.\n${json}\n`;
  const signature = createHash('sha256').update(patch).update(JSON.stringify(Object.entries(env).sort())).digest('hex').slice(0, 16);
  return { patch, env, routes, defaultRoute, signature };
}

export const routeFor = (profile, connectionId, modelId) => profile.routes.find(r => r.connectionId === connectionId && r.modelId === modelId) ?? null;
